#pragma once

// =============================================================================
// execution/hash_table.hpp — Cache-Friendly Open-Addressing Hash Table
// =============================================================================
//
// Power-of-two linear-probing hash table designed for vectorized `Distinct`,
// `HashAgg`, and `HashJoin` operators, replacing `std::unordered_map` node
// allocations with two flat contiguous arrays:
//
//   1. `salts_` (`uint8_t[capacity]`):
//      Stores a 1-byte occupancy + 7-bit fingerprint salt per bucket:
//        - `0x00`         -> empty slot (terminates probe chain)
//        - `0x80 | h[57..63]` -> occupied slot with top 7 bits of 64-bit hash
//      64 salt bytes pack into a single CPU cache line, allowing linear probes
//      to reject empty or non-matching slots without touching `slots_` or the
//      backing `TupleDataCollection` rows.
//
//   2. `slots_` (`Slot[capacity]`, 16 bytes each):
//      Stores `{uint64_t hash, uint64_t payload}` (typically a compact
//      `TupleDataCollection` `row_id` or hash-chain head). Only inspected when
//      the 1-byte salt matches; caller equality `eq(payload)` is only invoked
//      when the full 64-bit hash also matches.
//
// Memory Governance:
//   Integrates directly with `MemoryTracker*` so every allocation and 2x
//   rehash accounts for exact byte usage, and callers can query
//   `NextRehashPeakBytes()` before inserting to decide whether to spill prior
//   to triggering table growth.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "execution/memory_manager.hpp"

namespace rocksql {

class LinearProbingHashTable {
 public:
  static constexpr size_t kInitialCapacity = 64;

  struct Slot {
    uint64_t hash = 0;
    uint64_t payload = 0;
  };

  explicit LinearProbingHashTable(MemoryTracker* tracker = nullptr) noexcept
      : tracker_(tracker) {}

  ~LinearProbingHashTable() noexcept { Reset(); }

  LinearProbingHashTable(const LinearProbingHashTable&) = delete;
  LinearProbingHashTable& operator=(const LinearProbingHashTable&) = delete;

  LinearProbingHashTable(LinearProbingHashTable&& other) noexcept
      : tracker_(other.tracker_),
        salts_(std::move(other.salts_)),
        slots_(std::move(other.slots_)),
        capacity_(std::exchange(other.capacity_, 0)),
        mask_(std::exchange(other.mask_, 0)),
        size_(std::exchange(other.size_, 0)),
        tracked_bytes_(std::exchange(other.tracked_bytes_, 0)) {}

  LinearProbingHashTable& operator=(LinearProbingHashTable&& other) noexcept {
    if (this == &other) {
      return *this;
    }

    Reset();
    tracker_ = other.tracker_;
    salts_ = std::move(other.salts_);
    slots_ = std::move(other.slots_);
    capacity_ = std::exchange(other.capacity_, 0);
    mask_ = std::exchange(other.mask_, 0);
    size_ = std::exchange(other.size_, 0);
    tracked_bytes_ = std::exchange(other.tracked_bytes_, 0);
    return *this;
  }

  // Rebinds the tracker (only valid when the table is empty).
  void SetTracker(MemoryTracker* tracker) noexcept {
    if (tracked_bytes_ > 0 && tracker_ != nullptr) {
      tracker_->Release(tracked_bytes_);
    }
    tracker_ = tracker;
    if (tracked_bytes_ > 0 && tracker_ != nullptr) {
      tracker_->Reserve(tracked_bytes_);
    }
  }

  // Returns `true` iff inserting one more entry will trigger a 2x rehash
  // (maintaining max load factor <= 0.70).
  [[nodiscard]] bool NeedsGrow() const noexcept {
    return capacity_ == 0 || (size_ + 1) * 10 > capacity_ * 7;
  }

  // Returns the additional bytes required by the next rehash (or 0 if the next
  // insertion will not grow). Callers should pass this to
  // `MemoryTracker::ShouldSpill(...)` BEFORE calling `Emplace` so spill-worthy
  // operators flush prior to doubling the bucket arrays.
  [[nodiscard]] uint64_t NextGrowthBytes() const noexcept {
    if (!NeedsGrow()) {
      return 0;
    }

    const size_t next_cap =
        (capacity_ == 0) ? kInitialCapacity : (capacity_ * 2);
    return static_cast<uint64_t>(next_cap) *
           static_cast<uint64_t>(sizeof(uint8_t) + sizeof(Slot));
  }

  // Looks up an existing entry matching `hash` and `eq(slot_payload)`.
  // Returns a pointer to the stored `payload`, or `nullptr` if absent.
  template <typename EqualFn>
  [[nodiscard]] uint64_t* Find(uint64_t hash, EqualFn&& eq) {
    if (capacity_ == 0) {
      return nullptr;
    }

    const uint8_t target_salt = MakeSalt(hash);
    size_t idx = static_cast<size_t>(hash) & mask_;

    for (;;) {
      const uint8_t salt = salts_[idx];
      if (salt == 0) {
        return nullptr;
      }

      if (salt == target_salt && slots_[idx].hash == hash &&
          eq(slots_[idx].payload)) {
        return &slots_[idx].payload;
      }

      idx = (idx + 1) & mask_;
    }
  }

  template <typename EqualFn>
  [[nodiscard]] const uint64_t* Find(uint64_t hash, EqualFn&& eq) const {
    if (capacity_ == 0) {
      return nullptr;
    }

    const uint8_t target_salt = MakeSalt(hash);
    size_t idx = static_cast<size_t>(hash) & mask_;

    for (;;) {
      const uint8_t salt = salts_[idx];
      if (salt == 0) {
        return nullptr;
      }

      if (salt == target_salt && slots_[idx].hash == hash &&
          eq(slots_[idx].payload)) {
        return &slots_[idx].payload;
      }

      idx = (idx + 1) & mask_;
    }
  }

  // Finds an existing key matching `(hash, eq)` or inserts `(hash, payload)`.
  // Returns `{&slot.payload, inserted}` where `inserted == true` iff a new
  // entry was created.
  template <typename EqualFn>
  std::pair<uint64_t*, bool> Emplace(uint64_t hash, uint64_t payload,
                                     EqualFn&& eq) {
    if (NeedsGrow()) {
      const size_t next_cap =
          (capacity_ == 0) ? kInitialCapacity : (capacity_ * 2);
      Rehash(next_cap);
    }

    const uint8_t target_salt = MakeSalt(hash);
    size_t idx = static_cast<size_t>(hash) & mask_;

    for (;;) {
      const uint8_t salt = salts_[idx];
      if (salt == 0) {
        salts_[idx] = target_salt;
        slots_[idx] = Slot{hash, payload};
        ++size_;
        return {&slots_[idx].payload, true};
      }

      if (salt == target_salt && slots_[idx].hash == hash &&
          eq(slots_[idx].payload)) {
        return {&slots_[idx].payload, false};
      }

      idx = (idx + 1) & mask_;
    }
  }

  // Inserts a guaranteed-distinct entry without invoking an equality callback
  // (useful when migrating already-deduplicated rows or building hash chains).
  uint64_t* InsertUnique(uint64_t hash, uint64_t payload) {
    if (NeedsGrow()) {
      const size_t next_cap =
          (capacity_ == 0) ? kInitialCapacity : (capacity_ * 2);
      Rehash(next_cap);
    }

    const uint8_t target_salt = MakeSalt(hash);
    size_t idx = static_cast<size_t>(hash) & mask_;

    while (salts_[idx] != 0) {
      idx = (idx + 1) & mask_;
    }

    salts_[idx] = target_salt;
    slots_[idx] = Slot{hash, payload};
    ++size_;
    return &slots_[idx].payload;
  }

  // Pre-sizes the bucket table to hold at least `expected_entries` without
  // intermediate rehashes.
  void Reserve(size_t expected_entries) {
    if (expected_entries == 0) {
      return;
    }

    size_t target_cap = kInitialCapacity;
    while (expected_entries * 10 > target_cap * 7) {
      target_cap *= 2;
    }

    if (target_cap > capacity_) {
      Rehash(target_cap);
    }
  }

  // Releases all bucket storage and returns tracked bytes to `MemoryTracker`.
  void Reset() noexcept {
    std::vector<uint8_t>().swap(salts_);
    std::vector<Slot>().swap(slots_);
    capacity_ = 0;
    mask_ = 0;
    size_ = 0;

    if (tracked_bytes_ > 0) {
      if (tracker_ != nullptr) {
        tracker_->Release(tracked_bytes_);
      }
      tracked_bytes_ = 0;
    }
  }

  [[nodiscard]] size_t Size() const noexcept { return size_; }
  [[nodiscard]] bool Empty() const noexcept { return size_ == 0; }
  [[nodiscard]] size_t Capacity() const noexcept { return capacity_; }
  [[nodiscard]] uint64_t MemoryBytes() const noexcept { return tracked_bytes_; }

 private:
  static constexpr uint8_t MakeSalt(uint64_t hash) noexcept {
    return static_cast<uint8_t>((hash >> 57) | 0x80U);
  }

  void Rehash(size_t new_capacity) {
    const uint64_t new_bytes =
        static_cast<uint64_t>(new_capacity) *
        static_cast<uint64_t>(sizeof(uint8_t) + sizeof(Slot));

    // Reserve new buffer bytes before allocating so `MemoryTracker::peak_bytes_`
    // captures the true transient peak while old and new tables coexist.
    if (tracker_ != nullptr) {
      tracker_->Reserve(new_bytes);
    }

    std::vector<uint8_t> new_salts(new_capacity, 0);
    std::vector<Slot> new_slots(new_capacity);
    const size_t new_mask = new_capacity - 1;

    for (size_t i = 0; i < capacity_; ++i) {
      if (salts_[i] == 0) {
        continue;
      }

      const Slot& old_slot = slots_[i];
      size_t idx = static_cast<size_t>(old_slot.hash) & new_mask;
      while (new_salts[idx] != 0) {
        idx = (idx + 1) & new_mask;
      }

      new_salts[idx] = salts_[i];
      new_slots[idx] = old_slot;
    }

    const uint64_t old_bytes = tracked_bytes_;
    salts_.swap(new_salts);
    slots_.swap(new_slots);
    capacity_ = new_capacity;
    mask_ = new_mask;
    tracked_bytes_ = new_bytes;

    // Release old arrays and return their tracked bytes immediately.
    std::vector<uint8_t>().swap(new_salts);
    std::vector<Slot>().swap(new_slots);
    if (old_bytes > 0 && tracker_ != nullptr) {
      tracker_->Release(old_bytes);
    }
  }

  MemoryTracker* tracker_ = nullptr;
  std::vector<uint8_t> salts_;
  std::vector<Slot> slots_;
  size_t capacity_ = 0;
  size_t mask_ = 0;
  size_t size_ = 0;
  uint64_t tracked_bytes_ = 0;
};

}  // namespace rocksql
