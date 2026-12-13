#pragma once

// =============================================================================
// runtime/vector/hash_table.hpp — 16-Byte SwissTable SIMD Open-Addressing Hash Table
// =============================================================================
//
// Power-of-two append-only SwissTable hash table shared across RockSQL's
// vectorized hash operators (`HashJoin`, `HashAgg`, `Distinct`, `SetOp`,
// `RecursiveCTE`, `StreamDistinct`, and `Window`), storing two flat arrays:
//
//   1. `salts_` (`uint8_t[capacity + 16]`):
//      Stores a 1-byte occupancy + 7-bit H2 fingerprint per bucket:
//        - `0x00`               -> empty slot (terminates probe sequence)
//        - `0x80 | h[57..63]`   -> occupied slot with 7-bit hash fingerprint
//      The final 16 bytes mirror `salts_[0..15]` so any unaligned 16-byte SIMD
//      or 8B SWAR group load starting at `group_pos in [0, capacity)` wraps
//      circularly without boundary branches.
//
//   2. `slots_` (`Slot[capacity]`, 16 bytes each):
//      Stores `{uint64_t hash, uint64_t payload}` (typically a compact
//      `TupleDataCollection` `row_id` or `KeyBucket` index). Only inspected on
//      a 1-byte salt hit; caller equality `eq(payload)` runs only when the full
//      64-bit hash also matches.
//
// Probing & Two-Stage Prefetching:
//   - Probing advances in 16-slot triangular steps (`jump += 16`,
//     `group_pos = (group_pos + jump) & mask_`). For any power-of-two capacity
//     `2^m >= 16`, `T_k = k*(k+1)/2 mod 2^(m-4)` visits every disjoint 16-slot
//     group exactly once, reducing primary clustering while guaranteeing
//     termination under max load factor `<= 0.70`.
//   - `PrefetchGroup(hash)` and `FindSingleHashCandidate(hash, &payload)` enable
//     two-stage software prefetching in `HashJoinState::ProbeKeysBatch`: Stage 1
//     isolates `salts_`/`slots_` cache misses, and Stage 2 prefetches
//     `TupleDataCollection` rows before key-equality verification.
//
// Memory Governance:
//   Integrates directly with `OperatorMemoryPool*`, accounting for the exact
//   byte footprint `(capacity + 16) * sizeof(uint8_t) + capacity *
//   sizeof(Slot)` across allocations, 2x rehashes, and `Reset()`.
// =============================================================================

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#if (defined(__aarch64__) || defined(_M_ARM64)) && \
    (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#include <arm_neon.h>
#define ROCKSQL_SWISS_HAS_NEON 1
#elif defined(__SSE2__)
#include <emmintrin.h>
#define ROCKSQL_SWISS_HAS_SSE2 1
#endif

#include "runtime/resource/memory_pool.hpp"

namespace rocksql {

// Result hint returned by `FindSingleHashCandidate` during Stage-1 hash-table
// probing (inspecting only `salts_` and `slots_` without touching tuple rows).
enum class HashLookupHint : uint8_t {
  MISS = 0,              // Guaranteed absent in the entire probe chain.
  SINGLE_CANDIDATE = 1,  // Exactly 1 slot matched the 64-bit hash.
  MULTI_CANDIDATE = 2,   // >= 2 slots matched the 64-bit hash (rare collision).
};

// -----------------------------------------------------------------------------
// Portable 8-Byte SWAR 16-Slot Control Group (Always Compiled & Unit-Tested)
// -----------------------------------------------------------------------------

class SwissGroupPortable {
 public:
  static constexpr size_t kWidth = 16;

  // Dual 64-bit lane bitmask iterating low 8 lanes (`0..7`) then high 8 lanes
  // (`8..15`) in ascending order. Each matching byte sets its MSB (`0x80`).
  class BitMask {
   public:
    constexpr BitMask(uint64_t lo, uint64_t hi) noexcept : lo_(lo), hi_(hi) {}

    [[nodiscard]] constexpr explicit operator bool() const noexcept {
      return (lo_ | hi_) != 0;
    }

    [[nodiscard]] constexpr size_t LowestBitSet() const noexcept {
      if (lo_ != 0) {
        return static_cast<size_t>(std::countr_zero(lo_) >> 3);
      }
      return 8U + static_cast<size_t>(std::countr_zero(hi_) >> 3);
    }

    constexpr void Advance() noexcept {
      if (lo_ != 0) {
        lo_ &= (lo_ - 1);
      } else {
        hi_ &= (hi_ - 1);
      }
    }

   private:
    uint64_t lo_ = 0;
    uint64_t hi_ = 0;
  };

  explicit SwissGroupPortable(const uint8_t* ctrl) noexcept {
    std::memcpy(&lo_, ctrl, sizeof(uint64_t));
    std::memcpy(&hi_, ctrl + 8, sizeof(uint64_t));

    // Normalize lane byte order to little-endian so `ctrl[0]` always resides in
    // bits `[0..7]` of `lo_` and `std::countr_zero(lo_) >> 3` returns exact
    // ascending lane indices on both little-endian and big-endian targets.
    if constexpr (std::endian::native == std::endian::big) {
      lo_ = ByteSwap64(lo_);
      hi_ = ByteSwap64(hi_);
    }
  }

  [[nodiscard]] BitMask MatchSalt(uint8_t salt) const noexcept {
    const uint64_t broadcast = 0x0101010101010101ULL * salt;
    return BitMask(HasZeroByteExact(lo_ ^ broadcast),
                   HasZeroByteExact(hi_ ^ broadcast));
  }

  [[nodiscard]] BitMask MatchEmpty() const noexcept {
    return BitMask(HasZeroByteExact(lo_), HasZeroByteExact(hi_));
  }

 private:
  [[nodiscard]] static constexpr uint64_t ByteSwap64(uint64_t x) noexcept {
    return ((x & 0x00000000000000FFULL) << 56) |
           ((x & 0x000000000000FF00ULL) << 40) |
           ((x & 0x0000000000FF0000ULL) << 24) |
           ((x & 0x00000000FF000000ULL) << 8) |
           ((x & 0x000000FF00000000ULL) >> 8) |
           ((x & 0x0000FF0000000000ULL) >> 24) |
           ((x & 0x00FF000000000000ULL) >> 40) |
           ((x & 0xFF00000000000000ULL) >> 56);
  }

  // Borrow-free per-byte zero detector: sets bit 7 (`0x80`) of byte `i` iff
  // byte `i` of `x` is strictly `0x00`. Unlike `((x - 0x01...) & ~x & 0x80...)`,
  // there is zero inter-byte borrow, so adjacent `(b, b ^ 1)` salts (e.g.
  // `0x80, 0x81` or `0xFE, 0xFF`) never false-trigger neighboring lanes.
  [[nodiscard]] static constexpr uint64_t HasZeroByteExact(
      uint64_t x) noexcept {
    const uint64_t t = (x & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL;
    return ~(t | x) & 0x8080808080808080ULL;
  }

  uint64_t lo_ = 0;
  uint64_t hi_ = 0;
};

// -----------------------------------------------------------------------------
// Native Hardware SIMD 16-Slot Control Group (ARM64 NEON / x86_64 SSE2)
// -----------------------------------------------------------------------------

#if defined(ROCKSQL_SWISS_HAS_NEON)

class SwissGroupNative {
 public:
  static constexpr size_t kWidth = 16;

  // 4-bit-per-lane narrowed NEON bitmask where matching lane `k in [0..15]`
  // sets bit `4 * k` (`mask & 0x1111111111111111ULL`).
  class BitMask {
   public:
    constexpr explicit BitMask(uint64_t mask) noexcept : mask_(mask) {}

    [[nodiscard]] constexpr explicit operator bool() const noexcept {
      return mask_ != 0;
    }

    [[nodiscard]] constexpr size_t LowestBitSet() const noexcept {
      return static_cast<size_t>(std::countr_zero(mask_) >> 2);
    }

    constexpr void Advance() noexcept { mask_ &= (mask_ - 1); }

   private:
    uint64_t mask_ = 0;
  };

  explicit SwissGroupNative(const uint8_t* ctrl) noexcept
      : ctrl_(vld1q_u8(ctrl)) {}

  [[nodiscard]] BitMask MatchSalt(uint8_t salt) const noexcept {
    const uint8x16_t cmp = vceqq_u8(ctrl_, vdupq_n_u8(salt));
    return NarrowMatch(cmp);
  }

  [[nodiscard]] BitMask MatchEmpty() const noexcept {
    const uint8x16_t cmp = vceqq_u8(ctrl_, vdupq_n_u8(0));
    return NarrowMatch(cmp);
  }

 private:
  // Packs 16 comparison bytes (`0x00`/`0xFF`) into 16 4-bit nibbles via
  // `vshrn_n_u16(..., 4)` and keeps bit 0 of each nibble (`0x1111...`) so
  // `mask_ &= (mask_ - 1)` steps one lane per cycle.
  [[nodiscard]] static BitMask NarrowMatch(uint8x16_t cmp) noexcept {
    const uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(cmp), 4);
    const uint64_t raw = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
    return BitMask(raw & 0x1111111111111111ULL);
  }

  uint8x16_t ctrl_;
};

#elif defined(ROCKSQL_SWISS_HAS_SSE2)

class SwissGroupNative {
 public:
  static constexpr size_t kWidth = 16;

  // 1-bit-per-lane 16-bit SSE2 movemask where matching lane `k in [0..15]`
  // sets bit `k`.
  class BitMask {
   public:
    constexpr explicit BitMask(uint32_t mask) noexcept : mask_(mask) {}

    [[nodiscard]] constexpr explicit operator bool() const noexcept {
      return mask_ != 0;
    }

    [[nodiscard]] constexpr size_t LowestBitSet() const noexcept {
      return static_cast<size_t>(std::countr_zero(mask_));
    }

    constexpr void Advance() noexcept { mask_ &= (mask_ - 1); }

   private:
    uint32_t mask_ = 0;
  };

  explicit SwissGroupNative(const uint8_t* ctrl) noexcept
      : ctrl_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ctrl))) {}

  [[nodiscard]] BitMask MatchSalt(uint8_t salt) const noexcept {
    const __m128i cmp =
        _mm_cmpeq_epi8(ctrl_, _mm_set1_epi8(static_cast<char>(salt)));
    return BitMask(static_cast<uint32_t>(_mm_movemask_epi8(cmp)));
  }

  [[nodiscard]] BitMask MatchEmpty() const noexcept {
    const __m128i cmp = _mm_cmpeq_epi8(ctrl_, _mm_setzero_si128());
    return BitMask(static_cast<uint32_t>(_mm_movemask_epi8(cmp)));
  }

 private:
  __m128i ctrl_;
};

#else

using SwissGroupNative = SwissGroupPortable;

#endif

// -----------------------------------------------------------------------------
// Parameterized 16-Byte SwissTable Hash Table (`BasicLinearProbingHashTable`)
// -----------------------------------------------------------------------------

template <typename GroupPolicy = SwissGroupNative>
class BasicLinearProbingHashTable {
 public:
  static constexpr size_t kGroupWidth = GroupPolicy::kWidth;
  static constexpr size_t kInitialCapacity = 64;
  static constexpr uint8_t kEmptySalt = 0;

  // Exact byte footprint `(cap + kGroupWidth) * sizeof(uint8_t) + cap *
  // sizeof(Slot)` for a power-of-two table capacity `cap`.
  [[nodiscard]] static constexpr uint64_t BytesForCapacity(
      size_t cap) noexcept {
    return static_cast<uint64_t>(cap + kGroupWidth) *
               static_cast<uint64_t>(sizeof(uint8_t)) +
           static_cast<uint64_t>(cap) * static_cast<uint64_t>(sizeof(Slot));
  }

  static_assert(kGroupWidth == 16, "SwissTable control group must be 16 bytes");
  static_assert((kInitialCapacity & (kInitialCapacity - 1)) == 0 &&
                    kInitialCapacity >= kGroupWidth,
                "kInitialCapacity must be a power of two >= kGroupWidth");

  struct Slot {
    uint64_t hash = 0;
    uint64_t payload = 0;
  };

  explicit BasicLinearProbingHashTable(
      OperatorMemoryPool* tracker = nullptr) noexcept
      : tracker_(tracker) {}

  ~BasicLinearProbingHashTable() noexcept { Reset(); }

  BasicLinearProbingHashTable(const BasicLinearProbingHashTable&) = delete;
  BasicLinearProbingHashTable& operator=(const BasicLinearProbingHashTable&) =
      delete;

  BasicLinearProbingHashTable(BasicLinearProbingHashTable&& other) noexcept
      : tracker_(other.tracker_),
        salts_(std::move(other.salts_)),
        slots_(std::move(other.slots_)),
        capacity_(std::exchange(other.capacity_, 0)),
        mask_(std::exchange(other.mask_, 0)),
        size_(std::exchange(other.size_, 0)),
        tracked_bytes_(std::exchange(other.tracked_bytes_, 0)) {}

  BasicLinearProbingHashTable& operator=(
      BasicLinearProbingHashTable&& other) noexcept {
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

  // Rebinds the tracker (transferring any currently tracked bytes cleanly).
  void SetTracker(OperatorMemoryPool* tracker) noexcept {
    if (tracked_bytes_ > 0 && tracker_ != nullptr) {
      tracker_->Release(tracked_bytes_);
    }
    tracker_ = tracker;
    if (tracked_bytes_ > 0 && tracker_ != nullptr) {
      tracker_->Reserve(tracked_bytes_);
    }
  }

  // Returns `true` iff inserting one more entry will trigger a 2x rehash
  // (maintaining max load factor <= 0.70 so at least 30% of slots stay empty).
  [[nodiscard]] bool NeedsGrow() const noexcept {
    return capacity_ == 0 || (size_ + 1) * 10 > capacity_ * 7;
  }

  // Returns the exact byte footprint required by the next rehash (or 0 if the
  // next insertion will not grow), including the 16-byte mirrored control tail.
  // Callers should pass this to `OperatorMemoryPool::ShouldSpill(...)` BEFORE
  // inserting so spill-worthy operators flush prior to doubling the table.
  [[nodiscard]] uint64_t NextGrowthBytes() const noexcept {
    if (!NeedsGrow()) {
      return 0;
    }

    const size_t next_cap =
        (capacity_ == 0) ? kInitialCapacity : (capacity_ * 2);
    return BytesForCapacity(next_cap);
  }

  // Issues read-only L2/L3 software prefetches for the initial SwissTable
  // control group and slot cache line corresponding to `hash`.
  void PrefetchGroup(uint64_t hash) const noexcept {
    if (capacity_ == 0) {
      return;
    }

    const size_t pos = static_cast<size_t>(hash) & mask_;
    __builtin_prefetch(salts_.data() + pos, /*rw=*/0, /*locality=*/1);
    __builtin_prefetch(slots_.data() + pos, /*rw=*/0, /*locality=*/1);
  }

  // Stage-1 hash-only probe for two-stage software prefetching: walks the
  // SwissTable probe chain inspecting ONLY `salts_` and `slots_` (zero
  // `TupleDataCollection` accesses).
  //   - `MISS`: guaranteed absent in the entire probe chain.
  //   - `SINGLE_CANDIDATE`: `*out_payload` holds the unique slot whose 64-bit
  //     hash matched; caller prefetches the tuple row and checks equality once.
  //   - `MULTI_CANDIDATE`: >= 2 distinct slots shared the exact 64-bit hash
  //     (caller falls back to `Find(hash, eq)`).
  [[nodiscard]] HashLookupHint FindSingleHashCandidate(
      uint64_t hash, uint64_t* out_payload) const noexcept {
    if (capacity_ == 0) {
      return HashLookupHint::MISS;
    }

    const uint8_t target_salt = MakeSalt(hash);
    size_t group_pos = static_cast<size_t>(hash) & mask_;
    size_t jump = 0;
    size_t hits = 0;

    for (;;) {
      const GroupPolicy group(salts_.data() + group_pos);

      auto salt_mask = group.MatchSalt(target_salt);
      while (salt_mask) {
        const size_t slot_idx = (group_pos + salt_mask.LowestBitSet()) & mask_;
        if (slots_[slot_idx].hash == hash) {
          if (hits == 0) {
            *out_payload = slots_[slot_idx].payload;
            ++hits;
          } else {
            return HashLookupHint::MULTI_CANDIDATE;
          }
        }
        salt_mask.Advance();
      }

      if (group.MatchEmpty()) {
        return (hits == 1) ? HashLookupHint::SINGLE_CANDIDATE
                           : HashLookupHint::MISS;
      }

      jump += kGroupWidth;
      group_pos = (group_pos + jump) & mask_;
    }
  }

  // Looks up an existing entry matching `hash` and `eq(slot_payload)`.
  // Returns a pointer to the stored `payload`, or `nullptr` if absent.
  template <typename EqualFn>
  [[nodiscard]] uint64_t* Find(uint64_t hash, EqualFn&& eq) {
    if (capacity_ == 0) {
      return nullptr;
    }

    const uint8_t target_salt = MakeSalt(hash);
    size_t group_pos = static_cast<size_t>(hash) & mask_;
    size_t jump = 0;

    for (;;) {
      const GroupPolicy group(salts_.data() + group_pos);

      auto salt_mask = group.MatchSalt(target_salt);
      while (salt_mask) {
        const size_t slot_idx = (group_pos + salt_mask.LowestBitSet()) & mask_;
        if (slots_[slot_idx].hash == hash && eq(slots_[slot_idx].payload)) {
          return &slots_[slot_idx].payload;
        }
        salt_mask.Advance();
      }

      if (group.MatchEmpty()) {
        return nullptr;
      }

      jump += kGroupWidth;
      group_pos = (group_pos + jump) & mask_;
    }
  }

  template <typename EqualFn>
  [[nodiscard]] const uint64_t* Find(uint64_t hash, EqualFn&& eq) const {
    if (capacity_ == 0) {
      return nullptr;
    }

    const uint8_t target_salt = MakeSalt(hash);
    size_t group_pos = static_cast<size_t>(hash) & mask_;
    size_t jump = 0;

    for (;;) {
      const GroupPolicy group(salts_.data() + group_pos);

      auto salt_mask = group.MatchSalt(target_salt);
      while (salt_mask) {
        const size_t slot_idx = (group_pos + salt_mask.LowestBitSet()) & mask_;
        if (slots_[slot_idx].hash == hash && eq(slots_[slot_idx].payload)) {
          return &slots_[slot_idx].payload;
        }
        salt_mask.Advance();
      }

      if (group.MatchEmpty()) {
        return nullptr;
      }

      jump += kGroupWidth;
      group_pos = (group_pos + jump) & mask_;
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
    size_t group_pos = static_cast<size_t>(hash) & mask_;
    size_t jump = 0;

    for (;;) {
      const GroupPolicy group(salts_.data() + group_pos);

      auto salt_mask = group.MatchSalt(target_salt);
      while (salt_mask) {
        const size_t slot_idx = (group_pos + salt_mask.LowestBitSet()) & mask_;
        if (slots_[slot_idx].hash == hash && eq(slots_[slot_idx].payload)) {
          return {&slots_[slot_idx].payload, false};
        }
        salt_mask.Advance();
      }

      const auto empty_mask = group.MatchEmpty();
      if (empty_mask) {
        const size_t insert_idx =
            (group_pos + empty_mask.LowestBitSet()) & mask_;
        SetSalt(salts_, capacity_, insert_idx, target_salt);
        slots_[insert_idx] = Slot{hash, payload};
        ++size_;
        return {&slots_[insert_idx].payload, true};
      }

      jump += kGroupWidth;
      group_pos = (group_pos + jump) & mask_;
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
    size_t group_pos = static_cast<size_t>(hash) & mask_;
    size_t jump = 0;

    for (;;) {
      const GroupPolicy group(salts_.data() + group_pos);
      const auto empty_mask = group.MatchEmpty();
      if (empty_mask) {
        const size_t insert_idx =
            (group_pos + empty_mask.LowestBitSet()) & mask_;
        SetSalt(salts_, capacity_, insert_idx, target_salt);
        slots_[insert_idx] = Slot{hash, payload};
        ++size_;
        return &slots_[insert_idx].payload;
      }

      jump += kGroupWidth;
      group_pos = (group_pos + jump) & mask_;
    }
  }

  // Visits every occupied `(hash, payload)` entry in `[0 .. capacity_)`
  // (strictly skipping empty slots and the mirrored control tail).
  template <typename Fn>
  void ForEachEntry(Fn&& fn) const {
    for (size_t i = 0; i < capacity_; ++i) {
      if (salts_[i] != kEmptySalt) {
        fn(slots_[i].hash, slots_[i].payload);
      }
    }
  }

  // Pre-sizes the bucket table to hold at least `expected_entries` without
  // intermediate rehashes.
  void Reserve(size_t expected_entries) {
    if (expected_entries == 0) {
      return;
    }

    // Overflow-safe `expected_entries > floor(target_cap * 0.7)` capacity loop.
    size_t target_cap = kInitialCapacity;
    while (target_cap <= (std::numeric_limits<size_t>::max() >> 1) &&
           expected_entries >
               (target_cap / 10) * 7 + ((target_cap % 10) * 7) / 10) {
      target_cap *= 2;
    }

    if (target_cap > capacity_) {
      Rehash(target_cap);
    }
  }

  // Pre-sizes an empty table (`capacity_ == 0`) to hold up to
  // `expected_entries` at 0.70 max load factor while strictly bounding the
  // allocation to `BytesForCapacity(target_cap) <= max_bytes`.
  //
  // No-op if the table is already allocated (`capacity_ != 0`),
  // `expected_entries == 0`, or even `kInitialCapacity` exceeds `max_bytes`.
  void ReserveBounded(size_t expected_entries, uint64_t max_bytes) {
    if (capacity_ != 0 || expected_entries == 0 ||
        max_bytes < BytesForCapacity(kInitialCapacity)) {
      return;
    }

    constexpr size_t kMaxSafeCap = static_cast<size_t>(
        (std::numeric_limits<uint64_t>::max() - kGroupWidth) /
        (sizeof(uint8_t) + sizeof(Slot)));

    size_t target_cap = kInitialCapacity;
    while (target_cap <= (kMaxSafeCap >> 1) &&
           expected_entries >
               (target_cap / 10) * 7 + ((target_cap % 10) * 7) / 10) {
      const size_t next_cap = target_cap * 2;
      if (BytesForCapacity(next_cap) > max_bytes) {
        break;
      }
      target_cap = next_cap;
    }

    Rehash(target_cap);
  }

  // Releases all bucket storage and returns tracked bytes to
  // `OperatorMemoryPool`.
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

  // Writes `salt` into `salts[idx]` and mirrors slots `[0 .. kGroupWidth)` into
  // `[cap .. cap + kGroupWidth)` so wrap-around 16-byte loads always see
  // consistent control bytes.
  static void SetSalt(std::vector<uint8_t>& salts, size_t cap, size_t idx,
                      uint8_t salt) noexcept {
    salts[idx] = salt;
    if (idx < kGroupWidth) {
      salts[idx + cap] = salt;
    }
  }

  void Rehash(size_t new_capacity) {
    const uint64_t new_bytes = BytesForCapacity(new_capacity);

    // Reserve new buffer bytes before allocating so `OperatorMemoryPool::PeakBytes()`
    // captures the true transient peak while old and new tables coexist.
    if (tracker_ != nullptr) {
      tracker_->Reserve(new_bytes);
    }

    std::vector<uint8_t> new_salts(new_capacity + kGroupWidth, 0);
    std::vector<Slot> new_slots(new_capacity);
    const size_t new_mask = new_capacity - 1;

    // Iterate strictly over `[0 .. capacity_)` (never into the mirrored tail).
    for (size_t i = 0; i < capacity_; ++i) {
      if (salts_[i] == kEmptySalt) {
        continue;
      }

      const Slot& old_slot = slots_[i];
      size_t group_pos = static_cast<size_t>(old_slot.hash) & new_mask;
      size_t jump = 0;

      for (;;) {
        const GroupPolicy group(new_salts.data() + group_pos);
        const auto empty_mask = group.MatchEmpty();
        if (empty_mask) {
          const size_t insert_idx =
              (group_pos + empty_mask.LowestBitSet()) & new_mask;
          // Mirror immediately during rehash so subsequent wrap-around probes
          // inside `new_salts` never miss newly inserted slots in `[0..15]`.
          SetSalt(new_salts, new_capacity, insert_idx, salts_[i]);
          new_slots[insert_idx] = old_slot;
          break;
        }

        jump += kGroupWidth;
        group_pos = (group_pos + jump) & new_mask;
      }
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

  OperatorMemoryPool* tracker_ = nullptr;
  std::vector<uint8_t> salts_;
  std::vector<Slot> slots_;
  size_t capacity_ = 0;
  size_t mask_ = 0;
  size_t size_ = 0;
  uint64_t tracked_bytes_ = 0;
};

using LinearProbingHashTable = BasicLinearProbingHashTable<>;

}  // namespace rocksql
