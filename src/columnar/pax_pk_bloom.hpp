#pragma once

// =============================================================================
// columnar/pax_pk_bloom.hpp — Cache-Line Blocked Primary-Key Bloom Filter
// =============================================================================
//
// Compact, cache-friendly Blocked Bloom Filter attached lazily to immutable
// `PaxSegmentReader` instances for sub-millisecond cold-partition PK lookups
// (`ColumnarManager::LookupColdRowByPk()`):
//   - 64-byte (512-bit) cache-line-aligned blocks (`alignas(64)`) so every
//     `MayContain()` probe touches at most ONE CPU cache line.
//   - 10 bits/key target density with `k = 7` independent bit probes per block
//     (~0.95% false-positive rate, mathematically guaranteed 0% false
//     negatives).
//   - Seeded with `HashBytes64()` (`XXH3-64`) plus a SplitMix64 avalanche mix
//     deriving the block index and 7 independent 9-bit intra-block offsets in
//     O(1) with zero modulo division.
//
// Dependency Invariant:
//   Depends strictly on `common/base/hash_utils.hpp` and the C++ standard
//   library (zero storage, txn, catalog, or upper-layer includes).
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace rocksql {

class PaxPkBloomFilter {
 public:
  // Target bits per inserted key (~0.95% FP rate at `k = 7` probes per
  // 512-bit cache-line block).
  static constexpr uint64_t kBitsPerKey = 10;
  static constexpr uint32_t kBitsPerBlock = 512;
  static constexpr uint32_t kBlockBytes = 64;
  static constexpr uint32_t kProbesPerKey = 7;

  PaxPkBloomFilter() = default;

  // Computes the exact heap byte footprint required for `expected_keys` keys
  // (a multiple of `kBlockBytes`, or `0` when `expected_keys == 0`).
  [[nodiscard]] static uint64_t ComputeRequiredBytes(
      uint64_t expected_keys) noexcept;

  // Allocates and zero-initializes blocks sized for `expected_keys`.
  void Init(uint64_t expected_keys);

  // Inserts one raw MemComparable PK byte slice into the filter.
  void Add(std::string_view key) noexcept;

  // Convenience builder initializing and populating the filter from `keys`.
  [[nodiscard]] static PaxPkBloomFilter Build(
      std::span<const std::string_view> keys);

  // Returns `true` if `key` may be present (guaranteed `true` for every key
  // previously passed to `Add()`), or `false` if `key` is definitely absent.
  [[nodiscard]] bool MayContain(std::string_view key) const noexcept;

  [[nodiscard]] bool Empty() const noexcept { return blocks_.empty(); }

  [[nodiscard]] uint64_t MemoryBytes() const noexcept {
    return static_cast<uint64_t>(blocks_.size()) * sizeof(Block);
  }

  [[nodiscard]] uint32_t BlockCount() const noexcept {
    return static_cast<uint32_t>(blocks_.size());
  }

 private:
  struct alignas(kBlockBytes) Block {
    std::array<uint64_t, 8> words{};
  };
  static_assert(sizeof(Block) == kBlockBytes);

  std::vector<Block> blocks_;
};

}  // namespace rocksql
