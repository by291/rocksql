// =============================================================================
// columnar/pax_pk_bloom.cpp — Cache-Line Blocked Primary-Key Bloom Filter
// =============================================================================

#include "columnar/pax_pk_bloom.hpp"

#include <algorithm>
#include <limits>

#include "common/base/hash_utils.hpp"

namespace rocksql {
namespace {

// Applies a full-avalanche SplitMix64 finalizer to derive 64 independent high-
// entropy bits from the primary `XXH3-64` digest.
[[nodiscard]] inline uint64_t MixBits64(uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// Fast division-free uniform reduction mapping a 32-bit hash into `[0, range)`.
[[nodiscard]] inline uint32_t FastRange32(uint32_t hash,
                                          uint32_t range) noexcept {
  return static_cast<uint32_t>((static_cast<uint64_t>(hash) * range) >> 32);
}

[[nodiscard]] uint32_t ComputeBlockCount(uint64_t expected_keys) noexcept {
  if (expected_keys == 0) {
    return 0;
  }

  // Guard against 64-bit overflow for pathological counts.
  constexpr uint64_t kMaxKeys = (std::numeric_limits<uint64_t>::max() -
                                 (PaxPkBloomFilter::kBitsPerBlock - 1u)) /
                                PaxPkBloomFilter::kBitsPerKey;
  const uint64_t clamped_keys = std::min(expected_keys, kMaxKeys);
  const uint64_t total_bits = clamped_keys * PaxPkBloomFilter::kBitsPerKey;
  const uint64_t raw_blocks =
      (total_bits + (PaxPkBloomFilter::kBitsPerBlock - 1u)) /
      PaxPkBloomFilter::kBitsPerBlock;

  const uint64_t capped_blocks = std::clamp<uint64_t>(
      raw_blocks, 1u, std::numeric_limits<uint32_t>::max());
  return static_cast<uint32_t>(capped_blocks);
}

}  // namespace

uint64_t PaxPkBloomFilter::ComputeRequiredBytes(
    uint64_t expected_keys) noexcept {
  return static_cast<uint64_t>(ComputeBlockCount(expected_keys)) *
         sizeof(Block);
}

void PaxPkBloomFilter::Init(uint64_t expected_keys) {
  const uint32_t num_blocks = ComputeBlockCount(expected_keys);
  blocks_.assign(num_blocks, Block{});
}

void PaxPkBloomFilter::Add(std::string_view key) noexcept {
  if (blocks_.empty()) {
    return;
  }

  const uint64_t h1 = HashBytes64(key);
  const uint32_t block_idx = FastRange32(static_cast<uint32_t>(h1 >> 32),
                                         static_cast<uint32_t>(blocks_.size()));

  // 7 independent 9-bit positions (63 bits total) inside the 512-bit block.
  const uint64_t probe_bits = MixBits64(h1);
  Block& block = blocks_[block_idx];

  for (uint32_t i = 0; i < kProbesPerKey; ++i) {
    const uint32_t bit_pos =
        static_cast<uint32_t>((probe_bits >> (i * 9u)) & 511u);
    block.words[bit_pos >> 6u] |= (uint64_t{1} << (bit_pos & 63u));
  }
}

PaxPkBloomFilter PaxPkBloomFilter::Build(
    std::span<const std::string_view> keys) {
  PaxPkBloomFilter filter;
  filter.Init(keys.size());
  for (std::string_view key : keys) {
    filter.Add(key);
  }
  return filter;
}

bool PaxPkBloomFilter::MayContain(std::string_view key) const noexcept {
  if (blocks_.empty()) {
    return false;
  }

  const uint64_t h1 = HashBytes64(key);
  const uint32_t block_idx = FastRange32(static_cast<uint32_t>(h1 >> 32),
                                         static_cast<uint32_t>(blocks_.size()));

  const uint64_t probe_bits = MixBits64(h1);
  const Block& block = blocks_[block_idx];

  for (uint32_t i = 0; i < kProbesPerKey; ++i) {
    const uint32_t bit_pos =
        static_cast<uint32_t>((probe_bits >> (i * 9u)) & 511u);
    if ((block.words[bit_pos >> 6u] & (uint64_t{1} << (bit_pos & 63u))) == 0u) {
      return false;
    }
  }
  return true;
}

}  // namespace rocksql
