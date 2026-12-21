#pragma once

// =============================================================================
// common/base/hash_utils.hpp — SIMD XXH3 Byte Hashing & Transparent String Hash
// =============================================================================
//
// Centralizes fast, high-avalanche 64-bit hashing (`XXH3_64bits_withSeed`) and
// heterogeneous string hash functors (`TransparentStringHash`) shared across
// `txn`, `catalog`, `execution`, `optimizer`, and `server`.
//
// Compatibility:
//   `TransparentStringHash` defines both `is_transparent` (enabling zero-copy
//   `std::string_view` lookups on `std::unordered_map<std::string, ...>`) and
//   `is_avalanching` (signaling full bit-mixing quality to
//   `ankerl::unordered_dense::map` so it skips redundant final mixing).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

#include <xxh3.h>

namespace rocksql {

// Computes a deterministic 64-bit XXH3 hash over arbitrary raw bytes with an
// optional per-table / per-depth seed. Kept under a distinct name from
// `HashBytes64(std::string_view, uint64_t)` so string-literal calls like
// `HashBytes64("alpha", 0)` can never silently resolve to `(const void*, 0)`.
[[nodiscard]] inline uint64_t HashRawBytes64(const void* data, size_t len,
                                             uint64_t seed = 0) noexcept {
  return static_cast<uint64_t>(XXH3_64bits_withSeed(data, len, seed));
}

// Computes a deterministic 64-bit XXH3 hash over `bytes` with an optional seed.
[[nodiscard]] inline uint64_t HashBytes64(std::string_view bytes,
                                          uint64_t seed = 0) noexcept {
  return HashRawBytes64(bytes.data(), bytes.size(), seed);
}

// Computes a deterministic 128-bit XXH3 hash over arbitrary raw bytes with an
// optional seed, returning `{high64, low64}`. Used by GIN `jsonb_ops` hashed
// long-key fallbacks (`> 1024B`) to keep `cf_index` keys bounded with
// negligible collision probability.
[[nodiscard]] inline std::pair<uint64_t, uint64_t> HashRawBytes128(
    const void* data, size_t len, uint64_t seed = 0) noexcept {
  const XXH128_hash_t h = XXH3_128bits_withSeed(data, len, seed);
  return {static_cast<uint64_t>(h.high64), static_cast<uint64_t>(h.low64)};
}

// Computes a deterministic 128-bit XXH3 hash over `bytes` with an optional seed,
// returning `{high64, low64}`.
[[nodiscard]] inline std::pair<uint64_t, uint64_t> HashBytes128(
    std::string_view bytes, uint64_t seed = 0) noexcept {
  return HashRawBytes128(bytes.data(), bytes.size(), seed);
}

// SplitMix64 bijective finalizer providing full 64-bit avalanche (~3 cycles
// inlined) for fixed-width scalar mixing, SwissTable H2 salts (`h >> 57`),
// spill partition routing, and `BlockedBloomFilter` probes.
[[nodiscard]] constexpr uint64_t Avalanche64(uint64_t x) noexcept {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

// Seeds a rolling 64-bit scalar hash accumulator with SplitMix64 avalanche.
[[nodiscard]] constexpr uint64_t HashInit64(uint64_t seed) noexcept {
  return Avalanche64(seed ^ 0x517cc1b727220a95ULL);
}

// Folds one 64-bit word `v` into rolling hash state `*h` with full avalanche.
constexpr void HashCombine64(uint64_t* h, uint64_t v) noexcept {
  *h = Avalanche64((*h * 0x9e3779b97f4a7c15ULL) ^ (v + 0x517cc1b727220a95ULL));
}

// Finalizes a rolling 64-bit hash state with `seed` domain separation.
[[nodiscard]] constexpr uint64_t HashFinalize64(uint64_t h,
                                                uint64_t seed) noexcept {
  return Avalanche64(h ^ (seed * 0x9e3779b97f4a7c15ULL));
}

// Zero-allocation transparent string hash functor backed by `XXH3_64bits`.
// Works identically with `std::unordered_map` / `std::unordered_set` (with
// `std::equal_to<>`) and `ankerl::unordered_dense::map` / `set`.
struct TransparentStringHash {
  using is_transparent = void;
  using is_avalanching = void;

  [[nodiscard]] size_t operator()(std::string_view sv) const noexcept {
    return static_cast<size_t>(HashBytes64(sv));
  }

  [[nodiscard]] size_t operator()(const std::string& s) const noexcept {
    return static_cast<size_t>(HashBytes64(s));
  }

  [[nodiscard]] size_t operator()(const char* s) const noexcept {
    return static_cast<size_t>(HashBytes64(std::string_view(s)));
  }
};

// Transparent equality functor for heterogeneous string lookups (`std::string`,
// `std::string_view`, `const char*`) without allocating temporary strings.
struct TransparentStringEqual {
  using is_transparent = void;

  [[nodiscard]] bool operator()(std::string_view a,
                                std::string_view b) const noexcept {
    return a == b;
  }
};

}  // namespace rocksql
