#pragma once

// =============================================================================
// common/hash_utils.hpp — SIMD XXH3 Byte Hashing & Transparent String Hash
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

}  // namespace rocksql
