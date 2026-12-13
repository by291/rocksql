#pragma once

// =============================================================================
// common/types/vector_codec.hpp — `VECTOR(dim)` Text & Binary Packing Codec
// =============================================================================
//
// Encodes and decodes `pgvector`-compatible `float32` vectors:
//   - Binary representation: tightly packed little-endian IEEE-754 `float[dim]`
//     (`byte_len == dim * sizeof(float)`, always a non-zero multiple of 4).
//   - Text representation: `"[v0,v1,...,v_{d-1}]"` with whitespace tolerated
//     around brackets, values, and commas on input; rejects empty `'[]'`,
//     non-finite floats (`NaN`, `Infinity`, `-Infinity`), malformed tokens,
//     and dimensions exceeding `LogicalType::kMaxVectorDim` (`16000`).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "common/base/status.hpp"

namespace rocksql::vector_codec {

// Returns the number of `float32` dimensions stored in `raw_bytes`.
[[nodiscard]] constexpr size_t VectorDim(std::string_view raw_bytes) noexcept {
  return raw_bytes.size() / sizeof(float);
}

// Validates that `raw_bytes` has a valid non-zero byte length (`4 * dim`,
// `1 <= dim <= kMaxVectorDim`), contains strictly finite floats, and matches
// `expected_dim` when `expected_dim > 0`.
[[nodiscard]] Status ValidateVectorBytes(std::string_view raw_bytes,
                                         uint16_t expected_dim = 0);

// Encodes a `float` span into packed little-endian binary bytes, rejecting
// empty spans, dimensions exceeding `kMaxVectorDim`, and non-finite elements.
[[nodiscard]] Result<std::string> EncodeFloats(std::span<const float> elems,
                                               uint16_t expected_dim = 0);

// Parses `pgvector` text syntax (`"[1.5, -2.0, 3]"`) into packed little-endian
// binary bytes. Enforces `expected_dim` when `expected_dim > 0`.
[[nodiscard]] Result<std::string> ParseVectorText(std::string_view text,
                                                  uint16_t expected_dim = 0);

// Formats packed little-endian `float32` bytes into canonical `pgvector` text
// (`"[1.5,-2,3]"`).
[[nodiscard]] std::string FormatVectorText(std::string_view raw_bytes);

// Lexicographical comparison of two packed `float32` vectors (`-1`, `0`, `+1`),
// comparing element-by-element up to `min(dim_a, dim_b)` and then by dimension.
[[nodiscard]] int CompareVectorBytes(std::string_view a,
                                     std::string_view b) noexcept;

// Reads element `index` from packed little-endian `raw_bytes` without UB.
[[nodiscard]] float ReadFloatAt(std::string_view raw_bytes,
                                size_t index) noexcept;

}  // namespace rocksql::vector_codec
