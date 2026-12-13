#pragma once

// =============================================================================
// common/types/vector_ops.hpp — SIMD Distance, Norm & Arithmetic Vector Kernels
// =============================================================================
//
// Provides architecture-dispatched SIMD kernels (ARM NEON on Apple Silicon /
// AArch64, x86 AVX2+FMA, and portable 4-way unrolled C++20 fallback) operating
// on both aligned `const float*` buffers (HNSW graphs, PAX columnar blocks) and
// arbitrary-alignment packed little-endian `std::string_view` slices (`Vector`
// `StringHeap` / `Value`).
//
// Semantics strictly follow `pgvector`:
//   - `L2DistanceSq(a, b)`  = sum((a_i - b_i)^2)
//   - `L2Distance(a, b)`    = sqrt(L2DistanceSq(a, b))
//   - `InnerProduct(a, b)`  = sum(a_i * b_i)        (`inner_product(a, b)`)
//   - `NegInnerProduct(a,b)`= -sum(a_i * b_i)       (`a <#> b`)
//   - `CosineDistance(a, b)`= 1 - dot / (||a|| * ||b||) (`NaN` if either norm
//                             is zero, clamped to `[0.0, 2.0]` otherwise)
// =============================================================================

#include <cstddef>
#include <string>
#include <string_view>

#include "common/base/status.hpp"

namespace rocksql::vector_ops {

// --- Raw `const float*` Kernels (Alignment-Safe via Unaligned SIMD Loads) ----

[[nodiscard]] double L2DistanceSq(const float* a, const float* b,
                                  size_t dim) noexcept;

[[nodiscard]] double L2Distance(const float* a, const float* b,
                                size_t dim) noexcept;

[[nodiscard]] double InnerProduct(const float* a, const float* b,
                                  size_t dim) noexcept;

[[nodiscard]] double NegInnerProduct(const float* a, const float* b,
                                     size_t dim) noexcept;

// Fused single-pass `(dot, ||a||^2, ||b||^2)` cosine distance kernel.
// Returns `NaN` when either vector has zero L2 norm (matching `pgvector`).
[[nodiscard]] double CosineDistance(const float* a, const float* b,
                                    size_t dim) noexcept;

[[nodiscard]] double VectorNormSq(const float* a, size_t dim) noexcept;

[[nodiscard]] double VectorNorm(const float* a, size_t dim) noexcept;

// Normalizes `src[0..dim)` into `dst[0..dim)` (`src == dst` allowed).
// Returns `true` if `src` had positive norm, or `false` (leaving `dst` zeroed)
// when `src` is a zero vector.
bool NormalizeL2(const float* src, float* dst, size_t dim) noexcept;

// --- Scalar Reference Kernels (Exposed for SIMD Equivalence Unit Tests) ------

[[nodiscard]] double L2DistanceSqScalar(const float* a, const float* b,
                                        size_t dim) noexcept;
[[nodiscard]] double InnerProductScalar(const float* a, const float* b,
                                        size_t dim) noexcept;
[[nodiscard]] double CosineDistanceScalar(const float* a, const float* b,
                                          size_t dim) noexcept;

// --- Packed Binary `std::string_view` Wrappers (Dimension-Checked) -----------

[[nodiscard]] Result<double> L2DistanceBytes(std::string_view a,
                                             std::string_view b);

[[nodiscard]] Result<double> CosineDistanceBytes(std::string_view a,
                                                 std::string_view b);

[[nodiscard]] Result<double> InnerProductBytes(std::string_view a,
                                               std::string_view b);

[[nodiscard]] Result<double> NegInnerProductBytes(std::string_view a,
                                                  std::string_view b);

[[nodiscard]] double VectorNormBytes(std::string_view a) noexcept;

[[nodiscard]] std::string NormalizeL2Bytes(std::string_view a);

[[nodiscard]] Result<std::string> VectorAddBytes(std::string_view a,
                                                 std::string_view b);

[[nodiscard]] Result<std::string> VectorSubBytes(std::string_view a,
                                                 std::string_view b);

[[nodiscard]] Result<std::string> VectorMulBytes(std::string_view a,
                                                 std::string_view b);

}  // namespace rocksql::vector_ops
