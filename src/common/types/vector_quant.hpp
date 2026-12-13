#pragma once

// =============================================================================
// common/types/vector_quant.hpp — FP16, Per-Vector SQ8 & 1-Bit BQ SIMD Kernels
// =============================================================================
//
// Implements index-level quantization encoders and architecture-dispatched SIMD
// distance kernels (ARM64 NEON, x86 AVX2+F16C, and portable C++20 fallbacks)
// shared by `HnswGraph`, `hnsw_format`, unit tests, and benchmarks:
//
//   1. `FP16` (IEEE-754 binary16, 2 bytes/dim, 2x smaller than FP32):
//      - Saturating finite conversion (`±65504.0f` clamp, never `±Inf`/`NaN`).
//      - Asymmetric `f32 vs fp16` (zero query quantization loss) and symmetric
//        `fp16 vs fp16` L2^2 and inner-product kernels.
//   2. `SQ8` (Per-Vector dynamic scalar quantization, 16B header + 1B/dim,
//      ~3.6-3.9x smaller than FP32, zero streaming distribution drift):
//      - `Sq8Header { min_val, scale, sum_q, norm_sq }` per vector.
//      - Asymmetric `f32 vs u8` L2^2 (direct, no cancellation) and inner
//        product (reusing precomputed `query_sum`), plus pure-integer SIMD
//        `DotU8U8` for fast symmetric node-to-node distance during graph build.
//   3. `BQ` (1-bit sign binary quantization, `ceil(dim / 64) * 8` bytes/vector,
//      32x smaller than FP32):
//      - Bit-packed little-endian `uint64_t` words (trailing unused bits 0).
//      - Single-instruction `std::popcount(a[w] ^ b[w])` Hamming distance.
// =============================================================================

#include <cstddef>
#include <cstdint>

namespace rocksql::vector_quant {

// =============================================================================
// 1. IEEE-754 Binary16 (`FP16`) Conversion & Distance Kernels
// =============================================================================

// Maximum finite magnitude representable in IEEE-754 binary16.
inline constexpr float kFp16MaxFinite = 65504.0f;

// Converts one finite `float32` value to IEEE-754 binary16 (`uint16_t`),
// clamping magnitudes exceeding `kFp16MaxFinite` to `±65504.0f` so finite
// inputs never overflow to `±Inf` and poison subsequent distance math.
[[nodiscard]] uint16_t FloatToFp16(float x) noexcept;

// Converts one IEEE-754 binary16 bit pattern back to exact `float32`.
[[nodiscard]] float Fp16ToFloat(uint16_t h) noexcept;

// Encodes `src[0..dim)` into `dst[0..dim)` as IEEE-754 binary16.
void EncodeFp16(const float* src, uint16_t* dst, size_t dim) noexcept;

// Asymmetric `f32` query vs `fp16` node distance kernels.
[[nodiscard]] float L2DistanceSqF32Fp16(const float* q, const uint16_t* node,
                                        size_t dim) noexcept;
[[nodiscard]] float InnerProductF32Fp16(const float* q, const uint16_t* node,
                                        size_t dim) noexcept;

// Symmetric `fp16` node vs `fp16` node distance kernels (graph construction).
[[nodiscard]] float L2DistanceSqFp16Fp16(const uint16_t* a, const uint16_t* b,
                                         size_t dim) noexcept;
[[nodiscard]] float InnerProductFp16Fp16(const uint16_t* a, const uint16_t* b,
                                         size_t dim) noexcept;

// Scalar reference kernels exposed for SIMD equivalence unit tests.
[[nodiscard]] float L2DistanceSqF32Fp16Scalar(const float* q,
                                              const uint16_t* node,
                                              size_t dim) noexcept;
[[nodiscard]] float InnerProductF32Fp16Scalar(const float* q,
                                              const uint16_t* node,
                                              size_t dim) noexcept;

// =============================================================================
// 2. Per-Vector Dynamic Scalar Quantization (`SQ8`)
// =============================================================================

// Fixed 16-byte per-vector quantization parameters stored alongside `uint8_t`
// codes (`x_i ~= min_val + scale * code[i]`).
struct Sq8Header {
  float min_val = 0.0f;  // Minimum element value in source vector
  float scale = 0.0f;    // `(max_val - min_val) / 255.0f` (`0` if constant)
  float sum_q = 0.0f;    // Sum of quantized codes `sum_i(code[i])`
  float norm_sq = 0.0f;  // Reconstructed `||x_hat||^2` for symmetric L2
};
static_assert(sizeof(Sq8Header) == 16);

// Encodes `src[0..dim)` into `codes[0..dim)` and populates `*hdr`.
void EncodeSq8(const float* src, uint8_t* codes, size_t dim,
               Sq8Header* hdr) noexcept;

// Computes `sum_i(q[i])` once per query for asymmetric SQ8 inner product.
[[nodiscard]] float SumFloats(const float* q, size_t dim) noexcept;

// Asymmetric `f32` query vs `Sq8` node squared L2 distance (direct widening
// subtraction, avoiding catastrophic cancellation when `q ~= x`).
[[nodiscard]] float L2DistanceSqF32Sq8(const float* q, const uint8_t* codes,
                                       const Sq8Header& hdr,
                                       size_t dim) noexcept;

// Asymmetric `f32` query vs `Sq8` node inner product:
//   `<q, x_hat> = hdr.min_val * query_sum + hdr.scale * sum_i(q[i] * codes[i])`
[[nodiscard]] float InnerProductF32Sq8(const float* q, float query_sum,
                                       const uint8_t* codes,
                                       const Sq8Header& hdr,
                                       size_t dim) noexcept;

// Pure-integer SIMD `sum_i(uint32_t(a[i]) * uint32_t(b[i]))` primitive.
[[nodiscard]] uint64_t DotU8U8(const uint8_t* a, const uint8_t* b,
                               size_t dim) noexcept;

// Symmetric `Sq8` node vs `Sq8` node inner product and squared L2 distance.
[[nodiscard]] float InnerProductSq8Sq8(const uint8_t* a, const Sq8Header& ha,
                                       const uint8_t* b, const Sq8Header& hb,
                                       size_t dim) noexcept;
[[nodiscard]] float L2DistanceSqSq8Sq8(const uint8_t* a, const Sq8Header& ha,
                                       const uint8_t* b, const Sq8Header& hb,
                                       size_t dim) noexcept;

// Scalar reference kernels exposed for SIMD equivalence unit tests.
[[nodiscard]] float L2DistanceSqF32Sq8Scalar(const float* q,
                                             const uint8_t* codes,
                                             const Sq8Header& hdr,
                                             size_t dim) noexcept;
[[nodiscard]] float InnerProductF32Sq8Scalar(const float* q, float query_sum,
                                             const uint8_t* codes,
                                             const Sq8Header& hdr,
                                             size_t dim) noexcept;
[[nodiscard]] uint64_t DotU8U8Scalar(const uint8_t* a, const uint8_t* b,
                                     size_t dim) noexcept;

// =============================================================================
// 3. 1-Bit Sign Binary Quantization (`BQ`)
// =============================================================================

// Number of `uint64_t` words required to store a `dim`-dimensional binary code.
[[nodiscard]] constexpr size_t BinaryWordsForDim(size_t dim) noexcept {
  return (dim + 63u) / 64u;
}

// Encodes `src[0..dim)` into `dst[0..BinaryWordsForDim(dim))`, setting bit `i`
// iff `src[i] >= 0.0f` and strictly zeroing any unused high bits in the final
// word.
void EncodeBinary(const float* src, uint64_t* dst, size_t dim) noexcept;

// Computes exact Hamming distance (`sum_w popcount(a[w] ^ b[w])`).
[[nodiscard]] uint32_t HammingDistance(const uint64_t* a, const uint64_t* b,
                                       size_t num_words) noexcept;

}  // namespace rocksql::vector_quant
