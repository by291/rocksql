// =============================================================================
// vector_index/vector_quant.cpp — FP16, Per-Vector SQ8 & 1-Bit BQ SIMD Kernels
// =============================================================================

#include "vector_index/vector_quant.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define ROCKSQL_QUANT_SIMD_NEON 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define ROCKSQL_QUANT_SIMD_AVX2 1
#endif

namespace rocksql::vector_quant {
namespace {

// Portable exact IEEE-754 float32 -> binary16 conversion with finite saturation
// to `±kFp16MaxFinite` (`±65504.0f`) and round-to-nearest-even.
[[nodiscard]] uint16_t FloatToFp16Portable(float x) noexcept {
  if (std::isnan(x)) {
    return 0u;
  }
  const float clamped = std::clamp(x, -kFp16MaxFinite, kFp16MaxFinite);
  const uint32_t bits = std::bit_cast<uint32_t>(clamped);
  const uint32_t sign = (bits >> 16u) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((bits >> 23u) & 0xFFu) - 127;
  uint32_t mant = bits & 0x007FFFFFu;

  if (exp < -25) {
    // Strictly below half the smallest binary16 subnormal (`2^-25`); rounds to
    // signed zero.
    return static_cast<uint16_t>(sign);
  }

  if (exp < -14) {
    // Subnormal binary16: restore implicit leading 1 bit and shift right with
    // round-to-nearest-even.
    mant |= 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
    const uint32_t half = 1u << (shift - 1u);
    const uint32_t rem = mant & ((1u << shift) - 1u);
    uint32_t frac = mant >> shift;
    if (rem > half || (rem == half && (frac & 1u) != 0u)) {
      ++frac;
    }
    return static_cast<uint16_t>(sign | frac);
  }

  // Normal binary16 (`exp` in `[-14, 15]`, biased `1..30`).
  uint32_t h_exp = static_cast<uint32_t>(exp + 15);
  const uint32_t rem = mant & 0x1FFFu;
  uint32_t frac = mant >> 13u;
  if (rem > 0x1000u || (rem == 0x1000u && (frac & 1u) != 0u)) {
    ++frac;
    if (frac == 0x0400u) {
      frac = 0u;
      ++h_exp;
      if (h_exp >= 31u) {
        return static_cast<uint16_t>(sign | 0x7BFFu);  // ±65504.0
      }
    }
  }
  return static_cast<uint16_t>(sign | (h_exp << 10u) | frac);
}

// Portable exact IEEE-754 binary16 -> float32 conversion.
[[nodiscard]] float Fp16ToFloatPortable(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16u;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
  uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;

  if (exp == 0u) {
    if (mant == 0u) {
      return std::bit_cast<float>(sign);
    }
    // Normalize binary16 subnormal into float32.
    int32_t f_exp = -14;
    while ((mant & 0x0400u) == 0u) {
      mant <<= 1u;
      --f_exp;
    }
    mant &= 0x03FFu;
    const uint32_t f_bits =
        sign | (static_cast<uint32_t>(f_exp + 127) << 23u) | (mant << 13u);
    return std::bit_cast<float>(f_bits);
  }

  if (exp == 31u) {
    // Clamp non-finite bit patterns defensively to ±kFp16MaxFinite / 0.
    return (mant == 0u) ? ((sign != 0u) ? -kFp16MaxFinite : kFp16MaxFinite)
                        : 0.0f;
  }

  const uint32_t f_bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
  return std::bit_cast<float>(f_bits);
}

#if defined(ROCKSQL_QUANT_SIMD_NEON)
[[nodiscard]] inline float HorizontalSumNeon(float32x4_t v) noexcept {
  return vaddvq_f32(v);
}
#endif

#if defined(ROCKSQL_QUANT_SIMD_AVX2)
[[nodiscard]] inline float HorizontalSumAvx2(__m256 v) noexcept {
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 sum = _mm_add_ps(lo, hi);
  sum = _mm_hadd_ps(sum, sum);
  sum = _mm_hadd_ps(sum, sum);
  return _mm_cvtss_f32(sum);
}
#endif

}  // namespace

// =============================================================================
// 1. IEEE-754 Binary16 (`FP16`)
// =============================================================================

uint16_t FloatToFp16(float x) noexcept {
  return FloatToFp16Portable(x);
}

float Fp16ToFloat(uint16_t h) noexcept {
  return Fp16ToFloatPortable(h);
}

void EncodeFp16(const float* src, uint16_t* dst, size_t dim) noexcept {
  size_t i = 0;
#if defined(ROCKSQL_QUANT_SIMD_NEON) && defined(__ARM_FP16_FORMAT_IEEE)
  const float32x4_t vmax = vdupq_n_f32(kFp16MaxFinite);
  const float32x4_t vmin = vdupq_n_f32(-kFp16MaxFinite);
  const float32x4_t vzero = vdupq_n_f32(0.0f);
  for (; i + 4u <= dim; i += 4u) {
    float32x4_t v = vld1q_f32(src + i);
    // Replace any NaN lane with `0.0f` to match `FloatToFp16Portable` exactly.
    v = vbslq_f32(vceqq_f32(v, v), v, vzero);
    v = vminq_f32(vmaxq_f32(v, vmin), vmax);
    const float16x4_t h = vcvt_f16_f32(v);
    vst1_u16(dst + i, vreinterpret_u16_f16(h));
  }
#elif defined(ROCKSQL_QUANT_SIMD_AVX2) && defined(__F16C__)
  const __m256 vmax = _mm256_set1_ps(kFp16MaxFinite);
  const __m256 vmin = _mm256_set1_ps(-kFp16MaxFinite);
  for (; i + 8u <= dim; i += 8u) {
    __m256 v = _mm256_loadu_ps(src + i);
    v = _mm256_and_ps(v, _mm256_cmp_ps(v, v, _CMP_ORD_Q));
    v = _mm256_min_ps(_mm256_max_ps(v, vmin), vmax);
    const __m128i h =
        _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
  }
#endif
  for (; i < dim; ++i) {
    dst[i] = FloatToFp16Portable(src[i]);
  }
}

float L2DistanceSqF32Fp16Scalar(const float* q, const uint16_t* node,
                                size_t dim) noexcept {
  double sum = 0.0;
  for (size_t i = 0; i < dim; ++i) {
    const double diff =
        static_cast<double>(q[i]) - static_cast<double>(Fp16ToFloat(node[i]));
    sum += diff * diff;
  }
  return static_cast<float>(sum);
}

float InnerProductF32Fp16Scalar(const float* q, const uint16_t* node,
                                size_t dim) noexcept {
  double sum = 0.0;
  for (size_t i = 0; i < dim; ++i) {
    sum +=
        static_cast<double>(q[i]) * static_cast<double>(Fp16ToFloat(node[i]));
  }
  return static_cast<float>(sum);
}

float L2DistanceSqF32Fp16(const float* q, const uint16_t* node,
                          size_t dim) noexcept {
  size_t i = 0;
  float total = 0.0f;

#if defined(ROCKSQL_QUANT_SIMD_NEON) && defined(__ARM_FP16_FORMAT_IEEE)
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  for (; i + 8u <= dim; i += 8u) {
    const float32x4_t q0 = vld1q_f32(q + i);
    const float32x4_t q1 = vld1q_f32(q + i + 4u);
    const float32x4_t n0 =
        vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(node + i)));
    const float32x4_t n1 =
        vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(node + i + 4u)));
    const float32x4_t d0 = vsubq_f32(q0, n0);
    const float32x4_t d1 = vsubq_f32(q1, n1);
    acc0 = vfmaq_f32(acc0, d0, d0);
    acc1 = vfmaq_f32(acc1, d1, d1);
  }
  for (; i + 4u <= dim; i += 4u) {
    const float32x4_t q0 = vld1q_f32(q + i);
    const float32x4_t n0 =
        vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(node + i)));
    const float32x4_t d0 = vsubq_f32(q0, n0);
    acc0 = vfmaq_f32(acc0, d0, d0);
  }
  total = HorizontalSumNeon(vaddq_f32(acc0, acc1));
#elif defined(ROCKSQL_QUANT_SIMD_AVX2) && defined(__F16C__)
  __m256 acc = _mm256_setzero_ps();
  for (; i + 8u <= dim; i += 8u) {
    const __m256 qv = _mm256_loadu_ps(q + i);
    const __m128i hv =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(node + i));
    const __m256 nv = _mm256_cvtph_ps(hv);
    const __m256 d = _mm256_sub_ps(qv, nv);
    acc = _mm256_fmadd_ps(d, d, acc);
  }
  total = HorizontalSumAvx2(acc);
#endif

  for (; i < dim; ++i) {
    const float diff = q[i] - Fp16ToFloatPortable(node[i]);
    total += diff * diff;
  }
  return total;
}

float InnerProductF32Fp16(const float* q, const uint16_t* node,
                          size_t dim) noexcept {
  size_t i = 0;
  float total = 0.0f;

#if defined(ROCKSQL_QUANT_SIMD_NEON) && defined(__ARM_FP16_FORMAT_IEEE)
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  for (; i + 8u <= dim; i += 8u) {
    const float32x4_t q0 = vld1q_f32(q + i);
    const float32x4_t q1 = vld1q_f32(q + i + 4u);
    const float32x4_t n0 =
        vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(node + i)));
    const float32x4_t n1 =
        vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(node + i + 4u)));
    acc0 = vfmaq_f32(acc0, q0, n0);
    acc1 = vfmaq_f32(acc1, q1, n1);
  }
  for (; i + 4u <= dim; i += 4u) {
    const float32x4_t q0 = vld1q_f32(q + i);
    const float32x4_t n0 =
        vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(node + i)));
    acc0 = vfmaq_f32(acc0, q0, n0);
  }
  total = HorizontalSumNeon(vaddq_f32(acc0, acc1));
#elif defined(ROCKSQL_QUANT_SIMD_AVX2) && defined(__F16C__)
  __m256 acc = _mm256_setzero_ps();
  for (; i + 8u <= dim; i += 8u) {
    const __m256 qv = _mm256_loadu_ps(q + i);
    const __m128i hv =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(node + i));
    const __m256 nv = _mm256_cvtph_ps(hv);
    acc = _mm256_fmadd_ps(qv, nv, acc);
  }
  total = HorizontalSumAvx2(acc);
#endif

  for (; i < dim; ++i) {
    total += q[i] * Fp16ToFloatPortable(node[i]);
  }
  return total;
}

float L2DistanceSqFp16Fp16(const uint16_t* a, const uint16_t* b,
                           size_t dim) noexcept {
  size_t i = 0;
  float total = 0.0f;

#if defined(ROCKSQL_QUANT_SIMD_NEON) && defined(__ARM_FP16_FORMAT_IEEE)
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  for (; i + 8u <= dim; i += 8u) {
    const float32x4_t a0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(a + i)));
    const float32x4_t a1 =
        vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(a + i + 4u)));
    const float32x4_t b0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b + i)));
    const float32x4_t b1 =
        vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b + i + 4u)));
    const float32x4_t d0 = vsubq_f32(a0, b0);
    const float32x4_t d1 = vsubq_f32(a1, b1);
    acc0 = vfmaq_f32(acc0, d0, d0);
    acc1 = vfmaq_f32(acc1, d1, d1);
  }
  for (; i + 4u <= dim; i += 4u) {
    const float32x4_t a0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(a + i)));
    const float32x4_t b0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b + i)));
    const float32x4_t d0 = vsubq_f32(a0, b0);
    acc0 = vfmaq_f32(acc0, d0, d0);
  }
  total = HorizontalSumNeon(vaddq_f32(acc0, acc1));
#elif defined(ROCKSQL_QUANT_SIMD_AVX2) && defined(__F16C__)
  __m256 acc = _mm256_setzero_ps();
  for (; i + 8u <= dim; i += 8u) {
    const __m256 av = _mm256_cvtph_ps(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
    const __m256 bv = _mm256_cvtph_ps(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
    const __m256 d = _mm256_sub_ps(av, bv);
    acc = _mm256_fmadd_ps(d, d, acc);
  }
  total = HorizontalSumAvx2(acc);
#endif

  for (; i < dim; ++i) {
    const float diff = Fp16ToFloatPortable(a[i]) - Fp16ToFloatPortable(b[i]);
    total += diff * diff;
  }
  return total;
}

float InnerProductFp16Fp16(const uint16_t* a, const uint16_t* b,
                           size_t dim) noexcept {
  size_t i = 0;
  float total = 0.0f;

#if defined(ROCKSQL_QUANT_SIMD_NEON) && defined(__ARM_FP16_FORMAT_IEEE)
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  for (; i + 8u <= dim; i += 8u) {
    const float32x4_t a0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(a + i)));
    const float32x4_t a1 =
        vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(a + i + 4u)));
    const float32x4_t b0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b + i)));
    const float32x4_t b1 =
        vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b + i + 4u)));
    acc0 = vfmaq_f32(acc0, a0, b0);
    acc1 = vfmaq_f32(acc1, a1, b1);
  }
  for (; i + 4u <= dim; i += 4u) {
    const float32x4_t a0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(a + i)));
    const float32x4_t b0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b + i)));
    acc0 = vfmaq_f32(acc0, a0, b0);
  }
  total = HorizontalSumNeon(vaddq_f32(acc0, acc1));
#elif defined(ROCKSQL_QUANT_SIMD_AVX2) && defined(__F16C__)
  __m256 acc = _mm256_setzero_ps();
  for (; i + 8u <= dim; i += 8u) {
    const __m256 av = _mm256_cvtph_ps(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
    const __m256 bv = _mm256_cvtph_ps(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
    acc = _mm256_fmadd_ps(av, bv, acc);
  }
  total = HorizontalSumAvx2(acc);
#endif

  for (; i < dim; ++i) {
    total += Fp16ToFloatPortable(a[i]) * Fp16ToFloatPortable(b[i]);
  }
  return total;
}

// =============================================================================
// 2. Per-Vector Dynamic Scalar Quantization (`SQ8`)
// =============================================================================

void EncodeSq8(const float* src, uint8_t* codes, size_t dim,
               Sq8Header* hdr) noexcept {
  if (dim == 0) {
    *hdr = Sq8Header{};
    return;
  }

  float min_v = src[0];
  float max_v = src[0];
  for (size_t i = 1; i < dim; ++i) {
    min_v = std::min(min_v, src[i]);
    max_v = std::max(max_v, src[i]);
  }

  constexpr double kMaxFloat =
      static_cast<double>(std::numeric_limits<float>::max());
  const double span = static_cast<double>(max_v) - static_cast<double>(min_v);
  const float scale = static_cast<float>(span / 255.0);
  if (!(span > 0.0) || !std::isfinite(span) || !(scale > 0.0f) ||
      !std::isfinite(scale)) {
    // Constant or subnormal-span vector: every code is `0`, `scale = 0`.
    std::memset(codes, 0, dim);
    hdr->min_val = std::isfinite(min_v) ? min_v : 0.0f;
    hdr->scale = 0.0f;
    hdr->sum_q = 0.0f;
    const double raw_norm_sq = static_cast<double>(dim) *
                               static_cast<double>(hdr->min_val) *
                               static_cast<double>(hdr->min_val);
    hdr->norm_sq = static_cast<float>(std::min(raw_norm_sq, kMaxFloat));
    return;
  }

  const double inv_span_255 = 255.0 / span;
  uint64_t sum_q_int = 0;
  double norm_sq_acc = 0.0;

  for (size_t i = 0; i < dim; ++i) {
    const double normalized =
        (static_cast<double>(src[i]) - static_cast<double>(min_v)) *
        inv_span_255;
    const double clamped =
        std::isfinite(normalized) ? std::clamp(normalized, 0.0, 255.0) : 0.0;
    const long rounded = std::lround(clamped);
    const auto code = static_cast<uint8_t>(std::clamp(rounded, 0L, 255L));
    codes[i] = code;
    sum_q_int += code;
    const double recon = static_cast<double>(min_v) +
                         static_cast<double>(scale) * static_cast<double>(code);
    norm_sq_acc += recon * recon;
  }

  hdr->min_val = min_v;
  hdr->scale = scale;
  hdr->sum_q = static_cast<float>(sum_q_int);
  hdr->norm_sq = static_cast<float>(std::min(norm_sq_acc, kMaxFloat));
}

float SumFloats(const float* q, size_t dim) noexcept {
  double acc = 0.0;
  for (size_t i = 0; i < dim; ++i) {
    acc += static_cast<double>(q[i]);
  }
  return static_cast<float>(acc);
}

float L2DistanceSqF32Sq8Scalar(const float* q, const uint8_t* codes,
                               const Sq8Header& hdr, size_t dim) noexcept {
  double sum = 0.0;
  for (size_t i = 0; i < dim; ++i) {
    const double recon =
        static_cast<double>(hdr.min_val) +
        static_cast<double>(hdr.scale) * static_cast<double>(codes[i]);
    const double diff = static_cast<double>(q[i]) - recon;
    sum += diff * diff;
  }
  return static_cast<float>(sum);
}

float InnerProductF32Sq8Scalar(const float* q, float query_sum,
                               const uint8_t* codes, const Sq8Header& hdr,
                               size_t dim) noexcept {
  double dot_qc = 0.0;
  for (size_t i = 0; i < dim; ++i) {
    dot_qc += static_cast<double>(q[i]) * static_cast<double>(codes[i]);
  }
  return static_cast<float>(static_cast<double>(hdr.min_val) *
                                static_cast<double>(query_sum) +
                            static_cast<double>(hdr.scale) * dot_qc);
}

uint64_t DotU8U8Scalar(const uint8_t* a, const uint8_t* b,
                       size_t dim) noexcept {
  uint64_t sum = 0;
  for (size_t i = 0; i < dim; ++i) {
    sum += static_cast<uint64_t>(a[i]) * static_cast<uint64_t>(b[i]);
  }
  return sum;
}

float L2DistanceSqF32Sq8(const float* q, const uint8_t* codes,
                         const Sq8Header& hdr, size_t dim) noexcept {
  size_t i = 0;
  float total = 0.0f;

#if defined(ROCKSQL_QUANT_SIMD_NEON)
  const float32x4_t vmin = vdupq_n_f32(hdr.min_val);
  const float32x4_t vscale = vdupq_n_f32(hdr.scale);
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  float32x4_t acc2 = vdupq_n_f32(0.0f);
  float32x4_t acc3 = vdupq_n_f32(0.0f);

  for (; i + 16u <= dim; i += 16u) {
    const uint8x16_t raw = vld1q_u8(codes + i);
    const uint16x8_t lo16 = vmovl_u8(vget_low_u8(raw));
    const uint16x8_t hi16 = vmovl_u8(vget_high_u8(raw));

    const float32x4_t c0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16)));
    const float32x4_t c1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16)));
    const float32x4_t c2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16)));
    const float32x4_t c3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16)));

    const float32x4_t d0 =
        vsubq_f32(vld1q_f32(q + i), vfmaq_f32(vmin, c0, vscale));
    const float32x4_t d1 =
        vsubq_f32(vld1q_f32(q + i + 4u), vfmaq_f32(vmin, c1, vscale));
    const float32x4_t d2 =
        vsubq_f32(vld1q_f32(q + i + 8u), vfmaq_f32(vmin, c2, vscale));
    const float32x4_t d3 =
        vsubq_f32(vld1q_f32(q + i + 12u), vfmaq_f32(vmin, c3, vscale));

    acc0 = vfmaq_f32(acc0, d0, d0);
    acc1 = vfmaq_f32(acc1, d1, d1);
    acc2 = vfmaq_f32(acc2, d2, d2);
    acc3 = vfmaq_f32(acc3, d3, d3);
  }
  total = HorizontalSumNeon(
      vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
#elif defined(ROCKSQL_QUANT_SIMD_AVX2)
  const __m256 vmin = _mm256_set1_ps(hdr.min_val);
  const __m256 vscale = _mm256_set1_ps(hdr.scale);
  __m256 acc = _mm256_setzero_ps();
  for (; i + 8u <= dim; i += 8u) {
    const __m128i u8 =
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + i));
    const __m256 cv = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(u8));
    const __m256 recon = _mm256_fmadd_ps(cv, vscale, vmin);
    const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(q + i), recon);
    acc = _mm256_fmadd_ps(d, d, acc);
  }
  total = HorizontalSumAvx2(acc);
#endif

  for (; i < dim; ++i) {
    const float recon = hdr.min_val + hdr.scale * static_cast<float>(codes[i]);
    const float diff = q[i] - recon;
    total += diff * diff;
  }
  return total;
}

float InnerProductF32Sq8(const float* q, float query_sum, const uint8_t* codes,
                         const Sq8Header& hdr, size_t dim) noexcept {
  size_t i = 0;
  float dot_qc = 0.0f;

#if defined(ROCKSQL_QUANT_SIMD_NEON)
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  float32x4_t acc2 = vdupq_n_f32(0.0f);
  float32x4_t acc3 = vdupq_n_f32(0.0f);

  for (; i + 16u <= dim; i += 16u) {
    const uint8x16_t raw = vld1q_u8(codes + i);
    const uint16x8_t lo16 = vmovl_u8(vget_low_u8(raw));
    const uint16x8_t hi16 = vmovl_u8(vget_high_u8(raw));

    const float32x4_t c0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16)));
    const float32x4_t c1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16)));
    const float32x4_t c2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16)));
    const float32x4_t c3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16)));

    acc0 = vfmaq_f32(acc0, vld1q_f32(q + i), c0);
    acc1 = vfmaq_f32(acc1, vld1q_f32(q + i + 4u), c1);
    acc2 = vfmaq_f32(acc2, vld1q_f32(q + i + 8u), c2);
    acc3 = vfmaq_f32(acc3, vld1q_f32(q + i + 12u), c3);
  }
  dot_qc = HorizontalSumNeon(
      vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
#elif defined(ROCKSQL_QUANT_SIMD_AVX2)
  __m256 acc = _mm256_setzero_ps();
  for (; i + 8u <= dim; i += 8u) {
    const __m128i u8 =
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + i));
    const __m256 cv = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(u8));
    acc = _mm256_fmadd_ps(_mm256_loadu_ps(q + i), cv, acc);
  }
  dot_qc = HorizontalSumAvx2(acc);
#endif

  for (; i < dim; ++i) {
    dot_qc += q[i] * static_cast<float>(codes[i]);
  }
  return hdr.min_val * query_sum + hdr.scale * dot_qc;
}

uint64_t DotU8U8(const uint8_t* a, const uint8_t* b, size_t dim) noexcept {
  size_t i = 0;
  uint64_t sum = 0;

#if defined(ROCKSQL_QUANT_SIMD_NEON)
  uint32x4_t acc = vdupq_n_u32(0u);
  for (; i + 16u <= dim; i += 16u) {
    const uint8x16_t va = vld1q_u8(a + i);
    const uint8x16_t vb = vld1q_u8(b + i);
    const uint16x8_t prod_lo = vmull_u8(vget_low_u8(va), vget_low_u8(vb));
    const uint16x8_t prod_hi = vmull_u8(vget_high_u8(va), vget_high_u8(vb));
    acc = vpadalq_u16(acc, prod_lo);
    acc = vpadalq_u16(acc, prod_hi);
  }
  sum = vaddvq_u64(vpaddlq_u32(acc));
#elif defined(ROCKSQL_QUANT_SIMD_AVX2)
  __m256i acc = _mm256_setzero_si256();
  for (; i + 16u <= dim; i += 16u) {
    const __m256i va = _mm256_cvtepu8_epi16(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
    const __m256i vb = _mm256_cvtepu8_epi16(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(va, vb));
  }
  alignas(32) uint32_t lanes[8];
  _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc);
  for (uint32_t lane : lanes) {
    sum += lane;
  }
#endif

  for (; i < dim; ++i) {
    sum += static_cast<uint64_t>(a[i]) * static_cast<uint64_t>(b[i]);
  }
  return sum;
}

float InnerProductSq8Sq8(const uint8_t* a, const Sq8Header& ha,
                         const uint8_t* b, const Sq8Header& hb,
                         size_t dim) noexcept {
  const double dot_q = static_cast<double>(DotU8U8(a, b, dim));
  const double d = static_cast<double>(dim);
  const double ma = static_cast<double>(ha.min_val);
  const double mb = static_cast<double>(hb.min_val);
  const double sa = static_cast<double>(ha.scale);
  const double sb = static_cast<double>(hb.scale);
  return static_cast<float>(d * ma * mb + ma * sb * hb.sum_q +
                            mb * sa * ha.sum_q + sa * sb * dot_q);
}

float L2DistanceSqSq8Sq8(const uint8_t* a, const Sq8Header& ha,
                         const uint8_t* b, const Sq8Header& hb,
                         size_t dim) noexcept {
  // Use `double` intermediate arithmetic and fall back to direct difference
  // accumulation if either header's `norm_sq` saturated at `FLT_MAX` so
  // extreme finite SQL vectors never yield `NaN` (`Inf - Inf`).
  constexpr float kSaturatedThreshold =
      std::numeric_limits<float>::max() * 0.5f;
  if (ha.norm_sq >= kSaturatedThreshold || hb.norm_sq >= kSaturatedThreshold) {
    double sum = 0.0;
    for (size_t i = 0; i < dim; ++i) {
      const double ra = static_cast<double>(ha.min_val) +
                        static_cast<double>(ha.scale) * a[i];
      const double rb = static_cast<double>(hb.min_val) +
                        static_cast<double>(hb.scale) * b[i];
      const double diff = ra - rb;
      sum += diff * diff;
    }
    return static_cast<float>(
        std::min(sum, static_cast<double>(std::numeric_limits<float>::max())));
  }

  const double dot = static_cast<double>(InnerProductSq8Sq8(a, ha, b, hb, dim));
  const double raw = static_cast<double>(ha.norm_sq) +
                     static_cast<double>(hb.norm_sq) - 2.0 * dot;
  if (!std::isfinite(raw)) {
    return std::numeric_limits<float>::max();
  }
  return static_cast<float>(std::max(0.0, raw));
}

// =============================================================================
// 3. 1-Bit Sign Binary Quantization (`BQ`)
// =============================================================================

void EncodeBinary(const float* src, uint64_t* dst, size_t dim) noexcept {
  const size_t num_words = BinaryWordsForDim(dim);
  for (size_t w = 0; w < num_words; ++w) {
    const size_t base = w * 64u;
    const size_t count = std::min<size_t>(64u, dim - base);
    uint64_t word = 0u;
    for (size_t bit = 0; bit < count; ++bit) {
      if (src[base + bit] >= 0.0f) {
        word |= (uint64_t{1} << bit);
      }
    }
    dst[w] = word;
  }
}

uint32_t HammingDistance(const uint64_t* a, const uint64_t* b,
                         size_t num_words) noexcept {
  uint32_t dist = 0u;
  for (size_t w = 0; w < num_words; ++w) {
    dist += static_cast<uint32_t>(std::popcount(a[w] ^ b[w]));
  }
  return dist;
}

}  // namespace rocksql::vector_quant
