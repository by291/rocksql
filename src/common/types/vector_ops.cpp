// =============================================================================
// common/types/vector_ops.cpp — SIMD Distance, Norm & Arithmetic Vector Kernels
// =============================================================================

#include "common/types/vector_ops.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define ROCKSQL_VEC_SIMD_NEON 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define ROCKSQL_VEC_SIMD_AVX2 1
#endif

#include "common/types/vector_codec.hpp"

namespace rocksql::vector_ops {
namespace {

// Loads a `float` safely from an arbitrary byte address (strict-aliasing &
// alignment safe; compiles to a single unaligned load instruction on x86/ARM).
[[nodiscard]] inline float LoadFloatUnaligned(const char* ptr) noexcept {
  float v = 0.0f;
  std::memcpy(&v, ptr, sizeof(float));
  return v;
}

[[nodiscard]] Status CheckSameDim(std::string_view a, std::string_view b,
                                  size_t* out_dim) {
  const size_t da = vector_codec::VectorDim(a);
  const size_t db = vector_codec::VectorDim(b);
  if (da != db) {
    return Status::Errorf(SqlState::DATA_EXCEPTION,
                          "different vector dimensions {} and {}", da, db);
  }
  *out_dim = da;
  return Status::Ok();
}

// Copies packed little-endian bytes into a small stack buffer (or heap vector
// for very large dimensions) only when the byte slice is not 4-byte aligned or
// host is big-endian; on little-endian CPUs with 4-byte-aligned buffers (or
// unaligned SIMD loads), executes directly on the raw pointer with zero copy.
template <typename KernelFn>
[[nodiscard]] double RunBinaryBytesKernel(std::string_view a,
                                          std::string_view b, size_t dim,
                                          KernelFn&& fn) noexcept {
  if constexpr (std::endian::native == std::endian::little) {
    // Copy into an aligned float buffer only if misaligned for `const float*`
    // formal UB safety under UBSan (`-fsanitize=alignment`).
    constexpr size_t kStackCap = 2048;
    const uintptr_t addr_a = reinterpret_cast<uintptr_t>(a.data());
    const uintptr_t addr_b = reinterpret_cast<uintptr_t>(b.data());
    if ((addr_a % alignof(float)) == 0 && (addr_b % alignof(float)) == 0) {
      return fn(reinterpret_cast<const float*>(a.data()),
                reinterpret_cast<const float*>(b.data()), dim);
    }

    if (dim <= kStackCap) {
      alignas(32) float buf_a[kStackCap];
      alignas(32) float buf_b[kStackCap];
      std::memcpy(buf_a, a.data(), dim * sizeof(float));
      std::memcpy(buf_b, b.data(), dim * sizeof(float));
      return fn(buf_a, buf_b, dim);
    }

    std::vector<float> heap_a(dim);
    std::vector<float> heap_b(dim);
    std::memcpy(heap_a.data(), a.data(), dim * sizeof(float));
    std::memcpy(heap_b.data(), b.data(), dim * sizeof(float));
    return fn(heap_a.data(), heap_b.data(), dim);
  } else {
    std::vector<float> heap_a(dim);
    std::vector<float> heap_b(dim);
    for (size_t i = 0; i < dim; ++i) {
      heap_a[i] = vector_codec::ReadFloatAt(a, i);
      heap_b[i] = vector_codec::ReadFloatAt(b, i);
    }
    return fn(heap_a.data(), heap_b.data(), dim);
  }
}

[[nodiscard]] double FinalizeCosineDistance(double dot, double norm_a_sq,
                                            double norm_b_sq) noexcept {
  if (norm_a_sq == 0.0 || norm_b_sq == 0.0) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const double denom = std::sqrt(norm_a_sq * norm_b_sq);
  if (denom == 0.0) {
    return std::numeric_limits<double>::quiet_NaN();
  }

  double similarity = dot / denom;
  if (similarity > 1.0) {
    similarity = 1.0;
  } else if (similarity < -1.0) {
    similarity = -1.0;
  }
  return 1.0 - similarity;
}

}  // namespace

// -----------------------------------------------------------------------------
// Scalar Reference Kernels
// -----------------------------------------------------------------------------

double L2DistanceSqScalar(const float* a, const float* b, size_t dim) noexcept {
  double s0 = 0.0;
  double s1 = 0.0;
  double s2 = 0.0;
  double s3 = 0.0;

  size_t i = 0;
  for (; i + 4 <= dim; i += 4) {
    const double d0 = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    const double d1 =
        static_cast<double>(a[i + 1]) - static_cast<double>(b[i + 1]);
    const double d2 =
        static_cast<double>(a[i + 2]) - static_cast<double>(b[i + 2]);
    const double d3 =
        static_cast<double>(a[i + 3]) - static_cast<double>(b[i + 3]);
    s0 += d0 * d0;
    s1 += d1 * d1;
    s2 += d2 * d2;
    s3 += d3 * d3;
  }

  double sum = (s0 + s1) + (s2 + s3);
  for (; i < dim; ++i) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    sum += d * d;
  }
  return sum;
}

double InnerProductScalar(const float* a, const float* b, size_t dim) noexcept {
  double s0 = 0.0;
  double s1 = 0.0;
  double s2 = 0.0;
  double s3 = 0.0;

  size_t i = 0;
  for (; i + 4 <= dim; i += 4) {
    s0 += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    s1 += static_cast<double>(a[i + 1]) * static_cast<double>(b[i + 1]);
    s2 += static_cast<double>(a[i + 2]) * static_cast<double>(b[i + 2]);
    s3 += static_cast<double>(a[i + 3]) * static_cast<double>(b[i + 3]);
  }

  double sum = (s0 + s1) + (s2 + s3);
  for (; i < dim; ++i) {
    sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  }
  return sum;
}

double CosineDistanceScalar(const float* a, const float* b,
                            size_t dim) noexcept {
  double dot = 0.0;
  double norm_a = 0.0;
  double norm_b = 0.0;

  for (size_t i = 0; i < dim; ++i) {
    const double va = static_cast<double>(a[i]);
    const double vb = static_cast<double>(b[i]);
    dot += va * vb;
    norm_a += va * va;
    norm_b += vb * vb;
  }

  return FinalizeCosineDistance(dot, norm_a, norm_b);
}

// -----------------------------------------------------------------------------
// Architecture-Dispatched SIMD Kernels
// -----------------------------------------------------------------------------

double L2DistanceSq(const float* a, const float* b, size_t dim) noexcept {
#if defined(ROCKSQL_VEC_SIMD_NEON)
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  float32x4_t acc2 = vdupq_n_f32(0.0f);
  float32x4_t acc3 = vdupq_n_f32(0.0f);

  size_t i = 0;
  for (; i + 16 <= dim; i += 16) {
    const float32x4_t d0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
    const float32x4_t d1 =
        vsubq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    const float32x4_t d2 =
        vsubq_f32(vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
    const float32x4_t d3 =
        vsubq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    acc0 = vfmaq_f32(acc0, d0, d0);
    acc1 = vfmaq_f32(acc1, d1, d1);
    acc2 = vfmaq_f32(acc2, d2, d2);
    acc3 = vfmaq_f32(acc3, d3, d3);
  }
  for (; i + 4 <= dim; i += 4) {
    const float32x4_t d0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
    acc0 = vfmaq_f32(acc0, d0, d0);
  }

  const float32x4_t sum4 =
      vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
  double sum = static_cast<double>(vaddvq_f32(sum4));
  for (; i < dim; ++i) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    sum += d * d;
  }
  return sum;
#elif defined(ROCKSQL_VEC_SIMD_AVX2)
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps();
  __m256 acc3 = _mm256_setzero_ps();

  size_t i = 0;
  for (; i + 32 <= dim; i += 32) {
    const __m256 d0 =
        _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
    const __m256 d1 =
        _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
    const __m256 d2 =
        _mm256_sub_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16));
    const __m256 d3 =
        _mm256_sub_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24));
#if defined(__FMA__)
    acc0 = _mm256_fmadd_ps(d0, d0, acc0);
    acc1 = _mm256_fmadd_ps(d1, d1, acc1);
    acc2 = _mm256_fmadd_ps(d2, d2, acc2);
    acc3 = _mm256_fmadd_ps(d3, d3, acc3);
#else
    acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(d0, d0));
    acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(d1, d1));
    acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(d2, d2));
    acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(d3, d3));
#endif
  }
  for (; i + 8 <= dim; i += 8) {
    const __m256 d0 =
        _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
#if defined(__FMA__)
    acc0 = _mm256_fmadd_ps(d0, d0, acc0);
#else
    acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(d0, d0));
#endif
  }

  const __m256 total =
      _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
  alignas(32) float lanes[8];
  _mm256_store_ps(lanes, total);
  double sum = static_cast<double>(lanes[0]) + lanes[1] + lanes[2] + lanes[3] +
               lanes[4] + lanes[5] + lanes[6] + lanes[7];
  for (; i < dim; ++i) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    sum += d * d;
  }
  return sum;
#else
  return L2DistanceSqScalar(a, b, dim);
#endif
}

double L2Distance(const float* a, const float* b, size_t dim) noexcept {
  const double sq = L2DistanceSq(a, b, dim);
  return std::sqrt(sq > 0.0 ? sq : 0.0);
}

double InnerProduct(const float* a, const float* b, size_t dim) noexcept {
#if defined(ROCKSQL_VEC_SIMD_NEON)
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  float32x4_t acc2 = vdupq_n_f32(0.0f);
  float32x4_t acc3 = vdupq_n_f32(0.0f);

  size_t i = 0;
  for (; i + 16 <= dim; i += 16) {
    acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    acc2 = vfmaq_f32(acc2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
    acc3 = vfmaq_f32(acc3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
  }
  for (; i + 4 <= dim; i += 4) {
    acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
  }

  const float32x4_t sum4 =
      vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
  double sum = static_cast<double>(vaddvq_f32(sum4));
  for (; i < dim; ++i) {
    sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  }
  return sum;
#elif defined(ROCKSQL_VEC_SIMD_AVX2)
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps();
  __m256 acc3 = _mm256_setzero_ps();

  size_t i = 0;
  for (; i + 32 <= dim; i += 32) {
#if defined(__FMA__)
    acc0 =
        _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),
                           _mm256_loadu_ps(b + i + 8), acc1);
    acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16),
                           _mm256_loadu_ps(b + i + 16), acc2);
    acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24),
                           _mm256_loadu_ps(b + i + 24), acc3);
#else
    acc0 = _mm256_add_ps(
        acc0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8),
                                             _mm256_loadu_ps(b + i + 8)));
    acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(_mm256_loadu_ps(a + i + 16),
                                             _mm256_loadu_ps(b + i + 16)));
    acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(_mm256_loadu_ps(a + i + 24),
                                             _mm256_loadu_ps(b + i + 24)));
#endif
  }
  for (; i + 8 <= dim; i += 8) {
#if defined(__FMA__)
    acc0 =
        _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
#else
    acc0 = _mm256_add_ps(
        acc0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
#endif
  }

  const __m256 total =
      _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
  alignas(32) float lanes[8];
  _mm256_store_ps(lanes, total);
  double sum = static_cast<double>(lanes[0]) + lanes[1] + lanes[2] + lanes[3] +
               lanes[4] + lanes[5] + lanes[6] + lanes[7];
  for (; i < dim; ++i) {
    sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  }
  return sum;
#else
  return InnerProductScalar(a, b, dim);
#endif
}

double NegInnerProduct(const float* a, const float* b, size_t dim) noexcept {
  return -InnerProduct(a, b, dim);
}

double CosineDistance(const float* a, const float* b, size_t dim) noexcept {
#if defined(ROCKSQL_VEC_SIMD_NEON)
  float32x4_t dot0 = vdupq_n_f32(0.0f);
  float32x4_t dot1 = vdupq_n_f32(0.0f);
  float32x4_t na0 = vdupq_n_f32(0.0f);
  float32x4_t na1 = vdupq_n_f32(0.0f);
  float32x4_t nb0 = vdupq_n_f32(0.0f);
  float32x4_t nb1 = vdupq_n_f32(0.0f);

  size_t i = 0;
  for (; i + 8 <= dim; i += 8) {
    const float32x4_t va0 = vld1q_f32(a + i);
    const float32x4_t vb0 = vld1q_f32(b + i);
    const float32x4_t va1 = vld1q_f32(a + i + 4);
    const float32x4_t vb1 = vld1q_f32(b + i + 4);
    dot0 = vfmaq_f32(dot0, va0, vb0);
    na0 = vfmaq_f32(na0, va0, va0);
    nb0 = vfmaq_f32(nb0, vb0, vb0);
    dot1 = vfmaq_f32(dot1, va1, vb1);
    na1 = vfmaq_f32(na1, va1, va1);
    nb1 = vfmaq_f32(nb1, vb1, vb1);
  }
  for (; i + 4 <= dim; i += 4) {
    const float32x4_t va0 = vld1q_f32(a + i);
    const float32x4_t vb0 = vld1q_f32(b + i);
    dot0 = vfmaq_f32(dot0, va0, vb0);
    na0 = vfmaq_f32(na0, va0, va0);
    nb0 = vfmaq_f32(nb0, vb0, vb0);
  }

  double dot = static_cast<double>(vaddvq_f32(vaddq_f32(dot0, dot1)));
  double norm_a = static_cast<double>(vaddvq_f32(vaddq_f32(na0, na1)));
  double norm_b = static_cast<double>(vaddvq_f32(vaddq_f32(nb0, nb1)));
  for (; i < dim; ++i) {
    const double va = static_cast<double>(a[i]);
    const double vb = static_cast<double>(b[i]);
    dot += va * vb;
    norm_a += va * va;
    norm_b += vb * vb;
  }
  return FinalizeCosineDistance(dot, norm_a, norm_b);
#elif defined(ROCKSQL_VEC_SIMD_AVX2)
  __m256 dot0 = _mm256_setzero_ps();
  __m256 na0 = _mm256_setzero_ps();
  __m256 nb0 = _mm256_setzero_ps();

  size_t i = 0;
  for (; i + 8 <= dim; i += 8) {
    const __m256 va = _mm256_loadu_ps(a + i);
    const __m256 vb = _mm256_loadu_ps(b + i);
#if defined(__FMA__)
    dot0 = _mm256_fmadd_ps(va, vb, dot0);
    na0 = _mm256_fmadd_ps(va, va, na0);
    nb0 = _mm256_fmadd_ps(vb, vb, nb0);
#else
    dot0 = _mm256_add_ps(dot0, _mm256_mul_ps(va, vb));
    na0 = _mm256_add_ps(na0, _mm256_mul_ps(va, va));
    nb0 = _mm256_add_ps(nb0, _mm256_mul_ps(vb, vb));
#endif
  }

  alignas(32) float ld[8];
  alignas(32) float la[8];
  alignas(32) float lb[8];
  _mm256_store_ps(ld, dot0);
  _mm256_store_ps(la, na0);
  _mm256_store_ps(lb, nb0);

  double dot = 0.0;
  double norm_a = 0.0;
  double norm_b = 0.0;
  for (int lane = 0; lane < 8; ++lane) {
    dot += ld[lane];
    norm_a += la[lane];
    norm_b += lb[lane];
  }
  for (; i < dim; ++i) {
    const double va = static_cast<double>(a[i]);
    const double vb = static_cast<double>(b[i]);
    dot += va * vb;
    norm_a += va * va;
    norm_b += vb * vb;
  }
  return FinalizeCosineDistance(dot, norm_a, norm_b);
#else
  return CosineDistanceScalar(a, b, dim);
#endif
}

double VectorNormSq(const float* a, size_t dim) noexcept {
  return InnerProduct(a, a, dim);
}

double VectorNorm(const float* a, size_t dim) noexcept {
  const double sq = VectorNormSq(a, dim);
  return std::sqrt(sq > 0.0 ? sq : 0.0);
}

bool NormalizeL2(const float* src, float* dst, size_t dim) noexcept {
  const double norm = VectorNorm(src, dim);
  if (norm == 0.0 || !std::isfinite(norm)) {
    std::fill(dst, dst + dim, 0.0f);
    return false;
  }

  const double inv_norm = 1.0 / norm;
  for (size_t i = 0; i < dim; ++i) {
    dst[i] = static_cast<float>(static_cast<double>(src[i]) * inv_norm);
  }
  return true;
}

// -----------------------------------------------------------------------------
// Packed Binary `std::string_view` Wrappers
// -----------------------------------------------------------------------------

Result<double> L2DistanceBytes(std::string_view a, std::string_view b) {
  size_t dim = 0;
  if (Status st = CheckSameDim(a, b, &dim); !st.ok()) {
    return st;
  }
  return RunBinaryBytesKernel(a, b, dim, &L2Distance);
}

Result<double> CosineDistanceBytes(std::string_view a, std::string_view b) {
  size_t dim = 0;
  if (Status st = CheckSameDim(a, b, &dim); !st.ok()) {
    return st;
  }
  return RunBinaryBytesKernel(a, b, dim, &CosineDistance);
}

Result<double> InnerProductBytes(std::string_view a, std::string_view b) {
  size_t dim = 0;
  if (Status st = CheckSameDim(a, b, &dim); !st.ok()) {
    return st;
  }
  return RunBinaryBytesKernel(a, b, dim, &InnerProduct);
}

Result<double> NegInnerProductBytes(std::string_view a, std::string_view b) {
  size_t dim = 0;
  if (Status st = CheckSameDim(a, b, &dim); !st.ok()) {
    return st;
  }
  return RunBinaryBytesKernel(a, b, dim, &NegInnerProduct);
}

double VectorNormBytes(std::string_view a) noexcept {
  const size_t dim = vector_codec::VectorDim(a);
  if (dim == 0) {
    return 0.0;
  }
  const double sq = RunBinaryBytesKernel(a, a, dim, &InnerProduct);
  return std::sqrt(sq > 0.0 ? sq : 0.0);
}

std::string NormalizeL2Bytes(std::string_view a) {
  const size_t dim = vector_codec::VectorDim(a);
  std::vector<float> tmp(dim);
  for (size_t i = 0; i < dim; ++i) {
    tmp[i] = (std::endian::native == std::endian::little)
                 ? LoadFloatUnaligned(a.data() + i * sizeof(float))
                 : vector_codec::ReadFloatAt(a, i);
  }

  NormalizeL2(tmp.data(), tmp.data(), dim);

  auto enc = vector_codec::EncodeFloats(tmp);
  return enc.ok() ? std::move(enc).value() : std::string(a);
}

namespace {

enum class VecArithOp : uint8_t { ADD, SUB, MUL };

Result<std::string> VectorArithBytes(std::string_view a, std::string_view b,
                                     VecArithOp op) {
  size_t dim = 0;
  if (Status st = CheckSameDim(a, b, &dim); !st.ok()) {
    return st;
  }

  std::vector<float> out(dim);
  for (size_t i = 0; i < dim; ++i) {
    const float fa = vector_codec::ReadFloatAt(a, i);
    const float fb = vector_codec::ReadFloatAt(b, i);
    float res = 0.0f;
    switch (op) {
      case VecArithOp::ADD:
        res = fa + fb;
        break;
      case VecArithOp::SUB:
        res = fa - fb;
        break;
      case VecArithOp::MUL:
        res = fa * fb;
        break;
    }
    if (!std::isfinite(res)) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "vector arithmetic result out of range");
    }
    out[i] = res;
  }

  return vector_codec::EncodeFloats(out);
}

}  // namespace

Result<std::string> VectorAddBytes(std::string_view a, std::string_view b) {
  return VectorArithBytes(a, b, VecArithOp::ADD);
}

Result<std::string> VectorSubBytes(std::string_view a, std::string_view b) {
  return VectorArithBytes(a, b, VecArithOp::SUB);
}

Result<std::string> VectorMulBytes(std::string_view a, std::string_view b) {
  return VectorArithBytes(a, b, VecArithOp::MUL);
}

}  // namespace rocksql::vector_ops
