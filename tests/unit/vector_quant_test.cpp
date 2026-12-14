// =============================================================================
// Unit tests for `vector_quant.{hpp,cpp}` (FP16, Per-Vector SQ8, 1-Bit BQ):
//   - SIMD vs scalar reference equivalence across odd/unaligned/large dims
//     (`1, 3, 7, 15, 16, 33, 64, 128, 768`)
//   - FP16 finite overflow clamping (`±65504.0f`, zero Inf/NaN poisoning)
//   - SQ8 constant-vector handling (`scale == 0`) & asymmetric/symmetric parity
//   - BQ sign packing, strictly zeroed trailing bits, and exact Hamming counts
// =============================================================================

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "common/types/vector_ops.hpp"
#include "vector_index/vector_quant.hpp"

namespace rocksql::vector_quant {
namespace {

std::vector<float> MakeRandVec(std::mt19937& rng, size_t dim) {
  std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
  std::vector<float> v(dim);
  for (float& x : v) {
    x = dist(rng);
  }
  return v;
}

TEST(VectorQuantTest, Fp16ConversionSaturationAndSimdEquivalence) {
  // Exact zero, subnormals, normals, and finite overflow clamping to ±65504.
  EXPECT_EQ(Fp16ToFloat(FloatToFp16(0.0f)), 0.0f);
  EXPECT_NEAR(Fp16ToFloat(FloatToFp16(1.5f)), 1.5f, 1e-6f);
  EXPECT_NEAR(Fp16ToFloat(FloatToFp16(-0.125f)), -0.125f, 1e-6f);
  EXPECT_EQ(Fp16ToFloat(FloatToFp16(1e9f)), kFp16MaxFinite);
  EXPECT_EQ(Fp16ToFloat(FloatToFp16(-1e9f)), -kFp16MaxFinite);
  EXPECT_TRUE(std::isfinite(Fp16ToFloat(FloatToFp16(1e30f))));

  std::mt19937 rng(42);
  for (size_t dim : {1u, 3u, 7u, 15u, 16u, 33u, 64u, 128u, 768u}) {
    const auto q = MakeRandVec(rng, dim);
    const auto x = MakeRandVec(rng, dim);
    std::vector<uint16_t> q_fp16(dim);
    std::vector<uint16_t> x_fp16(dim);
    EncodeFp16(q.data(), q_fp16.data(), dim);
    EncodeFp16(x.data(), x_fp16.data(), dim);

    const float l2_simd = L2DistanceSqF32Fp16(q.data(), x_fp16.data(), dim);
    const float l2_ref =
        L2DistanceSqF32Fp16Scalar(q.data(), x_fp16.data(), dim);
    EXPECT_NEAR(l2_simd, l2_ref, std::max(1e-3f, std::abs(l2_ref) * 1e-4f))
        << "dim=" << dim;

    const float ip_simd = InnerProductF32Fp16(q.data(), x_fp16.data(), dim);
    const float ip_ref =
        InnerProductF32Fp16Scalar(q.data(), x_fp16.data(), dim);
    EXPECT_NEAR(ip_simd, ip_ref, std::max(1e-3f, std::abs(ip_ref) * 1e-4f))
        << "dim=" << dim;

    // Symmetric FP16 vs FP16 should closely match exact FP32 distance.
    const float exact_l2 =
        static_cast<float>(vector_ops::L2DistanceSq(q.data(), x.data(), dim));
    const float sym_l2 =
        L2DistanceSqFp16Fp16(q_fp16.data(), x_fp16.data(), dim);
    EXPECT_NEAR(sym_l2, exact_l2, std::max(0.05f, exact_l2 * 0.01f))
        << "dim=" << dim;

    const float exact_ip =
        static_cast<float>(vector_ops::InnerProduct(q.data(), x.data(), dim));
    const float sym_ip =
        InnerProductFp16Fp16(q_fp16.data(), x_fp16.data(), dim);
    EXPECT_NEAR(sym_ip, exact_ip, std::max(0.05f, std::abs(exact_ip) * 0.01f))
        << "dim=" << dim;
  }
}

TEST(VectorQuantTest, Sq8ConstantVectorAndSimdEquivalence) {
  // Constant vector (`scale == 0`) must reconstruct identically without NaN.
  const std::vector<float> constant(19, 3.25f);
  std::vector<uint8_t> const_codes(19, 0xFFu);
  Sq8Header const_hdr{};
  EncodeSq8(constant.data(), const_codes.data(), 19, &const_hdr);
  EXPECT_EQ(const_hdr.scale, 0.0f);
  EXPECT_EQ(const_hdr.min_val, 3.25f);
  EXPECT_NEAR(
      L2DistanceSqF32Sq8(constant.data(), const_codes.data(), const_hdr, 19),
      0.0f, 1e-5f);
  EXPECT_NEAR(
      InnerProductF32Sq8(constant.data(), SumFloats(constant.data(), 19),
                         const_codes.data(), const_hdr, 19),
      19.0f * 3.25f * 3.25f, 1e-3f);

  std::mt19937 rng(1337);
  for (size_t dim : {1u, 3u, 7u, 15u, 16u, 33u, 64u, 128u, 768u}) {
    const auto q = MakeRandVec(rng, dim);
    const auto x = MakeRandVec(rng, dim);

    std::vector<uint8_t> q_codes(dim);
    std::vector<uint8_t> x_codes(dim);
    Sq8Header q_hdr{};
    Sq8Header x_hdr{};
    EncodeSq8(q.data(), q_codes.data(), dim, &q_hdr);
    EncodeSq8(x.data(), x_codes.data(), dim, &x_hdr);

    const float q_sum = SumFloats(q.data(), dim);
    const float l2_simd =
        L2DistanceSqF32Sq8(q.data(), x_codes.data(), x_hdr, dim);
    const float l2_ref =
        L2DistanceSqF32Sq8Scalar(q.data(), x_codes.data(), x_hdr, dim);
    EXPECT_NEAR(l2_simd, l2_ref, std::max(1e-3f, std::abs(l2_ref) * 1e-4f))
        << "dim=" << dim;

    const float ip_simd =
        InnerProductF32Sq8(q.data(), q_sum, x_codes.data(), x_hdr, dim);
    const float ip_ref =
        InnerProductF32Sq8Scalar(q.data(), q_sum, x_codes.data(), x_hdr, dim);
    EXPECT_NEAR(ip_simd, ip_ref, std::max(1e-3f, std::abs(ip_ref) * 1e-4f))
        << "dim=" << dim;

    EXPECT_EQ(DotU8U8(q_codes.data(), x_codes.data(), dim),
              DotU8U8Scalar(q_codes.data(), x_codes.data(), dim))
        << "dim=" << dim;

    // Symmetric SQ8 vs SQ8 should stay accurate relative to exact FP32.
    const float exact_l2 =
        static_cast<float>(vector_ops::L2DistanceSq(q.data(), x.data(), dim));
    const float sym_l2 =
        L2DistanceSqSq8Sq8(q_codes.data(), q_hdr, x_codes.data(), x_hdr, dim);
    EXPECT_NEAR(sym_l2, exact_l2, std::max(0.5f, exact_l2 * 0.03f))
        << "dim=" << dim;
  }
}

TEST(VectorQuantTest, BinaryQuantPackingTrailingBitsAndHamming) {
  for (size_t dim : {1u, 3u, 7u, 63u, 64u, 65u, 128u, 768u}) {
    const size_t words = BinaryWordsForDim(dim);
    std::vector<float> a(dim);
    std::vector<float> b(dim);
    uint32_t expected_hamming = 0;
    for (size_t i = 0; i < dim; ++i) {
      a[i] = (i % 2 == 0) ? 0.5f : -0.5f;
      b[i] = (i % 3 == 0) ? 0.5f : -0.5f;
      if ((a[i] >= 0.0f) != (b[i] >= 0.0f)) {
        ++expected_hamming;
      }
    }

    // Pre-fill with all-1s to prove `EncodeBinary` strictly zeroes trailing bits.
    std::vector<uint64_t> a_bits(words, ~uint64_t{0});
    std::vector<uint64_t> b_bits(words, ~uint64_t{0});
    EncodeBinary(a.data(), a_bits.data(), dim);
    EncodeBinary(b.data(), b_bits.data(), dim);

    if (dim % 64u != 0u) {
      const uint64_t unused_mask = ~((uint64_t{1} << (dim % 64u)) - 1u);
      EXPECT_EQ(a_bits.back() & unused_mask, 0u) << "dim=" << dim;
      EXPECT_EQ(b_bits.back() & unused_mask, 0u) << "dim=" << dim;
    }

    EXPECT_EQ(HammingDistance(a_bits.data(), b_bits.data(), words),
              expected_hamming)
        << "dim=" << dim;
    EXPECT_EQ(HammingDistance(a_bits.data(), a_bits.data(), words), 0u);
  }
}

TEST(VectorQuantTest, ExtremeFiniteSq8AndFp16SubnormalNanParity) {
  // 1. Valid finite extreme SQL vectors (`1e20f`, `±2e38f`, and subnormal
  //    `1e-40f` span) must produce strictly finite `Sq8Header` fields and
  //    finite symmetric L2 distances (never Inf/NaN).
  {
    const std::vector<float> huge = {1e20f, 0.0f, 0.0f, 0.0f};
    std::vector<uint8_t> codes(4);
    Sq8Header hdr{};
    EncodeSq8(huge.data(), codes.data(), 4, &hdr);
    EXPECT_TRUE(std::isfinite(hdr.min_val));
    EXPECT_TRUE(std::isfinite(hdr.scale));
    EXPECT_TRUE(std::isfinite(hdr.sum_q));
    EXPECT_TRUE(std::isfinite(hdr.norm_sq));
    const float self_l2 =
        L2DistanceSqSq8Sq8(codes.data(), hdr, codes.data(), hdr, 4);
    EXPECT_TRUE(std::isfinite(self_l2));
    EXPECT_EQ(self_l2, 0.0f);
  }
  {
    const std::vector<float> wide = {-2e38f, 2e38f, 0.0f, 1e38f};
    std::vector<uint8_t> codes(4);
    Sq8Header hdr{};
    EncodeSq8(wide.data(), codes.data(), 4, &hdr);
    EXPECT_TRUE(std::isfinite(hdr.min_val));
    EXPECT_TRUE(std::isfinite(hdr.scale));
    EXPECT_GT(hdr.scale, 0.0f);
    EXPECT_TRUE(std::isfinite(hdr.norm_sq));
    const float self_l2 =
        L2DistanceSqSq8Sq8(codes.data(), hdr, codes.data(), hdr, 4);
    EXPECT_TRUE(std::isfinite(self_l2));
    EXPECT_EQ(self_l2, 0.0f);
  }
  {
    // Subnormal span `< 255 * FLT_TRUE_MIN` (`~3.57e-43f`) underflows `scale`
    // to `0.0f` and must be treated cleanly as a constant vector.
    const std::vector<float> tiny = {0.0f, 1e-44f, 2e-44f, 3e-44f};
    std::vector<uint8_t> codes(4, 0xFFu);
    Sq8Header hdr{};
    EncodeSq8(tiny.data(), codes.data(), 4, &hdr);
    EXPECT_EQ(hdr.scale, 0.0f);
    EXPECT_EQ(hdr.sum_q, 0.0f);
    EXPECT_TRUE(std::isfinite(hdr.norm_sq));
  }

  // 2. FP16 SIMD lanes must agree bit-for-bit with portable scalar on
  //    `2^-25 < |x| < 2^-24` subnormals (rounding to `0x0001`) and `NaN`
  //    (mapped deterministically to `0x0000`).
  const float subnorm_round_up = std::ldexp(1.5f, -25);  // 1.5 * 2^-25 -> 2^-24
  const float nan_val = std::numeric_limits<float>::quiet_NaN();
  const std::vector<float> edge = {
      subnorm_round_up, -subnorm_round_up, nan_val, 1e9f,
      subnorm_round_up, -subnorm_round_up, nan_val, -1e9f,
      subnorm_round_up};
  std::vector<uint16_t> simd_out(edge.size(), 0xFFFFu);
  EncodeFp16(edge.data(), simd_out.data(), edge.size());
  for (size_t i = 0; i < edge.size(); ++i) {
    EXPECT_EQ(simd_out[i], FloatToFp16(edge[i])) << "lane=" << i;
  }
  EXPECT_EQ(simd_out[0], 0x0001u);
  EXPECT_EQ(simd_out[1], 0x8001u);
  EXPECT_EQ(simd_out[2], 0x0000u);
}

}  // namespace
}  // namespace rocksql::vector_quant
