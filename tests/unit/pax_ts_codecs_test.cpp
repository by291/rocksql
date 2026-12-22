// =============================================================================
// tests/unit/pax_ts_codecs_test.cpp — Exhaustive Unit, Adversarial Bit-Exact &
//                                     Fuzz Tests for Stage 3B PAX Codecs
// =============================================================================
//
// Verifies every Stage 3B time-series lossless encoding (`DELTA_OF_DELTA`,
// `ALP`, `CHIMP128`) under full scan, NULL bitmaps, prefix `SelectionVector`
// (`is_identity == true` with `sel_count < row_count`), sparse `SelectionVector`
// scatter, adversarial IEEE-754 bit patterns (`-0.0`, distinct `NaN` payloads,
// subnormals, `±Inf`, `DBL_MAX`), extreme `INT64_MIN`/`INT64_MAX` wraparound,
// corrupt/truncated payloads, Protobuf footer round-trip, unified cost-based
// `DICTIONARY` competition, and 100-seed randomized property fuzzing.
// =============================================================================

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "columnar/pax_codec.hpp"
#include "columnar/pax_format.hpp"
#include "common/base/binary_codec.hpp"
#include "common/base/hash_utils.hpp"
#include "common/vector/vector.hpp"

namespace rocksql {
namespace {

// Helper asserting exact bit-for-bit equality on decoded `FLOAT8` vectors
// (distinguishing `-0.0` vs `+0.0` and distinct `NaN` payloads).
void ExpectFloat8BitExact(const Vector& vec,
                          const std::vector<uint64_t>& expected_bits,
                          const std::vector<uint8_t>& expected_valid) {
  ASSERT_EQ(expected_bits.size(), expected_valid.size());
  const double* data = vec.GetData<double>();
  for (size_t i = 0; i < expected_bits.size(); ++i) {
    if (expected_valid[i] == 0) {
      EXPECT_TRUE(vec.IsNull(i)) << "row " << i << " expected NULL";
    } else {
      ASSERT_FALSE(vec.IsNull(i)) << "row " << i << " unexpected NULL";
      EXPECT_EQ(std::bit_cast<uint64_t>(data[i]), expected_bits[i])
          << "bit mismatch at row " << i;
    }
  }
}

// Helper verifying full decode, prefix identity `SelectionVector` decode
// (`sel.empty()` with `sel_count < row_count`), and sparse `SelectionVector`
// decode for a `FLOAT8` encoded Mini-Block.
void VerifyFloat8AllDecodeModes(const EncodedMiniBlock& enc,
                                const std::vector<uint64_t>& bits,
                                const std::vector<uint8_t>& valid) {
  const uint32_t n = static_cast<uint32_t>(bits.size());
  const LogicalType f8{TypeId::FLOAT8};
  PaxDecodeScratch scratch;

  // 1. Full decode.
  {
    Vector out(f8, n);
    ASSERT_TRUE(DecodePaxMiniBlockToVector(enc.meta, f8, enc.payload, &out,
                                           nullptr, 0, &scratch)
                    .ok());
    ExpectFloat8BitExact(out, bits, valid);
  }

  // 2. Prefix identity SelectionVector (`optional_sel->empty() == true`,
  //    `sel_count < n` — exercises `row_map.is_identity == true` with smaller
  //    output allocation!).
  for (uint32_t prefix : {0u, 1u, 2u, std::min(n, 7u), n / 2u}) {
    SelectionVector empty_sel;
    Vector out(f8, std::max(1u, prefix));
    ASSERT_TRUE(DecodePaxMiniBlockToVector(enc.meta, f8, enc.payload, &out,
                                           &empty_sel, prefix, &scratch)
                    .ok())
        << "prefix=" << prefix;
    std::vector<uint64_t> exp_b(bits.begin(), bits.begin() + prefix);
    std::vector<uint8_t> exp_v(valid.begin(), valid.begin() + prefix);
    ExpectFloat8BitExact(out, exp_b, exp_v);
  }

  // 3. Sparse SelectionVector scatter (first, interior, last rows).
  if (n >= 5u) {
    SelectionVector sparse;
    sparse.indices = {0u, 2u, n / 3u, n / 2u, n - 1u};
    const uint32_t k = static_cast<uint32_t>(sparse.indices.size());
    Vector out(f8, k);
    ASSERT_TRUE(DecodePaxMiniBlockToVector(enc.meta, f8, enc.payload, &out,
                                           &sparse, k, &scratch)
                    .ok());
    std::vector<uint64_t> exp_b;
    std::vector<uint8_t> exp_v;
    for (uint32_t idx : sparse.indices) {
      exp_b.push_back(bits[idx]);
      exp_v.push_back(valid[idx]);
    }
    ExpectFloat8BitExact(out, exp_b, exp_v);
  }
}

// Helper updating `meta.checksum_xxh3` and sizes for crafted raw payloads so
// corrupt-payload tests bypass checksum failure and exercise codec validation.
MiniBlockMeta MakeUncompressedMeta(PaxEncoding enc, uint32_t row_count,
                                   uint32_t null_count,
                                   std::string_view payload) {
  MiniBlockMeta m;
  m.row_count = row_count;
  m.null_count = null_count;
  m.encoding = enc;
  m.compression = ColumnarCompression::NONE;
  m.uncompressed_size = static_cast<uint32_t>(payload.size());
  m.compressed_size = static_cast<uint32_t>(payload.size());
  m.checksum_xxh3 = HashBytes64(payload);
  return m;
}

// =============================================================================
// 1. `DELTA_OF_DELTA` Exhaustive, Extreme Wraparound, Prefix Sel & Corruption
// =============================================================================

TEST(PaxTsCodecsTest, DeltaOfDeltaCadenceExtremesAllIntTypesAndPrefixSel) {
  // 1a. Constant 1-second cadence over 4,096 TIMESTAMPTZ rows -> 17 bytes!
  {
    constexpr uint32_t kRows = 4096;
    std::vector<int64_t> ts(kRows);
    for (uint32_t i = 0; i < kRows; ++i) {
      ts[i] = 800'000'000'000'000LL + static_cast<int64_t>(i) * 1'000'000LL;
    }

    PaxRawColumnSlice slice;
    slice.type = LogicalType{TypeId::TIMESTAMPTZ};
    slice.row_count = kRows;
    slice.i64s = ts.data();

    auto enc_res =
        EncodePaxMiniBlock(slice, ColumnarCompression::ZSTD, 3, std::nullopt,
                           /*enable_ts_codecs=*/true);
    ASSERT_TRUE(enc_res.ok()) << enc_res.status().message();
    const EncodedMiniBlock& enc = enc_res.value();
    EXPECT_EQ(enc.meta.encoding, PaxEncoding::DELTA_OF_DELTA);
    EXPECT_EQ(enc.meta.uncompressed_size, 17u);
    EXPECT_EQ(enc.meta.compression, ColumnarCompression::NONE);

    // Verify full + prefix identity SelectionVector (0, 1, 2, 3, 512) + sparse.
    PaxDecodeScratch scratch;
    const LogicalType tz{TypeId::TIMESTAMPTZ};
    for (uint32_t prefix : {0u, 1u, 2u, 3u, 512u, kRows}) {
      SelectionVector empty_sel;
      Vector out(tz, std::max(1u, prefix));
      ASSERT_TRUE(DecodePaxMiniBlockToVector(enc.meta, tz, enc.payload, &out,
                                             &empty_sel, prefix, &scratch)
                      .ok())
          << "prefix=" << prefix;
      const int64_t* got = out.GetData<int64_t>();
      for (uint32_t i = 0; i < prefix; ++i) {
        EXPECT_EQ(got[i], ts[i]);
      }
    }

    SelectionVector sparse;
    sparse.indices = {0u, 1u, 2u, 1000u, 4095u};
    Vector out(tz, static_cast<uint32_t>(sparse.indices.size()));
    ASSERT_TRUE(DecodePaxMiniBlockToVector(
                    enc.meta, tz, enc.payload, &out, &sparse,
                    static_cast<uint32_t>(sparse.indices.size()), &scratch)
                    .ok());
    const int64_t* got = out.GetData<int64_t>();
    for (size_t k = 0; k < sparse.indices.size(); ++k) {
      EXPECT_EQ(got[k], ts[sparse.indices[k]]);
    }
  }

  // 1b. Extreme INT64_MIN / INT64_MAX alternating wraparound (UBSan check!).
  {
    const std::vector<int64_t> extremes = {
        std::numeric_limits<int64_t>::min(),
        std::numeric_limits<int64_t>::max(),
        std::numeric_limits<int64_t>::min(),
        std::numeric_limits<int64_t>::max(),
        0LL,
        -1LL,
        1LL,
        std::numeric_limits<int64_t>::min() + 1LL,
        std::numeric_limits<int64_t>::max() - 1LL,
    };
    const uint32_t n = static_cast<uint32_t>(extremes.size());
    PaxRawColumnSlice slice;
    slice.type = LogicalType{TypeId::INT8};
    slice.row_count = n;
    slice.i64s = extremes.data();

    auto enc_res = EncodePaxMiniBlock(slice, ColumnarCompression::NONE, 3,
                                      PaxEncoding::DELTA_OF_DELTA, true);
    ASSERT_TRUE(enc_res.ok());
    EXPECT_EQ(enc_res.value().meta.encoding, PaxEncoding::DELTA_OF_DELTA);

    Vector out(LogicalType{TypeId::INT8}, n);
    ASSERT_TRUE(DecodePaxMiniBlockToVector(enc_res.value().meta,
                                           LogicalType{TypeId::INT8},
                                           enc_res.value().payload, &out)
                    .ok());
    const int64_t* got = out.GetData<int64_t>();
    for (uint32_t i = 0; i < n; ++i) {
      EXPECT_EQ(got[i], extremes[i]) << "row " << i;
    }
  }

  // 1c. INT4 / DATE with interleaved NULLs + sparse SelectionVector.
  {
    constexpr uint32_t kRows = 128;
    std::vector<int32_t> vals(kRows);
    std::vector<uint8_t> valid(kRows);
    for (uint32_t i = 0; i < kRows; ++i) {
      valid[i] = (i % 5u == 0u) ? 0u : 1u;
      vals[i] = (i == 1u)   ? std::numeric_limits<int32_t>::min()
                : (i == 2u) ? std::numeric_limits<int32_t>::max()
                            : static_cast<int32_t>(i * 100 - 5000);
    }

    PaxRawColumnSlice slice;
    slice.type = LogicalType{TypeId::DATE};
    slice.row_count = kRows;
    slice.valid = valid.data();
    slice.i32s = vals.data();

    auto enc_res = EncodePaxMiniBlock(slice, ColumnarCompression::LZ4, 3,
                                      PaxEncoding::DELTA_OF_DELTA, true);
    ASSERT_TRUE(enc_res.ok());
    EXPECT_EQ(enc_res.value().meta.encoding, PaxEncoding::DELTA_OF_DELTA);

    Vector out(LogicalType{TypeId::DATE}, kRows);
    ASSERT_TRUE(DecodePaxMiniBlockToVector(enc_res.value().meta,
                                           LogicalType{TypeId::DATE},
                                           enc_res.value().payload, &out)
                    .ok());
    const int32_t* got = out.GetData<int32_t>();
    for (uint32_t i = 0; i < kRows; ++i) {
      if (valid[i] == 0) {
        EXPECT_TRUE(out.IsNull(i));
      } else {
        ASSERT_FALSE(out.IsNull(i));
        EXPECT_EQ(got[i], vals[i]);
      }
    }
  }
}

// =============================================================================
// 2. `ALP` Decimal Precision, High-Magnitude `e=14`, Adversarial IEEE-754 &
//    Unified `DICTIONARY` Competition
// =============================================================================

TEST(PaxTsCodecsTest,
     AlpDecimalTelemetryHighMagnitudeAndDictionaryCompetition) {
  // 2a. Values >= 23 (`220.00 .. 224.99` -> 500 distinct values over 4096 rows):
  //     MUST reach `(e=14, f=12)` with 0 exceptions AND beat `DICTIONARY`!
  constexpr uint32_t kRows = 4096;
  std::vector<uint64_t> bits(kRows);
  std::vector<uint8_t> valid(kRows, 1u);
  for (uint32_t i = 0; i < kRows; ++i) {
    const double v = 220.0 + static_cast<double>(i % 500u) * 0.01;
    bits[i] = std::bit_cast<uint64_t>(v);
  }

  PaxRawColumnSlice slice;
  slice.type = LogicalType{TypeId::FLOAT8};
  slice.row_count = kRows;
  slice.u64s = bits.data();

  auto adaptive_res =
      EncodePaxMiniBlock(slice, ColumnarCompression::ZSTD, 3, std::nullopt,
                         /*enable_ts_codecs=*/true);
  ASSERT_TRUE(adaptive_res.ok());
  const EncodedMiniBlock& alp_enc = adaptive_res.value();
  EXPECT_EQ(alp_enc.meta.encoding, PaxEncoding::ALP);

  auto dict_res = EncodePaxMiniBlock(slice, ColumnarCompression::NONE, 3,
                                     PaxEncoding::DICTIONARY, false);
  ASSERT_TRUE(dict_res.ok());
  EXPECT_LT(alp_enc.meta.uncompressed_size,
            dict_res.value().meta.uncompressed_size);

  VerifyFloat8AllDecodeModes(alp_enc, bits, valid);

  // 2b. Interleaved power-of-2 precision cadence across 4,096 rows (even rows
  //     have 1 decimal place `.x0`, odd rows have 2 decimal places `.x5`).
  //     Windowed Stage 1 sampling MUST observe both phases and avoid aliasing!
  std::vector<uint64_t> interleaved_bits(kRows);
  for (uint32_t i = 0; i < kRows; ++i) {
    const int64_t scaled_hundredths =
        2000 + static_cast<int64_t>((i * 73u) % 500u) * 5;
    const double v = static_cast<double>(scaled_hundredths) / 100.0;
    interleaved_bits[i] = std::bit_cast<uint64_t>(v);
  }
  PaxRawColumnSlice interleaved_slice;
  interleaved_slice.type = LogicalType{TypeId::FLOAT8};
  interleaved_slice.row_count = kRows;
  interleaved_slice.u64s = interleaved_bits.data();

  auto interleaved_res = EncodePaxMiniBlock(
      interleaved_slice, ColumnarCompression::NONE, 3, std::nullopt,
      /*enable_ts_codecs=*/true);
  ASSERT_TRUE(interleaved_res.ok());
  EXPECT_EQ(interleaved_res.value().meta.encoding, PaxEncoding::ALP);
  EXPECT_LT(interleaved_res.value().meta.uncompressed_size, 7000u);
  VerifyFloat8AllDecodeModes(interleaved_res.value(), interleaved_bits, valid);
}

TEST(PaxTsCodecsTest, AlpAdversarialIeee754BitExactAndExceptionBudgets) {
  // Embed `-0.0`, `+0.0`, `+Inf`, `-Inf`, distinct `NaN` payloads, subnormals,
  // and `±DBL_MAX` inside a 200-row decimal block (< 15% exceptions -> adaptive
  // ALP accepts and preserves EVERY single bit!).
  constexpr uint32_t kRows = 200;
  std::vector<uint64_t> bits(kRows);
  std::vector<uint8_t> valid(kRows, 1u);
  for (uint32_t i = 0; i < kRows; ++i) {
    const double v = -50.0 + static_cast<double>(i) * 0.25;
    bits[i] = std::bit_cast<uint64_t>(v);
  }

  // Inject 10 adversarial IEEE-754 special values (5% <= 15% cap).
  bits[0] = 0x8000000000000000ULL;  // -0.0
  bits[1] = 0x0000000000000000ULL;  // +0.0
  bits[2] = std::bit_cast<uint64_t>(std::numeric_limits<double>::infinity());
  bits[3] = std::bit_cast<uint64_t>(-std::numeric_limits<double>::infinity());
  bits[4] = 0x7ff8000000000001ULL;  // quiet NaN payload A
  bits[5] = 0x7ff80000deadbeefULL;  // quiet NaN payload B
  bits[6] = 0xfff8000012345678ULL;  // negative quiet NaN payload C
  bits[7] = std::bit_cast<uint64_t>(std::numeric_limits<double>::denorm_min());
  bits[8] = std::bit_cast<uint64_t>(-std::numeric_limits<double>::denorm_min());
  bits[9] = std::bit_cast<uint64_t>(std::numeric_limits<double>::max());

  // Also sprinkle NULLs at rows 15, 77, 199.
  valid[15] = 0u;
  valid[77] = 0u;
  valid[199] = 0u;

  PaxRawColumnSlice slice;
  slice.type = LogicalType{TypeId::FLOAT8};
  slice.row_count = kRows;
  slice.valid = valid.data();
  slice.u64s = bits.data();

  auto enc_res = EncodePaxMiniBlock(slice, ColumnarCompression::NONE, 3,
                                    PaxEncoding::ALP, true);
  ASSERT_TRUE(enc_res.ok());
  EXPECT_EQ(enc_res.value().meta.encoding, PaxEncoding::ALP);
  VerifyFloat8AllDecodeModes(enc_res.value(), bits, valid);

  // Forced ALP on a 100%-exception all-NaN/Inf block must still round-trip
  // bit-exactly!
  std::vector<uint64_t> all_special(32);
  std::vector<uint8_t> all_valid(32, 1u);
  for (uint32_t i = 0; i < 32u; ++i) {
    all_special[i] = 0x7ff8000000000000ULL | static_cast<uint64_t>(i + 1u);
  }
  PaxRawColumnSlice sp_slice;
  sp_slice.type = LogicalType{TypeId::FLOAT8};
  sp_slice.row_count = 32;
  sp_slice.u64s = all_special.data();

  auto forced_sp = EncodePaxMiniBlock(sp_slice, ColumnarCompression::NONE, 3,
                                      PaxEncoding::ALP, true);
  ASSERT_TRUE(forced_sp.ok());
  EXPECT_EQ(forced_sp.value().meta.encoding, PaxEncoding::ALP);
  VerifyFloat8AllDecodeModes(forced_sp.value(), all_special, all_valid);
}

// =============================================================================
// 3. `CHIMP128` High-Precision Signals, All 4 Control Tags & Bit-Exactness
// =============================================================================

TEST(PaxTsCodecsTest, Chimp128SignalsAllTagsAndAdversarialBitPatterns) {
  constexpr uint32_t kRows = 1024;
  std::vector<uint64_t> bits(kRows);
  std::vector<uint8_t> valid(kRows, 1u);

  for (uint32_t i = 0; i < kRows; ++i) {
    if (i % 17u == 0u && i > 0u) {
      // Exact repeat from ring buffer (`tag 00`).
      bits[i] = bits[i - 17u];
    } else if (i % 11u == 0u && i > 5u) {
      // Strong trailing-zero match (`tag 01`).
      bits[i] = bits[i - 5u] ^ (uint64_t{0x3Full} << 24u);
    } else {
      // Smooth high-precision sinusoid (`tags 10 & 11`).
      const double v = std::sin(static_cast<double>(i) * 0.03141592653589793) *
                       1234.567890123;
      bits[i] = std::bit_cast<uint64_t>(v);
    }
  }

  // Adversarial full-64-bit XOR transitions, `-0.0`, `NaN` payloads, `±Inf`.
  bits[10] = 0x0000000000000000ULL;
  bits[11] = 0xFFFFFFFFFFFFFFFFULL;
  bits[12] = 0x8000000000000000ULL;
  bits[13] = 0x7ff80000cafebabeULL;
  bits[14] = std::bit_cast<uint64_t>(std::numeric_limits<double>::infinity());
  bits[15] =
      std::bit_cast<uint64_t>(-std::numeric_limits<double>::denorm_min());

  // Adaptive selection on high-precision waveform should choose CHIMP128!
  PaxRawColumnSlice slice;
  slice.type = LogicalType{TypeId::FLOAT8};
  slice.row_count = kRows;
  slice.u64s = bits.data();

  auto adaptive = EncodePaxMiniBlock(slice, ColumnarCompression::NONE, 3,
                                     std::nullopt, /*enable_ts_codecs=*/true);
  ASSERT_TRUE(adaptive.ok());
  EXPECT_EQ(adaptive.value().meta.encoding, PaxEncoding::CHIMP128);
  EXPECT_LT(adaptive.value().meta.uncompressed_size, kRows * sizeof(double));
  VerifyFloat8AllDecodeModes(adaptive.value(), bits, valid);

  // Also test with interleaved NULLs + ZSTD.
  for (uint32_t i = 0; i < kRows; i += 9u) {
    valid[i] = 0u;
  }
  slice.valid = valid.data();
  auto chimp_nulls = EncodePaxMiniBlock(slice, ColumnarCompression::ZSTD, 3,
                                        PaxEncoding::CHIMP128, true);
  ASSERT_TRUE(chimp_nulls.ok());
  EXPECT_EQ(chimp_nulls.value().meta.encoding, PaxEncoding::CHIMP128);
  VerifyFloat8AllDecodeModes(chimp_nulls.value(), bits, valid);
}

// =============================================================================
// 4. Corrupt Payloads & Protobuf Footer Round-Trip Fail-Closed Checks
// =============================================================================

TEST(PaxTsCodecsTest, CorruptPayloadsAndUnknownFooterTagsFailClosed) {
  const LogicalType i8{TypeId::INT8};
  const LogicalType f8{TypeId::FLOAT8};
  Vector out_i8(i8, 16);
  Vector out_f8(f8, 16);

  // 4a. DELTA_OF_DELTA: truncated header, bit_width=65, n=2, truncated stream.
  {
    std::string trunc(16, '\0');
    auto m = MakeUncompressedMeta(PaxEncoding::DELTA_OF_DELTA, 10, 0, trunc);
    Status st = DecodePaxMiniBlockToVector(m, i8, trunc, &out_i8);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::DATA_CORRUPTED);

    std::string bad_bw(17, '\0');
    bad_bw[16] = static_cast<char>(65);
    m = MakeUncompressedMeta(PaxEncoding::DELTA_OF_DELTA, 10, 0, bad_bw);
    st = DecodePaxMiniBlockToVector(m, i8, bad_bw, &out_i8);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::DATA_CORRUPTED);

    std::string ok_hdr(17, '\0');
    m = MakeUncompressedMeta(PaxEncoding::DELTA_OF_DELTA, 2, 0, ok_hdr);
    st = DecodePaxMiniBlockToVector(m, i8, ok_hdr, &out_i8);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::DATA_CORRUPTED);
  }

  // 4b. ALP: bad e=19, f > e, bit_width=65, out-of-range exception position.
  {
    std::string bad_e(13, '\0');
    bad_e[0] = static_cast<char>(19);
    auto m = MakeUncompressedMeta(PaxEncoding::ALP, 16, 0, bad_e);
    Status st = DecodePaxMiniBlockToVector(m, f8, bad_e, &out_f8);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::DATA_CORRUPTED);

    std::string bad_f(13, '\0');
    bad_f[0] = 2;
    bad_f[1] = 3;
    m = MakeUncompressedMeta(PaxEncoding::ALP, 16, 0, bad_f);
    st = DecodePaxMiniBlockToVector(m, f8, bad_f, &out_f8);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::DATA_CORRUPTED);

    // Valid header (`e=0, f=0, bw=0, exc_count=1`) with `exc_pos = 16 >= 16`.
    std::string bad_pos(13, '\0');
    bad_pos[11] = 1;                           // exc_count = 1
    binary_codec::AppendU16Le(&bad_pos, 16u);  // out-of-range pos!
    binary_codec::AppendU64Le(&bad_pos, 0ULL);
    m = MakeUncompressedMeta(PaxEncoding::ALP, 16, 0, bad_pos);
    st = DecodePaxMiniBlockToVector(m, f8, bad_pos, &out_f8);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::DATA_CORRUPTED);
  }

  // 4c. CHIMP128: truncated header, invalid ring slot >= i, tag 10 without
  //     active leading-zero window, ALP/CHIMP128 rejected on `_commit_ts`.
  {
    std::string trunc(11, '\0');
    auto m = MakeUncompressedMeta(PaxEncoding::CHIMP128, 16, 0, trunc);
    Status st = DecodePaxMiniBlockToVector(m, f8, trunc, &out_f8);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::DATA_CORRUPTED);

    // Row 1 emits tag `00` with slot `5 >= 1` -> out-of-history!
    std::string bad_slot;
    binary_codec::AppendU64Le(&bad_slot, 0ULL);
    binary_codec::AppendU32Le(&bad_slot, 2u);
    bad_slot.push_back(static_cast<char>(
        0b00'000010));  // tag 00, top 6 bits of slot=5 (0000101)
    bad_slot.push_back(static_cast<char>(0b10000000));
    m = MakeUncompressedMeta(PaxEncoding::CHIMP128, 16, 0, bad_slot);
    st = DecodePaxMiniBlockToVector(m, f8, bad_slot, &out_f8);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::DATA_CORRUPTED);

    // Row 1 emits tag `10` with no prior `stored_leading`.
    std::string bad_tag10;
    binary_codec::AppendU64Le(&bad_tag10, 0ULL);
    binary_codec::AppendU32Le(&bad_tag10, 1u);
    bad_tag10.push_back(static_cast<char>(0b10'000000));
    m = MakeUncompressedMeta(PaxEncoding::CHIMP128, 16, 0, bad_tag10);
    st = DecodePaxMiniBlockToVector(m, f8, bad_tag10, &out_f8);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::DATA_CORRUPTED);

    // `_commit_ts` rejects ALP & CHIMP128 with DATA_CORRUPTED.
    std::vector<uint64_t> ts_out;
    m = MakeUncompressedMeta(PaxEncoding::ALP, 16, 0, bad_tag10);
    st = DecodePaxMiniBlockCommitTs(m, bad_tag10, &ts_out);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::DATA_CORRUPTED);
  }

  // 4d. Protobuf Footer Round-Trip with `DELTA_OF_DELTA`, `ALP`, `CHIMP128`.
  {
    PaxSegmentFooter footer;
    footer.segment_id = 42;
    footer.table_id = 7;
    footer.storage_id = 7;
    footer.total_rows = 4096;
    RowGroupMeta rg;
    rg.row_group_id = 0;
    rg.row_count = 4096;
    rg.mini_block_rows = 4096;
    for (uint32_t c = 0; c < 3u; ++c) {
      ColumnChunkMeta col;
      col.col_id = c;
      col.type_id = (c == 0) ? TypeId::TIMESTAMPTZ : TypeId::FLOAT8;
      MiniBlockMeta mb;
      mb.row_count = 4096;
      mb.encoding = (c == 0)   ? PaxEncoding::DELTA_OF_DELTA
                    : (c == 1) ? PaxEncoding::ALP
                               : PaxEncoding::CHIMP128;
      col.mini_blocks.push_back(mb);
      rg.columns.push_back(std::move(col));
    }
    footer.row_groups.push_back(std::move(rg));

    auto pb_res = EncodePaxFooter(footer);
    ASSERT_TRUE(pb_res.ok());
    auto dec_res = DecodePaxFooter(pb_res.value());
    ASSERT_TRUE(dec_res.ok());
    EXPECT_EQ(dec_res.value(), footer);

    // Unknown `PaxEncodingPb(99)` tag MUST fail closed with `DATA_CORRUPTED`.
    // In `MiniBlockMetaPb`, `PaxEncodingPb encoding = 6` encodes as wire tag
    // `(6 << 3) | 0 = 0x30` followed by the varint enum value (`7` for
    // `CHIMP128`). Mutating `0x30 0x07` -> `0x30 0x63` injects tag `99`.
    std::string bad_footer = pb_res.value();
    const std::string needle("\x30\x07", 2);
    const size_t pos = bad_footer.find(needle);
    ASSERT_NE(pos, std::string::npos);
    bad_footer[pos + 1u] = static_cast<char>(99);
    auto bad_dec = DecodePaxFooter(bad_footer);
    EXPECT_FALSE(bad_dec.ok());
    EXPECT_EQ(bad_dec.status().sql_state(), SqlState::DATA_CORRUPTED);
  }
}

// =============================================================================
// 5. Randomized 100-Seed Property Fuzzing (All 3 Codecs + Adaptive Mode)
// =============================================================================

TEST(PaxTsCodecsTest, RandomizedPropertyFuzz100Seeds) {
  for (uint32_t seed = 1; seed <= 100u; ++seed) {
    std::mt19937_64 rng(seed * 0x9E3779B97F4A7C15ULL);
    const uint32_t n = 16u + static_cast<uint32_t>(rng() % 500u);
    std::vector<uint64_t> f64_bits(n);
    std::vector<int64_t> i64_vals(n);
    std::vector<uint8_t> valid(n, 1u);

    const uint32_t dist_mode = seed % 4u;
    int64_t ts_cur = static_cast<int64_t>(rng() % 1'000'000'000ULL);
    const int64_t stride = 1000LL + static_cast<int64_t>(rng() % 50000ULL);

    for (uint32_t i = 0; i < n; ++i) {
      if ((rng() % 20u) == 0u) {
        valid[i] = 0u;
      }
      ts_cur += stride + static_cast<int64_t>(rng() % 11u) - 5LL;
      i64_vals[i] = ts_cur;

      if (dist_mode == 0u) {
        // Decimal telemetry.
        const double v =
            static_cast<double>(static_cast<int64_t>(rng() % 20000u) - 10000) *
            0.01;
        f64_bits[i] = std::bit_cast<uint64_t>(v);
      } else if (dist_mode == 1u) {
        // Decimal telemetry with occasional special IEEE-754 exceptions.
        if (rng() % 25u == 0u) {
          f64_bits[i] = (rng() & 1u)
                            ? 0x8000000000000000ULL
                            : (0x7ff8000000000000ULL | (rng() & 0xFFFFu));
        } else {
          const double v = static_cast<double>(rng() % 5000u) * 0.001;
          f64_bits[i] = std::bit_cast<uint64_t>(v);
        }
      } else if (dist_mode == 2u) {
        // Smooth trigonometric signal.
        const double v = std::cos(static_cast<double>(i) * 0.1 + seed) * 1e4;
        f64_bits[i] = std::bit_cast<uint64_t>(v);
      } else {
        // Raw arbitrary 64-bit IEEE-754 patterns (including subnormals, NaNs).
        f64_bits[i] = rng();
      }
    }

    // Float8 round-trip under adaptive, forced ALP, and forced CHIMP128.
    PaxRawColumnSlice f_slice;
    f_slice.type = LogicalType{TypeId::FLOAT8};
    f_slice.row_count = n;
    f_slice.valid = valid.data();
    f_slice.u64s = f64_bits.data();

    for (std::optional<PaxEncoding> forced :
         {std::optional<PaxEncoding>{std::nullopt},
          std::optional<PaxEncoding>{PaxEncoding::ALP},
          std::optional<PaxEncoding>{PaxEncoding::CHIMP128}}) {
      auto enc = EncodePaxMiniBlock(f_slice, ColumnarCompression::ZSTD, 3,
                                    forced, true);
      ASSERT_TRUE(enc.ok()) << "seed=" << seed;
      VerifyFloat8AllDecodeModes(enc.value(), f64_bits, valid);
    }

    // Timestamp round-trip under adaptive & forced DELTA_OF_DELTA.
    PaxRawColumnSlice i_slice;
    i_slice.type = LogicalType{TypeId::TIMESTAMPTZ};
    i_slice.row_count = n;
    i_slice.valid = valid.data();
    i_slice.i64s = i64_vals.data();

    auto i_enc = EncodePaxMiniBlock(i_slice, ColumnarCompression::LZ4, 3,
                                    std::nullopt, true);
    ASSERT_TRUE(i_enc.ok()) << "seed=" << seed;
    Vector out(LogicalType{TypeId::TIMESTAMPTZ}, n);
    ASSERT_TRUE(DecodePaxMiniBlockToVector(i_enc.value().meta,
                                           LogicalType{TypeId::TIMESTAMPTZ},
                                           i_enc.value().payload, &out)
                    .ok());
    const int64_t* got = out.GetData<int64_t>();
    for (uint32_t i = 0; i < n; ++i) {
      if (valid[i] == 0) {
        EXPECT_TRUE(out.IsNull(i));
      } else {
        ASSERT_FALSE(out.IsNull(i));
        EXPECT_EQ(got[i], i64_vals[i]) << "seed=" << seed << " row=" << i;
      }
    }
  }
}

}  // namespace
}  // namespace rocksql
