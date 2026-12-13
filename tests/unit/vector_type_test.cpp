// =============================================================================
// tests/unit/vector_type_test.cpp — `VECTOR(dim)` Type, Codec, SIMD & Atomic IO
// =============================================================================

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "common/base/atomic_file.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/types/value_compare.hpp"
#include "common/types/vector_codec.hpp"
#include "common/types/vector_ops.hpp"
#include "common/vector/tuple_data_collection.hpp"
#include "common/vector/vector.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"

namespace rocksql {
namespace {

TEST(VectorTypeTest, LogicalTypeSizeOidAndSupertype) {
  static_assert(sizeof(LogicalType) == 24,
                "LogicalType::vector_dim must fit in existing padding");

  const LogicalType v_unconstrained = LogicalType::Vector();
  const LogicalType v3 = LogicalType::Vector(3);
  const LogicalType v1536 = LogicalType::Vector(1536);

  EXPECT_EQ(v_unconstrained.id, TypeId::VECTOR);
  EXPECT_EQ(v_unconstrained.vector_dim, 0u);
  EXPECT_EQ(v3.vector_dim, 3u);
  EXPECT_TRUE(v3.IsVarLenBytes());
  EXPECT_TRUE(v3.UsesCompactSlot());
  EXPECT_FALSE(v3.IsComposite());

  EXPECT_EQ(v_unconstrained.Name(), "VECTOR");
  EXPECT_EQ(v1536.Name(), "VECTOR(1536)");
  EXPECT_EQ(v3.PgOid(), LogicalType::kVectorPgOid);
  EXPECT_EQ(LogicalType::Array(v3).PgOid(), LogicalType::kVectorArrayPgOid);
  EXPECT_EQ(LogicalType::FromPgOid(LogicalType::kVectorPgOid), v_unconstrained);
  EXPECT_EQ(LogicalType::FromPgOid(LogicalType::kVectorArrayPgOid),
            LogicalType::Array(v_unconstrained));

  EXPECT_EQ(CommonSuperType(v3, v3), v3);
  EXPECT_EQ(CommonSuperType(v3, v1536), v_unconstrained);
  EXPECT_EQ(CommonSuperType(v3, v_unconstrained), v_unconstrained);
  EXPECT_TRUE(IsAssignmentCoercible(v3, v_unconstrained));
  EXPECT_TRUE(IsAssignmentCoercible(v_unconstrained, v3));
}

TEST(VectorTypeTest, TextCodecRoundTripAndValidationErrors) {
  auto ok = vector_codec::ParseVectorText("  [ 1.5 , -0.0 , 3 , -2.25 ] ", 4);
  ASSERT_TRUE(ok.ok()) << ok.status().message();
  EXPECT_EQ(vector_codec::VectorDim(ok.value()), 4u);
  EXPECT_EQ(vector_codec::FormatVectorText(ok.value()), "[1.5,0,3,-2.25]");

  // Empty vector rejected.
  EXPECT_FALSE(vector_codec::ParseVectorText("[]").ok());
  EXPECT_FALSE(vector_codec::ParseVectorText(" [ ] ").ok());

  // Non-finite floats rejected (`22023`).
  auto nan_res = vector_codec::ParseVectorText("[1.0, NaN, 2.0]");
  ASSERT_FALSE(nan_res.ok());
  EXPECT_EQ(nan_res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  auto inf_res = vector_codec::ParseVectorText("[1.0, Infinity]");
  ASSERT_FALSE(inf_res.ok());
  EXPECT_EQ(inf_res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  auto neg_inf = vector_codec::ParseVectorText("[-Infinity, 0]");
  ASSERT_FALSE(neg_inf.ok());
  EXPECT_EQ(neg_inf.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  // Dimension mismatch rejected (`22000`).
  auto dim_err = vector_codec::ParseVectorText("[1, 2, 3]", 4);
  ASSERT_FALSE(dim_err.ok());
  EXPECT_EQ(dim_err.status().sql_state(), SqlState::DATA_EXCEPTION);

  // Malformed syntax rejected (`22P02`).
  EXPECT_EQ(vector_codec::ParseVectorText("1,2,3").status().sql_state(),
            SqlState::INVALID_TEXT_REPRESENTATION);
  EXPECT_EQ(vector_codec::ParseVectorText("[1,2").status().sql_state(),
            SqlState::INVALID_TEXT_REPRESENTATION);
  EXPECT_EQ(
      vector_codec::ParseVectorText("[1,2] trailing").status().sql_state(),
      SqlState::INVALID_TEXT_REPRESENTATION);

  // Dimension ceiling (`kMaxVectorDim = 16000`).
  std::vector<float> too_big(LogicalType::kMaxVectorDim + 1u, 1.0f);
  auto big_res = vector_codec::EncodeFloats(too_big);
  ASSERT_FALSE(big_res.ok());
  EXPECT_EQ(big_res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
}

TEST(VectorTypeTest, ValueCastsRowCodecAndKeyCodecOrdering) {
  // Parse & Cast TEXT <-> VECTOR <-> FLOAT8[].
  auto parsed = Value::ParseFromText(LogicalType::Vector(3), "[1, 2.5, -3]");
  ASSERT_TRUE(parsed.ok()) << parsed.status().message();
  const Value v = parsed.value();
  EXPECT_EQ(v.ToPgText(), "[1,2.5,-3]");

  // VECTOR(3) -> VECTOR(4) fails with DATA_EXCEPTION.
  auto bad_dim = v.CastTo(LogicalType::Vector(4));
  ASSERT_FALSE(bad_dim.ok());
  EXPECT_EQ(bad_dim.status().sql_state(), SqlState::DATA_EXCEPTION);

  // VECTOR(3) -> FLOAT8[] -> VECTOR(3).
  auto as_arr = v.CastTo(LogicalType::Array(LogicalType{TypeId::FLOAT8}));
  ASSERT_TRUE(as_arr.ok()) << as_arr.status().message();
  ASSERT_EQ(as_arr.value().GetArray().size(), 3u);
  EXPECT_DOUBLE_EQ(as_arr.value().GetArray()[1].GetFloat8(), 2.5);

  auto back_vec = as_arr.value().CastTo(LogicalType::Vector(3));
  ASSERT_TRUE(back_vec.ok()) << back_vec.status().message();
  EXPECT_EQ(back_vec.value().ToPgText(), "[1,2.5,-3]");

  // Array containing NULL rejected.
  Value null_arr = Value::MakeArray(
      LogicalType::Array(LogicalType{TypeId::INT4}),
      {Value::MakeInt4(1), Value::Null(LogicalType{TypeId::INT4})});
  EXPECT_FALSE(null_arr.CastTo(LogicalType::Vector(2)).ok());

  // RowCodec round-trip.
  const std::vector<LogicalType> schema = {LogicalType{TypeId::INT4},
                                           LogicalType::Vector(3)};
  const std::vector<Value> row_in = {Value::MakeInt4(7), v};
  const std::string encoded_row = RowCodec::EncodeLiveRow(1, row_in);
  const std::vector<uint32_t> proj = {0, 1};
  auto decoded_row = RowCodec::DecodeRow(encoded_row, schema, proj);
  ASSERT_TRUE(decoded_row.ok()) << decoded_row.status().message();
  EXPECT_EQ(decoded_row.value()[1].ToPgText(), "[1,2.5,-3]");

  // KeyCodec MemComparable ASC & DESC ordering.
  const std::vector<std::string> ordered_literals = {
      "[-10, 0]", "[-1.5, 2]", "[-1.5, 3]", "[0, -1]", "[0, 0]", "[2.5, 1]",
  };
  std::vector<std::string> asc_keys;
  std::vector<std::string> desc_keys;
  for (const std::string& lit : ordered_literals) {
    Value val = Value::ParseFromText(LogicalType::Vector(2), lit).value();
    std::string k_asc;
    KeyCodec::EncodeValueAsc(val, &k_asc);
    std::string k_desc;
    KeyCodec::EncodeValueDesc(val, &k_desc);

    std::string_view asc_cur(k_asc);
    auto dec_asc = KeyCodec::DecodeValueAsc(LogicalType::Vector(2), &asc_cur);
    ASSERT_TRUE(dec_asc.ok()) << dec_asc.status().message();
    EXPECT_EQ(CompareNonNullPgValues(dec_asc.value(), val), 0);

    std::string_view desc_cur(k_desc);
    auto dec_desc =
        KeyCodec::DecodeValueDesc(LogicalType::Vector(2), &desc_cur);
    ASSERT_TRUE(dec_desc.ok()) << dec_desc.status().message();
    EXPECT_EQ(CompareNonNullPgValues(dec_desc.value(), val), 0);

    asc_keys.push_back(std::move(k_asc));
    desc_keys.push_back(std::move(k_desc));
  }

  for (size_t i = 1; i < asc_keys.size(); ++i) {
    EXPECT_LT(asc_keys[i - 1], asc_keys[i]);
    EXPECT_GT(desc_keys[i - 1], desc_keys[i]);
  }
}

TEST(VectorTypeTest, SimdMatchesScalarAcrossAllDimensionsAndEdgeCases) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-5.0f, 5.0f);

  const std::vector<size_t> dims = {1,  3,  7,   15,  16,  31,
                                    32, 64, 127, 384, 768, 1536};
  for (size_t d : dims) {
    std::vector<float> a(d);
    std::vector<float> b(d);
    for (size_t i = 0; i < d; ++i) {
      a[i] = dist(rng);
      b[i] = dist(rng);
    }

    const double l2_simd = vector_ops::L2DistanceSq(a.data(), b.data(), d);
    const double l2_ref = vector_ops::L2DistanceSqScalar(a.data(), b.data(), d);
    EXPECT_NEAR(l2_simd, l2_ref, std::max(1e-3, std::abs(l2_ref) * 1e-5))
        << "dim=" << d;

    const double ip_simd = vector_ops::InnerProduct(a.data(), b.data(), d);
    const double ip_ref = vector_ops::InnerProductScalar(a.data(), b.data(), d);
    EXPECT_NEAR(ip_simd, ip_ref, std::max(1e-3, std::abs(ip_ref) * 1e-5))
        << "dim=" << d;

    const double cos_simd = vector_ops::CosineDistance(a.data(), b.data(), d);
    const double cos_ref =
        vector_ops::CosineDistanceScalar(a.data(), b.data(), d);
    EXPECT_NEAR(cos_simd, cos_ref, 1e-5) << "dim=" << d;

    // Verify unaligned byte-slice wrappers match raw float kernels.
    const std::string bytes_a = vector_codec::EncodeFloats(a).value();
    const std::string bytes_b = vector_codec::EncodeFloats(b).value();
    // Shift by 1 byte inside a padded buffer to force misaligned pointer path.
    const std::string padded_a = "x" + bytes_a;
    const std::string padded_b = "y" + bytes_b;
    const std::string_view unaligned_a(padded_a.data() + 1, bytes_a.size());
    const std::string_view unaligned_b(padded_b.data() + 1, bytes_b.size());

    EXPECT_NEAR(vector_ops::L2DistanceBytes(unaligned_a, unaligned_b).value(),
                std::sqrt(l2_ref), 1e-4)
        << "dim=" << d;
    EXPECT_NEAR(
        vector_ops::CosineDistanceBytes(unaligned_a, unaligned_b).value(),
        cos_ref, 1e-5)
        << "dim=" << d;
    EXPECT_NEAR(
        vector_ops::NegInnerProductBytes(unaligned_a, unaligned_b).value(),
        -ip_ref, std::max(1e-3, std::abs(ip_ref) * 1e-5))
        << "dim=" << d;
  }

  // Zero-norm vector in CosineDistance returns NaN (`pgvector` semantics).
  const std::vector<float> zero = {0.0f, 0.0f, 0.0f};
  const std::vector<float> unit = {1.0f, 0.0f, 0.0f};
  EXPECT_TRUE(
      std::isnan(vector_ops::CosineDistance(zero.data(), unit.data(), 3)));
  EXPECT_TRUE(
      std::isnan(vector_ops::CosineDistance(unit.data(), zero.data(), 3)));

  // NormalizeL2 returns false on zero vector and true (unit norm) on non-zero.
  std::vector<float> norm_out(3, 9.0f);
  EXPECT_FALSE(vector_ops::NormalizeL2(zero.data(), norm_out.data(), 3));
  EXPECT_FLOAT_EQ(norm_out[0], 0.0f);

  const std::vector<float> v34 = {3.0f, 4.0f, 0.0f};
  EXPECT_TRUE(vector_ops::NormalizeL2(v34.data(), norm_out.data(), 3));
  EXPECT_NEAR(vector_ops::VectorNorm(norm_out.data(), 3), 1.0, 1e-6);

  // Element-wise arithmetic + dimension mismatch.
  const std::string b1 = vector_codec::ParseVectorText("[1, 2, 3]").value();
  const std::string b2 = vector_codec::ParseVectorText("[4, 5, 6]").value();
  const std::string b_short = vector_codec::ParseVectorText("[1, 2]").value();
  EXPECT_EQ(vector_codec::FormatVectorText(
                vector_ops::VectorAddBytes(b1, b2).value()),
            "[5,7,9]");
  EXPECT_EQ(vector_codec::FormatVectorText(
                vector_ops::VectorSubBytes(b2, b1).value()),
            "[3,3,3]");
  EXPECT_EQ(vector_codec::FormatVectorText(
                vector_ops::VectorMulBytes(b1, b2).value()),
            "[4,10,18]");
  EXPECT_EQ(vector_ops::L2DistanceBytes(b1, b_short).status().sql_state(),
            SqlState::DATA_EXCEPTION);
}

TEST(VectorTypeTest, AtomicFileWriteReadAndOverwriteLeavesNoTempFiles) {
  namespace fs = std::filesystem;
  const fs::path dir =
      fs::temp_directory_path() / "rocksql_atomic_file_unit_test";
  std::error_code ec;
  fs::remove_all(dir, ec);

  const fs::path target = dir / "manifest.bin";
  ASSERT_TRUE(atomic_file::WriteFileAtomically(target, "v1-payload").ok());

  std::string content;
  ASSERT_TRUE(atomic_file::ReadEntireFile(target, &content).ok());
  EXPECT_EQ(content, "v1-payload");

  ASSERT_TRUE(atomic_file::WriteFileAtomically(target, "v2-updated").ok());
  ASSERT_TRUE(atomic_file::ReadEntireFile(target, &content).ok());
  EXPECT_EQ(content, "v2-updated");

  size_t file_count = 0;
  for (const auto& entry : fs::directory_iterator(dir)) {
    ++file_count;
    EXPECT_EQ(entry.path().filename(), "manifest.bin");
  }
  EXPECT_EQ(file_count, 1u);

  fs::remove_all(dir, ec);
}

}  // namespace
}  // namespace rocksql
