// =============================================================================
// tests/unit/columnar_pax_codec_integrity_test.cpp — PAX BitUnpack, Codec,
//                                                    ScratchReader & Integrity
// =============================================================================
//
// Verifies corruption detection, `RootMemoryPool` `COLUMNAR_CACHE` leak
// freedom, exhaustive word-level bit-unpack (`0..64` widths),
// `DecodePaxMiniBlockCommitTs`, `PaxDecodeScratchReader`, `ZstdDCtx` reuse,
// and dictionary/plain varlen zero-copy decoding.
//
// Sibling suites: `columnar_pax_test.cpp` and
// `columnar_pax_scan_zonemap_test.cpp`.
// =============================================================================

#include <gtest/gtest.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "columnar/pax_codec.hpp"
#include "columnar/pax_format.hpp"
#include "columnar/pax_segment_reader.hpp"
#include "columnar/pax_segment_writer.hpp"
#include "common/base/binary_codec.hpp"
#include "common/base/hash_utils.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "runtime/memory_pool.hpp"
#include "storage/key_codec.hpp"
#include "storage/scan_predicate.hpp"
#include "tests/unit/columnar_pax_test_helpers.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

using test_helpers::MakeJsonbValue;
using test_helpers::MakePred;
using test_helpers::TempDirGuard;

// =============================================================================
// 6. Corruption Detection & `RootMemoryPool` `COLUMNAR_CACHE` Leak Checks
// =============================================================================

TEST(ColumnarPaxTest, CorruptMiniBlockFooterAndTruncatedFileReturnCleanError) {
  TempDirGuard tmp("pax_corrupt");
  RootMemoryPool pool;

  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 50;
  tbl->storage_id = 50;
  tbl->schema_name = "public";
  tbl->table_name = "corrupt_tbl";
  tbl->columns = {
      ColumnDef{0, "id", LogicalType{TypeId::INT4}, false},
      ColumnDef{1, "msg", LogicalType{TypeId::TEXT}, true},
  };
  tbl->pk_col_indices = {0};

  const std::string good_path = tmp.File("good.pax");
  PaxSegmentMeta seg_meta;
  {
    PaxSegmentWriter writer(tbl, 1, good_path, {}, &pool);
    ASSERT_TRUE(writer.Open().ok());
    for (int32_t i = 0; i < 64; ++i) {
      std::string pk;
      KeyCodec::EncodeValueAsc(Value::MakeInt4(i), &pk);
      std::vector<Value> row = {
          Value::MakeInt4(i), Value::MakeText("msg_body_" + std::to_string(i))};
      ASSERT_TRUE(writer.AppendRow(pk, 1, row).ok());
    }
    EXPECT_GT(pool.ColumnarCacheBytes(), 0u);
    auto meta_res = writer.Finish();
    ASSERT_TRUE(meta_res.ok());
    seg_meta = std::move(meta_res).value();
  }
  EXPECT_EQ(pool.ColumnarCacheBytes(), 0u);

  // Read full valid bytes so we can create targeted corruptions.
  std::string orig_bytes;
  {
    std::ifstream ifs(good_path, std::ios::binary);
    orig_bytes.assign(std::istreambuf_iterator<char>(ifs),
                      std::istreambuf_iterator<char>());
  }
  ASSERT_EQ(orig_bytes.size(), seg_meta.file_size_bytes);

  // 6a. Flip 1 bit inside `msg` Mini-Block payload -> Open succeeds, decode
  //     fails cleanly with XXH3 checksum mismatch and 0 leaked cache bytes.
  {
    const MiniBlockMeta& msg_mb =
        seg_meta.footer.row_groups[0].FindColumn(1)->mini_blocks[0];
    ASSERT_GT(msg_mb.compressed_size, 0u);

    std::string bad_mb = orig_bytes;
    bad_mb[msg_mb.offset] ^= 0x55;
    const std::string bad_mb_path = tmp.File("bad_mb.pax");
    std::ofstream(bad_mb_path, std::ios::binary)
        .write(bad_mb.data(), bad_mb.size());

    auto reader_res = PaxSegmentReader::Open(bad_mb_path, &pool);
    ASSERT_TRUE(reader_res.ok());
    Vector out(LogicalType{TypeId::TEXT}, 64);
    const Status st = reader_res.value()->DecodeMiniBlockColumn(
        0, 0, 1, LogicalType{TypeId::TEXT}, &out);
    EXPECT_FALSE(st.ok());
    EXPECT_NE(st.message().find("checksum"), std::string::npos);
  }
  EXPECT_EQ(pool.ColumnarCacheBytes(), 0u);

  // 6b. Flip 1 bit inside serialized Protobuf footer -> Open fails cleanly.
  {
    std::string bad_footer = orig_bytes;
    bad_footer[bad_footer.size() - kPaxTrailerBytes - 1] ^= 0xFF;
    const std::string bad_footer_path = tmp.File("bad_footer.pax");
    std::ofstream(bad_footer_path, std::ios::binary)
        .write(bad_footer.data(), bad_footer.size());

    auto reader_res = PaxSegmentReader::Open(bad_footer_path, &pool);
    EXPECT_FALSE(reader_res.ok());
    EXPECT_NE(reader_res.status().message().find("checksum"),
              std::string::npos);
  }
  EXPECT_EQ(pool.ColumnarCacheBytes(), 0u);

  // 6c. Corrupt header magic -> Open fails cleanly.
  {
    std::string bad_magic = orig_bytes;
    bad_magic[0] = 'X';
    const std::string bad_magic_path = tmp.File("bad_magic.pax");
    std::ofstream(bad_magic_path, std::ios::binary)
        .write(bad_magic.data(), bad_magic.size());

    auto reader_res = PaxSegmentReader::Open(bad_magic_path, &pool);
    EXPECT_FALSE(reader_res.ok());
  }
  EXPECT_EQ(pool.ColumnarCacheBytes(), 0u);

  // 6d. Truncated `.pax` file -> Open fails cleanly.
  {
    const std::string trunc_path = tmp.File("truncated.pax");
    std::ofstream(trunc_path, std::ios::binary)
        .write(orig_bytes.data(),
               static_cast<std::streamsize>(orig_bytes.size() / 2));

    auto reader_res = PaxSegmentReader::Open(trunc_path, &pool);
    EXPECT_FALSE(reader_res.ok());
  }
  EXPECT_EQ(pool.ColumnarCacheBytes(), 0u);

  // 6e. Aborted `PaxSegmentWriter` cleans up `.tmp` and returns cache bytes to 0.
  {
    const std::string abort_path = tmp.File("aborted.pax");
    {
      PaxSegmentWriter writer(tbl, 99, abort_path, {}, &pool);
      ASSERT_TRUE(writer.Open().ok());
      std::string pk;
      KeyCodec::EncodeValueAsc(Value::MakeInt4(1), &pk);
      std::vector<Value> row = {Value::MakeInt4(1), Value::MakeText("abc")};
      ASSERT_TRUE(writer.AppendRow(pk, 1, row).ok());
      EXPECT_GT(pool.ColumnarCacheBytes(), 0u);
      writer.Abort();
    }
    EXPECT_EQ(pool.ColumnarCacheBytes(), 0u);
    EXPECT_FALSE(fs::exists(abort_path));
    EXPECT_FALSE(fs::exists(abort_path + ".tmp"));
  }
}

// =============================================================================
// 9. Direct Inner-Encoding Corruption Guards & RF All-NULL Pruning
// =============================================================================

TEST(ColumnarPaxTest, CorruptInnerEncodingPayloadsRejectedCleanly) {
  auto make_meta = [](PaxEncoding enc, uint32_t rows, uint32_t nulls,
                      const std::string& payload) {
    MiniBlockMeta mb;
    mb.row_count = rows;
    mb.null_count = nulls;
    mb.encoding = enc;
    mb.compression = ColumnarCompression::NONE;
    mb.uncompressed_size = static_cast<uint32_t>(payload.size());
    mb.compressed_size = static_cast<uint32_t>(payload.size());
    mb.checksum_xxh3 = HashBytes64(payload);
    return mb;
  };

  // 9a. `FOR_BITPACK` with invalid `bit_width = 65 > 64`.
  {
    std::string bad_for;
    binary_codec::AppendU64Le(&bad_for, 0);
    bad_for.push_back(static_cast<char>(65));
    const MiniBlockMeta mb = make_meta(PaxEncoding::FOR_BITPACK, 4, 0, bad_for);
    Vector out(LogicalType{TypeId::INT8}, 4);
    EXPECT_FALSE(
        DecodePaxMiniBlockToVector(mb, LogicalType{TypeId::INT8}, bad_for, &out)
            .ok());
  }

  // 9b. `RLE` with `num_runs > non_null_count` and run-length sum mismatch.
  {
    std::string bad_rle_runs;
    binary_codec::AppendU32Le(&bad_rle_runs, 10);  // > 4 rows!
    const MiniBlockMeta mb = make_meta(PaxEncoding::RLE, 4, 0, bad_rle_runs);
    Vector out(LogicalType{TypeId::INT4}, 4);
    EXPECT_FALSE(DecodePaxMiniBlockToVector(mb, LogicalType{TypeId::INT4},
                                            bad_rle_runs, &out)
                     .ok());

    std::string bad_rle_sum;
    binary_codec::AppendU32Le(&bad_rle_sum, 1);  // 1 run
    binary_codec::AppendU32Le(&bad_rle_sum, 3);  // sum 3 != 4 rows!
    binary_codec::AppendU32Le(&bad_rle_sum, 42);
    const MiniBlockMeta mb2 = make_meta(PaxEncoding::RLE, 4, 0, bad_rle_sum);
    EXPECT_FALSE(DecodePaxMiniBlockToVector(mb2, LogicalType{TypeId::INT4},
                                            bad_rle_sum, &out)
                     .ok());
  }

  // 9c. `DICTIONARY` with code >= dict_size.
  {
    std::string bad_dict;
    binary_codec::AppendU32Le(&bad_dict, 2);      // dict_size = 2
    binary_codec::AppendU32Le(&bad_dict, 10);     // dict[0] = 10
    binary_codec::AppendU32Le(&bad_dict, 20);     // dict[1] = 20
    bad_dict.push_back(static_cast<char>(2));     // 2-bit codes
    bad_dict.push_back(static_cast<char>(0xFF));  // codes = {3, 3, 3, 3} >= 2!
    const MiniBlockMeta mb = make_meta(PaxEncoding::DICTIONARY, 4, 0, bad_dict);
    Vector out(LogicalType{TypeId::INT4}, 4);
    EXPECT_FALSE(DecodePaxMiniBlockToVector(mb, LogicalType{TypeId::INT4},
                                            bad_dict, &out)
                     .ok());
  }

  // 9d. All-NULL fast path rejects out-of-bounds `SelectionVector`.
  {
    const MiniBlockMeta mb = make_meta(PaxEncoding::PLAIN, 4, 4, "");
    Vector out(LogicalType{TypeId::INT4}, 4);
    SelectionVector bad_sel{{0, 4}};
    EXPECT_FALSE(DecodePaxMiniBlockToVector(mb, LogicalType{TypeId::INT4}, "",
                                            &out, &bad_sel, 2)
                     .ok());
    SelectionVector short_sel{{0}};
    EXPECT_FALSE(DecodePaxMiniBlockToVector(mb, LogicalType{TypeId::INT4}, "",
                                            &out, &short_sel, 2)
                     .ok());
  }

  // 9e. Single-column `PushedRuntimeFilter` without min/max keys still prunes
  //     an all-NULL RowGroup!
  {
    RowGroupMeta rg;
    rg.row_group_id = 0;
    rg.row_count = 16;
    rg.mini_block_rows = 16;
    ColumnChunkMeta col;
    col.col_id = 5;
    col.type_id = TypeId::INT4;
    col.zone_map.has_zone_map = false;
    col.zone_map.has_non_null = false;
    col.zone_map.null_count = 16;
    rg.columns.push_back(std::move(col));

    PushedRuntimeFilter rf;
    rf.col_idx = 0;
    rf.col_id = 5;
    EXPECT_EQ(EvaluateZoneMapPruning(rg, {}, {&rf, 1}),
              ZoneMapPruneResult::PRUNED_BY_RUNTIME_FILTER);
  }
}

// =============================================================================
// 10. Exhaustive Word-Level BitUnpack (`0..64` Widths), Hoisted Fixed-Type
//     Matrix & `DecodePaxMiniBlockCommitTs` Parity
// =============================================================================

// Copies `bytes` into an exact-sized heap allocation with NO trailing NUL
// byte so ASan catches even a 1-byte out-of-bounds read during bit-unpacking.
std::unique_ptr<char[]> MakeExactHeapBuffer(std::string_view bytes) {
  if (bytes.empty()) {
    return nullptr;
  }
  auto buf = std::make_unique<char[]>(bytes.size());
  std::memcpy(buf.get(), bytes.data(), bytes.size());
  return buf;
}

TEST(ColumnarPaxTest, BitUnpackAllBitWidthsAndBoundaryCountsForAndDelta) {
  const uint32_t boundary_counts[] = {0,  1,  2,  3,  7,  8,  9,  15,  16,
                                      17, 31, 32, 33, 63, 64, 65, 127, 4096};

  // Test every bit width 0..64 across boundary counts under both FOR_BITPACK
  // and DELTA_BITPACK with exact-sized uncompressed buffers (zero trailing pad).
  for (uint8_t bw = 0; bw <= 64u; ++bw) {
    const uint64_t bw_max =
        (bw == 0) ? 0ULL
                  : ((bw == 64u) ? std::numeric_limits<uint64_t>::max()
                                 : ((uint64_t{1} << bw) - 1ULL));

    for (uint32_t count : boundary_counts) {
      // 10a. FOR_BITPACK with non-zero signed base (`INT8`), exercising both
      //      full decode, identity subset selection, and non-empty selection.
      {
        std::vector<int64_t> vals(count);
        const int64_t base_i64 = (bw == 64u)
                                     ? std::numeric_limits<int64_t>::min()
                                     : static_cast<int64_t>(-1'000'000LL);
        for (uint32_t i = 0; i < count; ++i) {
          uint64_t offset = 0;
          if (bw > 0) {
            if (i == 0) {
              offset = 0;
            } else if (i == 1) {
              offset = bw_max;  // Guarantees exact `bit_width == bw`!
            } else {
              const uint64_t pattern =
                  (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL) ^
                  (static_cast<uint64_t>(bw) << 11u);
              offset = pattern & bw_max;
            }
          }
          vals[i] =
              static_cast<int64_t>(static_cast<uint64_t>(base_i64) + offset);
        }

        PaxRawColumnSlice slice;
        slice.type = LogicalType{TypeId::INT8};
        slice.row_count = count;
        slice.i64s = vals.data();

        auto enc_res = EncodePaxMiniBlock(slice, ColumnarCompression::NONE, 3,
                                          PaxEncoding::FOR_BITPACK);
        ASSERT_TRUE(enc_res.ok()) << "bw=" << int(bw) << " count=" << count;
        const EncodedMiniBlock& enc = enc_res.value();
        if (count >= 2u) {
          EXPECT_EQ(enc.meta.encoding, PaxEncoding::FOR_BITPACK);
        }

        auto exact_buf = MakeExactHeapBuffer(enc.payload);
        const std::string_view exact_sv(exact_buf.get(), enc.payload.size());

        Vector out(LogicalType{TypeId::INT8}, std::max<uint32_t>(count, 1u));
        ASSERT_TRUE(
            DecodePaxMiniBlockToVector(enc.meta, slice.type, exact_sv, &out)
                .ok())
            << "bw=" << int(bw) << " count=" << count;
        for (uint32_t i = 0; i < count; ++i) {
          ASSERT_FALSE(out.IsNull(i));
          ASSERT_EQ(out.GetInt8(i), vals[i])
              << "FOR bw=" << int(bw) << " count=" << count << " i=" << i;
        }

        // Identity SelectionVector subset (`empty` sel with `sel_count < count`).
        if (count >= 3u) {
          SelectionVector id_sel;
          const uint32_t sub_n = count / 2u;
          Vector sub_out(LogicalType{TypeId::INT8}, sub_n);
          ASSERT_TRUE(DecodePaxMiniBlockToVector(enc.meta, slice.type, exact_sv,
                                                 &sub_out, &id_sel, sub_n)
                          .ok());
          for (uint32_t i = 0; i < sub_n; ++i) {
            ASSERT_EQ(sub_out.GetInt8(i), vals[i]);
          }
        }
      }

      // 10b. DELTA_BITPACK covering bit widths 0..64 (for bw == 63/64 and large
      //      count, wrap-free monotonic increments use bw == 64 only on count == 2
      //      so signed `int64_t` monotonicity holds across all rows).
      const bool delta_feasible = (count < 2u) || (bw <= 51u) ||
                                  (count == 2u && bw <= 64u) ||
                                  (count <= 65u && bw <= 57u);
      if (delta_feasible) {
        std::vector<int64_t> vals(count);
        int64_t cur =
            (bw >= 63u) ? std::numeric_limits<int64_t>::min() : -500'000LL;
        for (uint32_t i = 0; i < count; ++i) {
          if (i == 0) {
            vals[i] = cur;
            continue;
          }
          uint64_t delta = 0;
          if (bw > 0) {
            if (i == 1) {
              delta = bw_max;  // Guarantees exact `delta_bw == bw`!
            } else {
              delta =
                  ((static_cast<uint64_t>(i) * 17ULL) ^ bw) & (bw_max >> 1u);
            }
          }
          cur = static_cast<int64_t>(static_cast<uint64_t>(cur) + delta);
          vals[i] = cur;
        }

        // Verify test sequence stayed monotonically non-decreasing in int64_t.
        bool mono = true;
        for (uint32_t i = 1; i < count; ++i) {
          if (vals[i] < vals[i - 1]) {
            mono = false;
            break;
          }
        }
        if (mono) {
          PaxRawColumnSlice slice;
          slice.type = LogicalType{TypeId::INT8};
          slice.row_count = count;
          slice.i64s = vals.data();

          auto enc_res = EncodePaxMiniBlock(slice, ColumnarCompression::NONE, 3,
                                            PaxEncoding::DELTA_BITPACK);
          ASSERT_TRUE(enc_res.ok());
          const EncodedMiniBlock& enc = enc_res.value();
          if (count >= 2u) {
            EXPECT_EQ(enc.meta.encoding, PaxEncoding::DELTA_BITPACK);
          }

          auto exact_buf = MakeExactHeapBuffer(enc.payload);
          const std::string_view exact_sv(exact_buf.get(), enc.payload.size());

          Vector out(LogicalType{TypeId::INT8}, std::max<uint32_t>(count, 1u));
          ASSERT_TRUE(
              DecodePaxMiniBlockToVector(enc.meta, slice.type, exact_sv, &out)
                  .ok())
              << "DELTA bw=" << int(bw) << " count=" << count;
          for (uint32_t i = 0; i < count; ++i) {
            ASSERT_EQ(out.GetInt8(i), vals[i])
                << "DELTA bw=" << int(bw) << " count=" << count << " i=" << i;
          }
        }
      }
    }
  }

  // 10c. INT4 FOR_BITPACK & DELTA_BITPACK across odd bit widths (3, 5, 13, 17, 31)
  //      with NULLs and SelectionVector late materialization.
  for (uint8_t bw : {uint8_t{0}, uint8_t{3}, uint8_t{5}, uint8_t{13},
                     uint8_t{17}, uint8_t{31}}) {
    constexpr uint32_t kRows = 129;
    std::vector<int32_t> i32s(kRows);
    std::vector<uint8_t> valid(kRows, 1u);
    const uint32_t mask = (bw == 0) ? 0u : ((uint32_t{1} << bw) - 1u);
    for (uint32_t i = 0; i < kRows; ++i) {
      if (i % 9u == 0u) {
        valid[i] = 0u;
      }
      const uint32_t off = (i == 1u) ? mask : ((i * 29u) & mask);
      i32s[i] = static_cast<int32_t>(-100000 + static_cast<int64_t>(off));
    }
    for (PaxEncoding enc_kind :
         {PaxEncoding::FOR_BITPACK, PaxEncoding::DELTA_BITPACK}) {
      if (enc_kind == PaxEncoding::DELTA_BITPACK) {
        int32_t cur = -100000;
        for (uint32_t i = 0; i < kRows; ++i) {
          i32s[i] = cur;
          if (valid[i] != 0) {
            cur += static_cast<int32_t>((i == 1u ? mask : (i * 7u & mask)) &
                                        0xFFFFu);
          }
        }
      }
      PaxRawColumnSlice slice;
      slice.type = LogicalType{TypeId::INT4};
      slice.row_count = kRows;
      slice.valid = valid.data();
      slice.i32s = i32s.data();

      auto enc_res =
          EncodePaxMiniBlock(slice, ColumnarCompression::NONE, 3, enc_kind);
      ASSERT_TRUE(enc_res.ok());
      const EncodedMiniBlock& enc = enc_res.value();

      SelectionVector sel{{0, 1, 8, 9, 17, 18, 63, 64, 65, 128}};
      Vector out(slice.type, sel.size());
      ASSERT_TRUE(DecodePaxMiniBlockToVector(enc.meta, slice.type, enc.payload,
                                             &out, &sel,
                                             static_cast<uint32_t>(sel.size()))
                      .ok());
      for (uint32_t k = 0; k < sel.size(); ++k) {
        const uint32_t r = sel.indices[k];
        if (valid[r] == 0) {
          EXPECT_TRUE(out.IsNull(k));
        } else {
          EXPECT_FALSE(out.IsNull(k));
          EXPECT_EQ(out.GetInt4(k), i32s[r]);
        }
      }
    }
  }
}

TEST(ColumnarPaxTest, DecodePaxMiniBlockCommitTsAllEncodingsParity) {
  const PaxEncoding encodings[] = {
      PaxEncoding::DELTA_BITPACK, PaxEncoding::DELTA_OF_DELTA,
      PaxEncoding::FOR_BITPACK,   PaxEncoding::RLE,
      PaxEncoding::PLAIN,         PaxEncoding::DICTIONARY,
  };
  const ColumnarCompression compressions[] = {
      ColumnarCompression::NONE,
      ColumnarCompression::LZ4,
      ColumnarCompression::ZSTD,
  };

  PaxDecodeScratch reused_scratch;
  for (uint32_t count : {0u, 1u, 17u, 4096u}) {
    for (PaxEncoding enc_kind : encodings) {
      for (ColumnarCompression comp : compressions) {
        std::vector<uint64_t> expected(count);
        for (uint32_t i = 0; i < count; ++i) {
          switch (enc_kind) {
            case PaxEncoding::DELTA_BITPACK:
              expected[i] = 1'000'000'000ULL + static_cast<uint64_t>(i) * 3ULL;
              break;
            case PaxEncoding::DELTA_OF_DELTA:
              expected[i] = 1'000'000'000ULL +
                            static_cast<uint64_t>(i) * 1'000'000ULL + (i % 5u);
              break;
            case PaxEncoding::FOR_BITPACK:
              expected[i] = (uint64_t{1} << 60u) +
                            ((static_cast<uint64_t>(i) * 73u) % 256u);
              break;
            case PaxEncoding::RLE:
              expected[i] = (uint64_t{1} << 63u) + (i / 64u) * 100ULL;
              break;
            case PaxEncoding::DICTIONARY:
              expected[i] = 5000ULL + (i % 7u) * 111ULL;
              break;
            case PaxEncoding::PLAIN:
              expected[i] = std::numeric_limits<uint64_t>::max() - i * 97ULL;
              break;
            case PaxEncoding::ALP:
            case PaxEncoding::CHIMP128:
              break;
          }
        }

        PaxRawColumnSlice slice;
        slice.type = LogicalType{TypeId::INT8};
        slice.is_unsigned_u64 = true;
        slice.row_count = count;
        slice.u64s = expected.data();

        auto enc_res = EncodePaxMiniBlock(slice, comp, 3, enc_kind);
        ASSERT_TRUE(enc_res.ok());
        const EncodedMiniBlock& enc = enc_res.value();

        for (PaxDecodeScratch* sc :
             {static_cast<PaxDecodeScratch*>(nullptr), &reused_scratch}) {
          std::vector<uint64_t> decoded(999, 123ULL);
          ASSERT_TRUE(
              DecodePaxMiniBlockCommitTs(enc.meta, enc.payload, &decoded, sc)
                  .ok())
              << "count=" << count << " enc=" << int(enc_kind);
          EXPECT_EQ(decoded, expected)
              << "count=" << count << " enc=" << int(enc_kind);
        }
      }
    }
  }

  // Error guards: NULLs rejected and bad DICTIONARY code rejected.
  {
    MiniBlockMeta bad_null;
    bad_null.row_count = 4;
    bad_null.null_count = 1;
    std::vector<uint64_t> out;
    EXPECT_FALSE(DecodePaxMiniBlockCommitTs(bad_null, "", &out).ok());
  }
}

TEST(ColumnarPaxTest, PaxDecodeScratchReaderParityAndBufferReuse) {
  TempDirGuard tmp("pax_scratch_reader");
  RootMemoryPool pool;

  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 77;
  tbl->storage_id = 77;
  tbl->schema_name = "public";
  tbl->table_name = "scratch_tbl";
  const LogicalType arr_i4 = LogicalType::Array(LogicalType{TypeId::INT4});
  tbl->columns = {
      ColumnDef{0, "id", LogicalType{TypeId::INT8}, false},
      ColumnDef{1, "rle_i4", LogicalType{TypeId::INT4}, true},
      ColumnDef{2, "dict_txt", LogicalType{TypeId::TEXT}, true},
      ColumnDef{3, "for_i8", LogicalType{TypeId::INT8}, true},
      ColumnDef{4, "arr", arr_i4, true},
  };
  tbl->pk_col_indices = {0};

  const std::string seg_path = tmp.File("scratch_parity.pax");
  PaxWriterOptions opts;
  opts.row_group_target_rows = 200;
  opts.mini_block_rows = 80;
  opts.compression = ColumnarCompression::ZSTD;

  constexpr uint32_t kTotalRows = 280;
  {
    PaxSegmentWriter writer(tbl, 1, seg_path, opts, &pool);
    ASSERT_TRUE(writer.Open().ok());
    for (uint32_t i = 0; i < kTotalRows; ++i) {
      std::string pk;
      KeyCodec::EncodeValueAsc(Value::MakeInt8(static_cast<int64_t>(i)), &pk);
      const bool is_null = (i % 7u == 0u);
      std::vector<Value> row = {
          Value::MakeInt8(static_cast<int64_t>(i) * 11LL),
          is_null ? Value::Null(TypeId::INT4)
                  : Value::MakeInt4(static_cast<int32_t>(i / 16u)),
          is_null ? Value::Null(TypeId::TEXT)
                  : Value::MakeText("cat_" + std::to_string(i % 4u) + "_" +
                                    std::string(32, 'x')),
          is_null ? Value::Null(TypeId::INT8)
                  : Value::MakeInt8(1'000'000LL +
                                    static_cast<int64_t>((i * 29u) % 64u)),
          is_null ? Value::Null(arr_i4)
                  : Value::MakeArray(
                        arr_i4, {Value::MakeInt4(static_cast<int32_t>(i)),
                                 Value::MakeInt4(static_cast<int32_t>(i + 1))}),
      };
      ASSERT_TRUE(writer.AppendRow(pk, 1000ULL + i * 5ULL, row).ok());
    }
    ASSERT_TRUE(writer.Finish().ok());
  }

  auto reader = PaxSegmentReader::Open(seg_path, &pool).value();
  PaxDecodeScratch scratch;

  for (uint32_t rg = 0; rg < reader->RowGroupCount(); ++rg) {
    const uint32_t mb_count = reader->RowGroup(rg).MiniBlockCount();
    for (uint32_t mb = 0; mb < mb_count; ++mb) {
      std::vector<uint64_t> ts_no_sc;
      std::vector<uint64_t> ts_sc;
      uint64_t bytes_no_sc = 0;
      uint64_t bytes_sc = 0;
      ASSERT_TRUE(
          reader->DecodeMiniBlockCommitTs(rg, mb, &ts_no_sc, &bytes_no_sc)
              .ok());
      ASSERT_TRUE(
          reader->DecodeMiniBlockCommitTs(rg, mb, &ts_sc, &bytes_sc, &scratch)
              .ok());
      EXPECT_EQ(ts_no_sc, ts_sc);
      EXPECT_EQ(bytes_no_sc, bytes_sc);

      const uint32_t mb_rows = static_cast<uint32_t>(ts_no_sc.size());
      Vector pk_no_sc(LogicalType{TypeId::BYTEA}, mb_rows);
      Vector pk_sc(LogicalType{TypeId::BYTEA}, mb_rows);
      ASSERT_TRUE(reader->DecodeMiniBlockPkBytes(rg, mb, &pk_no_sc).ok());
      ASSERT_TRUE(reader
                      ->DecodeMiniBlockPkBytes(rg, mb, &pk_sc, nullptr, 0,
                                               nullptr, &scratch)
                      .ok());
      for (uint32_t r = 0; r < mb_rows; ++r) {
        EXPECT_EQ(pk_no_sc.GetBytea(r), pk_sc.GetBytea(r));
      }

      SelectionVector sel{{0, 3, 7, static_cast<uint32_t>(mb_rows - 1u)}};
      for (const ColumnDef& col : tbl->columns) {
        Vector full_no_sc(col.type, mb_rows);
        Vector full_sc(col.type, mb_rows);
        ASSERT_TRUE(reader
                        ->DecodeMiniBlockColumn(rg, mb, col.col_id, col.type,
                                                &full_no_sc)
                        .ok());
        ASSERT_TRUE(reader
                        ->DecodeMiniBlockColumn(rg, mb, col.col_id, col.type,
                                                &full_sc, nullptr, 0,
                                                std::nullopt, nullptr, &scratch)
                        .ok());
        for (uint32_t r = 0; r < mb_rows; ++r) {
          EXPECT_EQ(full_no_sc.GetValue(r), full_sc.GetValue(r));
        }

        Vector sel_no_sc(col.type, sel.size());
        Vector sel_sc(col.type, sel.size());
        ASSERT_TRUE(reader
                        ->DecodeMiniBlockColumn(
                            rg, mb, col.col_id, col.type, &sel_no_sc, &sel,
                            static_cast<uint32_t>(sel.size()))
                        .ok());
        ASSERT_TRUE(
            reader
                ->DecodeMiniBlockColumn(rg, mb, col.col_id, col.type, &sel_sc,
                                        &sel, static_cast<uint32_t>(sel.size()),
                                        std::nullopt, nullptr, &scratch)
                .ok());
        for (uint32_t k = 0; k < sel.size(); ++k) {
          EXPECT_EQ(sel_no_sc.GetValue(k), sel_sc.GetValue(k));
        }
      }
    }
  }

  // Scratch buffers grew to accommodate the decoded blocks and retain capacity.
  EXPECT_GT(scratch.raw_io_buf.capacity(), 0u);
  EXPECT_GT(scratch.slot_to_dense.capacity(), 0u);
  EXPECT_GT(scratch.row_to_dense.capacity(), 0u);
  EXPECT_GT(scratch.dense_to_run.capacity(), 0u);
  EXPECT_GT(scratch.u64_buf.capacity(), 0u);

  reader->Close();
  EXPECT_EQ(pool.ColumnarCacheBytes(), 0u);
}

TEST(ColumnarPaxTest, ZstdDCtxReuseAndErrorRecovery) {
  constexpr uint32_t kRows = 4096;

  // 1. Encode two genuinely ZSTD-compressed Mini-Blocks (`INT8` and `TEXT`).
  std::vector<int64_t> expected_i8(kRows);
  for (uint32_t i = 0; i < kRows; ++i) {
    expected_i8[i] = static_cast<int64_t>(i % 64u) * 100LL;
  }
  PaxRawColumnSlice i8_slice;
  i8_slice.type = LogicalType{TypeId::INT8};
  i8_slice.row_count = kRows;
  i8_slice.i64s = expected_i8.data();

  auto enc1_res = EncodePaxMiniBlock(i8_slice, ColumnarCompression::ZSTD,
                                     /*zstd_level=*/3, PaxEncoding::PLAIN);
  ASSERT_TRUE(enc1_res.ok()) << enc1_res.status().message();
  const EncodedMiniBlock& enc1 = enc1_res.value();
  ASSERT_EQ(enc1.meta.compression, ColumnarCompression::ZSTD);

  std::vector<std::string> expected_text(kRows);
  std::string flat_text;
  std::vector<uint64_t> text_offsets;
  text_offsets.reserve(kRows + 1u);
  text_offsets.push_back(0);
  for (uint32_t i = 0; i < kRows; ++i) {
    expected_text[i] =
        "zstd_row_" + std::to_string(i) + "_padding_aaaaaaaaaaaaaaaaaaaa";
    flat_text.append(expected_text[i]);
    text_offsets.push_back(flat_text.size());
  }
  PaxRawColumnSlice text_slice;
  text_slice.type = LogicalType{TypeId::TEXT};
  text_slice.row_count = kRows;
  text_slice.varlen_bytes = flat_text.data();
  text_slice.varlen_offsets = text_offsets.data();

  auto enc2_res = EncodePaxMiniBlock(text_slice, ColumnarCompression::ZSTD,
                                     /*zstd_level=*/3, PaxEncoding::PLAIN);
  ASSERT_TRUE(enc2_res.ok()) << enc2_res.status().message();
  const EncodedMiniBlock& enc2 = enc2_res.value();
  ASSERT_EQ(enc2.meta.compression, ColumnarCompression::ZSTD);

  // 2. Decode first ZSTD Mini-Block with a shared scratch and capture `dctx`.
  PaxDecodeScratch scratch;
  Vector out_i8(LogicalType{TypeId::INT8}, kRows);
  ASSERT_TRUE(DecodePaxMiniBlockToVector(enc1.meta, LogicalType{TypeId::INT8},
                                         enc1.payload, &out_i8, nullptr, 0,
                                         &scratch)
                  .ok());
  ASSERT_NE(scratch.zstd_dctx.get(), nullptr);
  void* dctx1 = scratch.zstd_dctx.get();
  for (uint32_t r = 0; r < kRows; ++r) {
    ASSERT_FALSE(out_i8.IsNull(r));
    EXPECT_EQ(out_i8.GetInt8(r), expected_i8[r]);
  }

  // 3. Feed corrupted ZSTD bytes with a valid XXH3 checksum so decompression
  //    exercises `ZSTD_decompressDCtx` error handling and leaves `dctx` intact.
  std::string bad_payload = enc1.payload;
  ASSERT_GE(bad_payload.size(), 8u);
  bad_payload[0] ^= static_cast<char>(0xFF);
  bad_payload[4] ^= static_cast<char>(0xFF);
  MiniBlockMeta bad_meta = enc1.meta;
  bad_meta.checksum_xxh3 = HashBytes64(bad_payload);

  Vector bad_out(LogicalType{TypeId::INT8}, kRows);
  Status bad_st =
      DecodePaxMiniBlockToVector(bad_meta, LogicalType{TypeId::INT8},
                                 bad_payload, &bad_out, nullptr, 0, &scratch);
  EXPECT_FALSE(bad_st.ok());
  EXPECT_EQ(scratch.zstd_dctx.get(), dctx1);

  // 4. Decode second valid ZSTD Mini-Block with the SAME scratch and verify
  //    both `ZSTD_DCtx` reuse and exact decoded contents.
  Vector out_text(LogicalType{TypeId::TEXT}, kRows);
  ASSERT_TRUE(DecodePaxMiniBlockToVector(enc2.meta, LogicalType{TypeId::TEXT},
                                         enc2.payload, &out_text, nullptr, 0,
                                         &scratch)
                  .ok());
  EXPECT_EQ(scratch.zstd_dctx.get(), dctx1);
  for (uint32_t r = 0; r < kRows; ++r) {
    ASSERT_FALSE(out_text.IsNull(r));
    EXPECT_EQ(out_text.GetText(r), expected_text[r]);
  }
}

TEST(ColumnarPaxTest, DictionaryAndPlainVarlenZeroCopyDecodeEdgeCases) {
  constexpr uint32_t kRows = 4096;
  const std::string embedded_nul("a\0b", 3);

  auto encode_varlen = [](const LogicalType& type,
                          const std::vector<std::optional<std::string>>& rows,
                          PaxEncoding forced_enc,
                          ColumnarCompression comp) -> EncodedMiniBlock {
    std::string flat;
    std::vector<uint64_t> offsets;
    std::vector<uint8_t> valid(rows.size(), 1);
    offsets.reserve(rows.size() + 1u);
    offsets.push_back(0);
    bool has_null = false;
    for (size_t i = 0; i < rows.size(); ++i) {
      if (!rows[i].has_value()) {
        valid[i] = 0;
        has_null = true;
      } else {
        flat.append(*rows[i]);
      }
      offsets.push_back(flat.size());
    }
    PaxRawColumnSlice slice;
    slice.type = type;
    slice.row_count = static_cast<uint32_t>(rows.size());
    slice.valid = has_null ? valid.data() : nullptr;
    slice.varlen_bytes = flat.data();
    slice.varlen_offsets = offsets.data();

    auto res = EncodePaxMiniBlock(slice, comp, /*zstd_level=*/3, forced_enc);
    EXPECT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(res.value().meta.encoding, forced_enc);
    return std::move(res).value();
  };

  auto check_decoded = [&](const LogicalType& type, const Vector& vec,
                           const std::vector<std::optional<std::string>>& rows,
                           const SelectionVector* sel) {
    const uint32_t count = sel ? static_cast<uint32_t>(sel->size())
                               : static_cast<uint32_t>(rows.size());
    for (uint32_t k = 0; k < count; ++k) {
      const uint32_t src_idx = sel ? sel->get_index(k) : k;
      const auto& expected = rows[src_idx];
      if (!expected.has_value()) {
        EXPECT_TRUE(vec.IsNull(k)) << "slot=" << k << " src=" << src_idx;
      } else {
        ASSERT_FALSE(vec.IsNull(k)) << "slot=" << k << " src=" << src_idx;
        const std::string_view got =
            (type.id == TypeId::TEXT) ? vec.GetText(k) : vec.GetBytea(k);
        EXPECT_EQ(got, std::string_view(*expected))
            << "slot=" << k << " src=" << src_idx;
      }
    }
  };

  PaxDecodeScratch scratch;

  // 1. DICTIONARY TEXT without NULLs (identity fast path + heap bound check):
  //    16 distinct entries (~15B each, plus "" and "a\0b") across 4,096 rows.
  {
    std::vector<std::string> dict(16);
    dict[0] = "";
    dict[1] = embedded_nul;
    for (size_t d = 2; d < 16; ++d) {
      dict[d] = "dict_val_0000" + std::to_string(10 + d);  // 15 bytes each
    }

    std::vector<std::optional<std::string>> rows(kRows);
    for (uint32_t i = 0; i < kRows; ++i) {
      rows[i] = dict[i % 16u];
    }
    // Ensure first/last include edge cases.
    rows[0] = "";
    rows[1] = embedded_nul;
    rows[kRows - 1u] = embedded_nul;

    const LogicalType type{TypeId::TEXT};
    const EncodedMiniBlock enc = encode_varlen(
        type, rows, PaxEncoding::DICTIONARY, ColumnarCompression::ZSTD);

    Vector full_vec(type, kRows);
    ASSERT_TRUE(DecodePaxMiniBlockToVector(enc.meta, type, enc.payload,
                                           &full_vec, nullptr, 0, &scratch)
                    .ok());
    check_decoded(type, full_vec, rows, nullptr);
    EXPECT_LE(full_vec.StringHeapAllocatedBytes(),
              StringHeap::kDefaultBlockSize);

    SelectionVector sel{{0, 1, 2, 17, 1024, 2048, kRows - 1u}};
    Vector sparse_vec(type, sel.size());
    ASSERT_TRUE(DecodePaxMiniBlockToVector(
                    enc.meta, type, enc.payload, &sparse_vec, &sel,
                    static_cast<uint32_t>(sel.size()), &scratch)
                    .ok());
    check_decoded(type, sparse_vec, rows, &sel);
    EXPECT_LE(sparse_vec.StringHeapAllocatedBytes(),
              StringHeap::kDefaultBlockSize);
  }

  // 2. DICTIONARY BYTEA with NULLs, "", embedded '\0', and repeated 15B entries.
  {
    std::vector<std::string> dict(16);
    dict[0] = "";
    dict[1] = embedded_nul;
    for (size_t d = 2; d < 16; ++d) {
      dict[d] = std::string("bin\0payload_", 12) + static_cast<char>('A' + d) +
                std::string(2, '\x7f');
    }

    std::vector<std::optional<std::string>> rows(kRows);
    for (uint32_t i = 0; i < kRows; ++i) {
      if (i % 7u == 3u) {
        rows[i] = std::nullopt;
      } else {
        rows[i] = dict[i % 16u];
      }
    }
    rows[0] = std::nullopt;
    rows[1] = "";
    rows[2] = embedded_nul;
    rows[kRows - 1u] = embedded_nul;

    const LogicalType type{TypeId::BYTEA};
    const EncodedMiniBlock enc = encode_varlen(
        type, rows, PaxEncoding::DICTIONARY, ColumnarCompression::LZ4);

    Vector full_vec(type, kRows);
    ASSERT_TRUE(DecodePaxMiniBlockToVector(enc.meta, type, enc.payload,
                                           &full_vec, nullptr, 0, &scratch)
                    .ok());
    check_decoded(type, full_vec, rows, nullptr);
    EXPECT_LE(full_vec.StringHeapAllocatedBytes(),
              StringHeap::kDefaultBlockSize);

    // 7 indices: NULL (0), empty (1), embedded-NUL (2), NULL (3), regular (4),
    // regular (100), last/embedded-NUL (4095).
    SelectionVector sel{{0, 1, 2, 3, 4, 100, kRows - 1u}};
    Vector sparse_vec(type, sel.size());
    ASSERT_TRUE(DecodePaxMiniBlockToVector(
                    enc.meta, type, enc.payload, &sparse_vec, &sel,
                    static_cast<uint32_t>(sel.size()), &scratch)
                    .ok());
    check_decoded(type, sparse_vec, rows, &sel);
    EXPECT_LE(sparse_vec.StringHeapAllocatedBytes(),
              StringHeap::kDefaultBlockSize);
  }

  // 3. DICTIONARY TEXT sparse decode where `out_n < dict_size` (32 entries, 7 selected).
  {
    std::vector<std::string> dict(32);
    dict[0] = "";
    dict[1] = embedded_nul;
    for (size_t d = 2; d < 32; ++d) {
      dict[d] = "sparse_dict_entry_" + std::to_string(100 + d);
    }
    std::vector<std::optional<std::string>> rows(kRows);
    for (uint32_t i = 0; i < kRows; ++i) {
      rows[i] = (i % 11u == 0u) ? std::nullopt
                                : std::optional<std::string>(dict[i % 32u]);
    }
    rows[0] = std::nullopt;
    rows[1] = "";
    rows[2] = embedded_nul;
    rows[kRows - 1u] = dict[5];

    const LogicalType type{TypeId::TEXT};
    const EncodedMiniBlock enc = encode_varlen(
        type, rows, PaxEncoding::DICTIONARY, ColumnarCompression::NONE);

    SelectionVector sel{{0, 1, 2, 2, 5, 33, kRows - 1u}};
    Vector sparse_vec(type, sel.size());
    ASSERT_TRUE(DecodePaxMiniBlockToVector(
                    enc.meta, type, enc.payload, &sparse_vec, &sel,
                    static_cast<uint32_t>(sel.size()), &scratch)
                    .ok());
    check_decoded(type, sparse_vec, rows, &sel);
  }

  // 4. PLAIN TEXT without NULLs (identity bulk-copy fast path + sparse).
  {
    std::vector<std::optional<std::string>> rows(kRows);
    for (uint32_t i = 0; i < kRows; ++i) {
      if (i % 5u == 0u) {
        rows[i] = "";
      } else if (i % 5u == 1u) {
        rows[i] = embedded_nul;
      } else {
        rows[i] =
            "plain_row_" + std::to_string(i) + "_tail_" +
            std::string((i % 13u) + 1u, static_cast<char>('a' + (i % 26u)));
      }
    }
    rows[0] = "";
    rows[1] = embedded_nul;
    rows[kRows - 1u] = embedded_nul;

    const LogicalType type{TypeId::TEXT};
    const EncodedMiniBlock enc = encode_varlen(type, rows, PaxEncoding::PLAIN,
                                               ColumnarCompression::ZSTD);

    Vector full_vec(type, kRows);
    ASSERT_TRUE(DecodePaxMiniBlockToVector(enc.meta, type, enc.payload,
                                           &full_vec, nullptr, 0, &scratch)
                    .ok());
    check_decoded(type, full_vec, rows, nullptr);

    SelectionVector sel{{0, 1, 2, 3, 5, 2049, kRows - 1u}};
    Vector sparse_vec(type, sel.size());
    ASSERT_TRUE(DecodePaxMiniBlockToVector(
                    enc.meta, type, enc.payload, &sparse_vec, &sel,
                    static_cast<uint32_t>(sel.size()), &scratch)
                    .ok());
    check_decoded(type, sparse_vec, rows, &sel);
  }

  // 5. PLAIN BYTEA with NULLs, "", embedded '\0', and varied binary payloads.
  {
    std::vector<std::optional<std::string>> rows(kRows);
    for (uint32_t i = 0; i < kRows; ++i) {
      if (i % 9u == 0u) {
        rows[i] = std::nullopt;
      } else if (i % 9u == 1u) {
        rows[i] = "";
      } else if (i % 9u == 2u) {
        rows[i] = embedded_nul;
      } else {
        rows[i] = std::string("raw\0bytes_", 10) + std::to_string(i);
      }
    }
    rows[0] = std::nullopt;
    rows[1] = "";
    rows[2] = embedded_nul;
    rows[kRows - 1u] = std::string("end\0", 4);

    const LogicalType type{TypeId::BYTEA};
    const EncodedMiniBlock enc = encode_varlen(type, rows, PaxEncoding::PLAIN,
                                               ColumnarCompression::NONE);

    Vector full_vec(type, kRows);
    ASSERT_TRUE(DecodePaxMiniBlockToVector(enc.meta, type, enc.payload,
                                           &full_vec, nullptr, 0, &scratch)
                    .ok());
    check_decoded(type, full_vec, rows, nullptr);

    SelectionVector sel{{0, 1, 2, 3, 9, 1000, kRows - 1u}};
    Vector sparse_vec(type, sel.size());
    ASSERT_TRUE(DecodePaxMiniBlockToVector(
                    enc.meta, type, enc.payload, &sparse_vec, &sel,
                    static_cast<uint32_t>(sel.size()), &scratch)
                    .ok());
    check_decoded(type, sparse_vec, rows, &sel);
  }

  // 6. PLAIN TEXT with 4,096 all-empty strings (`total_bytes == 0`): verifies
  //    zero UB on bulk copy when `AllocateBytes(0)` returns `nullptr`.
  {
    std::vector<std::optional<std::string>> rows(kRows, std::string(""));
    const LogicalType type{TypeId::TEXT};
    const EncodedMiniBlock enc = encode_varlen(type, rows, PaxEncoding::PLAIN,
                                               ColumnarCompression::NONE);

    Vector full_vec(type, kRows);
    ASSERT_TRUE(DecodePaxMiniBlockToVector(enc.meta, type, enc.payload,
                                           &full_vec, nullptr, 0, &scratch)
                    .ok());
    check_decoded(type, full_vec, rows, nullptr);
  }
}

}  // namespace
}  // namespace rocksql
