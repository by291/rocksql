// =============================================================================
// tests/unit/columnar_pax_test.cpp — Native PAX Types, Encoding Matrix,
//                                    Schema Evolution & Edge-Case Tests
// =============================================================================
//
// Sibling suites: `columnar_pax_codec_integrity_test.cpp` and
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

// Helper building a 16-column table covering all 15 PostgreSQL types plus a
// hidden `_rowid` column (`has_hidden_rowid == true`).
std::shared_ptr<TableCatalogEntry> MakeAllTypesKeylessTable() {
  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 42;
  tbl->storage_id = 42;
  tbl->schema_name = "public";
  tbl->table_name = "all_types_pax";
  tbl->schema_version = 1;
  tbl->has_hidden_rowid = true;

  const LogicalType arr_i4 = LogicalType::Array(LogicalType{TypeId::INT4});
  const LogicalType struct_t =
      LogicalType::Struct({StructField{"a", LogicalType{TypeId::INT4}},
                           StructField{"b", LogicalType{TypeId::TEXT}}},
                          "pair_t", 0);

  tbl->columns = {
      ColumnDef{0, "c_bool", LogicalType{TypeId::BOOLEAN}, true},
      ColumnDef{1, "c_i4", LogicalType{TypeId::INT4}, true},
      ColumnDef{2, "c_i8", LogicalType{TypeId::INT8}, true},
      ColumnDef{3, "c_f8", LogicalType{TypeId::FLOAT8}, true},
      ColumnDef{4, "c_num", LogicalType::Numeric(18, 4), true},
      ColumnDef{5, "c_text", LogicalType{TypeId::TEXT}, true},
      ColumnDef{6, "c_bytea", LogicalType{TypeId::BYTEA}, true},
      ColumnDef{7, "c_date", LogicalType{TypeId::DATE}, true},
      ColumnDef{8, "c_ts", LogicalType{TypeId::TIMESTAMP}, true},
      ColumnDef{9, "c_tstz", LogicalType{TypeId::TIMESTAMPTZ}, true},
      ColumnDef{10, "c_iv", LogicalType{TypeId::INTERVAL}, true},
      ColumnDef{11, "c_uuid", LogicalType{TypeId::UUID}, true},
      ColumnDef{12, "c_jsonb", LogicalType{TypeId::JSONB}, true},
      ColumnDef{13, "c_arr", arr_i4, true},
      ColumnDef{14, "c_struct", struct_t, true},
      ColumnDef{15, "_rowid", LogicalType{TypeId::INT8}, false},
  };
  tbl->next_col_id = 16;
  tbl->pk_col_indices = {15};
  return tbl;
}

// =============================================================================
// 1. All 15 PostgreSQL Types + NULLs + Special FLOAT8 + Keyless `_rowid`
// =============================================================================

TEST(ColumnarPaxTest, All15PgTypesRoundTripAppendRowAndBatch) {
  TempDirGuard tmp("pax_all_types");
  RootMemoryPool pool;
  auto table = MakeAllTypesKeylessTable();
  const LogicalType arr_i4 = table->columns[13].type;
  const LogicalType struct_t = table->columns[14].type;

  constexpr uint32_t kTotalRows = 300;
  std::vector<std::string> expected_pks;
  std::vector<uint64_t> expected_ts;
  std::vector<std::vector<Value>> expected_rows;
  expected_pks.reserve(kTotalRows);
  expected_ts.reserve(kTotalRows);
  expected_rows.reserve(kTotalRows);

  for (uint32_t i = 0; i < kTotalRows; ++i) {
    const int64_t rowid = static_cast<int64_t>(1000 + i);
    std::string pk;
    KeyCodec::EncodeValueAsc(Value::MakeInt8(rowid), &pk);
    expected_pks.push_back(pk);
    expected_ts.push_back(50000ULL + i * 3ULL);

    std::vector<Value> row;
    row.reserve(table->columns.size());

    // Inject NULLs systematically on every nullable column while preserving
    // special FLOAT8 values (`-0.0`, `+0.0`, `NaN`, `-Inf`, `+Inf`).
    const bool is_null_row = (i % 7 == 0);

    row.push_back(is_null_row ? Value::Null(TypeId::BOOLEAN)
                              : Value::MakeBool((i % 2) == 0));
    row.push_back((i % 5 == 0)
                      ? Value::Null(TypeId::INT4)
                      : Value::MakeInt4(static_cast<int32_t>(i) - 100));
    row.push_back(is_null_row ? Value::Null(TypeId::INT8)
                              : Value::MakeInt8(static_cast<int64_t>(i) *
                                                    1'000'000'000LL -
                                                50'000'000'000LL));

    // Special IEEE-754 FLOAT8 bit patterns.
    if (i == 1) {
      row.push_back(Value::MakeFloat8(-0.0));
    } else if (i == 2) {
      row.push_back(Value::MakeFloat8(+0.0));
    } else if (i == 3) {
      row.push_back(
          Value::MakeFloat8(std::numeric_limits<double>::quiet_NaN()));
    } else if (i == 4) {
      row.push_back(
          Value::MakeFloat8(-std::numeric_limits<double>::infinity()));
    } else if (i == 5) {
      row.push_back(
          Value::MakeFloat8(+std::numeric_limits<double>::infinity()));
    } else if (i % 11 == 0) {
      row.push_back(Value::Null(TypeId::FLOAT8));
    } else {
      row.push_back(Value::MakeFloat8(static_cast<double>(i) * 0.25 - 12.5));
    }

    row.push_back(is_null_row
                      ? Value::Null(LogicalType::Numeric(18, 4))
                      : Value::MakeNumeric(
                            static_cast<Int128>(i) * 12345 - 500000, 18, 4));

    row.push_back((i % 9 == 0)
                      ? Value::Null(TypeId::TEXT)
                      : Value::MakeText("row_text_" + std::to_string(i % 17)));

    std::string raw_bin("bin\0payload_", 12);
    raw_bin.push_back(static_cast<char>(i & 0xFF));
    row.push_back(is_null_row ? Value::Null(TypeId::BYTEA)
                              : Value::MakeBytea(std::move(raw_bin)));

    row.push_back(is_null_row ? Value::Null(TypeId::DATE)
                              : Value::MakeDate(static_cast<int32_t>(i) - 50));
    row.push_back(is_null_row ? Value::Null(TypeId::TIMESTAMP)
                              : Value::MakeTimestamp(static_cast<int64_t>(i) *
                                                     1'000'000LL));
    row.push_back(is_null_row ? Value::Null(TypeId::TIMESTAMPTZ)
                              : Value::MakeTimestampTz(static_cast<int64_t>(i) *
                                                       2'000'000LL));

    PgInterval iv{static_cast<int32_t>(i % 12), static_cast<int32_t>(i % 28),
                  static_cast<int64_t>(i) * 1000LL};
    row.push_back(is_null_row ? Value::Null(TypeId::INTERVAL)
                              : Value::MakeInterval(iv));

    PgUuid uuid{};
    for (size_t b = 0; b < 16; ++b) {
      uuid.bytes[b] = static_cast<uint8_t>((i + b * 13u) & 0xFFu);
    }
    row.push_back(is_null_row ? Value::Null(TypeId::UUID)
                              : Value::MakeUuid(uuid));

    row.push_back(is_null_row ? Value::Null(TypeId::JSONB)
                              : MakeJsonbValue("{\"k\":" + std::to_string(i) +
                                               ",\"tag\":\"v" +
                                               std::to_string(i % 5) + "\"}"));

    if (is_null_row) {
      row.push_back(Value::Null(arr_i4));
    } else if (i % 13 == 0) {
      row.push_back(Value::MakeArray(arr_i4, {}));
    } else {
      row.push_back(Value::MakeArray(
          arr_i4,
          {Value::MakeInt4(static_cast<int32_t>(i)), Value::Null(TypeId::INT4),
           Value::MakeInt4(static_cast<int32_t>(i * 2))}));
    }

    if (is_null_row) {
      row.push_back(Value::Null(struct_t));
    } else {
      row.push_back(Value::MakeStruct(
          struct_t,
          {Value::MakeInt4(static_cast<int32_t>(i)),
           (i % 3 == 0) ? Value::Null(TypeId::TEXT)
                        : Value::MakeText("s_" + std::to_string(i))}));
    }

    // Hidden `_rowid` (`NOT NULL`).
    row.push_back(Value::MakeInt8(rowid));
    expected_rows.push_back(std::move(row));
  }

  // Write first 150 rows via `AppendRow` and remaining 150 rows via
  // `AppendBatch` across multiple RowGroups (120 rows/RG) & Mini-Blocks (64).
  PaxWriterOptions opts;
  opts.row_group_target_rows = 120;
  opts.mini_block_rows = 64;
  opts.compression = ColumnarCompression::ZSTD;

  const std::string seg_path = tmp.File("seg_all_types.pax");
  {
    PaxSegmentWriter writer(table, /*segment_id=*/7, seg_path, opts, &pool);
    ASSERT_TRUE(writer.Open().ok());

    for (uint32_t i = 0; i < 150; ++i) {
      ASSERT_TRUE(
          writer.AppendRow(expected_pks[i], expected_ts[i], expected_rows[i])
              .ok());
    }

    // Build DataChunk for rows [150, 300).
    std::vector<LogicalType> col_types;
    col_types.reserve(table->columns.size());
    for (const ColumnDef& col : table->columns) {
      col_types.push_back(col.type);
    }

    DataChunk batch;
    batch.Initialize(col_types, 150);
    std::vector<std::string_view> batch_pks;
    std::vector<uint64_t> batch_ts;
    for (uint32_t i = 0; i < 150; ++i) {
      const uint32_t r = 150 + i;
      batch_pks.push_back(expected_pks[r]);
      batch_ts.push_back(expected_ts[r]);
      for (size_t c = 0; c < table->columns.size(); ++c) {
        batch.data(c).SetValue(i, expected_rows[r][c]);
      }
    }
    batch.SetCardinality(150);

    ASSERT_TRUE(writer.AppendBatch(batch, batch_pks, batch_ts).ok());

    auto meta_res = writer.Finish();
    ASSERT_TRUE(meta_res.ok()) << meta_res.status().message();
    EXPECT_EQ(meta_res.value().total_rows, kTotalRows);
    EXPECT_EQ(meta_res.value().row_group_count, 3u);  // 120 + 120 + 60
    EXPECT_EQ(meta_res.value().min_commit_ts, expected_ts.front());
    EXPECT_EQ(meta_res.value().max_commit_ts, expected_ts.back());
  }

  // Writer released 100% of tracked `COLUMNAR_CACHE` memory.
  EXPECT_EQ(pool.ColumnarCacheBytes(), 0u);

  // Open segment and verify every row, every column, `_pk_bytes`, `_commit_ts`,
  // and bit-exact `-0.0` vs `+0.0` / `NaN` / `-Inf` / `+Inf`.
  {
    auto reader_res = PaxSegmentReader::Open(seg_path, &pool);
    ASSERT_TRUE(reader_res.ok()) << reader_res.status().message();
    auto reader = std::move(reader_res).value();
    EXPECT_GT(pool.ColumnarCacheBytes(), 0u);
    EXPECT_EQ(reader->RowGroupCount(), 3u);

    uint32_t global_row = 0;
    for (uint32_t rg_idx = 0; rg_idx < reader->RowGroupCount(); ++rg_idx) {
      const RowGroupMeta& rg = reader->RowGroup(rg_idx);
      const uint32_t mb_count = rg.MiniBlockCount();
      for (uint32_t mb_idx = 0; mb_idx < mb_count; ++mb_idx) {
        std::vector<uint64_t> decoded_ts;
        ASSERT_TRUE(
            reader->DecodeMiniBlockCommitTs(rg_idx, mb_idx, &decoded_ts).ok());

        Vector decoded_pk(LogicalType{TypeId::BYTEA}, decoded_ts.size());
        ASSERT_TRUE(
            reader->DecodeMiniBlockPkBytes(rg_idx, mb_idx, &decoded_pk).ok());

        std::vector<Vector> decoded_cols;
        decoded_cols.reserve(table->columns.size());
        for (const ColumnDef& col : table->columns) {
          Vector vec(col.type, decoded_ts.size());
          ASSERT_TRUE(reader
                          ->DecodeMiniBlockColumn(rg_idx, mb_idx, col.col_id,
                                                  col.type, &vec)
                          .ok());
          decoded_cols.push_back(std::move(vec));
        }

        for (size_t r = 0; r < decoded_ts.size(); ++r) {
          EXPECT_EQ(decoded_ts[r], expected_ts[global_row]);
          EXPECT_EQ(decoded_pk.GetBytea(r), expected_pks[global_row]);

          for (size_t c = 0; c < table->columns.size(); ++c) {
            const Value got = decoded_cols[c].GetValue(r);
            const Value& exp = expected_rows[global_row][c];
            ASSERT_EQ(got.IsNull(), exp.IsNull())
                << "row=" << global_row << " col=" << table->columns[c].name;
            if (exp.IsNull()) {
              continue;
            }

            if (exp.Type().id == TypeId::FLOAT8) {
              const double gd = got.GetFloat8();
              const double ed = exp.GetFloat8();
              if (std::isnan(ed)) {
                EXPECT_TRUE(std::isnan(gd)) << "row=" << global_row;
              } else {
                // Bit-exact equality verifies `-0.0` vs `+0.0` preservation!
                EXPECT_EQ(std::bit_cast<uint64_t>(gd),
                          std::bit_cast<uint64_t>(ed))
                    << "row=" << global_row;
              }
            } else {
              EXPECT_EQ(got, exp)
                  << "row=" << global_row << " col=" << table->columns[c].name;
            }
          }

          ++global_row;
        }
      }
    }

    EXPECT_EQ(global_row, kTotalRows);
    reader->Close();
  }

  // Reader released 100% of tracked `COLUMNAR_CACHE` memory.
  EXPECT_EQ(pool.ColumnarCacheBytes(), 0u);
}

// =============================================================================
// 2. All 5 Adaptive Encodings × All 3 Compression Modes + FLOAT8 Bit-Exactness
// =============================================================================

TEST(ColumnarPaxTest, AdaptiveSelectionTriggersAll5EncodingsNaturally) {
  TempDirGuard tmp("pax_adaptive");
  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 10;
  tbl->storage_id = 10;
  tbl->schema_name = "public";
  tbl->table_name = "adaptive_tbl";
  tbl->columns = {
      ColumnDef{0, "rle_col", LogicalType{TypeId::INT4}, true},
      ColumnDef{1, "dict_col", LogicalType{TypeId::TEXT}, true},
      ColumnDef{2, "delta_col", LogicalType{TypeId::INT8}, true},
      ColumnDef{3, "for_col", LogicalType{TypeId::INT8}, true},
      ColumnDef{4, "plain_col", LogicalType{TypeId::TEXT}, true},
      ColumnDef{5, "f8_signed_zero_rle", LogicalType{TypeId::FLOAT8}, false},
      ColumnDef{6, "f8_signed_zero_dict", LogicalType{TypeId::FLOAT8}, false},
  };
  tbl->pk_col_indices = {2};

  constexpr uint32_t kRows = 256;
  const std::string seg_path = tmp.File("adaptive.pax");

  PaxWriterOptions opts;
  opts.row_group_target_rows = kRows;
  opts.mini_block_rows = kRows;
  opts.compression = ColumnarCompression::ZSTD;
  // Preserve legacy 5-encoding adaptive regression (`DELTA_BITPACK` on fixed
  // stride 7); Stage 3B `DELTA_OF_DELTA`/`ALP`/`CHIMP128` selection is tested
  // in `tests/unit/pax_ts_codecs_test.cpp`.
  opts.enable_ts_codecs = false;

  std::vector<std::vector<Value>> rows;
  rows.reserve(kRows);
  {
    PaxSegmentWriter writer(tbl, 1, seg_path, opts);
    ASSERT_TRUE(writer.Open().ok());

    for (uint32_t i = 0; i < kRows; ++i) {
      std::string pk;
      KeyCodec::EncodeValueAsc(Value::MakeInt8(static_cast<int64_t>(i)), &pk);

      // col 0: long runs (4 runs over 256 rows -> RLE).
      Value v_rle = Value::MakeInt4(static_cast<int32_t>(i / 64));

      // col 1: 4 distinct strings interleaved (256 runs, 4 distinct -> DICT).
      static const char* kDictVals[4] = {"alpha_category", "beta_category",
                                         "gamma_category", "delta_category"};
      Value v_dict = Value::MakeText(kDictVals[i % 4]);

      // col 2: strictly increasing timestamps with small deltas (256 distinct
      // -> DELTA_BITPACK).
      Value v_delta =
          Value::MakeInt8(1'000'000'000LL + static_cast<int64_t>(i) * 7LL);

      // col 3: unsorted narrow-range integers (all 256 distinct, non-monotonic,
      // range 255 -> 8-bit FOR_BITPACK).
      const int64_t permuted = static_cast<int64_t>((i * 73u + 19u) % kRows);
      Value v_for = Value::MakeInt8(500'000'000LL + permuted);

      // col 4: all unique strings (256 runs, 256 distinct -> PLAIN).
      Value v_plain =
          Value::MakeText("unique_payload_value_" + std::to_string(i));

      // col 5: FLOAT8 runs of `-0.0` then `+0.0` (must trigger RLE and preserve
      // sign bit!).
      Value v_f8_rle = Value::MakeFloat8((i < 128) ? -0.0 : +0.0);

      // col 6: interleaved `-0.0` and `+0.0` (must trigger DICTIONARY and
      // preserve sign bit!).
      Value v_f8_dict = Value::MakeFloat8((i % 2 == 0) ? -0.0 : +0.0);

      std::vector<Value> r = {v_rle,   v_dict,   v_delta,  v_for,
                              v_plain, v_f8_rle, v_f8_dict};
      ASSERT_TRUE(writer.AppendRow(pk, 100ULL + i, r).ok());
      rows.push_back(std::move(r));
    }

    ASSERT_TRUE(writer.Finish().ok());
  }

  auto reader_res = PaxSegmentReader::Open(seg_path);
  ASSERT_TRUE(reader_res.ok());
  auto reader = std::move(reader_res).value();

  EXPECT_EQ(reader->FindColumn(0, 0)->mini_blocks[0].encoding,
            PaxEncoding::RLE);
  EXPECT_EQ(reader->FindColumn(0, 1)->mini_blocks[0].encoding,
            PaxEncoding::DICTIONARY);
  EXPECT_EQ(reader->FindColumn(0, 2)->mini_blocks[0].encoding,
            PaxEncoding::DELTA_BITPACK);
  EXPECT_EQ(reader->FindColumn(0, 3)->mini_blocks[0].encoding,
            PaxEncoding::FOR_BITPACK);
  EXPECT_EQ(reader->FindColumn(0, 4)->mini_blocks[0].encoding,
            PaxEncoding::PLAIN);
  EXPECT_EQ(reader->FindColumn(0, 5)->mini_blocks[0].encoding,
            PaxEncoding::RLE);
  EXPECT_EQ(reader->FindColumn(0, 6)->mini_blocks[0].encoding,
            PaxEncoding::DICTIONARY);

  // Verify bit-exact `-0.0` vs `+0.0` round-trip under both RLE and DICTIONARY.
  Vector f8_rle(LogicalType{TypeId::FLOAT8}, kRows);
  Vector f8_dict(LogicalType{TypeId::FLOAT8}, kRows);
  ASSERT_TRUE(
      reader
          ->DecodeMiniBlockColumn(0, 0, 5, LogicalType{TypeId::FLOAT8}, &f8_rle)
          .ok());
  ASSERT_TRUE(reader
                  ->DecodeMiniBlockColumn(0, 0, 6, LogicalType{TypeId::FLOAT8},
                                          &f8_dict)
                  .ok());

  for (uint32_t i = 0; i < kRows; ++i) {
    EXPECT_EQ(std::bit_cast<uint64_t>(f8_rle.GetFloat8(i)),
              std::bit_cast<uint64_t>(rows[i][5].GetFloat8()))
        << "RLE FLOAT8 bit mismatch at row " << i;
    EXPECT_EQ(std::bit_cast<uint64_t>(f8_dict.GetFloat8(i)),
              std::bit_cast<uint64_t>(rows[i][6].GetFloat8()))
        << "DICTIONARY FLOAT8 bit mismatch at row " << i;
  }
}

TEST(ColumnarPaxTest, MatrixAll5EncodingsByAll3Compressions) {
  TempDirGuard tmp("pax_matrix");
  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 11;
  tbl->storage_id = 11;
  tbl->schema_name = "public";
  tbl->table_name = "matrix_tbl";
  tbl->columns = {
      ColumnDef{0, "k", LogicalType{TypeId::INT8}, false},
      ColumnDef{1, "v_int", LogicalType{TypeId::INT4}, true},
      ColumnDef{2, "v_text", LogicalType{TypeId::TEXT}, true},
  };
  tbl->pk_col_indices = {0};

  const PaxEncoding encodings[] = {
      PaxEncoding::PLAIN,         PaxEncoding::RLE,
      PaxEncoding::DICTIONARY,    PaxEncoding::FOR_BITPACK,
      PaxEncoding::DELTA_BITPACK,
  };
  const ColumnarCompression compressions[] = {
      ColumnarCompression::ZSTD,
      ColumnarCompression::LZ4,
      ColumnarCompression::NONE,
  };

  constexpr uint32_t kRows = 128;
  int case_idx = 0;
  for (PaxEncoding enc : encodings) {
    for (ColumnarCompression comp : compressions) {
      PaxWriterOptions opts;
      opts.row_group_target_rows = kRows;
      opts.mini_block_rows = kRows;
      opts.compression = comp;
      opts.forced_encoding = enc;

      const std::string path =
          tmp.File("matrix_" + std::to_string(++case_idx) + ".pax");
      std::vector<std::vector<Value>> expected;
      expected.reserve(kRows);

      {
        PaxSegmentWriter writer(tbl, static_cast<uint64_t>(case_idx), path,
                                opts);
        ASSERT_TRUE(writer.Open().ok());
        for (uint32_t i = 0; i < kRows; ++i) {
          std::string pk;
          KeyCodec::EncodeValueAsc(Value::MakeInt8(static_cast<int64_t>(i)),
                                   &pk);
          // Monotonic non-decreasing values with periodic NULLs so all 5
          // encodings (including DELTA_BITPACK) are structurally valid on
          // `v_int` and `k`.
          Value v_k = Value::MakeInt8(10000LL + static_cast<int64_t>(i) * 2LL);
          Value v_i = (i % 10 == 0)
                          ? Value::Null(TypeId::INT4)
                          : Value::MakeInt4(static_cast<int32_t>(i / 2));
          Value v_t = (i % 8 == 0)
                          ? Value::Null(TypeId::TEXT)
                          : Value::MakeText("payload_repeated_" +
                                            std::to_string(i / 4) +
                                            "________________________");
          std::vector<Value> row = {v_k, v_i, v_t};
          ASSERT_TRUE(writer.AppendRow(pk, 10ULL + i, row).ok());
          expected.push_back(std::move(row));
        }
        ASSERT_TRUE(writer.Finish().ok());
      }

      auto reader_res = PaxSegmentReader::Open(path);
      ASSERT_TRUE(reader_res.ok());
      auto reader = std::move(reader_res).value();

      // Confirm requested encoding was used on `v_int` and requested
      // compression was honored (or cleanly fell back to NONE when >= 95%).
      const MiniBlockMeta& int_mb = reader->FindColumn(0, 1)->mini_blocks[0];
      EXPECT_EQ(int_mb.encoding, enc);
      if (comp == ColumnarCompression::NONE) {
        EXPECT_EQ(int_mb.compression, ColumnarCompression::NONE);
      } else {
        // On compressible `v_text` with PLAIN, ZSTD/LZ4 should compress well.
        const MiniBlockMeta& txt_mb = reader->FindColumn(0, 2)->mini_blocks[0];
        if (enc == PaxEncoding::PLAIN) {
          EXPECT_EQ(txt_mb.compression, comp);
          EXPECT_LT(txt_mb.compressed_size * 100u,
                    txt_mb.uncompressed_size * 95u);
        }
      }

      for (size_t c = 0; c < tbl->columns.size(); ++c) {
        Vector vec(tbl->columns[c].type, kRows);
        ASSERT_TRUE(reader
                        ->DecodeMiniBlockColumn(0, 0, tbl->columns[c].col_id,
                                                tbl->columns[c].type, &vec)
                        .ok());
        for (uint32_t r = 0; r < kRows; ++r) {
          EXPECT_EQ(vec.GetValue(r), expected[r][c]);
        }
      }
    }
  }
}

// =============================================================================
// 5. O(1) `ADD COLUMN` (`missing_default_value` + NULL) & `DROP COLUMN` Reads
// =============================================================================

TEST(ColumnarPaxTest, SchemaEvolutionAddAndDropColumnReadsAndZoneMap) {
  TempDirGuard tmp("pax_evolution");
  auto v1_tbl = std::make_shared<TableCatalogEntry>();
  v1_tbl->table_id = 40;
  v1_tbl->storage_id = 40;
  v1_tbl->schema_name = "public";
  v1_tbl->table_name = "evo_tbl";
  v1_tbl->schema_version = 1;
  v1_tbl->columns = {
      ColumnDef{0, "id", LogicalType{TypeId::INT4}, false},
      ColumnDef{1, "dropped_col", LogicalType{TypeId::TEXT}, true},
      ColumnDef{2, "kept_col", LogicalType{TypeId::INT8}, true},
  };
  v1_tbl->pk_col_indices = {0};

  const std::string path = tmp.File("evo_v1.pax");
  {
    PaxSegmentWriter writer(v1_tbl, 1, path);
    ASSERT_TRUE(writer.Open().ok());
    for (int32_t i = 0; i < 32; ++i) {
      std::string pk;
      KeyCodec::EncodeValueAsc(Value::MakeInt4(i), &pk);
      std::vector<Value> row = {Value::MakeInt4(i),
                                Value::MakeText("drop_me_" + std::to_string(i)),
                                Value::MakeInt8(i * 100LL)};
      ASSERT_TRUE(writer.AppendRow(pk, 10, row).ok());
    }
    ASSERT_TRUE(writer.Finish().ok());
  }

  // Simulate O(1) DDL: DROP `col_id=1`, ADD `col_id=3` (`DEFAULT 42`),
  // ADD `col_id=4` (`NULL` default).
  auto v2_tbl = std::make_shared<TableCatalogEntry>(*v1_tbl);
  v2_tbl->schema_version = 2;
  v2_tbl->columns = {
      ColumnDef{0, "id", LogicalType{TypeId::INT4}, false},
      ColumnDef{2, "kept_col", LogicalType{TypeId::INT8}, true},
      ColumnDef{3,
                "added_with_default",
                LogicalType{TypeId::INT4},
                false,
                std::nullopt,
                IdentityKind::NONE,
                0,
                0,
                {},
                Value::MakeInt4(42)},
      ColumnDef{4, "added_null", LogicalType{TypeId::TEXT}, true},
  };

  auto reader = PaxSegmentReader::Open(path).value();
  uint64_t added_bytes_read = 0;

  Vector kept_vec(LogicalType{TypeId::INT8}, 32);
  ASSERT_TRUE(
      reader
          ->DecodeMiniBlockColumn(0, 0, 2, LogicalType{TypeId::INT8}, &kept_vec)
          .ok());
  for (uint32_t i = 0; i < 32; ++i) {
    EXPECT_EQ(kept_vec.GetInt8(i), static_cast<int64_t>(i) * 100LL);
  }

  // Absent `col_id=3`: synthesizes frozen `missing_default_value = 42` with
  // zero disk I/O.
  Vector added_def_vec(LogicalType{TypeId::INT4}, 32);
  ASSERT_TRUE(reader
                  ->DecodeMiniBlockColumn(
                      0, 0, 3, LogicalType{TypeId::INT4}, &added_def_vec,
                      nullptr, 0, v2_tbl->columns[2].missing_default_value,
                      &added_bytes_read)
                  .ok());
  EXPECT_EQ(added_bytes_read, 0u);
  for (uint32_t i = 0; i < 32; ++i) {
    EXPECT_FALSE(added_def_vec.IsNull(i));
    EXPECT_EQ(added_def_vec.GetInt4(i), 42);
  }

  // Absent `col_id=4`: synthesizes SQL NULL with zero disk I/O.
  Vector added_null_vec(LogicalType{TypeId::TEXT}, 32);
  ASSERT_TRUE(reader
                  ->DecodeMiniBlockColumn(
                      0, 0, 4, LogicalType{TypeId::TEXT}, &added_null_vec,
                      nullptr, 0, v2_tbl->columns[3].missing_default_value,
                      &added_bytes_read)
                  .ok());
  EXPECT_EQ(added_bytes_read, 0u);
  for (uint32_t i = 0; i < 32; ++i) {
    EXPECT_TRUE(added_null_vec.IsNull(i));
  }

  // ZoneMap pruning on absent `col_id=3`:
  //   - `added_with_default = 42` MUST NOT prune!
  //   - `added_with_default = 99` safely prunes when `v2_tbl` is supplied, and
  //     conservatively keeps when `table == nullptr`!
  const PushedColumnPredicate p42 = MakePred(
      2, 3, LogicalType{TypeId::INT4}, ScanPredOp::EQ, Value::MakeInt4(42));
  const PushedColumnPredicate p99 = MakePred(
      2, 3, LogicalType{TypeId::INT4}, ScanPredOp::EQ, Value::MakeInt4(99));

  EXPECT_EQ(reader->CanPruneRowGroup(0, {&p42, 1}, {}, v2_tbl.get()),
            ZoneMapPruneResult::KEEP);
  EXPECT_EQ(reader->CanPruneRowGroup(0, {&p99, 1}, {}, v2_tbl.get()),
            ZoneMapPruneResult::PRUNED_BY_PREDICATE);
  EXPECT_EQ(reader->CanPruneRowGroup(0, {&p99, 1}, {}, nullptr),
            ZoneMapPruneResult::KEEP);
}

// =============================================================================
// 8. Edge Cases: 0-Row & 1-Row Segments, INT64_MIN/MAX (64-bit), Empty &
//    Embedded-NUL TEXT, Non-FLAT AppendBatch, ADD COLUMN + Selection, and
//    Multi-Threaded Concurrent `PaxSegmentReader`
// =============================================================================

TEST(ColumnarPaxTest,
     EdgeCasesEmptySingleRowExtremesNonFlatAndConcurrentReads) {
  TempDirGuard tmp("pax_edge_cases");
  RootMemoryPool pool;

  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 60;
  tbl->storage_id = 60;
  tbl->schema_name = "public";
  tbl->table_name = "edge_tbl";
  tbl->columns = {
      ColumnDef{0, "i64", LogicalType{TypeId::INT8}, false},
      ColumnDef{1, "i32", LogicalType{TypeId::INT4}, true},
      ColumnDef{2, "txt", LogicalType{TypeId::TEXT}, true},
  };
  tbl->pk_col_indices = {0};

  // 8a. 0-row segment.
  {
    const std::string p0 = tmp.File("zero.pax");
    PaxSegmentWriter writer(tbl, 1, p0, {}, &pool);
    ASSERT_TRUE(writer.Open().ok());
    auto meta = writer.Finish();
    ASSERT_TRUE(meta.ok());
    EXPECT_EQ(meta.value().total_rows, 0u);
    EXPECT_EQ(meta.value().row_group_count, 0u);

    auto reader = PaxSegmentReader::Open(p0, &pool);
    ASSERT_TRUE(reader.ok());
    EXPECT_EQ(reader.value()->RowGroupCount(), 0u);
    EXPECT_EQ(reader.value()->Footer().total_rows, 0u);
  }
  EXPECT_EQ(pool.ColumnarCacheBytes(), 0u);

  // 8b. 1-row segment with `INT64_MIN`, `INT32_MIN`, empty `""` TEXT, and
  //     high `UINT64_MAX` `_commit_ts`.
  {
    const std::string p1 = tmp.File("one.pax");
    PaxSegmentWriter writer(tbl, 2, p1, {}, &pool);
    ASSERT_TRUE(writer.Open().ok());
    std::string pk;
    KeyCodec::EncodeValueAsc(
        Value::MakeInt8(std::numeric_limits<int64_t>::min()), &pk);
    std::vector<Value> row = {
        Value::MakeInt8(std::numeric_limits<int64_t>::min()),
        Value::MakeInt4(std::numeric_limits<int32_t>::min()),
        Value::MakeText(""),
    };
    ASSERT_TRUE(
        writer.AppendRow(pk, std::numeric_limits<uint64_t>::max(), row).ok());
    ASSERT_TRUE(writer.Finish().ok());

    auto reader = PaxSegmentReader::Open(p1, &pool).value();
    ASSERT_EQ(reader->RowGroupCount(), 1u);
    std::vector<uint64_t> ts;
    ASSERT_TRUE(reader->DecodeMiniBlockCommitTs(0, 0, &ts).ok());
    ASSERT_EQ(ts.size(), 1u);
    EXPECT_EQ(ts[0], std::numeric_limits<uint64_t>::max());

    Vector v0(LogicalType{TypeId::INT8}, 1);
    Vector v1(LogicalType{TypeId::INT4}, 1);
    Vector v2(LogicalType{TypeId::TEXT}, 1);
    ASSERT_TRUE(
        reader->DecodeMiniBlockColumn(0, 0, 0, LogicalType{TypeId::INT8}, &v0)
            .ok());
    ASSERT_TRUE(
        reader->DecodeMiniBlockColumn(0, 0, 1, LogicalType{TypeId::INT4}, &v1)
            .ok());
    ASSERT_TRUE(
        reader->DecodeMiniBlockColumn(0, 0, 2, LogicalType{TypeId::TEXT}, &v2)
            .ok());
    EXPECT_EQ(v0.GetInt8(0), std::numeric_limits<int64_t>::min());
    EXPECT_EQ(v1.GetInt4(0), std::numeric_limits<int32_t>::min());
    EXPECT_EQ(v2.GetText(0), "");
  }
  EXPECT_EQ(pool.ColumnarCacheBytes(), 0u);

  // 8c. `INT64_MIN`/`INT64_MAX` (`bit_width == 64` for both FOR_BITPACK and
  //     DELTA_BITPACK) + empty `""` & embedded-`\0` TEXT across PLAIN/RLE/DICT.
  for (PaxEncoding enc :
       {PaxEncoding::PLAIN, PaxEncoding::RLE, PaxEncoding::DICTIONARY,
        PaxEncoding::FOR_BITPACK, PaxEncoding::DELTA_BITPACK}) {
    const std::string p =
        tmp.File("extreme_" + std::to_string(static_cast<int>(enc)) + ".pax");
    PaxWriterOptions opts;
    opts.forced_encoding = enc;
    opts.compression = ColumnarCompression::ZSTD;

    std::string nul_text("a\0b\0c", 5);
    std::vector<std::vector<Value>> expected = {
        {Value::MakeInt8(std::numeric_limits<int64_t>::min()),
         Value::MakeInt4(std::numeric_limits<int32_t>::min()),
         Value::MakeText("")},
        {Value::MakeInt8(std::numeric_limits<int64_t>::min()),
         Value::MakeInt4(0), Value::MakeText(nul_text)},
        {Value::MakeInt8(std::numeric_limits<int64_t>::max()),
         Value::MakeInt4(std::numeric_limits<int32_t>::max()),
         Value::MakeText(nul_text)},
        {Value::MakeInt8(std::numeric_limits<int64_t>::max()),
         Value::Null(TypeId::INT4), Value::MakeText("")},
    };

    {
      PaxSegmentWriter writer(tbl, 3, p, opts);
      ASSERT_TRUE(writer.Open().ok());
      for (size_t i = 0; i < expected.size(); ++i) {
        std::string pk;
        KeyCodec::EncodeValueAsc(Value::MakeInt8(static_cast<int64_t>(i)), &pk);
        ASSERT_TRUE(writer.AppendRow(pk, 100ULL + i, expected[i]).ok());
      }
      ASSERT_TRUE(writer.Finish().ok());
    }

    auto reader = PaxSegmentReader::Open(p).value();
    for (size_t c = 0; c < 3; ++c) {
      Vector vec(tbl->columns[c].type, 4);
      ASSERT_TRUE(reader
                      ->DecodeMiniBlockColumn(0, 0, tbl->columns[c].col_id,
                                              tbl->columns[c].type, &vec)
                      .ok());
      for (size_t r = 0; r < expected.size(); ++r) {
        EXPECT_EQ(vec.GetValue(r), expected[r][c]);
      }
    }
  }

  // 8d. `AppendBatch` with CONSTANT + DICTIONARY vectors, `ADD COLUMN` +
  //     `optional_sel`, and multi-threaded concurrent reads.
  const std::string p_conc = tmp.File("concurrent.pax");
  {
    PaxWriterOptions opts;
    opts.row_group_target_rows = 64;
    opts.mini_block_rows = 32;
    PaxSegmentWriter writer(tbl, 4, p_conc, opts, &pool);
    ASSERT_TRUE(writer.Open().ok());

    for (int batch_idx = 0; batch_idx < 4; ++batch_idx) {
      std::vector<LogicalType> types = {LogicalType{TypeId::INT8},
                                        LogicalType{TypeId::INT4},
                                        LogicalType{TypeId::TEXT}};
      DataChunk chunk;
      chunk.Initialize(types, 64);

      // Build base FLAT vectors and slice col 0 & col 2 via DICTIONARY, while
      // making col 1 CONSTANT!
      Vector base_i8(LogicalType{TypeId::INT8}, 64);
      Vector base_txt(LogicalType{TypeId::TEXT}, 64);
      SelectionVector rev_sel;
      rev_sel.resize(64);
      std::vector<std::string> pk_storage(64);
      std::vector<std::string_view> pks(64);
      std::vector<uint64_t> ts(64);
      for (uint32_t i = 0; i < 64; ++i) {
        const int64_t k = static_cast<int64_t>(batch_idx) * 64 + i;
        base_i8.SetInt8(i, k);
        base_txt.SetText(i, "conc_" + std::to_string(k));
        rev_sel.indices[i] = 63u - i;
        KeyCodec::EncodeValueAsc(Value::MakeInt8(k), &pk_storage[i]);
        pks[i] = pk_storage[i];
        ts[i] = 1000ULL + static_cast<uint64_t>(k);
      }

      chunk.data(0).ReferenceAndSlice(base_i8, rev_sel, 64);
      chunk.data(1).SetConstant(Value::MakeInt4(batch_idx * 10));
      chunk.data(2).ReferenceAndSlice(base_txt, rev_sel, 64);
      chunk.SetCardinality(64);

      ASSERT_TRUE(writer.AppendBatch(chunk, pks, ts).ok());
    }

    ASSERT_TRUE(writer.Finish().ok());
  }
  EXPECT_EQ(pool.ColumnarCacheBytes(), 0u);

  {
    auto reader = PaxSegmentReader::Open(p_conc, &pool).value();
    ASSERT_EQ(reader->RowGroupCount(), 4u);

    // ADD COLUMN (`col_id = 99`) + `optional_sel` (valid subset & empty subset)
    // plus out-of-bounds selection validation.
    {
      SelectionVector sel{{1, 5, 10}};
      Vector added_vec(LogicalType{TypeId::INT4}, 3);
      uint64_t bytes_read = 0;
      ASSERT_TRUE(reader
                      ->DecodeMiniBlockColumn(
                          0, 0, 99, LogicalType{TypeId::INT4}, &added_vec, &sel,
                          3, Value::MakeInt4(777), &bytes_read)
                      .ok());
      EXPECT_EQ(bytes_read, 0u);
      EXPECT_EQ(added_vec.GetInt4(0), 777);
      EXPECT_EQ(added_vec.GetInt4(1), 777);
      EXPECT_EQ(added_vec.GetInt4(2), 777);

      // OOB `sel_count > sel.size()` and `sel[k] >= mb_row_count` must fail!
      EXPECT_FALSE(
          reader
              ->DecodeMiniBlockColumn(0, 0, 99, LogicalType{TypeId::INT4},
                                      &added_vec, &sel, 4, Value::MakeInt4(777))
              .ok());
      SelectionVector bad_idx{{0, 32}};
      EXPECT_FALSE(reader
                       ->DecodeMiniBlockColumn(
                           0, 0, 99, LogicalType{TypeId::INT4}, &added_vec,
                           &bad_idx, 2, Value::MakeInt4(777))
                       .ok());

      // Type mismatch between requested `col_type` and stored column or vector.
      Vector wrong_vec(LogicalType{TypeId::TEXT}, 32);
      EXPECT_FALSE(reader
                       ->DecodeMiniBlockColumn(
                           0, 0, 0, LogicalType{TypeId::INT8}, &wrong_vec)
                       .ok());
      EXPECT_FALSE(reader
                       ->DecodeMiniBlockColumn(
                           0, 0, 0, LogicalType{TypeId::TEXT}, &wrong_vec)
                       .ok());
    }

    // 4 concurrent reader threads decoding all RowGroups & Mini-Blocks.
    std::atomic<bool> all_ok{true};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
      threads.emplace_back([&, t]() {
        for (uint32_t rg = 0; rg < reader->RowGroupCount(); ++rg) {
          for (uint32_t mb = 0; mb < reader->RowGroup(rg).MiniBlockCount();
               ++mb) {
            Vector v0(LogicalType{TypeId::INT8}, 32);
            Vector v1(LogicalType{TypeId::INT4}, 32);
            Vector v2(LogicalType{TypeId::TEXT}, 32);
            if (!reader
                     ->DecodeMiniBlockColumn(rg, mb, 0,
                                             LogicalType{TypeId::INT8}, &v0)
                     .ok() ||
                !reader
                     ->DecodeMiniBlockColumn(rg, mb, 1,
                                             LogicalType{TypeId::INT4}, &v1)
                     .ok() ||
                !reader
                     ->DecodeMiniBlockColumn(rg, mb, 2,
                                             LogicalType{TypeId::TEXT}, &v2)
                     .ok()) {
              all_ok.store(false);
              return;
            }
            for (uint32_t r = 0; r < 32; ++r) {
              const uint32_t local_in_rg = mb * 32u + r;
              const int64_t expected_k =
                  static_cast<int64_t>(rg) * 64 + (63 - local_in_rg);
              if (v0.GetInt8(r) != expected_k ||
                  v1.GetInt4(r) != static_cast<int32_t>(rg) * 10 ||
                  v2.GetText(r) != ("conc_" + std::to_string(expected_k))) {
                all_ok.store(false);
                return;
              }
            }
          }
        }
        (void)t;
      });
    }
    for (std::thread& th : threads) {
      th.join();
    }
    EXPECT_TRUE(all_ok.load());

    // Closing reader rejects subsequent `DecodeMiniBlockColumn` even for
    // `sel_count == 0` and releases 100% of `COLUMNAR_CACHE`.
    reader->Close();
    SelectionVector empty_sel;
    Vector dummy(LogicalType{TypeId::INT8}, 1);
    EXPECT_FALSE(reader
                     ->DecodeMiniBlockColumn(0, 0, 0, LogicalType{TypeId::INT8},
                                             &dummy, &empty_sel, 0)
                     .ok());
  }
  EXPECT_EQ(pool.ColumnarCacheBytes(), 0u);
}

TEST(ColumnarPaxTest, All5EncodingsByAll10FixedTypesMatrix) {
  const LogicalType fixed_types[] = {
      LogicalType{TypeId::BOOLEAN},   LogicalType{TypeId::INT4},
      LogicalType{TypeId::DATE},      LogicalType{TypeId::INT8},
      LogicalType{TypeId::TIMESTAMP}, LogicalType{TypeId::TIMESTAMPTZ},
      LogicalType{TypeId::FLOAT8},    LogicalType::Numeric(18, 4),
      LogicalType{TypeId::INTERVAL},  LogicalType{TypeId::UUID},
  };
  const PaxEncoding encodings[] = {
      PaxEncoding::PLAIN,         PaxEncoding::RLE,
      PaxEncoding::DICTIONARY,    PaxEncoding::FOR_BITPACK,
      PaxEncoding::DELTA_BITPACK,
  };

  constexpr uint32_t kRows = 130;

  PaxDecodeScratch reused_scratch;

  for (const LogicalType& col_type : fixed_types) {
    for (PaxEncoding enc_kind : encodings) {
      for (bool with_nulls : {false, true}) {
        std::vector<uint8_t> valid(kRows, 1u);
        std::vector<uint8_t> bools(kRows);
        std::vector<int32_t> i32s(kRows);
        std::vector<int64_t> i64s(kRows);
        std::vector<uint64_t> u64s(kRows);
        std::vector<Int128> i128s(kRows);
        std::vector<PgInterval> intervals(kRows);
        std::vector<PgUuid> uuids(kRows);

        for (uint32_t i = 0; i < kRows; ++i) {
          if (with_nulls && (i % 6u == 0u)) {
            valid[i] = 0u;
          }
          // Vary pattern by encoding so RLE has long runs, DICTIONARY repeats
          // a small domain, FOR_BITPACK is unsorted narrow range, DELTA is
          // monotonic, and PLAIN exercises distinct values.
          const uint32_t key =
              (enc_kind == PaxEncoding::RLE)
                  ? (i / 16u)
                  : ((enc_kind == PaxEncoding::DICTIONARY)
                         ? (i % 5u)
                         : ((enc_kind == PaxEncoding::FOR_BITPACK)
                                ? ((i * 37u + 11u) % 64u)
                                : i));

          bools[i] = (key % 2u == 0u) ? 1u : 0u;
          i32s[i] = static_cast<int32_t>(key) * 13 - 200;
          i64s[i] = static_cast<int64_t>(key) * 100'000LL - 5'000'000LL;
          if (i == 1 && enc_kind != PaxEncoding::RLE) {
            u64s[i] = std::bit_cast<uint64_t>(-0.0);
          } else if (i == 2 && enc_kind != PaxEncoding::RLE) {
            u64s[i] = std::bit_cast<uint64_t>(+0.0);
          } else if (i == 3 && enc_kind != PaxEncoding::RLE) {
            u64s[i] = std::bit_cast<uint64_t>(
                std::numeric_limits<double>::quiet_NaN());
          } else {
            u64s[i] =
                std::bit_cast<uint64_t>(static_cast<double>(key) * 1.25 - 10.5);
          }
          i128s[i] = static_cast<Int128>(key) * 987654321LL - 123456789LL;
          intervals[i] = PgInterval{
              static_cast<int32_t>(key % 11u) - 3,
              static_cast<int32_t>(key % 27u) - 5,
              static_cast<int64_t>(key) * 5000LL - 10000LL,
          };
          for (size_t b = 0; b < 16; ++b) {
            uuids[i].bytes[b] =
                static_cast<uint8_t>((key * 7u + b * 19u) & 0xFFu);
          }
        }

        PaxRawColumnSlice slice;
        slice.type = col_type;
        slice.row_count = kRows;
        slice.valid = with_nulls ? valid.data() : nullptr;
        slice.bools = bools.data();
        slice.i32s = i32s.data();
        slice.i64s = i64s.data();
        slice.u64s = u64s.data();
        slice.i128s = i128s.data();
        slice.intervals = intervals.data();
        slice.uuids = uuids.data();

        auto enc_res =
            EncodePaxMiniBlock(slice, ColumnarCompression::ZSTD, 3, enc_kind);
        ASSERT_TRUE(enc_res.ok())
            << "type=" << col_type.Name() << " enc=" << int(enc_kind);
        const EncodedMiniBlock& enc = enc_res.value();

        auto verify_row = [&](const Vector& vec, uint32_t out_slot,
                              uint32_t src_row) {
          if (with_nulls && valid[src_row] == 0) {
            ASSERT_TRUE(vec.IsNull(out_slot))
                << col_type.Name() << " slot=" << out_slot;
            return;
          }
          ASSERT_FALSE(vec.IsNull(out_slot))
              << col_type.Name() << " slot=" << out_slot;
          switch (col_type.id) {
            case TypeId::BOOLEAN:
              EXPECT_EQ(vec.GetBool(out_slot), bools[src_row] != 0);
              break;
            case TypeId::INT4:
              EXPECT_EQ(vec.GetInt4(out_slot), i32s[src_row]);
              break;
            case TypeId::DATE:
              EXPECT_EQ(vec.GetDate(out_slot), i32s[src_row]);
              break;
            case TypeId::INT8:
              EXPECT_EQ(vec.GetInt8(out_slot), i64s[src_row]);
              break;
            case TypeId::TIMESTAMP:
              EXPECT_EQ(vec.GetTimestamp(out_slot), i64s[src_row]);
              break;
            case TypeId::TIMESTAMPTZ:
              EXPECT_EQ(vec.GetTimestampTz(out_slot), i64s[src_row]);
              break;
            case TypeId::FLOAT8:
              EXPECT_EQ(std::bit_cast<uint64_t>(vec.GetFloat8(out_slot)),
                        u64s[src_row]);
              break;
            case TypeId::NUMERIC:
              EXPECT_EQ(vec.GetNumeric(out_slot), i128s[src_row]);
              break;
            case TypeId::INTERVAL:
              EXPECT_EQ(vec.GetInterval(out_slot), intervals[src_row]);
              break;
            case TypeId::UUID:
              EXPECT_EQ(vec.GetUuid(out_slot), uuids[src_row]);
              break;
            default:
              FAIL() << "Unexpected type";
          }
        };

        // Mode A: Full Mini-Block decode (`optional_sel == nullptr`) with both
        // `scratch == nullptr` and `reused_scratch`.
        for (PaxDecodeScratch* sc :
             {static_cast<PaxDecodeScratch*>(nullptr), &reused_scratch}) {
          Vector out(col_type, kRows);
          ASSERT_TRUE(DecodePaxMiniBlockToVector(
                          enc.meta, col_type, enc.payload, &out, nullptr, 0, sc)
                          .ok());
          for (uint32_t r = 0; r < kRows; ++r) {
            verify_row(out, r, r);
          }
        }

        // Mode B: Identity SelectionVector subset (`empty` sel, `sel_count < kRows`).
        for (PaxDecodeScratch* sc :
             {static_cast<PaxDecodeScratch*>(nullptr), &reused_scratch}) {
          SelectionVector id_sel;
          constexpr uint32_t kSub = 37;
          Vector out(col_type, kSub);
          ASSERT_TRUE(DecodePaxMiniBlockToVector(enc.meta, col_type,
                                                 enc.payload, &out, &id_sel,
                                                 kSub, sc)
                          .ok());
          for (uint32_t r = 0; r < kSub; ++r) {
            verify_row(out, r, r);
          }
        }

        // Mode C: Late Materialization (`optional_sel` hitting NULL & non-NULL).
        for (PaxDecodeScratch* sc :
             {static_cast<PaxDecodeScratch*>(nullptr), &reused_scratch}) {
          SelectionVector sel{{0, 1, 2, 3, 6, 11, 12, 64, 99, 129}};
          Vector out(col_type, sel.size());
          ASSERT_TRUE(DecodePaxMiniBlockToVector(
                          enc.meta, col_type, enc.payload, &out, &sel,
                          static_cast<uint32_t>(sel.size()), sc)
                          .ok());
          for (uint32_t k = 0; k < sel.size(); ++k) {
            verify_row(out, k, sel.indices[k]);
          }
        }
      }
    }
  }

  // Verify BOOLEAN normalization (`!= 0 -> 1`) on raw non-canonical PLAIN bytes.
  {
    const std::string raw_bools("\x00\x01\x02\x7F\xFF", 5);
    MiniBlockMeta meta;
    meta.row_count = 5;
    meta.null_count = 0;
    meta.encoding = PaxEncoding::PLAIN;
    meta.compression = ColumnarCompression::NONE;
    meta.uncompressed_size = 5;
    meta.compressed_size = 5;
    meta.checksum_xxh3 = HashBytes64(raw_bools);

    Vector out(LogicalType{TypeId::BOOLEAN}, 5);
    ASSERT_TRUE(DecodePaxMiniBlockToVector(meta, LogicalType{TypeId::BOOLEAN},
                                           raw_bools, &out)
                    .ok());
    const uint8_t* raw_out = out.GetData<uint8_t>();
    EXPECT_EQ(raw_out[0], 0u);
    EXPECT_EQ(raw_out[1], 1u);
    EXPECT_EQ(raw_out[2], 1u);
    EXPECT_EQ(raw_out[3], 1u);
    EXPECT_EQ(raw_out[4], 1u);
  }
}

}  // namespace
}  // namespace rocksql
