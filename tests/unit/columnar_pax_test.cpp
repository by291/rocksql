// =============================================================================
// tests/unit/columnar_pax_test.cpp — Native PAX Codec, ZoneMap, Late
//                                    Materialization, Evolution & Integrity Tests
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

namespace rocksql {
namespace {

namespace fs = std::filesystem;

class TempDirGuard {
 public:
  explicit TempDirGuard(const std::string& prefix) {
    static std::atomic<uint64_t> counter{0};
    path_ = fs::temp_directory_path() /
            (prefix + "_" + std::to_string(++counter) + "_" +
             std::to_string(static_cast<uint64_t>(::getpid())));
    fs::create_directories(path_);
  }

  ~TempDirGuard() {
    std::error_code ec;
    fs::remove_all(path_, ec);
  }

  [[nodiscard]] std::string File(const std::string& name) const {
    return (path_ / name).string();
  }

 private:
  fs::path path_;
};

// Helper creating a `PushedColumnPredicate` and populating its MemComparable
// encodings with strict type/scale validation.
PushedColumnPredicate MakePred(uint32_t col_idx, uint32_t col_id,
                               const LogicalType& col_type, ScanPredOp op,
                               Value lo = Value::Null(),
                               Value hi = Value::Null(),
                               std::vector<Value> in_vals = {}) {
  PushedColumnPredicate pred;
  pred.col_idx = col_idx;
  pred.col_id = col_id;
  pred.op = op;
  pred.literal = std::move(lo);
  pred.literal_hi = std::move(hi);
  pred.in_values = std::move(in_vals);
  const Status st = PopulatePushedPredicateEncodings(col_type, &pred);
  EXPECT_TRUE(st.ok()) << st.message();
  return pred;
}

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

Value MakeJsonbValue(std::string_view json_text) {
  auto res = Value::ParseFromText(TypeId::JSONB, json_text);
  EXPECT_TRUE(res.ok()) << res.status().message();
  return std::move(res).value();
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
// 3. Exact ZoneMap Pruning Across All 10 ScanPredOps, RuntimeFilters & Edge Cases
// =============================================================================

TEST(ColumnarPaxTest, ZoneMapPruningAllOpsNullsWideValuesAndRuntimeFilters) {
  TempDirGuard tmp("pax_zonemap");
  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 20;
  tbl->storage_id = 20;
  tbl->schema_name = "public";
  tbl->table_name = "zm_tbl";
  tbl->columns = {
      ColumnDef{0, "id", LogicalType{TypeId::INT4}, false},
      ColumnDef{1, "val", LogicalType{TypeId::INT4}, true},
      ColumnDef{2, "const_col", LogicalType{TypeId::INT4}, true},
      ColumnDef{3, "all_null", LogicalType{TypeId::INT4}, true},
      ColumnDef{4, "wide_text", LogicalType{TypeId::TEXT}, true},
  };
  tbl->pk_col_indices = {0};

  // RowGroup 0: id in [10, 19], val in [100, 109] (with 1 NULL at row 0),
  //             const_col == 77 (all non-NULL), all_null == NULL,
  //             wide_text has a 200-byte string (> 128B cap -> has_zone_map=false).
  // RowGroup 1: id in [20, 29], val in [200, 209] (0 NULLs),
  //             const_col == 88 (with NULLs), all_null == NULL,
  //             wide_text has short strings (<= 128B -> has_zone_map=true).
  const std::string path = tmp.File("zm.pax");
  PaxWriterOptions opts;
  opts.row_group_target_rows = 10;
  opts.mini_block_rows = 10;

  {
    PaxSegmentWriter writer(tbl, 1, path, opts);
    ASSERT_TRUE(writer.Open().ok());

    for (int32_t i = 0; i < 10; ++i) {
      std::string pk;
      KeyCodec::EncodeValueAsc(Value::MakeInt4(10 + i), &pk);
      std::vector<Value> row = {
          Value::MakeInt4(10 + i),
          (i == 0) ? Value::Null(TypeId::INT4) : Value::MakeInt4(100 + i),
          Value::MakeInt4(77),
          Value::Null(TypeId::INT4),
          Value::MakeText(i == 5 ? std::string(200, 'x') : "short"),
      };
      ASSERT_TRUE(writer.AppendRow(pk, 1, row).ok());
    }

    for (int32_t i = 0; i < 10; ++i) {
      std::string pk;
      KeyCodec::EncodeValueAsc(Value::MakeInt4(20 + i), &pk);
      std::vector<Value> row = {
          Value::MakeInt4(20 + i),
          Value::MakeInt4(200 + i),
          (i % 2 == 0) ? Value::Null(TypeId::INT4) : Value::MakeInt4(88),
          Value::Null(TypeId::INT4),
          Value::MakeText("short_" + std::to_string(i)),
      };
      ASSERT_TRUE(writer.AppendRow(pk, 2, row).ok());
    }

    ASSERT_TRUE(writer.Finish().ok());
  }

  auto reader = PaxSegmentReader::Open(path).value();
  ASSERT_EQ(reader->RowGroupCount(), 2u);

  const LogicalType i4{TypeId::INT4};
  const LogicalType txt{TypeId::TEXT};

  // Verify metadata invariants for all-NULL and >128B wide column.
  const ColumnZoneMap& rg0_all_null = reader->FindColumn(0, 3)->zone_map;
  EXPECT_FALSE(rg0_all_null.has_zone_map);
  EXPECT_FALSE(rg0_all_null.has_non_null);
  EXPECT_EQ(rg0_all_null.null_count, 10u);
  EXPECT_EQ(reader->FindColumn(0, 3)->mini_blocks[0].compressed_size, 0u);

  const ColumnZoneMap& rg0_wide = reader->FindColumn(0, 4)->zone_map;
  EXPECT_FALSE(rg0_wide.has_zone_map);
  EXPECT_TRUE(rg0_wide.has_non_null);
  EXPECT_TRUE(rg0_wide.min_encoded_key.empty());

  const ColumnZoneMap& rg1_wide = reader->FindColumn(1, 4)->zone_map;
  EXPECT_TRUE(rg1_wide.has_zone_map);
  EXPECT_TRUE(rg1_wide.has_non_null);

  // EQ
  {
    auto p = MakePred(1, 1, i4, ScanPredOp::EQ, Value::MakeInt4(105));
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p, 1}), ZoneMapPruneResult::KEEP);
    EXPECT_EQ(reader->CanPruneRowGroup(1, {&p, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);
  }

  // NE: prunes ONLY when min == max == lo (even if nulls exist, since NULL != x
  // is falsy), and MUST NOT prune when min != max!
  {
    auto p77 = MakePred(2, 2, i4, ScanPredOp::NE, Value::MakeInt4(77));
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p77, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);
    EXPECT_EQ(reader->CanPruneRowGroup(1, {&p77, 1}), ZoneMapPruneResult::KEEP);

    auto p88 = MakePred(2, 2, i4, ScanPredOp::NE, Value::MakeInt4(88));
    // RG1 has NULLs and 88s; every row fails `const_col != 88` -> prunes!
    EXPECT_EQ(reader->CanPruneRowGroup(1, {&p88, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);

    auto p_range = MakePred(0, 0, i4, ScanPredOp::NE, Value::MakeInt4(10));
    // RG0 has id in [10, 19]: min == 10 != max == 19 -> MUST NOT prune!
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_range, 1}),
              ZoneMapPruneResult::KEEP);
  }

  // LT / LE / GT / GE
  {
    auto p_lt = MakePred(0, 0, i4, ScanPredOp::LT, Value::MakeInt4(20));
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_lt, 1}),
              ZoneMapPruneResult::KEEP);
    EXPECT_EQ(reader->CanPruneRowGroup(1, {&p_lt, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);

    auto p_le = MakePred(0, 0, i4, ScanPredOp::LE, Value::MakeInt4(19));
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_le, 1}),
              ZoneMapPruneResult::KEEP);
    EXPECT_EQ(reader->CanPruneRowGroup(1, {&p_le, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);

    auto p_gt = MakePred(0, 0, i4, ScanPredOp::GT, Value::MakeInt4(19));
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_gt, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);
    EXPECT_EQ(reader->CanPruneRowGroup(1, {&p_gt, 1}),
              ZoneMapPruneResult::KEEP);

    auto p_ge = MakePred(0, 0, i4, ScanPredOp::GE, Value::MakeInt4(20));
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_ge, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);
    EXPECT_EQ(reader->CanPruneRowGroup(1, {&p_ge, 1}),
              ZoneMapPruneResult::KEEP);
  }

  // BETWEEN (normal & inverted)
  {
    auto p_btw = MakePred(1, 1, i4, ScanPredOp::BETWEEN, Value::MakeInt4(150),
                          Value::MakeInt4(199));
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_btw, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);
    EXPECT_EQ(reader->CanPruneRowGroup(1, {&p_btw, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);

    auto p_hit = MakePred(1, 1, i4, ScanPredOp::BETWEEN, Value::MakeInt4(109),
                          Value::MakeInt4(150));
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_hit, 1}),
              ZoneMapPruneResult::KEEP);

    auto p_inv = MakePred(1, 1, i4, ScanPredOp::BETWEEN, Value::MakeInt4(205),
                          Value::MakeInt4(201));
    EXPECT_EQ(reader->CanPruneRowGroup(1, {&p_inv, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);
  }

  // IN_LIST
  {
    auto p_in = MakePred(
        0, 0, i4, ScanPredOp::IN_LIST, Value::Null(), Value::Null(),
        {Value::MakeInt4(5), Value::Null(TypeId::INT4), Value::MakeInt4(25)});
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_in, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);
    EXPECT_EQ(reader->CanPruneRowGroup(1, {&p_in, 1}),
              ZoneMapPruneResult::KEEP);
  }

  // IS_NULL & IS_NOT_NULL
  {
    // `val`: RG0 has 1 NULL, RG1 has 0 NULLs.
    auto p_is_null = MakePred(1, 1, i4, ScanPredOp::IS_NULL);
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_is_null, 1}),
              ZoneMapPruneResult::KEEP);
    EXPECT_EQ(reader->CanPruneRowGroup(1, {&p_is_null, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);

    // `all_null`: IS_NULL MUST NEVER prune an all-NULL RowGroup!
    auto p_all_null_is_null = MakePred(3, 3, i4, ScanPredOp::IS_NULL);
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_all_null_is_null, 1}),
              ZoneMapPruneResult::KEEP);

    // `all_null`: IS_NOT_NULL and EQ MUST prune an all-NULL RowGroup!
    auto p_all_null_not_null = MakePred(3, 3, i4, ScanPredOp::IS_NOT_NULL);
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_all_null_not_null, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);

    auto p_all_null_eq = MakePred(3, 3, i4, ScanPredOp::EQ, Value::MakeInt4(1));
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_all_null_eq, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);
  }

  // Wide column (`> 128 B` -> `has_zone_map == false`): NEVER falsely prunes!
  {
    auto p_wide =
        MakePred(4, 4, txt, ScanPredOp::EQ, Value::MakeText("zzzz_not_there"));
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_wide, 1}),
              ZoneMapPruneResult::KEEP);
    EXPECT_EQ(reader->CanPruneRowGroup(1, {&p_wide, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);
  }

  // PushedRuntimeFilter pruning (`always_false`, min/max bounds, all-NULL).
  {
    PushedRuntimeFilter rf_false;
    rf_false.always_false = true;
    EXPECT_EQ(reader->CanPruneRowGroup(0, {}, {&rf_false, 1}),
              ZoneMapPruneResult::PRUNED_BY_RUNTIME_FILTER);

    PushedRuntimeFilter rf_range;
    rf_range.col_idx = 0;
    rf_range.col_id = 0;
    std::string min_k;
    std::string max_k;
    KeyCodec::EncodeValueAsc(Value::MakeInt4(21), &min_k);
    KeyCodec::EncodeValueAsc(Value::MakeInt4(25), &max_k);
    rf_range.encoded_min_key = min_k;
    rf_range.encoded_max_key = max_k;

    EXPECT_EQ(reader->CanPruneRowGroup(0, {}, {&rf_range, 1}),
              ZoneMapPruneResult::PRUNED_BY_RUNTIME_FILTER);
    EXPECT_EQ(reader->CanPruneRowGroup(1, {}, {&rf_range, 1}),
              ZoneMapPruneResult::KEEP);
  }

  // Strict NUMERIC scale mismatch check & NULL non-encoding guard.
  {
    PushedColumnPredicate bad;
    bad.col_idx = 0;
    bad.col_id = 0;
    bad.op = ScanPredOp::EQ;
    bad.literal = Value::MakeNumeric(1234, 10, 3);
    const Status st =
        PopulatePushedPredicateEncodings(LogicalType::Numeric(10, 2), &bad);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::DATATYPE_MISMATCH);

    PushedColumnPredicate null_pred;
    null_pred.col_idx = 0;
    null_pred.col_id = 0;
    null_pred.op = ScanPredOp::EQ;
    null_pred.literal = Value::Null(TypeId::INT4);
    ASSERT_TRUE(
        PopulatePushedPredicateEncodings(LogicalType{TypeId::INT4}, &null_pred)
            .ok());
    EXPECT_TRUE(null_pred.encoded_lo.empty());
  }
}

// =============================================================================
// 4. Mini-Block Late Materialization & `EvalPushedPredicateOnVector`
// =============================================================================

TEST(ColumnarPaxTest, MiniBlockLateMaterializationSkipsWidePayloadBytes) {
  TempDirGuard tmp("pax_late_mat");
  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 30;
  tbl->storage_id = 30;
  tbl->schema_name = "public";
  tbl->table_name = "wide_tbl";
  tbl->columns = {
      ColumnDef{0, "id", LogicalType{TypeId::INT4}, false},
      ColumnDef{1, "filter_col", LogicalType{TypeId::INT4}, true},
      ColumnDef{2, "wide_payload", LogicalType{TypeId::TEXT}, true},
  };
  tbl->pk_col_indices = {0};

  // 1 RowGroup of 192 rows split into 3 Mini-Blocks of 64 rows:
  //   MB 0 (rows   0..63): filter_col in [0, 63]
  //   MB 1 (rows  64..127): filter_col == 999 only at rows 70 and 120!
  //   MB 2 (rows 128..191): filter_col in [0, 63]
  const std::string path = tmp.File("late_mat.pax");
  PaxWriterOptions opts;
  opts.row_group_target_rows = 192;
  opts.mini_block_rows = 64;
  opts.compression = ColumnarCompression::LZ4;

  {
    PaxSegmentWriter writer(tbl, 1, path, opts);
    ASSERT_TRUE(writer.Open().ok());
    for (int32_t i = 0; i < 192; ++i) {
      std::string pk;
      KeyCodec::EncodeValueAsc(Value::MakeInt4(i), &pk);
      const int32_t fval = (i == 70 || i == 120) ? 999 : (i % 64);
      std::string wide(2048, static_cast<char>('A' + (i % 26)));
      wide += "_row_" + std::to_string(i);
      std::vector<Value> row = {Value::MakeInt4(i), Value::MakeInt4(fval),
                                Value::MakeText(std::move(wide))};
      ASSERT_TRUE(writer.AppendRow(pk, 1, row).ok());
    }
    ASSERT_TRUE(writer.Finish().ok());
  }

  auto reader = PaxSegmentReader::Open(path).value();
  ASSERT_EQ(reader->RowGroupCount(), 1u);
  ASSERT_EQ(reader->RowGroup(0).MiniBlockCount(), 3u);

  const PushedColumnPredicate pred = MakePred(
      1, 1, LogicalType{TypeId::INT4}, ScanPredOp::EQ, Value::MakeInt4(999));

  uint64_t payload_bytes_read_mb0 = 0;
  uint64_t payload_bytes_read_mb1 = 0;
  uint64_t payload_bytes_read_mb2 = 0;
  std::vector<std::string> surviving_payloads;

  for (uint32_t mb = 0; mb < 3; ++mb) {
    Vector filter_vec(LogicalType{TypeId::INT4}, 64);
    ASSERT_TRUE(reader
                    ->DecodeMiniBlockColumn(0, mb, 1, LogicalType{TypeId::INT4},
                                            &filter_vec)
                    .ok());

    SelectionVector sel;
    uint32_t sel_count = 64;
    EvalPushedPredicateOnVector(pred, filter_vec, 64, &sel, &sel_count);

    Vector payload_vec(LogicalType{TypeId::TEXT}, sel_count);
    uint64_t* counter = (mb == 0) ? &payload_bytes_read_mb0
                                  : ((mb == 1) ? &payload_bytes_read_mb1
                                               : &payload_bytes_read_mb2);

    ASSERT_TRUE(reader
                    ->DecodeMiniBlockColumn(0, mb, 2, LogicalType{TypeId::TEXT},
                                            &payload_vec, &sel, sel_count,
                                            std::nullopt, counter)
                    .ok());

    for (uint32_t k = 0; k < sel_count; ++k) {
      surviving_payloads.emplace_back(payload_vec.GetText(k));
    }
  }

  // MB 0 and MB 2 had zero matching rows -> ZERO bytes read from `wide_payload`!
  EXPECT_EQ(payload_bytes_read_mb0, 0u);
  EXPECT_GT(payload_bytes_read_mb1, 0u);
  EXPECT_EQ(payload_bytes_read_mb2, 0u);

  ASSERT_EQ(surviving_payloads.size(), 2u);
  EXPECT_TRUE(surviving_payloads[0].ends_with("_row_70"));
  EXPECT_TRUE(surviving_payloads[1].ends_with("_row_120"));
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
// 7. `EvalPushedPredicateOnVector` Across All Ops, FLOAT8 NaN/-0.0, JSONB &
//    Chained Selection Narrowing
// =============================================================================

TEST(ColumnarPaxTest, EvalPushedPredicateOnVectorAllOpsAndSpecialTypes) {
  // 7a. INT4 with NULLs across EQ, NE, LT, LE, GT, GE, IS_NULL, IS_NOT_NULL,
  //     BETWEEN, IN_LIST, and chained selections.
  const LogicalType i4{TypeId::INT4};
  Vector v_int(i4, 6);
  v_int.SetInt4(0, 10);
  v_int.SetNull(1);
  v_int.SetInt4(2, 20);
  v_int.SetInt4(3, 30);
  v_int.SetNull(4);
  v_int.SetInt4(5, 40);

  auto run_eval = [&](const Vector& vec, uint32_t n,
                      const PushedColumnPredicate& pred) {
    SelectionVector sel;
    uint32_t cnt = n;
    EvalPushedPredicateOnVector(pred, vec, n, &sel, &cnt);
    std::vector<uint32_t> out;
    out.reserve(cnt);
    for (uint32_t i = 0; i < cnt; ++i) {
      out.push_back(sel.get_index(i));
    }
    return out;
  };

  EXPECT_EQ(run_eval(v_int, 6, MakePred(0, 0, i4, ScanPredOp::IS_NULL)),
            (std::vector<uint32_t>{1, 4}));
  EXPECT_EQ(run_eval(v_int, 6, MakePred(0, 0, i4, ScanPredOp::IS_NOT_NULL)),
            (std::vector<uint32_t>{0, 2, 3, 5}));
  EXPECT_EQ(run_eval(v_int, 6,
                     MakePred(0, 0, i4, ScanPredOp::EQ, Value::MakeInt4(20))),
            (std::vector<uint32_t>{2}));
  EXPECT_EQ(run_eval(v_int, 6,
                     MakePred(0, 0, i4, ScanPredOp::NE, Value::MakeInt4(20))),
            (std::vector<uint32_t>{0, 3, 5}));
  EXPECT_EQ(run_eval(v_int, 6,
                     MakePred(0, 0, i4, ScanPredOp::LT, Value::MakeInt4(30))),
            (std::vector<uint32_t>{0, 2}));
  EXPECT_EQ(run_eval(v_int, 6,
                     MakePred(0, 0, i4, ScanPredOp::LE, Value::MakeInt4(30))),
            (std::vector<uint32_t>{0, 2, 3}));
  EXPECT_EQ(run_eval(v_int, 6,
                     MakePred(0, 0, i4, ScanPredOp::GT, Value::MakeInt4(20))),
            (std::vector<uint32_t>{3, 5}));
  EXPECT_EQ(run_eval(v_int, 6,
                     MakePred(0, 0, i4, ScanPredOp::GE, Value::MakeInt4(20))),
            (std::vector<uint32_t>{2, 3, 5}));
  EXPECT_EQ(run_eval(v_int, 6,
                     MakePred(0, 0, i4, ScanPredOp::BETWEEN,
                              Value::MakeInt4(15), Value::MakeInt4(35))),
            (std::vector<uint32_t>{2, 3}));
  EXPECT_EQ(run_eval(v_int, 6,
                     MakePred(0, 0, i4, ScanPredOp::IN_LIST, Value::Null(),
                              Value::Null(),
                              {Value::MakeInt4(10), Value::Null(TypeId::INT4),
                               Value::MakeInt4(40)})),
            (std::vector<uint32_t>{0, 5}));

  // Chained selection narrowing: GE 20 -> {2, 3, 5}, then LE 30 -> {2, 3}.
  {
    SelectionVector sel;
    uint32_t cnt = 6;
    EvalPushedPredicateOnVector(
        MakePred(0, 0, i4, ScanPredOp::GE, Value::MakeInt4(20)), v_int, 6, &sel,
        &cnt);
    ASSERT_EQ(cnt, 3u);
    EvalPushedPredicateOnVector(
        MakePred(0, 0, i4, ScanPredOp::LE, Value::MakeInt4(30)), v_int, 6, &sel,
        &cnt);
    ASSERT_EQ(cnt, 2u);
    EXPECT_EQ(sel.get_index(0), 2u);
    EXPECT_EQ(sel.get_index(1), 3u);
  }

  // 7b. FLOAT8 PostgreSQL total order: `-0.0 == +0.0`, `NaN == NaN`,
  //     `NaN > +Inf`.
  const LogicalType f8{TypeId::FLOAT8};
  Vector v_f8(f8, 4);
  v_f8.SetFloat8(0, -0.0);
  v_f8.SetFloat8(1, +0.0);
  v_f8.SetFloat8(2, +std::numeric_limits<double>::infinity());
  v_f8.SetFloat8(3, std::numeric_limits<double>::quiet_NaN());

  EXPECT_EQ(
      run_eval(v_f8, 4,
               MakePred(0, 0, f8, ScanPredOp::EQ, Value::MakeFloat8(+0.0))),
      (std::vector<uint32_t>{0, 1}));
  EXPECT_EQ(
      run_eval(
          v_f8, 4,
          MakePred(0, 0, f8, ScanPredOp::GT,
                   Value::MakeFloat8(std::numeric_limits<double>::infinity()))),
      (std::vector<uint32_t>{3}));
  EXPECT_EQ(run_eval(v_f8, 4,
                     MakePred(0, 0, f8, ScanPredOp::EQ,
                              Value::MakeFloat8(
                                  std::numeric_limits<double>::quiet_NaN()))),
            (std::vector<uint32_t>{3}));

  // 7c. JSONB canonical comparison (`1 == 1.0`, numeric ordering).
  const LogicalType jb{TypeId::JSONB};
  Vector v_jb(jb, 3);
  v_jb.SetValue(0, MakeJsonbValue("1"));
  v_jb.SetValue(1, MakeJsonbValue("1.0"));
  v_jb.SetValue(2, MakeJsonbValue("2"));
  EXPECT_EQ(
      run_eval(v_jb, 3,
               MakePred(0, 0, jb, ScanPredOp::EQ, MakeJsonbValue("1.00"))),
      (std::vector<uint32_t>{0, 1}));

  // 7d. CONSTANT and DICTIONARY Vector layouts in `EvalPushedPredicateOnVector`.
  {
    Vector v_const(Value::MakeInt4(77));
    EXPECT_EQ(run_eval(v_const, 5,
                       MakePred(0, 0, i4, ScanPredOp::EQ, Value::MakeInt4(77))),
              (std::vector<uint32_t>{0, 1, 2, 3, 4}));
    EXPECT_EQ(run_eval(v_const, 5,
                       MakePred(0, 0, i4, ScanPredOp::EQ, Value::MakeInt4(99))),
              (std::vector<uint32_t>{}));

    Vector v_dict(i4, 6);
    v_dict.ReferenceAndSlice(v_int, SelectionVector{{5, 1, 2, 0}}, 4);
    ASSERT_EQ(v_dict.vector_type(), VectorType::DICTIONARY);
    // Logical rows of `v_dict`: [40, NULL, 20, 10].
    EXPECT_EQ(run_eval(v_dict, 4,
                       MakePred(0, 0, i4, ScanPredOp::GE, Value::MakeInt4(20))),
              (std::vector<uint32_t>{0, 2}));
    EXPECT_EQ(run_eval(v_dict, 4, MakePred(0, 0, i4, ScanPredOp::IS_NULL)),
              (std::vector<uint32_t>{1}));
  }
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
              expected[i] =
                  1'000'000'000ULL + static_cast<uint64_t>(i) * 1'000'000ULL +
                  (i % 5u);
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

TEST(ColumnarPaxTest, SpatialZoneMapParityGatesAndPruning) {
  const SpatialZoneMap base_zm{
      .bbox = BBox2D{0.0, 0.0, 10.0, 10.0},
      .uniform_srid = 4326,
      .has_bbox = true,
      .has_empty = false,
  };

  PushedSpatialPredicate disjoint_sp{};
  disjoint_sp.query_boxes[0] = BBox2D{20.0, 20.0, 30.0, 30.0};
  disjoint_sp.box_count = 1;
  disjoint_sp.query_srid = 4326;

  // Legacy block without spatial ZoneMap metadata never passes or prunes.
  EXPECT_FALSE(SpatialZoneMapPassesParityGates(base_zm, /*has_zm=*/false, 0,
                                               disjoint_sp));
  EXPECT_FALSE(
      SpatialZoneMapCanPrune(base_zm, /*has_zm=*/false, 0, disjoint_sp));

  // Trailing fault guard (`require_no_nulls`): blocks with NULLs never prune.
  PushedSpatialPredicate no_null_sp = disjoint_sp;
  no_null_sp.require_no_nulls = true;
  EXPECT_FALSE(SpatialZoneMapPassesParityGates(base_zm, true, 1, no_null_sp));
  EXPECT_FALSE(SpatialZoneMapCanPrune(base_zm, true, 1, no_null_sp));
  EXPECT_TRUE(SpatialZoneMapPassesParityGates(base_zm, true, 0, no_null_sp));
  EXPECT_TRUE(SpatialZoneMapCanPrune(base_zm, true, 0, no_null_sp));

  // SRID mismatch and mixed SRID (-1) never pass parity gates or prune.
  SpatialZoneMap srid_3857_zm = base_zm;
  srid_3857_zm.uniform_srid = 3857;
  EXPECT_FALSE(
      SpatialZoneMapPassesParityGates(srid_3857_zm, true, 0, disjoint_sp));
  EXPECT_FALSE(SpatialZoneMapCanPrune(srid_3857_zm, true, 0, disjoint_sp));

  SpatialZoneMap mixed_zm = base_zm;
  mixed_zm.uniform_srid = -1;
  EXPECT_FALSE(SpatialZoneMapPassesParityGates(mixed_zm, true, 0, disjoint_sp));
  EXPECT_FALSE(SpatialZoneMapCanPrune(mixed_zm, true, 0, disjoint_sp));

  // Unspecified SRID (0) in block or query passes parity gates.
  SpatialZoneMap srid_0_zm = base_zm;
  srid_0_zm.uniform_srid = 0;
  EXPECT_TRUE(SpatialZoneMapCanPrune(srid_0_zm, true, 0, disjoint_sp));

  PushedSpatialPredicate query_srid_0_sp = disjoint_sp;
  query_srid_0_sp.query_srid = 0;
  EXPECT_TRUE(SpatialZoneMapCanPrune(mixed_zm, true, 0, query_srid_0_sp));

  // Geographic bounds parity (`ST_DWithinSphere`).
  PushedSpatialPredicate geo_sp = disjoint_sp;
  geo_sp.require_geographic_bounds = true;
  geo_sp.query_srid = 0;
  EXPECT_TRUE(SpatialZoneMapCanPrune(base_zm, true, 0, geo_sp));
  EXPECT_TRUE(SpatialZoneMapCanPrune(srid_0_zm, true, 0, geo_sp));
  EXPECT_FALSE(SpatialZoneMapPassesParityGates(srid_3857_zm, true, 0, geo_sp));
  EXPECT_FALSE(SpatialZoneMapCanPrune(srid_3857_zm, true, 0, geo_sp));
  EXPECT_FALSE(SpatialZoneMapPassesParityGates(mixed_zm, true, 0, geo_sp));

  SpatialZoneMap bad_lon_zm = base_zm;
  bad_lon_zm.bbox = BBox2D{185.0, 0.0, 200.0, 10.0};
  EXPECT_FALSE(SpatialZoneMapPassesParityGates(bad_lon_zm, true, 0, geo_sp));
  EXPECT_FALSE(SpatialZoneMapCanPrune(bad_lon_zm, true, 0, geo_sp));

  // Geographic bounds parity with NaN coordinate never passes.
  SpatialZoneMap nan_lon_zm = base_zm;
  nan_lon_zm.bbox =
      BBox2D{std::numeric_limits<double>::quiet_NaN(), 0.0, 1.0, 1.0};
  EXPECT_FALSE(SpatialZoneMapPassesParityGates(nan_lon_zm, true, 0, geo_sp));
  EXPECT_FALSE(SpatialZoneMapCanPrune(nan_lon_zm, true, 0, geo_sp));

  // `ST_Equals(EMPTY)` guard: passes fault-parity gates (so another disjoint
  // conjunct in the same AND can still prune), yet is NOT itself disjoint when
  // `zm.has_empty == true`.
  PushedSpatialPredicate eq_empty_sp{};
  eq_empty_sp.box_count = 0;
  eq_empty_sp.allow_empty_match = true;
  SpatialZoneMap with_empty_zm = base_zm;
  with_empty_zm.has_empty = true;
  EXPECT_TRUE(
      SpatialZoneMapPassesParityGates(with_empty_zm, true, 0, eq_empty_sp));
  EXPECT_FALSE(SpatialZoneMapIsDisjoint(with_empty_zm, eq_empty_sp));
  EXPECT_FALSE(SpatialZoneMapCanPrune(with_empty_zm, true, 0, eq_empty_sp));
  EXPECT_TRUE(SpatialZoneMapIsDisjoint(base_zm, eq_empty_sp));
  EXPECT_TRUE(SpatialZoneMapCanPrune(base_zm, true, 0, eq_empty_sp));

  // Multi-predicate AND: `ST_Equals(g1, EMPTY)` passes parity gates even when
  // `zm1.has_empty == true`, so a second disjoint conjunct can still prune.
  const bool multi_and_parity =
      SpatialZoneMapPassesParityGates(with_empty_zm, true, 0, eq_empty_sp) &&
      SpatialZoneMapPassesParityGates(base_zm, true, 0, disjoint_sp);
  const bool multi_and_disjoint =
      SpatialZoneMapIsDisjoint(with_empty_zm, eq_empty_sp) ||
      SpatialZoneMapIsDisjoint(base_zm, disjoint_sp);
  EXPECT_TRUE(multi_and_parity && multi_and_disjoint);

  // All-NULL block (`has_zm && !has_bbox && !has_empty`) prunes cleanly.
  const SpatialZoneMap all_null_zm{};
  EXPECT_TRUE(SpatialZoneMapCanPrune(all_null_zm, true, 128, disjoint_sp));
  EXPECT_TRUE(SpatialZoneMapCanPrune(all_null_zm, true, 128, eq_empty_sp));
  EXPECT_FALSE(SpatialZoneMapCanPrune(all_null_zm, true, 128, no_null_sp));

  // Unsatisfiable predicate (`box_count == 0`, `!allow_empty_match`) prunes.
  PushedSpatialPredicate unsat_sp{};
  unsat_sp.box_count = 0;
  unsat_sp.query_srid = 4326;
  EXPECT_TRUE(SpatialZoneMapCanPrune(base_zm, true, 0, unsat_sp));
  EXPECT_FALSE(SpatialZoneMapCanPrune(mixed_zm, true, 0, unsat_sp));

  // Antimeridian 2-box split pruning.
  PushedSpatialPredicate split_sp{};
  split_sp.query_boxes[0] = BBox2D{179.0, -1.0, 180.0, 1.0};
  split_sp.query_boxes[1] = BBox2D{-180.0, -1.0, -179.0, 1.0};
  split_sp.box_count = 2;
  EXPECT_TRUE(SpatialZoneMapCanPrune(base_zm, true, 0, split_sp));

  SpatialZoneMap east_zm = base_zm;
  east_zm.bbox = BBox2D{179.5, -0.5, 179.8, 0.5};
  EXPECT_FALSE(SpatialZoneMapCanPrune(east_zm, true, 0, split_sp));

  SpatialZoneMap west_zm = base_zm;
  west_zm.bbox = BBox2D{-179.8, -0.5, -179.5, 0.5};
  EXPECT_FALSE(SpatialZoneMapCanPrune(west_zm, true, 0, split_sp));

  // Containment check (`require_block_contains_query`) for CONTAINS/COVERS.
  PushedSpatialPredicate contains_sp{};
  contains_sp.query_boxes[0] = BBox2D{5.0, 5.0, 12.0, 12.0};
  contains_sp.box_count = 1;
  contains_sp.require_block_contains_query = true;
  EXPECT_TRUE(SpatialZoneMapCanPrune(base_zm, true, 0, contains_sp));

  contains_sp.query_boxes[0] = BBox2D{0.0, 0.0, 10.0, 10.0};
  EXPECT_FALSE(SpatialZoneMapCanPrune(base_zm, true, 0, contains_sp));

  contains_sp.query_boxes[0] = BBox2D{2.0, 2.0, 8.0, 8.0};
  EXPECT_FALSE(SpatialZoneMapCanPrune(base_zm, true, 0, contains_sp));

  // Defensive: malformed box_count > 2 refuses to prune.
  PushedSpatialPredicate bad_count_sp = disjoint_sp;
  bad_count_sp.box_count = 3;
  EXPECT_FALSE(SpatialZoneMapIsDisjoint(base_zm, bad_count_sp));
  EXPECT_FALSE(SpatialZoneMapCanPrune(base_zm, true, 0, bad_count_sp));
}

TEST(ColumnarPaxTest, TwoLevelSpatialZoneMapRoundTripAndPruning) {
  TempDirGuard tmp("pax_spatial_zm");
  RootMemoryPool pool;

  auto table = std::make_shared<TableCatalogEntry>();
  table->table_id = 77;
  table->storage_id = 77;
  table->schema_name = "public";
  table->table_name = "spatial_pax";
  table->schema_version = 1;
  table->columns = {
      ColumnDef{0, "id", LogicalType{TypeId::INT4}, false},
      ColumnDef{1, "g1", LogicalType{TypeId::GEOMETRY}, true},
      ColumnDef{2, "g2", LogicalType{TypeId::GEOMETRY}, true},
  };
  table->next_col_id = 3;
  table->pk_col_indices = {0};

  auto make_geom = [](std::string_view ewkt) -> Value {
    auto res = geometry_codec::ParseText(ewkt);
    EXPECT_TRUE(res.ok()) << ewkt << ": " << res.status().message();
    return Value::MakeGeometry(std::move(res).value());
  };

  constexpr uint32_t kRgRows = 1024;
  constexpr uint32_t kMbRows = 128;
  PaxWriterOptions opts;
  opts.row_group_target_rows = kRgRows;
  opts.mini_block_rows = kMbRows;
  opts.fsync_on_finish = false;

  const std::string pax_path = tmp.File("spatial.pax");
  PaxSegmentWriter writer(table, /*segment_id=*/1, pax_path, opts, &pool);
  ASSERT_TRUE(writer.Open().ok());

  for (uint32_t i = 0; i < kRgRows * 2u; ++i) {
    const uint32_t rg = i / kRgRows;
    const uint32_t mb = (i % kRgRows) / kMbRows;
    const uint32_t local = i % kMbRows;
    const double frac = static_cast<double>(local) / static_cast<double>(kMbRows - 1u);

    Value g1 = Value::Null(TypeId::GEOMETRY);
    Value g2 = make_geom("SRID=4326;POINT(0 0)");

    if (rg == 0) {
      if (mb == 0) {
        // Cluster A: Points in [0, 10] x [0, 10], SRID=4326.
        const double x = frac * 10.0;
        g1 = make_geom("SRID=4326;POINT(" + std::to_string(x) + " " +
                       std::to_string(x) + ")");
      } else if (mb == 1) {
        // Cluster B: Polygons spanning [20, 30] x [20, 30], SRID=4326.
        const double x0 = 20.0 + frac * 8.0;
        const double x1 = x0 + 2.0;
        g1 = make_geom("SRID=4326;POLYGON((" + std::to_string(x0) + " " +
                       std::to_string(x0) + "," + std::to_string(x1) + " " +
                       std::to_string(x0) + "," + std::to_string(x1) + " " +
                       std::to_string(x1) + "," + std::to_string(x0) + " " +
                       std::to_string(x1) + "," + std::to_string(x0) + " " +
                       std::to_string(x0) + "))");
      } else if (mb == 2) {
        // All-NULL Mini-Block on `g1`.
        g1 = Value::Null(TypeId::GEOMETRY);
      } else if (mb == 3) {
        // Contains `EMPTY` rows + Points in [40, 50] x [40, 50], SRID=4326.
        if (local == 0) {
          g1 = make_geom("SRID=4326;POINT EMPTY");
        } else {
          const double x = 40.0 + frac * 10.0;
          g1 = make_geom("SRID=4326;POINT(" + std::to_string(x) + " " +
                         std::to_string(x) + ")");
        }
        g2 = make_geom("SRID=4326;POINT(500 500)");
      } else if (mb == 4) {
        // Mixed SRID block via `SRID=3857 POINT EMPTY`.
        if (local == 0) {
          g1 = make_geom("SRID=3857;POINT EMPTY");
        } else {
          g1 = make_geom("SRID=4326;POINT(15 15)");
        }
      } else if (mb == 5) {
        // Out-of-range geographic coordinate (`lon = 200`, SRID=4326).
        g1 = (local == 0) ? make_geom("SRID=4326;POINT(200 10)")
                          : make_geom("SRID=4326;POINT(55 55)");
      } else if (mb == 6) {
        // Cluster D in [60, 70] x [60, 70] with 1 NULL row.
        if (local != 0) {
          const double x = 60.0 + frac * 10.0;
          g1 = make_geom("SRID=4326;POINT(" + std::to_string(x) + " " +
                         std::to_string(x) + ")");
        }
      } else {
        // Cluster E in [80, 90] x [80, 90], zero NULLs.
        const double x = 80.0 + frac * 10.0;
        g1 = make_geom("SRID=4326;POINT(" + std::to_string(x) + " " +
                       std::to_string(x) + ")");
      }
    } else {
      // RowGroup 1: Clean SRID=4326 Points inside [100, 110] x [100, 110].
      const double x = (mb == 0) ? (100.0 + frac * 2.0)
                                 : (mb == 1 ? (105.0 + frac * 2.0)
                                            : (108.0 + frac * 2.0));
      g1 = make_geom("SRID=4326;POINT(" + std::to_string(x) + " " +
                     std::to_string(x) + ")");
      g2 = make_geom("SRID=4326;POINT(10 10)");
    }

    std::string pk;
    KeyCodec::EncodeValueAsc(Value::MakeInt4(static_cast<int32_t>(i)), &pk);
    const Value row[3] = {Value::MakeInt4(static_cast<int32_t>(i)), g1, g2};
    ASSERT_TRUE(writer.AppendRow(pk, 100ULL + i, row).ok());
  }

  auto meta_res = writer.Finish();
  ASSERT_TRUE(meta_res.ok()) << meta_res.status().message();
  ASSERT_EQ(meta_res.value().row_group_count, 2u);

  auto reader_res = PaxSegmentReader::Open(pax_path, &pool);
  ASSERT_TRUE(reader_res.ok()) << reader_res.status().message();
  auto reader = std::move(reader_res).value();

  // Verify RowGroup-level SpatialZoneMaps loaded accurately.
  const ColumnChunkMeta* rg0_g1 = reader->FindColumn(0, 1);
  ASSERT_NE(rg0_g1, nullptr);
  EXPECT_TRUE(rg0_g1->zone_map.has_spatial_zone_map);
  EXPECT_TRUE(rg0_g1->zone_map.spatial_zone_map.has_bbox);
  EXPECT_TRUE(rg0_g1->zone_map.spatial_zone_map.has_empty);
  EXPECT_EQ(rg0_g1->zone_map.spatial_zone_map.uniform_srid, -1);
  EXPECT_DOUBLE_EQ(rg0_g1->zone_map.spatial_zone_map.bbox.min_x, 0.0);
  EXPECT_DOUBLE_EQ(rg0_g1->zone_map.spatial_zone_map.bbox.max_x, 200.0);
  EXPECT_DOUBLE_EQ(rg0_g1->zone_map.spatial_zone_map.bbox.min_y, 0.0);
  EXPECT_DOUBLE_EQ(rg0_g1->zone_map.spatial_zone_map.bbox.max_y, 90.0);

  const ColumnChunkMeta* rg1_g1 = reader->FindColumn(1, 1);
  ASSERT_NE(rg1_g1, nullptr);
  EXPECT_TRUE(rg1_g1->zone_map.has_spatial_zone_map);
  EXPECT_TRUE(rg1_g1->zone_map.spatial_zone_map.has_bbox);
  EXPECT_FALSE(rg1_g1->zone_map.spatial_zone_map.has_empty);
  EXPECT_EQ(rg1_g1->zone_map.spatial_zone_map.uniform_srid, 4326);
  EXPECT_DOUBLE_EQ(rg1_g1->zone_map.spatial_zone_map.bbox.min_x, 100.0);
  EXPECT_DOUBLE_EQ(rg1_g1->zone_map.spatial_zone_map.bbox.max_x, 110.0);

  // Verify Mini-Block SpatialZoneMaps across all clusters.
  ASSERT_EQ(rg0_g1->mini_blocks.size(), 8u);
  EXPECT_TRUE(rg0_g1->mini_blocks[0].has_spatial_zone_map);
  EXPECT_TRUE(rg0_g1->mini_blocks[0].spatial_zone_map.has_bbox);
  EXPECT_FALSE(rg0_g1->mini_blocks[0].spatial_zone_map.has_empty);
  EXPECT_EQ(rg0_g1->mini_blocks[0].spatial_zone_map.uniform_srid, 4326);
  EXPECT_DOUBLE_EQ(rg0_g1->mini_blocks[0].spatial_zone_map.bbox.max_x, 10.0);

  EXPECT_DOUBLE_EQ(rg0_g1->mini_blocks[1].spatial_zone_map.bbox.min_x, 20.0);
  EXPECT_DOUBLE_EQ(rg0_g1->mini_blocks[1].spatial_zone_map.bbox.max_x, 30.0);

  EXPECT_TRUE(rg0_g1->mini_blocks[2].has_spatial_zone_map);
  EXPECT_FALSE(rg0_g1->mini_blocks[2].spatial_zone_map.has_bbox);
  EXPECT_FALSE(rg0_g1->mini_blocks[2].spatial_zone_map.has_empty);
  EXPECT_EQ(rg0_g1->mini_blocks[2].spatial_zone_map.uniform_srid, 0);
  EXPECT_EQ(rg0_g1->mini_blocks[2].null_count, kMbRows);

  EXPECT_TRUE(rg0_g1->mini_blocks[3].has_spatial_zone_map);
  EXPECT_TRUE(rg0_g1->mini_blocks[3].spatial_zone_map.has_empty);
  EXPECT_TRUE(rg0_g1->mini_blocks[3].spatial_zone_map.has_bbox);
  EXPECT_EQ(rg0_g1->mini_blocks[3].spatial_zone_map.uniform_srid, 4326);

  EXPECT_TRUE(rg0_g1->mini_blocks[4].has_spatial_zone_map);
  EXPECT_TRUE(rg0_g1->mini_blocks[4].spatial_zone_map.has_empty);
  EXPECT_EQ(rg0_g1->mini_blocks[4].spatial_zone_map.uniform_srid, -1);

  EXPECT_TRUE(rg0_g1->mini_blocks[5].has_spatial_zone_map);
  EXPECT_DOUBLE_EQ(rg0_g1->mini_blocks[5].spatial_zone_map.bbox.max_x, 200.0);

  EXPECT_EQ(rg0_g1->mini_blocks[6].null_count, 1u);
  EXPECT_EQ(rg0_g1->mini_blocks[7].null_count, 0u);

  // Disjoint SRID=4326 query targeting [21, 22] x [21, 22] (hits only RG 0 MB 1).
  PushedSpatialPredicate q_mb1{};
  q_mb1.col_idx = 1;
  q_mb1.col_id = 1;
  q_mb1.query_boxes[0] = BBox2D{21.0, 21.0, 22.0, 22.0};
  q_mb1.box_count = 1;
  q_mb1.query_srid = 4326;

  // RG 0 kept (mixed SRID -1 blocks RowGroup prune); RG 1 pruned.
  EXPECT_EQ(reader->CanPruneRowGroup(0, {}, {}, table.get(), {&q_mb1, 1}),
            ZoneMapPruneResult::KEEP);
  EXPECT_EQ(reader->CanPruneRowGroup(1, {}, {}, table.get(), {&q_mb1, 1}),
            ZoneMapPruneResult::PRUNED_BY_PREDICATE);

  // Intra-RG 0 Mini-Block pruning:
  //   MB 0 disjoint -> pruned; MB 1 overlaps -> kept; MB 2 all-NULL -> pruned;
  //   MB 3 disjoint -> pruned; MB 4 mixed SRID (-1) -> kept;
  //   MB 5 disjoint SRID=4326 (non-geographic) -> pruned;
  //   MB 6 disjoint -> pruned; MB 7 disjoint -> pruned.
  EXPECT_TRUE(reader->CanPruneMiniBlockSpatial(0, 0, {&q_mb1, 1}, table.get()));
  EXPECT_FALSE(
      reader->CanPruneMiniBlockSpatial(0, 1, {&q_mb1, 1}, table.get()));
  EXPECT_TRUE(reader->CanPruneMiniBlockSpatial(0, 2, {&q_mb1, 1}, table.get()));
  EXPECT_TRUE(reader->CanPruneMiniBlockSpatial(0, 3, {&q_mb1, 1}, table.get()));
  EXPECT_FALSE(
      reader->CanPruneMiniBlockSpatial(0, 4, {&q_mb1, 1}, table.get()));
  EXPECT_TRUE(reader->CanPruneMiniBlockSpatial(0, 5, {&q_mb1, 1}, table.get()));
  EXPECT_TRUE(reader->CanPruneMiniBlockSpatial(0, 6, {&q_mb1, 1}, table.get()));
  EXPECT_TRUE(reader->CanPruneMiniBlockSpatial(0, 7, {&q_mb1, 1}, table.get()));

  // Intra-RG 1 Mini-Block pruning for [105.5, 106.5].
  PushedSpatialPredicate q_rg1_mb1 = q_mb1;
  q_rg1_mb1.query_boxes[0] = BBox2D{105.5, 105.5, 106.5, 106.5};
  EXPECT_TRUE(
      reader->CanPruneMiniBlockSpatial(1, 0, {&q_rg1_mb1, 1}, table.get()));
  EXPECT_FALSE(
      reader->CanPruneMiniBlockSpatial(1, 1, {&q_rg1_mb1, 1}, table.get()));
  EXPECT_TRUE(
      reader->CanPruneMiniBlockSpatial(1, 2, {&q_rg1_mb1, 1}, table.get()));

  // Geographic bounds gate: MB 5 (lon=200) must NOT prune.
  PushedSpatialPredicate q_geo = q_mb1;
  q_geo.query_srid = 0;
  q_geo.require_geographic_bounds = true;
  EXPECT_FALSE(
      reader->CanPruneMiniBlockSpatial(0, 5, {&q_geo, 1}, table.get()));
  EXPECT_TRUE(reader->CanPruneMiniBlockSpatial(0, 0, {&q_geo, 1}, table.get()));

  // Trailing fault guard (`require_no_nulls`): MB 2 (all NULL) and MB 6 (1 NULL)
  // must NOT prune, while MB 7 (0 NULLs) prunes cleanly.
  PushedSpatialPredicate q_no_null = q_mb1;
  q_no_null.require_no_nulls = true;
  EXPECT_FALSE(
      reader->CanPruneMiniBlockSpatial(0, 2, {&q_no_null, 1}, table.get()));
  EXPECT_FALSE(
      reader->CanPruneMiniBlockSpatial(0, 6, {&q_no_null, 1}, table.get()));
  EXPECT_TRUE(
      reader->CanPruneMiniBlockSpatial(0, 7, {&q_no_null, 1}, table.get()));

  // `ST_Equals(EMPTY)` must NOT prune MB 3 (`has_empty == true`), while pruning
  // MB 0 and RG 1.
  PushedSpatialPredicate q_eq_empty{};
  q_eq_empty.col_idx = 1;
  q_eq_empty.col_id = 1;
  q_eq_empty.box_count = 0;
  q_eq_empty.query_srid = 4326;
  q_eq_empty.allow_empty_match = true;
  EXPECT_TRUE(
      reader->CanPruneMiniBlockSpatial(0, 0, {&q_eq_empty, 1}, table.get()));
  EXPECT_FALSE(
      reader->CanPruneMiniBlockSpatial(0, 3, {&q_eq_empty, 1}, table.get()));
  EXPECT_FALSE(
      reader->CanPruneMiniBlockSpatial(0, 4, {&q_eq_empty, 1}, table.get()));
  EXPECT_EQ(reader->CanPruneRowGroup(1, {}, {}, table.get(), {&q_eq_empty, 1}),
            ZoneMapPruneResult::PRUNED_BY_PREDICATE);

  // Two-phase multi-predicate AND:
  //   1. `g2` disjoint + `g1` fails SRID parity on RG 0 / MB 4 -> MUST KEEP.
  PushedSpatialPredicate q_g2_disjoint{};
  q_g2_disjoint.col_idx = 2;
  q_g2_disjoint.col_id = 2;
  q_g2_disjoint.query_boxes[0] = BBox2D{490.0, 490.0, 510.0, 510.0};
  q_g2_disjoint.box_count = 1;
  q_g2_disjoint.query_srid = 4326;
  const PushedSpatialPredicate and_srid_fail[2] = {q_g2_disjoint, q_mb1};
  EXPECT_EQ(reader->CanPruneRowGroup(0, {}, {}, table.get(), and_srid_fail),
            ZoneMapPruneResult::KEEP);
  EXPECT_FALSE(
      reader->CanPruneMiniBlockSpatial(0, 4, and_srid_fail, table.get()));
  EXPECT_TRUE(
      reader->CanPruneMiniBlockSpatial(0, 0, and_srid_fail, table.get()));
  EXPECT_EQ(reader->CanPruneRowGroup(1, {}, {}, table.get(), and_srid_fail),
            ZoneMapPruneResult::PRUNED_BY_PREDICATE);

  //   2. `g2` disjoint + `g1` fails geographic bounds on MB 5 -> MUST KEEP.
  const PushedSpatialPredicate and_geo_fail[2] = {q_g2_disjoint, q_geo};
  EXPECT_FALSE(
      reader->CanPruneMiniBlockSpatial(0, 5, and_geo_fail, table.get()));
  EXPECT_EQ(reader->CanPruneRowGroup(0, {}, {}, table.get(), and_geo_fail),
            ZoneMapPruneResult::KEEP);

  //   3. `g1 ST_Equals(EMPTY)` (passes parity gates, has_empty=true) AND
  //      `g2` disjoint (targets [0, 0], disjoint from MB 3's [500, 500]) ->
  //      `g1` passes parity, `g2` is disjoint -> PRUNED!
  PushedSpatialPredicate q_g2_zero = q_g2_disjoint;
  q_g2_zero.query_boxes[0] = BBox2D{-1.0, -1.0, 1.0, 1.0};
  const PushedSpatialPredicate and_empty_plus_disjoint[2] = {q_eq_empty,
                                                             q_g2_zero};
  EXPECT_TRUE(reader->CanPruneMiniBlockSpatial(0, 3, and_empty_plus_disjoint,
                                               table.get()));

  // Historical `ADD COLUMN` missing geometry column: NULL default prunes iff
  // `table != nullptr`, never when `table == nullptr`.
  auto evolved = std::make_shared<TableCatalogEntry>(*table);
  evolved->columns.push_back(
      ColumnDef{3, "g_added", LogicalType{TypeId::GEOMETRY}, true});
  PushedSpatialPredicate q_missing = q_mb1;
  q_missing.col_idx = 3;
  q_missing.col_id = 3;
  EXPECT_FALSE(
      reader->CanPruneMiniBlockSpatial(1, 0, {&q_missing, 1}, nullptr));
  EXPECT_TRUE(
      reader->CanPruneMiniBlockSpatial(1, 0, {&q_missing, 1}, evolved.get()));

  reader->Close();
  EXPECT_EQ(pool.ColumnarCacheBytes(), 0u);
}

TEST(ColumnarPaxTest, MissingAndCorruptSpatialZoneMapPbFooterValidation) {
  // Verify the v2 PAX format bump rejects legacy v1 footers.
  EXPECT_EQ(kPaxFormatVersion, 2u);
  PaxSegmentFooter v1_footer;
  v1_footer.format_version = 1;
  auto v1_bytes = EncodePaxFooter(v1_footer);
  ASSERT_TRUE(v1_bytes.ok()) << v1_bytes.status().message();
  auto v1_decoded = DecodePaxFooter(v1_bytes.value());
  EXPECT_FALSE(v1_decoded.ok());
  EXPECT_EQ(v1_decoded.status().sql_state(), SqlState::INTERNAL_ERROR);

  // Absent nested `SpatialZoneMapPb` (`has_spatial_zone_map == false`) omits
  // the submessage on the wire, resets coordinates on decode, and never prunes.
  PaxSegmentFooter absent_footer;
  absent_footer.format_version = kPaxFormatVersion;
  RowGroupMeta rg;
  rg.row_group_id = 0;
  rg.row_count = 128;
  rg.mini_block_rows = 128;
  ColumnChunkMeta col;
  col.col_id = 1;
  col.type_id = TypeId::GEOMETRY;
  col.zone_map.has_spatial_zone_map = false;
  col.zone_map.spatial_zone_map = SpatialZoneMap{
      .bbox = BBox2D{0.0, 0.0, 1.0, 1.0},
      .uniform_srid = 4326,
      .has_bbox = true,
      .has_empty = false,
  };
  MiniBlockMeta mb;
  mb.row_count = 128;
  mb.has_spatial_zone_map = false;
  mb.spatial_zone_map = col.zone_map.spatial_zone_map;
  col.mini_blocks.push_back(mb);
  rg.columns.push_back(col);
  absent_footer.row_groups.push_back(rg);

  auto absent_bytes = EncodePaxFooter(absent_footer);
  ASSERT_TRUE(absent_bytes.ok()) << absent_bytes.status().message();
  auto absent_decoded = DecodePaxFooter(absent_bytes.value());
  ASSERT_TRUE(absent_decoded.ok()) << absent_decoded.status().message();
  EXPECT_FALSE(absent_decoded.value()
                   .row_groups[0]
                   .columns[0]
                   .zone_map.has_spatial_zone_map);
  EXPECT_FALSE(absent_decoded.value()
                   .row_groups[0]
                   .columns[0]
                   .mini_blocks[0]
                   .has_spatial_zone_map);

  PushedSpatialPredicate sp{};
  sp.col_idx = 1;
  sp.col_id = 1;
  sp.query_boxes[0] = BBox2D{50.0, 50.0, 60.0, 60.0};
  sp.box_count = 1;
  EXPECT_EQ(EvaluateZoneMapPruning(absent_decoded.value().row_groups[0], {}, {},
                                   nullptr, {&sp, 1}),
            ZoneMapPruneResult::KEEP);

  // Corrupt RowGroup and Mini-Block `SpatialZoneMapPb` bboxes (`NaN`, `+Inf`,
  // inverted X/Y) must be rejected with `SqlState::INTERNAL_ERROR`.
  const std::array<BBox2D, 4> bad_boxes = {{
      BBox2D{std::numeric_limits<double>::quiet_NaN(), 0.0, 1.0, 1.0},
      BBox2D{0.0, 0.0, std::numeric_limits<double>::infinity(), 1.0},
      BBox2D{10.0, 0.0, 5.0, 1.0},
      BBox2D{0.0, 10.0, 1.0, 5.0},
  }};
  for (const BBox2D& bad : bad_boxes) {
    PaxSegmentFooter bad_rg = absent_footer;
    bad_rg.row_groups[0].columns[0].zone_map.has_spatial_zone_map = true;
    bad_rg.row_groups[0].columns[0].zone_map.spatial_zone_map.has_bbox = true;
    bad_rg.row_groups[0].columns[0].zone_map.spatial_zone_map.bbox = bad;
    auto enc_rg = EncodePaxFooter(bad_rg);
    ASSERT_TRUE(enc_rg.ok());
    auto dec_rg = DecodePaxFooter(enc_rg.value());
    EXPECT_FALSE(dec_rg.ok());
    EXPECT_EQ(dec_rg.status().sql_state(), SqlState::INTERNAL_ERROR);

    PaxSegmentFooter bad_mb = absent_footer;
    bad_mb.row_groups[0].columns[0].mini_blocks[0].has_spatial_zone_map = true;
    bad_mb.row_groups[0].columns[0].mini_blocks[0].spatial_zone_map.has_bbox =
        true;
    bad_mb.row_groups[0].columns[0].mini_blocks[0].spatial_zone_map.bbox = bad;
    auto enc_mb = EncodePaxFooter(bad_mb);
    ASSERT_TRUE(enc_mb.ok());
    auto dec_mb = DecodePaxFooter(enc_mb.value());
    EXPECT_FALSE(dec_mb.ok());
    EXPECT_EQ(dec_mb.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  // Corrupt `SpatialZoneMapPb.uniform_srid` values (`-2`, `kMaxGeometrySrid + 1`)
  // must be rejected on both RowGroup and Mini-Block footers.
  const std::array<int32_t, 2> bad_srids = {{-2, kMaxGeometrySrid + 1}};
  for (int32_t bad_srid : bad_srids) {
    PaxSegmentFooter bad_rg = absent_footer;
    bad_rg.row_groups[0].columns[0].zone_map.has_spatial_zone_map = true;
    bad_rg.row_groups[0].columns[0].zone_map.spatial_zone_map.has_bbox = false;
    bad_rg.row_groups[0].columns[0].zone_map.spatial_zone_map.uniform_srid =
        bad_srid;
    auto enc_rg = EncodePaxFooter(bad_rg);
    ASSERT_TRUE(enc_rg.ok());
    auto dec_rg = DecodePaxFooter(enc_rg.value());
    EXPECT_FALSE(dec_rg.ok());
    EXPECT_EQ(dec_rg.status().sql_state(), SqlState::INTERNAL_ERROR);

    PaxSegmentFooter bad_mb = absent_footer;
    bad_mb.row_groups[0].columns[0].mini_blocks[0].has_spatial_zone_map = true;
    bad_mb.row_groups[0].columns[0].mini_blocks[0].spatial_zone_map.has_bbox =
        false;
    bad_mb.row_groups[0]
        .columns[0]
        .mini_blocks[0]
        .spatial_zone_map.uniform_srid = bad_srid;
    auto enc_mb = EncodePaxFooter(bad_mb);
    ASSERT_TRUE(enc_mb.ok());
    auto dec_mb = DecodePaxFooter(enc_mb.value());
    EXPECT_FALSE(dec_mb.ok());
    EXPECT_EQ(dec_mb.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  // Raw protobuf v2 wire-layout checks:
  //   - `ColumnZoneMapPb.spatial_zone_map` is field 6 (length-delimited).
  //   - `MiniBlockMetaPb.spatial_zone_map` is field 9 (length-delimited).
  //   - `SpatialZoneMapPb.uniform_srid` is field 6 (varint, two's-complement
  //     10-byte int32 for negative values).
  auto append_varint = [](std::string* dst, uint64_t v) {
    while (v >= 0x80u) {
      dst->push_back(static_cast<char>((v & 0x7Fu) | 0x80u));
      v >>= 7u;
    }
    dst->push_back(static_cast<char>(v));
  };
  auto append_len_field = [&](std::string* dst, uint32_t field_num,
                              std::string_view payload) {
    append_varint(dst, (static_cast<uint64_t>(field_num) << 3u) | 2u);
    append_varint(dst, payload.size());
    dst->append(payload.data(), payload.size());
  };
  auto build_raw_footer = [&](std::string_view zm_bytes,
                              std::string_view mb_bytes) {
    std::string col_bytes;
    append_varint(&col_bytes, (1u << 3u) | 0u);
    append_varint(&col_bytes, 1u);
    append_varint(&col_bytes, (2u << 3u) | 0u);
    append_varint(&col_bytes, static_cast<uint64_t>(TypeId::GEOMETRY));
    append_len_field(&col_bytes, 3u, zm_bytes);
    append_len_field(&col_bytes, 4u, mb_bytes);

    std::string rg_bytes;
    append_varint(&rg_bytes, (2u << 3u) | 0u);
    append_varint(&rg_bytes, 128u);
    append_varint(&rg_bytes, (4u << 3u) | 0u);
    append_varint(&rg_bytes, 128u);
    append_len_field(&rg_bytes, 5u, col_bytes);

    std::string footer_bytes;
    append_varint(&footer_bytes, (1u << 3u) | 0u);
    append_varint(&footer_bytes, kPaxFormatVersion);
    append_len_field(&footer_bytes, 9u, rg_bytes);
    return footer_bytes;
  };

  std::string mb_clean;
  append_varint(&mb_clean, (4u << 3u) | 0u);
  append_varint(&mb_clean, 128u);

  // Missing `spatial_zone_map` submessages decode cleanly as absent.
  auto dec_raw_missing = DecodePaxFooter(build_raw_footer("", mb_clean));
  ASSERT_TRUE(dec_raw_missing.ok()) << dec_raw_missing.status().message();
  EXPECT_FALSE(dec_raw_missing.value()
                   .row_groups[0]
                   .columns[0]
                   .zone_map.has_spatial_zone_map);
  EXPECT_FALSE(dec_raw_missing.value()
                   .row_groups[0]
                   .columns[0]
                   .mini_blocks[0]
                   .has_spatial_zone_map);

  // Nested `SpatialZoneMapPb` with corrupt `uniform_srid = -2` fails on both
  // RowGroup (field 6) and Mini-Block (field 9).
  std::string bad_spatial_pb;
  append_varint(&bad_spatial_pb, (6u << 3u) | 0u);
  append_varint(&bad_spatial_pb, static_cast<uint64_t>(int64_t{-2}));

  std::string zm_corrupt_submsg;
  append_len_field(&zm_corrupt_submsg, 6u, bad_spatial_pb);

  std::string mb_corrupt_submsg = mb_clean;
  append_len_field(&mb_corrupt_submsg, 9u, bad_spatial_pb);

  auto dec_raw_rg =
      DecodePaxFooter(build_raw_footer(zm_corrupt_submsg, mb_clean));
  EXPECT_FALSE(dec_raw_rg.ok());
  EXPECT_EQ(dec_raw_rg.status().sql_state(), SqlState::INTERNAL_ERROR);

  auto dec_raw_mb =
      DecodePaxFooter(build_raw_footer("", mb_corrupt_submsg));
  EXPECT_FALSE(dec_raw_mb.ok());
  EXPECT_EQ(dec_raw_mb.status().sql_state(), SqlState::INTERNAL_ERROR);

  // Valid nested `SpatialZoneMapPb` (empty geometry, SRID 4326) sets presence.
  std::string valid_spatial_pb;
  append_varint(&valid_spatial_pb, (6u << 3u) | 0u);
  append_varint(&valid_spatial_pb, 4326u);
  append_varint(&valid_spatial_pb, (7u << 3u) | 0u);
  append_varint(&valid_spatial_pb, 1u);

  std::string zm_valid_submsg;
  append_len_field(&zm_valid_submsg, 6u, valid_spatial_pb);
  std::string mb_valid_submsg = mb_clean;
  append_len_field(&mb_valid_submsg, 9u, valid_spatial_pb);

  auto dec_raw_valid =
      DecodePaxFooter(build_raw_footer(zm_valid_submsg, mb_valid_submsg));
  ASSERT_TRUE(dec_raw_valid.ok()) << dec_raw_valid.status().message();
  const auto& dec_rg_zm = dec_raw_valid.value().row_groups[0].columns[0].zone_map;
  EXPECT_TRUE(dec_rg_zm.has_spatial_zone_map);
  EXPECT_FALSE(dec_rg_zm.spatial_zone_map.has_bbox);
  EXPECT_EQ(dec_rg_zm.spatial_zone_map.uniform_srid, 4326);
  EXPECT_TRUE(dec_rg_zm.spatial_zone_map.has_empty);
  const auto& dec_mb_zm =
      dec_raw_valid.value().row_groups[0].columns[0].mini_blocks[0];
  EXPECT_TRUE(dec_mb_zm.has_spatial_zone_map);
  EXPECT_FALSE(dec_mb_zm.spatial_zone_map.has_bbox);
  EXPECT_EQ(dec_mb_zm.spatial_zone_map.uniform_srid, 4326);
  EXPECT_TRUE(dec_mb_zm.spatial_zone_map.has_empty);
}

}  // namespace
}  // namespace rocksql
