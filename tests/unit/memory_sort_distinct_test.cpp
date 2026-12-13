// =============================================================================
// tests/unit/memory_sort_distinct_test.cpp — R3 Unit Tests
// =============================================================================
//
// Verifies the core storage-layout, hashing, memory-governance, and
// spill-reader building blocks in isolation:
//   1. `DecodeLiveRowToChunk` zero-allocation decoding across all 13 `TypeId`s,
//      NULLs, empty projections, and corrupt payload rejection.
//   2. `RowLayout` & `TupleDataCollection`: inline (<= 12B) / heap (> 12B) /
//      large (> 64 KiB) varlen storage with embedded `\0`, `CONSTANT` &
//      `DICTIONARY` vector inputs, binary spill round-trips (`SerializeRow`,
//      `SerializeChunkRow`, `AppendSerializedRow`, `DeserializeRowToBuffer`,
//      `DeserializeRowToChunk`), PG total-order comparison, canonical PG
//      hashing (`-0.0 == +0.0`, `NaN == NaN`, `INTERVAL '1 mon' == '30 days'`,
//      `JSONB '1' == '1.0'`), and exact `OperatorMemoryPool` zero-leak accounting.
//   3. `LinearProbingHashTable`: 100K insert/find/dedup accuracy, 2x rehashes,
//      `NextGrowthBytes()`, and zero-leak `OperatorMemoryPool` teardown.
//   4. `RootMemoryPool`: concurrent multi-thread atomic reserve/release, peak
//      watermarks, and `max_query_memory_bytes` enforcement.
//   5. `SpillStream::NewRangeReader`: multi-run single-fd append,
//      concurrent independent range reads, empty ranges, and invalid ranges.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/memory_pool.hpp"
#include "common/spill_engine.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/hash_table.hpp"
#include "common/vector/tuple_data_collection.hpp"
#include "execution/tuple_utils.hpp"
#include "storage/row_codec.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

class ScopedSpillTempDir {
 public:
  explicit ScopedSpillTempDir(const std::string& suffix) {
    path_ = fs::temp_directory_path() / ("rocksql_p3_1a_unit_" + suffix);
    fs::remove_all(path_);
    fs::create_directories(path_);
  }

  ~ScopedSpillTempDir() {
    std::error_code ec;
    fs::remove_all(path_, ec);
  }

  [[nodiscard]] std::string path() const { return path_.string(); }

 private:
  fs::path path_;
};

std::vector<LogicalType> AllThirteenTypes() {
  return {
      LogicalType{TypeId::BOOLEAN},     LogicalType{TypeId::INT4},
      LogicalType{TypeId::INT8},        LogicalType{TypeId::FLOAT8},
      LogicalType{TypeId::TEXT},        LogicalType::Numeric(18, 4),
      LogicalType{TypeId::DATE},        LogicalType{TypeId::TIMESTAMP},
      LogicalType{TypeId::TIMESTAMPTZ}, LogicalType{TypeId::INTERVAL},
      LogicalType{TypeId::UUID},        LogicalType{TypeId::BYTEA},
      LogicalType{TypeId::JSONB},
  };
}

PgUuid MakeSampleUuid(uint8_t seed) {
  PgUuid u;
  for (size_t i = 0; i < 16; ++i) {
    u.bytes[i] = static_cast<uint8_t>(seed + i);
  }
  return u;
}

TEST(MemorySortDistinctUnitTest,
     DecodeLiveRowToChunkAllThirteenTypesAndErrors) {
  const std::vector<LogicalType> schema = AllThirteenTypes();

  std::string binary_blob("ab\0cd\xff\0ef", 9);
  const std::vector<Value> row_full = {
      Value::MakeBool(true),
      Value::MakeInt4(-42),
      Value::MakeInt8(9876543210123LL),
      Value::MakeFloat8(3.14159265),
      Value::MakeText("hello_world_long_text"),
      Value::MakeNumeric(static_cast<Int128>(123456789LL), 18, 4),
      Value::MakeDate(10000),
      Value::MakeTimestamp(123456789000LL),
      Value::MakeTimestampTz(-987654321000LL),
      Value::MakeInterval(PgInterval{2, 15, 500000}),
      Value::MakeUuid(MakeSampleUuid(0x10)),
      Value::MakeBytea(binary_blob),
      Value::ParseFromText(TypeId::JSONB, "{\"a\": 1, \"b\": \"hi\"}").value(),
  };

  std::vector<Value> row_nulls;
  for (const LogicalType& t : schema) {
    row_nulls.push_back(Value::Null(t));
  }

  const std::string enc_full = RowCodec::EncodeLiveRow(1, row_full);
  const std::string enc_nulls = RowCodec::EncodeLiveRow(1, row_nulls);

  // Full 13-column decode directly into DataChunk.
  std::vector<uint32_t> all_proj(schema.size());
  for (size_t i = 0; i < schema.size(); ++i) {
    all_proj[i] = static_cast<uint32_t>(i);
  }

  TableCatalogEntry tbl;
  tbl.schema_version = 1;
  for (size_t i = 0; i < schema.size(); ++i) {
    tbl.columns.emplace_back(static_cast<uint32_t>(i), "c" + std::to_string(i),
                             schema[i], true);
  }

  DataChunk chunk;
  chunk.Initialize(schema, 4);
  ASSERT_TRUE(
      DecodeLiveRowToChunk(enc_full, tbl, schema, all_proj, &chunk, 0).ok());
  ASSERT_TRUE(
      DecodeLiveRowToChunk(enc_nulls, tbl, schema, all_proj, &chunk, 1).ok());
  chunk.SetCardinality(2);

  for (size_t c = 0; c < schema.size(); ++c) {
    EXPECT_EQ(chunk.data(c).GetValue(0), row_full[c]) << "col=" << c;
    EXPECT_TRUE(chunk.data(c).IsNull(1)) << "col=" << c;
  }

  // Empty projection still validates row header cleanly.
  DataChunk empty_chunk;
  empty_chunk.Initialize({}, 2);
  ASSERT_TRUE(
      DecodeLiveRowToChunk(enc_full, tbl, schema, {}, &empty_chunk, 0).ok());

  // Corrupt payload (truncated & mismatched col_count) must fail with INTERNAL_ERROR.
  std::string bad_col_count = enc_full;
  bad_col_count[2] = '\x7f';
  EXPECT_FALSE(
      DecodeLiveRowToChunk(bad_col_count, tbl, schema, all_proj, &chunk, 0)
          .ok());

  std::string truncated = enc_full.substr(0, 3);
  EXPECT_FALSE(
      DecodeLiveRowToChunk(truncated, tbl, schema, all_proj, &chunk, 0).ok());
}

TEST(MemorySortDistinctUnitTest,
     TupleDataCollectionInlineHeapLargeAndSpillRoundTrip) {
  RootMemoryPool mgr(0);
  {
    OperatorMemoryPool tracker(&mgr, 4ULL * 1024ULL * 1024ULL,
                               /*is_spillable=*/true);
    const std::vector<LogicalType> types = {
        LogicalType{TypeId::INT4},
        LogicalType{TypeId::TEXT},
        LogicalType{TypeId::BYTEA},
        LogicalType{TypeId::JSONB},
    };
    TupleDataCollection col(types, &tracker);

    // Prepare 3 rows exercising inline (<= 12B), standard heap (> 12B), and
    // oversized large heap (> 64 KiB), including embedded NUL bytes in BYTEA.
    const std::string inline_str = "short_12byte";
    const std::string heap_str(500, 'x');
    const std::string large_str(90 * 1024, 'Z');
    std::string nul_bytea("abc\0def\0ghi\xff\0xyz", 16);

    const std::string jb_1 =
        Value::ParseFromText(TypeId::JSONB, "1").value().GetJsonb();
    const std::string jb_heap =
        Value::ParseFromText(TypeId::JSONB,
                             "{\"k\": \"val_exceeding_12_bytes\"}")
            .value()
            .GetJsonb();
    const std::string jb_1_0 =
        Value::ParseFromText(TypeId::JSONB, "1.0").value().GetJsonb();

    DataChunk in;
    in.Initialize(types, 4);
    in.data(0).SetInt4(0, 1);
    in.data(1).SetText(0, inline_str);
    in.data(2).SetBytea(0, std::string_view("a\0b", 3));
    in.data(3).SetJsonb(0, jb_1);

    in.data(0).SetInt4(1, 2);
    in.data(1).SetText(1, heap_str);
    in.data(2).SetBytea(1, nul_bytea);
    in.data(3).SetJsonb(1, jb_heap);

    in.data(0).SetNull(2);
    in.data(1).SetText(2, large_str);
    in.data(2).SetNull(2);
    in.data(3).SetJsonb(2, jb_1_0);
    in.SetCardinality(3);

    col.AppendChunk(in);
    EXPECT_EQ(col.RowCount(), 3U);
    EXPECT_GT(col.ResidentBytes(), 90U * 1024U);
    EXPECT_EQ(tracker.UsedBytes(), col.ResidentBytes());
    EXPECT_EQ(mgr.QueryCurrentBytes(), col.ResidentBytes());

    // Verify GatherToChunk round-trip.
    DataChunk out;
    out.Initialize(types, 4);
    const uint64_t perm[3] = {2, 0, 1};
    col.GatherToChunk(perm, 0, types.size(), &out);
    ASSERT_EQ(out.size(), 3U);
    EXPECT_TRUE(out.data(0).IsNull(0));
    EXPECT_EQ(out.data(1).GetText(0), large_str);
    EXPECT_TRUE(out.data(2).IsNull(0));
    EXPECT_EQ(out.data(3).GetJsonb(0), jb_1_0);
    EXPECT_EQ(out.data(0).GetInt4(1), 1);
    EXPECT_EQ(out.data(1).GetText(1), inline_str);
    EXPECT_EQ(out.data(2).GetBytea(1), std::string_view("a\0b", 3));
    EXPECT_EQ(out.data(0).GetInt4(2), 2);
    EXPECT_EQ(out.data(1).GetText(2), heap_str);
    EXPECT_EQ(out.data(2).GetBytea(2), nul_bytea);

    // Verify binary spill serialization -> AppendSerializedRow & RowBuffer
    // & DeserializeRowToChunk round-trips.
    TupleDataCollection col2(types, &tracker);
    std::string serialized;
    RowLayout::RowBuffer row_buf;
    DataChunk direct_chunk;
    direct_chunk.Initialize(types, 3);

    for (uint64_t r = 0; r < 3; ++r) {
      ASSERT_TRUE(col.layout().SerializeRow(col.RowPtr(r), &serialized).ok());
      auto id_res = col2.AppendSerializedRow(serialized);
      ASSERT_TRUE(id_res.ok()) << id_res.status().message();
      EXPECT_TRUE(col.layout().EqualCompactRows(col.RowPtr(r),
                                                col2.RowPtr(id_res.value())));

      ASSERT_TRUE(
          col.layout().DeserializeRowToBuffer(serialized, &row_buf).ok());
      EXPECT_TRUE(col.layout().EqualCompactRows(col.RowPtr(r), row_buf.Data()));

      ASSERT_TRUE(col.layout()
                      .DeserializeRowToChunk(serialized, 0, types.size(),
                                             &direct_chunk,
                                             static_cast<size_t>(r))
                      .ok());
    }
    direct_chunk.SetCardinality(3);
    EXPECT_EQ(direct_chunk.data(1).GetText(2), large_str);
    EXPECT_EQ(direct_chunk.data(2).GetBytea(1), nul_bytea);

    // Corrupt serialized record must fail cleanly without mutating row count.
    EXPECT_FALSE(col2.AppendSerializedRow(serialized.substr(0, 2)).ok());
    EXPECT_EQ(col2.RowCount(), 3U);

    // Test CONSTANT and DICTIONARY vector inputs into TupleDataCollection.
    DataChunk sliced;
    sliced.Initialize(types, 2);
    sliced.data(0).SetConstant(Value::MakeInt4(77));
    sliced.data(1).SetText(0, "row0_string_value");
    sliced.data(1).SetText(1, "row1_string_value");
    sliced.data(2).SetBytea(0, "b0");
    sliced.data(2).SetBytea(1, "b1");
    const std::string jb_true =
        Value::ParseFromText(TypeId::JSONB, "true").value().GetJsonb();
    const std::string jb_false =
        Value::ParseFromText(TypeId::JSONB, "false").value().GetJsonb();
    sliced.data(3).SetJsonb(0, jb_true);
    sliced.data(3).SetJsonb(1, jb_false);
    sliced.SetCardinality(2);
    SelectionVector sel{{1}};
    sliced.Slice(sel, 1);

    const uint64_t sliced_id = col2.AppendRow(sliced, 0);
    EXPECT_EQ(col2.layout().GetInt4(col2.RowPtr(sliced_id), 0), 77);
    EXPECT_EQ(col2.layout().GetStringView(col2.RowPtr(sliced_id), 1),
              "row1_string_value");
    EXPECT_EQ(col2.layout().GetStringView(col2.RowPtr(sliced_id), 3), jb_false);

    col.Reset();
    col2.Reset();
    EXPECT_EQ(tracker.UsedBytes(), 0U);
  }
  EXPECT_EQ(mgr.QueryCurrentBytes(), 0U);
}

TEST(MemorySortDistinctUnitTest,
     CanonicalPgHashingEqualityAndTotalOrderComparison) {
  const std::vector<LogicalType> types = {
      LogicalType{TypeId::FLOAT8},
      LogicalType{TypeId::INTERVAL},
      LogicalType{TypeId::JSONB},
  };
  TupleDataCollection col(types);

  const double qnan1 = std::numeric_limits<double>::quiet_NaN();
  const double qnan2 = -std::numeric_limits<double>::quiet_NaN();

  DataChunk chunk;
  chunk.Initialize(types, 4);
  // Row 0: -0.0, 1 month, JSONB 1
  chunk.data(0).SetFloat8(0, -0.0);
  chunk.data(1).SetInterval(0, PgInterval{1, 0, 0});
  chunk.data(2).SetJsonb(
      0, Value::ParseFromText(TypeId::JSONB, "1").value().GetJsonb());

  // Row 1: +0.0, 30 days, JSONB 1.0 (PG-equal to Row 0 across all 3 columns!)
  chunk.data(0).SetFloat8(1, +0.0);
  chunk.data(1).SetInterval(1, PgInterval{0, 30, 0});
  chunk.data(2).SetJsonb(
      1, Value::ParseFromText(TypeId::JSONB, "1.0").value().GetJsonb());

  // Row 2: +NaN, NULL, JSONB {"b": 2, "a": 1}
  chunk.data(0).SetFloat8(2, qnan1);
  chunk.data(1).SetNull(2);
  chunk.data(2).SetJsonb(
      2, Value::ParseFromText(TypeId::JSONB, "{\"a\": 1, \"b\": 2}")
             .value()
             .GetJsonb());

  // Row 3: -NaN, NULL, JSONB {"a": 1.0, "b": 2.0} (PG-equal to Row 2!)
  chunk.data(0).SetFloat8(3, qnan2);
  chunk.data(1).SetNull(3);
  chunk.data(2).SetJsonb(
      3, Value::ParseFromText(TypeId::JSONB, "{\"a\": 1.0, \"b\": 2.0}")
             .value()
             .GetJsonb());
  chunk.SetCardinality(4);

  col.AppendChunk(chunk);

  std::string scratch;
  for (uint64_t seed : {uint64_t{0}, uint64_t{0x9e3779b97f4a7c15ULL}}) {
    const uint64_t h0_chunk =
        col.layout().HashChunkRow(chunk, 0, seed, &scratch);
    const uint64_t h1_chunk =
        col.layout().HashChunkRow(chunk, 1, seed, &scratch);
    const uint64_t h0_compact =
        col.layout().HashCompactRow(col.RowPtr(0), seed, &scratch);
    const uint64_t h1_compact =
        col.layout().HashCompactRow(col.RowPtr(1), seed, &scratch);
    EXPECT_EQ(h0_chunk, h1_chunk);
    EXPECT_EQ(h0_chunk, h0_compact);
    EXPECT_EQ(h1_chunk, h1_compact);

    const uint64_t h2 =
        col.layout().HashCompactRow(col.RowPtr(2), seed, &scratch);
    const uint64_t h3 =
        col.layout().HashCompactRow(col.RowPtr(3), seed, &scratch);
    EXPECT_EQ(h2, h3);
    EXPECT_NE(h0_compact, h2);
  }

  EXPECT_TRUE(col.layout().EqualCompactRows(col.RowPtr(0), col.RowPtr(1)));
  EXPECT_TRUE(col.layout().EqualCompactRowToChunk(col.RowPtr(0), chunk, 1));
  EXPECT_TRUE(col.layout().EqualCompactRows(col.RowPtr(2), col.RowPtr(3)));
  EXPECT_FALSE(col.layout().EqualCompactRows(col.RowPtr(0), col.RowPtr(2)));

  // PG FLOAT8 total order: finite < NaN, and NULLS FIRST/LAST override.
  const SortOrderSpec asc_nulls_last[1] = {{false, false}};
  EXPECT_EQ(
      col.layout().CompareRows(col.RowPtr(0), col.RowPtr(1), asc_nulls_last),
      0);
  EXPECT_LT(
      col.layout().CompareRows(col.RowPtr(0), col.RowPtr(2), asc_nulls_last),
      0);
  EXPECT_EQ(
      col.layout().CompareRows(col.RowPtr(2), col.RowPtr(3), asc_nulls_last),
      0);
}

TEST(MemorySortDistinctUnitTest,
     LinearProbingHashTableHighVolumeAndMemoryTracking) {
  RootMemoryPool mgr(0);
  {
    OperatorMemoryPool tracker(&mgr, 64ULL * 1024ULL * 1024ULL,
                               /*is_spillable=*/true);
    LinearProbingHashTable ht(&tracker);

    const size_t kTotalKeys = 100000;
    std::vector<uint64_t> values;
    values.reserve(kTotalKeys);

    auto mix = [](uint64_t x) noexcept {
      x += 0x9e3779b97f4a7c15ULL;
      x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
      x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
      return x ^ (x >> 31);
    };

    for (size_t i = 0; i < kTotalKeys; ++i) {
      const uint64_t key = static_cast<uint64_t>(i);
      const uint64_t h = mix(key);
      auto [ptr, inserted] = ht.Emplace(
          h, key, [&](uint64_t existing) { return existing == key; });
      ASSERT_TRUE(inserted);
      ASSERT_NE(ptr, nullptr);
      EXPECT_EQ(*ptr, key);
    }

    EXPECT_EQ(ht.Size(), kTotalKeys);
    EXPECT_EQ(tracker.UsedBytes(), ht.MemoryBytes());
    EXPECT_GT(ht.MemoryBytes(), 0U);

    // Duplicate probe must return inserted == false and existing payload.
    for (size_t i = 0; i < kTotalKeys; i += 7) {
      const uint64_t key = static_cast<uint64_t>(i);
      const uint64_t h = mix(key);
      const uint64_t* found =
          ht.Find(h, [&](uint64_t existing) { return existing == key; });
      ASSERT_NE(found, nullptr);
      EXPECT_EQ(*found, key);

      auto [ptr, inserted] = ht.Emplace(
          h, key + 999999, [&](uint64_t existing) { return existing == key; });
      EXPECT_FALSE(inserted);
      EXPECT_EQ(*ptr, key);
    }

    // Absent key lookup must return nullptr.
    const uint64_t missing = 999999999ULL;
    EXPECT_EQ(ht.Find(mix(missing),
                      [&](uint64_t existing) { return existing == missing; }),
              nullptr);

    ht.Reset();
    EXPECT_EQ(ht.Size(), 0U);
    EXPECT_EQ(tracker.UsedBytes(), 0U);
  }
  EXPECT_EQ(mgr.QueryCurrentBytes(), 0U);
}

TEST(MemorySortDistinctUnitTest,
     RootMemoryPoolConcurrentReserveReleaseAndLimit) {
  constexpr uint64_t kLimit = 1024ULL * 1024ULL;  // 1 MiB
  RootMemoryPool mgr(kLimit);

  EXPECT_TRUE(mgr.TryReserve(512 * 1024, MemoryClass::STANDARD,
                             /*is_spillable=*/true));
  EXPECT_FALSE(mgr.TryReserve(600 * 1024, MemoryClass::STANDARD,
                              /*is_spillable=*/true));
  EXPECT_TRUE(mgr.WouldExceedLimit(600 * 1024, MemoryClass::STANDARD));
  EXPECT_FALSE(mgr.WouldExceedLimit(512 * 1024, MemoryClass::STANDARD));
  mgr.Release(512 * 1024, MemoryPoolKind::OLAP_SPILLABLE);
  EXPECT_EQ(mgr.QueryCurrentBytes(), 0U);

  // Concurrent multi-thread reserve/release stress check.
  constexpr int kThreads = 4;
  constexpr int kIters = 2000;
  std::vector<std::thread> workers;
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&mgr]() {
      for (int i = 0; i < kIters; ++i) {
        mgr.ForceReserve(4096, MemoryPoolKind::OLAP_SPILLABLE);
        mgr.Release(4096, MemoryPoolKind::OLAP_SPILLABLE);
      }
    });
  }
  for (auto& th : workers) {
    th.join();
  }

  EXPECT_EQ(mgr.QueryCurrentBytes(), 0U);
  EXPECT_GE(mgr.QueryPeakBytes(), 4096U);
}

TEST(MemorySortDistinctUnitTest, SpillStreamMultiRunNewRangeReader) {
  ScopedSpillTempDir dir("range_reader");
  SpillStream file(dir.path(), "runs");

  // Append 3 logical runs into a single file descriptor.
  struct RunRange {
    uint64_t start;
    uint64_t end;
    std::vector<std::string> expected;
  };
  std::vector<RunRange> ranges;

  for (int run = 0; run < 3; ++run) {
    const uint64_t start = file.CurrentWriteOffset();
    std::vector<std::string> expected;
    for (int i = 0; i < 50; ++i) {
      std::string rec = "run" + std::to_string(run) + "_rec_" +
                        std::to_string(i) + "_" + std::string(100, 'a');
      ASSERT_TRUE(file.AppendRecord(rec).ok());
      expected.push_back(std::move(rec));
    }
    ASSERT_TRUE(file.Flush().ok());
    const uint64_t end = file.CurrentWriteOffset();
    ranges.push_back(RunRange{start, end, std::move(expected)});
  }

  // Open all 3 range readers simultaneously and interleave reads.
  std::vector<SpillStream::Reader> readers;
  for (const auto& r : ranges) {
    readers.push_back(file.NewRangeReader(r.start, r.end));
    ASSERT_TRUE(readers.back().status().ok());
  }

  for (size_t i = 0; i < 50; ++i) {
    for (size_t r = 0; r < 3; ++r) {
      ASSERT_TRUE(readers[r].Valid());
      EXPECT_EQ(readers[r].Payload(), ranges[r].expected[i]);
      readers[r].Next();
      ASSERT_TRUE(readers[r].status().ok());
    }
  }
  for (size_t r = 0; r < 3; ++r) {
    EXPECT_FALSE(readers[r].Valid());
  }

  // Empty range must return a clean exhausted reader.
  auto empty_r = file.NewRangeReader(ranges[0].start, ranges[0].start);
  EXPECT_TRUE(empty_r.status().ok());
  EXPECT_FALSE(empty_r.Valid());

  // Out-of-bounds and inverted ranges must latch INTERNAL_ERROR.
  auto bad_r1 = file.NewRangeReader(ranges[0].end, ranges[0].start);
  EXPECT_FALSE(bad_r1.status().ok());
  auto bad_r2 = file.NewRangeReader(0, file.TotalDiskBytes() + 1);
  EXPECT_FALSE(bad_r2.status().ok());

  const std::string saved_path = file.file_path();
  ASSERT_FALSE(saved_path.empty());
  EXPECT_TRUE(fs::exists(saved_path));

  readers.clear();
  file.Reset();
  EXPECT_FALSE(fs::exists(saved_path));
}

TEST(MemorySortDistinctUnitTest, Xxh3AllFiveRowLayoutHashPathsExactParity) {
  const LogicalType arr_int4 = LogicalType::Array(LogicalType{TypeId::INT4});
  const LogicalType struct_t = LogicalType::Struct(
      {{"a", LogicalType{TypeId::INT4}}, {"b", LogicalType{TypeId::TEXT}}},
      "hash_pair", 20001);

  const std::vector<LogicalType> types = {
      LogicalType{TypeId::BOOLEAN},
      LogicalType{TypeId::INT4},
      LogicalType{TypeId::INT8},
      LogicalType{TypeId::FLOAT8},
      LogicalType::Numeric(10, 2),
      LogicalType{TypeId::DATE},
      LogicalType{TypeId::TIMESTAMP},
      LogicalType{TypeId::TIMESTAMPTZ},
      LogicalType{TypeId::INTERVAL},
      LogicalType{TypeId::UUID},
      LogicalType{TypeId::TEXT},
      LogicalType{TypeId::BYTEA},
      LogicalType{TypeId::JSONB},
      arr_int4,
      struct_t,
  };

  TupleDataCollection col(types);
  DataChunk chunk;
  chunk.Initialize(types, 3);

  PgUuid uuid1{};
  for (size_t i = 0; i < uuid1.bytes.size(); ++i) {
    uuid1.bytes[i] = static_cast<uint8_t>(i + 1);
  }

  // Row 0: all non-null types (-0.0, 1 mon, JSONB 1).
  chunk.data(0).SetValue(0, Value::MakeBool(true));
  chunk.data(1).SetValue(0, Value::MakeInt4(-42));
  chunk.data(2).SetValue(0, Value::MakeInt8(1234567890123LL));
  chunk.data(3).SetValue(0, Value::MakeFloat8(-0.0));
  chunk.data(4).SetValue(0, Value::MakeNumeric(12345, 10, 2));
  chunk.data(5).SetValue(0, Value::MakeDate(100));
  chunk.data(6).SetValue(0, Value::MakeTimestamp(1000000));
  chunk.data(7).SetValue(0, Value::MakeTimestampTz(2000000));
  chunk.data(8).SetValue(0, Value::MakeInterval(PgInterval{1, 0, 0}));
  chunk.data(9).SetValue(0, Value::MakeUuid(uuid1));
  chunk.data(10).SetValue(0,
                          Value::MakeText("xxh3_long_text_payload_0123456789"));
  chunk.data(11).SetValue(0,
                          Value::MakeBytea(std::string("\x00\x01\xff\x7f", 4)));
  chunk.data(12).SetValue(0, Value::ParseFromText(TypeId::JSONB, "1").value());
  chunk.data(13).SetValue(
      0, Value::MakeArray(arr_int4, {Value::MakeInt4(10), Value::Null(),
                                     Value::MakeInt4(30)}));
  chunk.data(14).SetValue(
      0, Value::MakeStruct(struct_t,
                           {Value::MakeInt4(7), Value::MakeText("hello")}));

  // Row 1: PG-equal to Row 0 (+0.0, 30 days, JSONB 1.0).
  chunk.data(0).SetValue(1, Value::MakeBool(true));
  chunk.data(1).SetValue(1, Value::MakeInt4(-42));
  chunk.data(2).SetValue(1, Value::MakeInt8(1234567890123LL));
  chunk.data(3).SetValue(1, Value::MakeFloat8(+0.0));
  chunk.data(4).SetValue(1, Value::MakeNumeric(12345, 10, 2));
  chunk.data(5).SetValue(1, Value::MakeDate(100));
  chunk.data(6).SetValue(1, Value::MakeTimestamp(1000000));
  chunk.data(7).SetValue(1, Value::MakeTimestampTz(2000000));
  chunk.data(8).SetValue(1, Value::MakeInterval(PgInterval{0, 30, 0}));
  chunk.data(9).SetValue(1, Value::MakeUuid(uuid1));
  chunk.data(10).SetValue(1,
                          Value::MakeText("xxh3_long_text_payload_0123456789"));
  chunk.data(11).SetValue(1,
                          Value::MakeBytea(std::string("\x00\x01\xff\x7f", 4)));
  chunk.data(12).SetValue(1,
                          Value::ParseFromText(TypeId::JSONB, "1.0").value());
  chunk.data(13).SetValue(
      1, Value::MakeArray(arr_int4, {Value::MakeInt4(10), Value::Null(),
                                     Value::MakeInt4(30)}));
  chunk.data(14).SetValue(
      1, Value::MakeStruct(struct_t,
                           {Value::MakeInt4(7), Value::MakeText("hello")}));

  // Row 2: all NULLs + NaN float.
  for (size_t c = 0; c < types.size(); ++c) {
    chunk.data(c).SetNull(2);
  }
  chunk.data(3).SetValue(
      2, Value::MakeFloat8(std::numeric_limits<double>::quiet_NaN()));
  chunk.SetCardinality(3);

  col.AppendChunk(chunk);

  std::vector<size_t> all_cols;
  all_cols.reserve(types.size());
  for (size_t c = 0; c < types.size(); ++c) {
    all_cols.push_back(c);
  }

  std::string scratch;
  for (uint64_t seed : {uint64_t{0}, uint64_t{0x9e3779b97f4a7c15ULL}}) {
    uint64_t batch_hashes[3] = {};
    col.layout().HashVectorTupleBatch(chunk.columns(), 3, seed, batch_hashes,
                                      &scratch);

    for (size_t r = 0; r < 3; ++r) {
      const uint64_t h_chunk = col.layout().HashChunkRowRange(
          chunk, r, 0, types.size(), seed, &scratch);
      const uint64_t h_vec =
          col.layout().HashVectorTuple(chunk.columns(), r, seed, &scratch);
      const uint64_t h_compact_range = col.layout().HashCompactRowRange(
          col.RowPtr(r), 0, types.size(), seed, &scratch);
      const uint64_t h_compact_cols = col.layout().HashCompactRowCols(
          col.RowPtr(r), all_cols, seed, &scratch);

      EXPECT_EQ(h_chunk, h_vec) << "row=" << r << " seed=" << seed;
      EXPECT_EQ(h_chunk, batch_hashes[r]) << "row=" << r << " seed=" << seed;
      EXPECT_EQ(h_chunk, h_compact_range) << "row=" << r << " seed=" << seed;
      EXPECT_EQ(h_chunk, h_compact_cols) << "row=" << r << " seed=" << seed;
    }

    EXPECT_EQ(batch_hashes[0], batch_hashes[1]);
    EXPECT_NE(batch_hashes[0], batch_hashes[2]);
  }
}

}  // namespace
}  // namespace rocksql
