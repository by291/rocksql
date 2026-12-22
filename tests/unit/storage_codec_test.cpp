// Unit tests for RockSQL storage layer:
//   - KeyCodec (MemComparable order, NULLS LAST, embedded-\0 TEXT, MVCC keys, PrefixUpperBound)
//   - RowCodec (tombstones, selective column projection, multi-type roundtrips, corrupt input guards)
//   - RocksEngine (cf_meta / cf_data creation, reopening, WriteBatch, GetMeta, NewDataIterator)

#include <gtest/gtest.h>
#include <rocksdb/advanced_cache.h>
#include <rocksdb/comparator.h>
#include <rocksdb/db.h>
#include <rocksdb/options.h>
#include <rocksdb/rate_limiter.h>
#include <rocksdb/slice_transform.h>
#include <rocksdb/statistics.h>
#include <rocksdb/table.h>
#include <rocksdb/write_buffer_manager.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/rocks_engine_test_access.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

TEST(StorageCodecTest, IntAndFloatMemComparableOrder) {
  // INT4 ordering across full signed range + roundtrip + NULLS LAST.
  std::vector<int32_t> ints = {INT32_MIN, -1000, -1, 0, 1, 1000, INT32_MAX};
  for (size_t i = 0; i + 1 < ints.size(); ++i) {
    std::string a, b;
    KeyCodec::EncodeValueAsc(Value::MakeInt4(ints[i]), &a);
    KeyCodec::EncodeValueAsc(Value::MakeInt4(ints[i + 1]), &b);
    EXPECT_LT(a, b);
    std::string_view cur = a;
    auto dec = KeyCodec::DecodeValueAsc(TypeId::INT4, &cur);
    ASSERT_TRUE(dec.ok()) << dec.status().message();
    EXPECT_TRUE(cur.empty());
    EXPECT_EQ(dec.value().GetInt4(), ints[i]);
  }
  {
    std::string max_enc, null_enc;
    KeyCodec::EncodeValueAsc(Value::MakeInt4(INT32_MAX), &max_enc);
    KeyCodec::EncodeValueAsc(Value::Null(TypeId::INT4), &null_enc);
    EXPECT_LT(max_enc, null_enc);

    std::string_view cur = null_enc;
    auto dec = KeyCodec::DecodeValueAsc(TypeId::INT4, &cur);
    ASSERT_TRUE(dec.ok());
    EXPECT_TRUE(cur.empty());
    EXPECT_TRUE(dec.value().IsNull());
    EXPECT_EQ(dec.value().Type().id, TypeId::INT4);
  }

  // INT8 ordering across full signed range + roundtrip + NULLS LAST.
  std::vector<int64_t> int8s = {INT64_MIN, -1000000000000LL, -1,       0,
                                1,         1000000000000LL,  INT64_MAX};
  for (size_t i = 0; i + 1 < int8s.size(); ++i) {
    std::string a, b;
    KeyCodec::EncodeValueAsc(Value::MakeInt8(int8s[i]), &a);
    KeyCodec::EncodeValueAsc(Value::MakeInt8(int8s[i + 1]), &b);
    EXPECT_LT(a, b);
    std::string_view cur = a;
    auto dec = KeyCodec::DecodeValueAsc(TypeId::INT8, &cur);
    ASSERT_TRUE(dec.ok());
    EXPECT_TRUE(cur.empty());
    EXPECT_EQ(dec.value().GetInt8(), int8s[i]);
  }

  // BOOLEAN ordering: false < true < NULL.
  {
    std::string f_enc, t_enc, n_enc;
    KeyCodec::EncodeValueAsc(Value::MakeBool(false), &f_enc);
    KeyCodec::EncodeValueAsc(Value::MakeBool(true), &t_enc);
    KeyCodec::EncodeValueAsc(Value::Null(TypeId::BOOLEAN), &n_enc);
    EXPECT_LT(f_enc, t_enc);
    EXPECT_LT(t_enc, n_enc);

    std::string_view cur = t_enc;
    auto dec = KeyCodec::DecodeValueAsc(TypeId::BOOLEAN, &cur);
    ASSERT_TRUE(dec.ok());
    EXPECT_TRUE(cur.empty());
    EXPECT_EQ(dec.value().GetBool(), true);
  }

  // -Inf < -1.0 < -0.0 == +0.0 < +1.0 < +Inf < NaN < NULL
  std::vector<double> floats = {-std::numeric_limits<double>::infinity(),
                                -1e100,
                                -1.5,
                                -std::numeric_limits<double>::denorm_min(),
                                -0.0,
                                0.0,
                                std::numeric_limits<double>::denorm_min(),
                                1.5,
                                1e100,
                                std::numeric_limits<double>::infinity(),
                                std::numeric_limits<double>::quiet_NaN()};
  std::vector<std::string> enc;
  for (double d : floats) {
    std::string s;
    KeyCodec::EncodeValueAsc(Value::MakeFloat8(d), &s);
    enc.push_back(std::move(s));
  }
  EXPECT_LT(enc[0], enc[1]);
  EXPECT_LT(enc[1], enc[2]);
  EXPECT_LT(enc[2], enc[3]);
  EXPECT_LT(enc[3], enc[4]);
  EXPECT_EQ(enc[4], enc[5]);  // -0.0 canonicalized to +0.0
  EXPECT_LT(enc[5], enc[6]);
  EXPECT_LT(enc[6], enc[7]);
  EXPECT_LT(enc[7], enc[8]);
  EXPECT_LT(enc[8], enc[9]);
  EXPECT_LT(enc[9], enc[10]);  // +Inf < NaN (PG ordering)

  // Negative NaN canonicalizes to the same NaN key and also sorts after +Inf.
  std::string neg_nan_enc, null_f_enc;
  KeyCodec::EncodeValueAsc(
      Value::MakeFloat8(-std::numeric_limits<double>::quiet_NaN()),
      &neg_nan_enc);
  KeyCodec::EncodeValueAsc(Value::Null(TypeId::FLOAT8), &null_f_enc);
  EXPECT_EQ(neg_nan_enc, enc[10]);
  EXPECT_LT(enc[10], null_f_enc);

  // Roundtrip FLOAT8 decode.
  for (size_t i = 0; i < floats.size(); ++i) {
    std::string_view cur = enc[i];
    auto dec = KeyCodec::DecodeValueAsc(TypeId::FLOAT8, &cur);
    ASSERT_TRUE(dec.ok());
    EXPECT_TRUE(cur.empty());
    if (std::isnan(floats[i])) {
      EXPECT_TRUE(std::isnan(dec.value().GetFloat8()));
    } else if (floats[i] == 0.0) {
      EXPECT_EQ(dec.value().GetFloat8(), 0.0);
      EXPECT_FALSE(std::signbit(dec.value().GetFloat8()));
    } else {
      EXPECT_EQ(dec.value().GetFloat8(), floats[i]);
    }
  }
}

TEST(StorageCodecTest, TextEmbeddedNullsAndPrefixCompositeKeys) {
  using namespace std::string_literals;

  // Verify exact order isomorphism over all pairs of special-byte strings
  // (including embedded '\0' and 8-byte chunk boundaries). Note that in ASCII/UTF-8
  // binary collation, "aaaaaaaa" < "aaaaaaaa\0" < "ab" because 'a' < 'b' at byte 1.
  std::vector<std::string> raw_strs = {""s,   "\0"s,       "\0a"s,
                                       "a"s,  "a\0"s,      "a\0b"s,
                                       "ab"s, "aaaaaaaa"s, "aaaaaaaa\0"s};
  std::vector<std::string> raw_enc(raw_strs.size());
  for (size_t i = 0; i < raw_strs.size(); ++i) {
    KeyCodec::EncodeValueAsc(Value::MakeText(raw_strs[i]), &raw_enc[i]);
    std::string_view cur = raw_enc[i];
    auto dec = KeyCodec::DecodeValueAsc(TypeId::TEXT, &cur);
    ASSERT_TRUE(dec.ok()) << dec.status().message();
    EXPECT_TRUE(cur.empty());
    EXPECT_EQ(dec.value().GetText(), raw_strs[i]);
  }
  for (size_t i = 0; i < raw_strs.size(); ++i) {
    for (size_t j = 0; j < raw_strs.size(); ++j) {
      EXPECT_EQ(raw_enc[i] < raw_enc[j], raw_strs[i] < raw_strs[j])
          << "Mismatch for i=" << i << " j=" << j;
    }
  }

  // Sorted sequence including multi-chunk boundaries (0, 8, 9, 16, 17 bytes).
  std::vector<std::string> sorted_strs = {""s,
                                          "\0"s,
                                          "\0a"s,
                                          "a"s,
                                          "a\0"s,
                                          "a\0b"s,
                                          "aaaaaaaa"s,
                                          "aaaaaaaa\0"s,
                                          "aaaaaaaaaaaaaaaa"s,
                                          "aaaaaaaaaaaaaaaa\0"s,
                                          "aaaaaaaaaaaaaaab"s,
                                          "ab"s,
                                          "b"s};
  for (size_t i = 0; i + 1 < sorted_strs.size(); ++i) {
    std::string a, b;
    KeyCodec::EncodeValueAsc(Value::MakeText(sorted_strs[i]), &a);
    KeyCodec::EncodeValueAsc(Value::MakeText(sorted_strs[i + 1]), &b);
    EXPECT_LT(a, b) << "Failed ordering at index " << i;
    std::string_view cur = a;
    auto dec = KeyCodec::DecodeValueAsc(TypeId::TEXT, &cur);
    ASSERT_TRUE(dec.ok());
    EXPECT_TRUE(cur.empty());
    EXPECT_EQ(dec.value().GetText(), sorted_strs[i]);
  }

  // NULL sorts after non-NULL (PG ASC NULLS LAST)
  std::string non_null_s, null_s;
  KeyCodec::EncodeValueAsc(Value::MakeText("zzz"), &non_null_s);
  KeyCodec::EncodeValueAsc(Value::Null(TypeId::TEXT), &null_s);
  EXPECT_LT(non_null_s, null_s);

  // Composite keys: table prefix isolation and multi-column decoding cursor advance.
  std::string t1_k = KeyCodec::EncodeTableLogicalKey(
      1, std::vector<Value>{Value::MakeText("a\0"s), Value::MakeInt4(-5)});
  std::string t1_k2 = KeyCodec::EncodeTableLogicalKey(
      1, std::vector<Value>{Value::MakeText("a\0"s), Value::MakeInt4(10)});
  std::string t2_k = KeyCodec::EncodeTableLogicalKey(
      2, std::vector<Value>{Value::MakeText(""s), Value::MakeInt4(INT32_MIN)});
  EXPECT_TRUE(t1_k.starts_with(KeyCodec::EncodeTablePrefix(1)));
  EXPECT_LT(t1_k, t1_k2);
  EXPECT_LT(t1_k2, t2_k);

  std::string_view cur = t1_k;
  ASSERT_EQ(cur.substr(0, 6), KeyCodec::EncodeTablePrefix(1));
  cur.remove_prefix(6);
  auto c0 = KeyCodec::DecodeValueAsc(TypeId::TEXT, &cur);
  auto c1 = KeyCodec::DecodeValueAsc(TypeId::INT4, &cur);
  ASSERT_TRUE(c0.ok());
  ASSERT_TRUE(c1.ok());
  EXPECT_TRUE(cur.empty());
  EXPECT_EQ(c0.value().GetText(), "a\0"s);
  EXPECT_EQ(c1.value().GetInt4(), -5);
}

TEST(StorageCodecTest, PrefixUpperBoundAndMvccTimestampSuffix) {
  // Ruling 2: PrefixUpperBound edge cases.
  std::string tbl1 = KeyCodec::EncodeTablePrefix(1);
  std::string tbl1_upper = KeyCodec::PrefixUpperBound(tbl1);
  EXPECT_EQ(tbl1_upper.size(), tbl1.size());
  EXPECT_EQ(tbl1_upper, KeyCodec::PrefixUpperBound(tbl1));
  EXPECT_LT(tbl1, tbl1_upper);
  EXPECT_LT(KeyCodec::EncodeTableLogicalKey(
                1, std::vector<Value>{Value::MakeInt4(INT32_MAX)}),
            tbl1_upper);
  EXPECT_LE(tbl1_upper, KeyCodec::EncodeTablePrefix(2));

  // Trailing 0xFF carry propagates and truncates so prefix "\x01\xFF" -> "\x02".
  EXPECT_EQ(KeyCodec::PrefixUpperBound("\x01\xFF"), "\x02");
  EXPECT_EQ(KeyCodec::PrefixUpperBound(std::string("\x01\xFE\xFF\xFF", 4)),
            std::string("\x01\xFF", 2));
  EXPECT_LT(std::string("\x01\xFF\xFF\xFF", 4),
            KeyCodec::PrefixUpperBound("\x01\xFF"));
  EXPECT_LE(KeyCodec::PrefixUpperBound("\x01\xFF"), std::string("\x02", 1));

  // Unbounded prefixes (all 0xFF or empty) return empty string sentinel.
  EXPECT_TRUE(KeyCodec::PrefixUpperBound("").empty());
  EXPECT_TRUE(KeyCodec::PrefixUpperBound("\xFF").empty());
  EXPECT_TRUE(KeyCodec::PrefixUpperBound("\xFF\xFF\xFF").empty());
}

TEST(StorageCodecTest, DecodeValueAscRejectsCorruptInput) {
  std::string_view empty_cur;
  EXPECT_FALSE(KeyCodec::DecodeValueAsc(TypeId::INT4, &empty_cur).ok());

  std::string bad_null_flag = "\x02\x00\x00\x00\x00";
  std::string_view bad_cur = bad_null_flag;
  EXPECT_FALSE(KeyCodec::DecodeValueAsc(TypeId::INT4, &bad_cur).ok());

  std::string short_int4 = std::string("\x00\x01\x02", 3);
  bad_cur = short_int4;
  EXPECT_FALSE(KeyCodec::DecodeValueAsc(TypeId::INT4, &bad_cur).ok());

  std::string bad_bool = std::string("\x00\x05", 2);
  bad_cur = bad_bool;
  EXPECT_FALSE(KeyCodec::DecodeValueAsc(TypeId::BOOLEAN, &bad_cur).ok());

  // Corrupt TEXT marker (< 0xF7) and non-zero padding byte.
  std::string bad_marker =
      std::string("\x00", 1) + std::string(8, '\0') + "\x10";
  bad_cur = bad_marker;
  EXPECT_FALSE(KeyCodec::DecodeValueAsc(TypeId::TEXT, &bad_cur).ok());

  std::string bad_padding =
      std::string("\x00", 1) + "a" + std::string(6, '\0') + "x\xF8";
  bad_cur = bad_padding;
  EXPECT_FALSE(KeyCodec::DecodeValueAsc(TypeId::TEXT, &bad_cur).ok());
}

TEST(StorageCodecTest, RowCodecSelectiveProjectionAndRocksPersistence) {
  using namespace std::string_literals;

  std::vector<LogicalType> schema = {{TypeId::INT4},    {TypeId::TEXT},
                                     {TypeId::BOOLEAN}, {TypeId::INT8},
                                     {TypeId::FLOAT8},  {TypeId::TEXT}};
  std::vector<Value> row = {
      Value::MakeInt4(9),       Value::Null(TypeId::TEXT),
      Value::MakeBool(true),    Value::MakeInt8(INT64_MIN + 7),
      Value::MakeFloat8(-3.25), Value::MakeText("hello\0world"s)};
  std::string encoded = RowCodec::EncodeLiveRow(1, row);
  EXPECT_EQ(RowCodec::kHeaderFixedBytes, 4u);

  // Selective, out-of-order projection.
  auto proj = RowCodec::DecodeRow(encoded, schema,
                                  std::vector<uint32_t>{2, 1, 5, 3, 4, 0});
  ASSERT_TRUE(proj.ok()) << proj.status().message();
  ASSERT_EQ(proj.value().size(), 6u);
  EXPECT_EQ(proj.value()[0].GetBool(), true);
  EXPECT_TRUE(proj.value()[1].IsNull());
  EXPECT_EQ(proj.value()[1].Type().id, TypeId::TEXT);
  EXPECT_EQ(proj.value()[2].GetText(), "hello\0world"s);
  EXPECT_EQ(proj.value()[3].GetInt8(), INT64_MIN + 7);
  EXPECT_DOUBLE_EQ(proj.value()[4].GetFloat8(), -3.25);
  EXPECT_EQ(proj.value()[5].GetInt4(), 9);

  // Empty projection returns empty vector cleanly.
  auto empty_proj =
      RowCodec::DecodeRow(encoded, schema, std::vector<uint32_t>{});
  ASSERT_TRUE(empty_proj.ok());
  EXPECT_TRUE(empty_proj.value().empty());

  // Multi-byte null_bitmap (> 8 columns) and non-trivial schema_version.
  std::vector<LogicalType> wide_schema(10, LogicalType{TypeId::INT4});
  wide_schema[8] = LogicalType{TypeId::TEXT};
  wide_schema[9] = LogicalType{TypeId::BOOLEAN};
  std::vector<Value> wide_row = {
      Value::Null(TypeId::INT4), Value::MakeInt4(1),
      Value::MakeInt4(2),        Value::MakeInt4(3),
      Value::MakeInt4(4),        Value::MakeInt4(5),
      Value::MakeInt4(6),        Value::Null(TypeId::INT4),
      Value::MakeText("col8"),   Value::Null(TypeId::BOOLEAN)};
  std::string wide_enc = RowCodec::EncodeLiveRow(0x0205, wide_row);
  auto wide_proj = RowCodec::DecodeRow(wide_enc, wide_schema,
                                       std::vector<uint32_t>{9, 8, 7, 0, 8});
  ASSERT_TRUE(wide_proj.ok()) << wide_proj.status().message();
  ASSERT_EQ(wide_proj.value().size(), 5u);
  EXPECT_TRUE(wide_proj.value()[0].IsNull());
  EXPECT_EQ(wide_proj.value()[0].Type().id, TypeId::BOOLEAN);
  EXPECT_EQ(wide_proj.value()[1].GetText(), "col8");
  EXPECT_TRUE(wide_proj.value()[2].IsNull());
  EXPECT_TRUE(wide_proj.value()[3].IsNull());
  EXPECT_EQ(wide_proj.value()[4].GetText(), "col8");

  // Error handling on empty / out-of-bounds projection / truncated buffer.
  EXPECT_FALSE(RowCodec::DecodeRow("", schema, std::vector<uint32_t>{0}).ok());
  EXPECT_FALSE(
      RowCodec::DecodeRow(encoded, schema, std::vector<uint32_t>{99}).ok());
  EXPECT_FALSE(RowCodec::DecodeRow(encoded.substr(0, 3), schema,
                                   std::vector<uint32_t>{0})
                   .ok());

  // RocksEngine persistence across close and reopen, plus UDT StorageIterator scan.
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_storage_test";
  std::filesystem::remove_all(tmp);
  std::string lk1 = KeyCodec::EncodeTableLogicalKey(
      1, std::vector<Value>{Value::MakeInt4(9)});
  {
    auto eng = RocksEngine::Open(tmp.string());
    ASSERT_TRUE(eng.ok()) << eng.status().message();
    ASSERT_NE(RocksEngineTestAccess::Db(eng.value().get()), nullptr);
    ASSERT_NE(RocksEngineTestAccess::CfMeta(eng.value().get()), nullptr);
    ASSERT_NE(RocksEngineTestAccess::CfData(eng.value().get()), nullptr);
    ASSERT_NE(RocksEngineTestAccess::CfIndex(eng.value().get()), nullptr);
    ASSERT_NE(RocksEngineTestAccess::CfSys(eng.value().get()), nullptr);

    const std::string meta_k = KeyCodec::EncodeMetaTableKey(42);
    std::string meta_v;
    auto missing = eng.value()->GetAtTimestamp(meta_k, 10, &meta_v);
    ASSERT_TRUE(missing.ok());
    EXPECT_FALSE(missing.value());

    StorageWriteBatch batch = eng.value()->NewWriteBatch();
    batch.PutUdt(meta_k, /*ts=*/1, "v1");
    batch.PutSys("sys_k", "sys_v");
    batch.PutUdt(lk1, /*ts=*/1, encoded);
    ASSERT_TRUE(eng.value()->WriteBatch(&batch, true).ok());
  }
  {
    auto eng = RocksEngine::Open(tmp.string());
    ASSERT_TRUE(eng.ok()) << eng.status().message();
    const std::string meta_k = KeyCodec::EncodeMetaTableKey(42);
    std::string meta_v;
    auto found = eng.value()->GetAtTimestamp(meta_k, 10, &meta_v);
    ASSERT_TRUE(found.ok());
    ASSERT_TRUE(found.value());
    EXPECT_EQ(meta_v, "v1");

    auto sys_val = eng.value()->GetSys("sys_k");
    ASSERT_TRUE(sys_val.ok());
    ASSERT_TRUE(sys_val.value().has_value());
    EXPECT_EQ(*sys_val.value(), "sys_v");

    std::string prefix = KeyCodec::EncodeTablePrefix(1);
    std::string upper = KeyCodec::PrefixUpperBound(prefix);
    auto it =
        eng.value()->NewStorageIterator(prefix, /*read_ts=*/1, prefix, upper);
    it->Seek(prefix);
    ASSERT_TRUE(it->Valid());
    EXPECT_LT(it->Key(), upper);
    EXPECT_EQ(it->Key(), lk1);
    EXPECT_EQ(it->Value(), encoded);
    EXPECT_EQ(it->Timestamp(), 1u);
    it->Next();
    EXPECT_FALSE(it->Valid());
    EXPECT_TRUE(it->status().ok());
  }
  std::filesystem::remove_all(tmp);
}

TEST(StorageCodecTest, RocksEngineConfiguresFourCfUdtAndTieredCompression) {
  const auto tmp = std::filesystem::temp_directory_path() /
                   "rocksql_tiered_compression_test";
  std::filesystem::remove_all(tmp);

  auto eng_res = RocksEngine::Open(tmp.string());
  ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
  auto eng = std::move(eng_res).value();

  // Verify DB-level parallel subcompactions enabled by native UDT.
  auto* db = RocksEngineTestAccess::Db(eng.get());
  const uint32_t expected_bg_jobs =
      std::clamp<uint32_t>(std::thread::hardware_concurrency(), 4u, 8u);
  const uint32_t expected_subcompactions =
      std::clamp<uint32_t>(expected_bg_jobs / 2u, 1u, 4u);
  EXPECT_EQ(db->GetDBOptions().max_background_jobs,
            static_cast<int>(expected_bg_jobs));
  EXPECT_EQ(db->GetDBOptions().max_subcompactions, expected_subcompactions);

  // Verify `cf_data` UDT comparator, tiered compression (L0/L1 LZ4, L2+/bottommost Zstd),
  // 16 KiB block size, and Whole-Key Full Bloom Filter.
  const rocksdb::Options data_opts =
      db->GetOptions(RocksEngineTestAccess::CfData(eng.get()));
  EXPECT_EQ(data_opts.comparator, rocksdb::BytewiseComparatorWithU64Ts());
  EXPECT_TRUE(data_opts.persist_user_defined_timestamps);
  EXPECT_EQ(data_opts.compression, rocksdb::kLZ4Compression);
  EXPECT_EQ(data_opts.bottommost_compression, rocksdb::kZSTD);
  ASSERT_GE(data_opts.compression_per_level.size(), 7u);
  EXPECT_EQ(data_opts.compression_per_level[0], rocksdb::kLZ4Compression);
  EXPECT_EQ(data_opts.compression_per_level[1], rocksdb::kLZ4Compression);
  for (size_t lvl = 2; lvl < data_opts.compression_per_level.size(); ++lvl) {
    EXPECT_EQ(data_opts.compression_per_level[lvl], rocksdb::kZSTD)
        << "level " << lvl;
  }
  const auto* data_bbto =
      data_opts.table_factory->GetOptions<rocksdb::BlockBasedTableOptions>();
  ASSERT_NE(data_bbto, nullptr);
  EXPECT_EQ(data_bbto->block_size, 16u * 1024u);
  EXPECT_TRUE(data_bbto->whole_key_filtering);
  EXPECT_NE(data_bbto->filter_policy, nullptr);

  // Verify `cf_index` UDT comparator, all-level LZ4, 4 KiB blocks, Whole-Key Bloom.
  const rocksdb::Options index_opts =
      db->GetOptions(RocksEngineTestAccess::CfIndex(eng.get()));
  EXPECT_EQ(index_opts.comparator, rocksdb::BytewiseComparatorWithU64Ts());
  EXPECT_TRUE(index_opts.persist_user_defined_timestamps);
  EXPECT_EQ(index_opts.compression, rocksdb::kLZ4Compression);
  EXPECT_EQ(index_opts.bottommost_compression, rocksdb::kLZ4Compression);
  const auto* index_bbto =
      index_opts.table_factory->GetOptions<rocksdb::BlockBasedTableOptions>();
  ASSERT_NE(index_bbto, nullptr);
  EXPECT_EQ(index_bbto->block_size, 4u * 1024u);
  EXPECT_TRUE(index_bbto->whole_key_filtering);
  EXPECT_NE(index_bbto->filter_policy, nullptr);

  // Verify `cf_meta` is UDT (`timestamp_size == 8`) with 4 KiB blocks, Bloom
  // filter, and LZ4 compression, while `cf_sys` remains non-UDT (`0`).
  const rocksdb::Options meta_opts =
      db->GetOptions(RocksEngineTestAccess::CfMeta(eng.get()));
  EXPECT_EQ(meta_opts.compression, rocksdb::kLZ4Compression);
  EXPECT_EQ(meta_opts.comparator->timestamp_size(), 8u);
  const auto* meta_bbto =
      meta_opts.table_factory->GetOptions<rocksdb::BlockBasedTableOptions>();
  ASSERT_NE(meta_bbto, nullptr);
  EXPECT_EQ(meta_bbto->block_size, 4u * 1024u);
  EXPECT_TRUE(meta_bbto->whole_key_filtering);
  EXPECT_NE(meta_bbto->filter_policy, nullptr);

  const rocksdb::Options sys_opts =
      db->GetOptions(RocksEngineTestAccess::CfSys(eng.get()));
  EXPECT_EQ(sys_opts.compression, rocksdb::kLZ4Compression);
  EXPECT_EQ(sys_opts.comparator->timestamp_size(), 0u);

  // Write highly compressible table + index rows, flush & compact, reopen, and
  // verify byte-for-byte integrity via `NewStorageIterator` and mixed-CF `MultiGetAtTimestamp`.
  const std::string payload_text(4096, 'Z');
  std::vector<std::pair<std::string, std::string>> expected_entries;
  std::string idx_key = KeyCodec::EncodeNonUniqueIndexKey(
      7, 1, std::vector<Value>{Value::MakeInt4(42)}, std::vector<bool>{false},
      std::vector<Value>{Value::MakeInt4(0)});
  std::string idx_val = KeyCodec::EncodeIndexValue(false, {});
  EXPECT_TRUE(idx_val.empty());
  {
    StorageWriteBatch batch = eng->NewWriteBatch();
    for (int32_t i = 0; i < 64; ++i) {
      std::string lk = KeyCodec::EncodeTableLogicalKey(
          7, std::vector<Value>{Value::MakeInt4(i)});
      std::string val = RowCodec::EncodeLiveRow(
          1, std::vector<Value>{Value::MakeInt4(i),
                                Value::MakeText(payload_text)});
      batch.PutUdt(lk, /*ts=*/1, val);
      expected_entries.emplace_back(std::move(lk), std::move(val));
    }
    batch.PutUdt(idx_key, /*ts=*/1, idx_val);
    ASSERT_TRUE(eng->WriteBatch(&batch, /*sync_wal=*/false).ok());
    ASSERT_TRUE(eng->CompactData().ok());
  }

  // Close and reopen to ensure compressed SSTs read cleanly from disk.
  eng.reset();
  eng_res = RocksEngine::Open(tmp.string());
  ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
  eng = std::move(eng_res).value();

  {
    const std::string pfx = KeyCodec::EncodeTablePrefix(7);
    auto it = eng->NewStorageIterator(pfx, /*read_ts=*/1, pfx,
                                      KeyCodec::PrefixUpperBound(pfx));
    size_t count = 0;
    for (it->Seek(pfx); it->Valid(); it->Next()) {
      ASSERT_LT(count, expected_entries.size());
      EXPECT_EQ(it->Key(), expected_entries[count].first);
      EXPECT_EQ(it->Value(), expected_entries[count].second);
      EXPECT_EQ(it->Timestamp(), 1u);
      ++count;
    }
    EXPECT_TRUE(it->status().ok());
    EXPECT_EQ(count, expected_entries.size());

    // Mixed-CF native `DB::MultiGet` across `cf_data` (`0x01`) + `cf_index` (`0x02`).
    std::vector<std::string_view> mixed_keys = {
        expected_entries[0].first,
        expected_entries[10].first,
        idx_key,
    };
    std::vector<std::optional<std::string>> vals;
    std::vector<uint64_t> commit_ts;
    std::vector<bool> found;
    ASSERT_TRUE(eng->MultiGetAtTimestamp(mixed_keys, /*read_ts=*/1, &vals,
                                         &commit_ts, &found)
                    .ok());
    ASSERT_EQ(vals.size(), 3u);
    EXPECT_TRUE(found[0] && vals[0] == expected_entries[0].second &&
                commit_ts[0] == 1u);
    EXPECT_TRUE(found[1] && vals[1] == expected_entries[10].second &&
                commit_ts[1] == 1u);
    EXPECT_TRUE(found[2] && vals[2].has_value() && vals[2]->empty() &&
                commit_ts[2] == 1u);
  }

  eng.reset();
  std::filesystem::remove_all(tmp);
}

TEST(StorageCodecTest, RowCodecSchemaVersionEvolutionAddAndDropColumns) {
  // Simulate a table evolving across 3 metadata-only schema versions:
  //   v1: (id INT4, legacy TEXT, score INT4)
  //   v2: ADD COLUMN bonus INT4 DEFAULT 100, ADD COLUMN tag TEXT DEFAULT NULL
  //       -> (id, legacy, score, bonus, tag)
  //   v3: DROP COLUMN legacy, ADD COLUMN active BOOLEAN DEFAULT true
  //       -> current logical schema: (id INT4, score INT4, bonus INT4, tag TEXT, active BOOLEAN)
  const std::vector<LogicalType> v3_schema = {
      LogicalType{TypeId::INT4},    // 0: id
      LogicalType{TypeId::INT4},    // 1: score
      LogicalType{TypeId::INT4},    // 2: bonus
      LogicalType{TypeId::TEXT},    // 3: tag
      LogicalType{TypeId::BOOLEAN}  // 4: active
  };

  // Historical row persisted under v1 (3 physical columns).
  const std::string row_v1 = RowCodec::EncodeLiveRow(
      /*schema_version=*/1,
      std::vector<Value>{Value::MakeInt4(10), Value::MakeText("dropped_me"),
                         Value::MakeInt4(55)});
  // Historical row persisted under v2 (5 physical columns; NULL score & non-NULL tag).
  const std::string row_v2 = RowCodec::EncodeLiveRow(
      /*schema_version=*/2,
      std::vector<Value>{Value::MakeInt4(20), Value::MakeText("old_v2"),
                         Value::Null(TypeId::INT4), Value::MakeInt4(250),
                         Value::MakeText("vip")});
  // Current row persisted under v3 (5 physical columns).
  const std::string row_v3 = RowCodec::EncodeLiveRow(
      /*schema_version=*/3,
      std::vector<Value>{Value::MakeInt4(30), Value::MakeInt4(99),
                         Value::MakeInt4(300), Value::Null(TypeId::TEXT),
                         Value::MakeBool(false)});

  // ReadSchemaVersion checks.
  EXPECT_EQ(RowCodec::ReadSchemaVersion(row_v1).value(), 1u);
  EXPECT_EQ(RowCodec::ReadSchemaVersion(row_v2).value(), 2u);
  EXPECT_EQ(RowCodec::ReadSchemaVersion(row_v3).value(), 3u);
  EXPECT_FALSE(RowCodec::ReadSchemaVersion("").ok());
  EXPECT_FALSE(RowCodec::ReadSchemaVersion(row_v1.substr(0, 3)).ok());

  RowVersionLayout layout_v1;
  layout_v1.schema_version = 1;
  layout_v1.physical_col_count = 3;
  layout_v1.logical_to_physical = {
      {0u, LogicalType{TypeId::INT4}, Value::Null(TypeId::INT4)},
      {2u, LogicalType{TypeId::INT4}, Value::Null(TypeId::INT4)},
      {EvolvedColumnBinding::kAbsentSlot, LogicalType{TypeId::INT4},
       Value::MakeInt4(100)},
      {EvolvedColumnBinding::kAbsentSlot, LogicalType{TypeId::TEXT},
       Value::Null(TypeId::TEXT)},
      {EvolvedColumnBinding::kAbsentSlot, LogicalType{TypeId::BOOLEAN},
       Value::MakeBool(true)},
  };

  RowVersionLayout layout_v2;
  layout_v2.schema_version = 2;
  layout_v2.physical_col_count = 5;
  layout_v2.logical_to_physical = {
      {0u, LogicalType{TypeId::INT4}, Value::Null(TypeId::INT4)},
      {2u, LogicalType{TypeId::INT4}, Value::Null(TypeId::INT4)},
      {3u, LogicalType{TypeId::INT4}, Value::MakeInt4(100)},
      {4u, LogicalType{TypeId::TEXT}, Value::Null(TypeId::TEXT)},
      {EvolvedColumnBinding::kAbsentSlot, LogicalType{TypeId::BOOLEAN},
       Value::MakeBool(true)},
  };

  size_t lookup_calls = 0;
  auto lookup_fn = [&](uint16_t ver) -> const RowVersionLayout* {
    ++lookup_calls;
    if (ver == 1)
      return &layout_v1;
    if (ver == 2)
      return &layout_v2;
    return nullptr;
  };

  auto decode_with_evolution =
      [](std::string_view raw_val, uint16_t current_ver,
         std::span<const LogicalType> current_schema, auto&& version_lookup,
         std::span<const uint32_t> proj) -> Result<std::vector<Value>> {
    std::vector<Value> result;
    result.reserve(proj.size());
    const Status st = RowCodec::ForEachProjectedCellWithEvolutionEx(
        raw_val, current_ver, current_schema,
        std::forward<decltype(version_lookup)>(version_lookup), proj,
        [&result](size_t /*out_c*/, const LogicalType& col_type, bool is_null,
                  std::string_view cell, bool is_toasted) -> Status {
          if (is_toasted) {
            return Status::Error(SqlState::INTERNAL_ERROR,
                                 "unexpected TOAST cell in test");
          }
          if (is_null) {
            result.push_back(Value::Null(col_type));
            return Status::Ok();
          }
          auto decoded = RowCodec::DecodeCellValue(col_type, cell);
          if (!decoded.ok()) {
            return decoded.status();
          }
          result.push_back(std::move(decoded).value());
          return Status::Ok();
        },
        [&result](size_t /*out_c*/, const Value& default_val) -> Status {
          result.push_back(default_val);
          return Status::Ok();
        });
    if (!st.ok()) {
      return st;
    }
    return result;
  };

  // 1. Current version (v3) takes zero-overhead fast path (lookup_fn not called).
  {
    const std::vector<uint32_t> proj = {0, 1, 2, 3, 4};
    auto res = decode_with_evolution(row_v3, /*current_ver=*/3, v3_schema,
                                     lookup_fn, proj);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(lookup_calls, 0u);
    ASSERT_EQ(res.value().size(), 5u);
    EXPECT_EQ(res.value()[0], Value::MakeInt4(30));
    EXPECT_EQ(res.value()[1], Value::MakeInt4(99));
    EXPECT_EQ(res.value()[2], Value::MakeInt4(300));
    EXPECT_TRUE(res.value()[3].IsNull());
    EXPECT_EQ(res.value()[4], Value::MakeBool(false));
  }

  // 2. Historical v1 row fills ADD COLUMN defaults & skips dropped `legacy`.
  {
    const std::vector<uint32_t> proj = {4, 2, 1, 3, 0};
    auto res = decode_with_evolution(row_v1, /*current_ver=*/3, v3_schema,
                                     lookup_fn, proj);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(lookup_calls, 1u);
    ASSERT_EQ(res.value().size(), 5u);
    EXPECT_EQ(res.value()[0], Value::MakeBool(true));  // active default
    EXPECT_EQ(res.value()[1], Value::MakeInt4(100));   // bonus default
    EXPECT_EQ(res.value()[2], Value::MakeInt4(55));    // physical slot 2
    EXPECT_TRUE(res.value()[3].IsNull());              // tag NULL default
    EXPECT_EQ(res.value()[4], Value::MakeInt4(10));    // physical slot 0
  }

  // 3. Historical v2 row preserves NULL physical slot + fills v3 `active` default.
  {
    const std::vector<uint32_t> proj = {0, 1, 2, 3, 4};
    auto res = decode_with_evolution(row_v2, /*current_ver=*/3, v3_schema,
                                     lookup_fn, proj);
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().size(), 5u);
    EXPECT_EQ(res.value()[0], Value::MakeInt4(20));
    EXPECT_TRUE(res.value()[1].IsNull());
    EXPECT_EQ(res.value()[2], Value::MakeInt4(250));
    EXPECT_EQ(res.value()[3], Value::MakeText("vip"));
    EXPECT_EQ(res.value()[4], Value::MakeBool(true));
  }

  // 4. Error handling: unknown schema version, mismatched physical_col_count,
  //    out-of-range logical projection, and truncated buffer.
  const std::string row_unknown_ver = RowCodec::EncodeLiveRow(
      /*schema_version=*/99, std::vector<Value>{Value::MakeInt4(1)});
  EXPECT_FALSE(decode_with_evolution(row_unknown_ver, 3, v3_schema, lookup_fn,
                                     std::vector<uint32_t>{0})
                   .ok());
  EXPECT_FALSE(decode_with_evolution(row_v1, 3, v3_schema, lookup_fn,
                                     std::vector<uint32_t>{99})
                   .ok());
  EXPECT_FALSE(decode_with_evolution(row_v1.substr(0, 4), 3, v3_schema,
                                     lookup_fn, std::vector<uint32_t>{0})
                   .ok());

  RowVersionLayout bad_count = layout_v1;
  bad_count.physical_col_count = 9;
  EXPECT_FALSE(decode_with_evolution(
                   row_v1, 3, v3_schema, [&](uint16_t) { return &bad_count; },
                   std::vector<uint32_t>{0})
                   .ok());

  // 5. Direct `ForEachProjectedCellWithEvolutionEx` visitor check (verifying
  //    `on_cell` vs `on_default_value` routing) and defensive invariant checks.
  {
    const std::vector<uint32_t> proj = {0, 2, 4};  // physical, default, default
    size_t cell_calls = 0;
    size_t default_calls = 0;
    Status st = RowCodec::ForEachProjectedCellWithEvolutionEx(
        row_v1, /*current_schema_version=*/3, v3_schema, lookup_fn, proj,
        [&](size_t out_c, const LogicalType& t, bool is_null,
            std::string_view cell, bool is_toasted) -> Status {
          ++cell_calls;
          EXPECT_EQ(out_c, 0u);
          EXPECT_EQ(t.id, TypeId::INT4);
          EXPECT_FALSE(is_null);
          EXPECT_FALSE(is_toasted);
          EXPECT_EQ(cell.size(), 4u);
          return Status::Ok();
        },
        [&](size_t out_c, const Value& def_val) -> Status {
          ++default_calls;
          if (out_c == 1u) {
            EXPECT_EQ(def_val, Value::MakeInt4(100));
          } else {
            EXPECT_EQ(out_c, 2u);
            EXPECT_EQ(def_val, Value::MakeBool(true));
          }
          return Status::Ok();
        });
    ASSERT_TRUE(st.ok()) << st.message();
    EXPECT_EQ(cell_calls, 1u);
    EXPECT_EQ(default_calls, 2u);
  }

  RowVersionLayout bad_ver = layout_v1;
  bad_ver.schema_version = 2;
  EXPECT_FALSE(decode_with_evolution(
                   row_v1, 3, v3_schema, [&](uint16_t) { return &bad_ver; },
                   std::vector<uint32_t>{0})
                   .ok());

  RowVersionLayout bad_type = layout_v1;
  bad_type.logical_to_physical[0].type = LogicalType{TypeId::TEXT};
  EXPECT_FALSE(decode_with_evolution(
                   row_v1, 3, v3_schema, [&](uint16_t) { return &bad_type; },
                   std::vector<uint32_t>{0})
                   .ok());

  RowVersionLayout bad_default_type = layout_v1;
  bad_default_type.logical_to_physical[2].default_value = Value::MakeText("x");
  EXPECT_FALSE(decode_with_evolution(
                   row_v1, 3, v3_schema,
                   [&](uint16_t) { return &bad_default_type; },
                   std::vector<uint32_t>{2})
                   .ok());

  RowVersionLayout bad_slot = layout_v1;
  bad_slot.logical_to_physical[0].physical_slot = 99u;
  EXPECT_FALSE(decode_with_evolution(
                   row_v1, 3, v3_schema, [&](uint16_t) { return &bad_slot; },
                   std::vector<uint32_t>{0})
                   .ok());

  RowVersionLayout bad_map_size = layout_v1;
  bad_map_size.logical_to_physical.pop_back();
  EXPECT_FALSE(decode_with_evolution(
                   row_v1, 3, v3_schema,
                   [&](uint16_t) { return &bad_map_size; },
                   std::vector<uint32_t>{0})
                   .ok());
}

TEST(StorageCodecTest, KeyBuilderAndForEachKeyCellBitForBitParity) {
  const LogicalType num_type = LogicalType::Numeric(18, 4);
  const LogicalType arr_type = LogicalType::Array(LogicalType{TypeId::INT4});
  const LogicalType struct_type =
      LogicalType::Struct({StructField{"x", LogicalType{TypeId::INT4}},
                           StructField{"y", LogicalType{TypeId::TEXT}}});

  const std::vector<LogicalType> types = {
      LogicalType{TypeId::BOOLEAN},
      LogicalType{TypeId::INT4},
      LogicalType{TypeId::INT8},
      LogicalType{TypeId::FLOAT8},
      num_type,
      LogicalType{TypeId::DATE},
      LogicalType{TypeId::TIMESTAMP},
      LogicalType{TypeId::TIMESTAMPTZ},
      LogicalType{TypeId::INTERVAL},
      LogicalType{TypeId::UUID},
      LogicalType{TypeId::TEXT},
      LogicalType{TypeId::BYTEA},
      LogicalType{TypeId::JSONB},
      arr_type,
      struct_type,
      LogicalType{TypeId::INT4},
  };

  PgUuid sample_uuid;
  for (size_t i = 0; i < 16; ++i) {
    sample_uuid.bytes[i] = static_cast<uint8_t>(0xA0u + i);
  }
  const PgInterval sample_iv{13, -4, 1234567LL};
  const std::string sample_jsonb =
      Value::ParseFromText(LogicalType{TypeId::JSONB}, R"({"k":[1,true,"hi"]})")
          .value()
          .GetJsonb();
  const std::string embedded_nul("a\0b\0cdefghij", 12);

  const std::vector<Value> vals = {
      Value::MakeBool(true),
      Value::MakeInt4(-123456),
      Value::MakeInt8(9876543210123LL),
      Value::MakeFloat8(-3.1415926535),
      Value::MakeNumeric(Int128{-99999999999LL}, 18, 4),
      Value::MakeDate(-42),
      Value::MakeTimestamp(123456789012345LL),
      Value::MakeTimestampTz(-5555555555LL),
      Value::MakeInterval(sample_iv),
      Value::MakeUuid(sample_uuid),
      Value::MakeText(embedded_nul),
      Value::MakeBytea(embedded_nul),
      Value::MakeJsonb(sample_jsonb),
      Value::MakeArray(arr_type, {Value::MakeInt4(1), Value::Null(TypeId::INT4),
                                  Value::MakeInt4(9)}),
      Value::MakeStruct(struct_type,
                        {Value::MakeInt4(7), Value::MakeText("z")}),
      Value::Null(TypeId::INT4),
  };

  for (bool is_desc : {false, true}) {
    std::string legacy;
    for (const Value& v : vals) {
      if (is_desc) {
        KeyCodec::EncodeValueDesc(v, &legacy);
      } else {
        KeyCodec::EncodeValueAsc(v, &legacy);
      }
    }

    std::string built;
    KeyCodec::KeyBuilder kb(&built);
    kb.AppendBool(true, is_desc);
    kb.AppendInt4(-123456, is_desc);
    kb.AppendInt8(9876543210123LL, is_desc);
    kb.AppendFloat8(-3.1415926535, is_desc);
    kb.AppendNumeric(Int128{-99999999999LL}, is_desc);
    kb.AppendDate(-42, is_desc);
    kb.AppendTimestamp(123456789012345LL, is_desc);
    kb.AppendTimestampTz(-5555555555LL, is_desc);
    kb.AppendInterval(sample_iv, is_desc);
    kb.AppendUuid(sample_uuid, is_desc);
    kb.AppendText(embedded_nul, is_desc);
    kb.AppendBytea(embedded_nul, is_desc);
    kb.AppendJsonb(sample_jsonb, is_desc);
    kb.AppendValue(vals[13], is_desc);
    kb.AppendValue(vals[14], is_desc);
    kb.AppendNull(is_desc);

    ASSERT_EQ(built, legacy) << "Parity mismatch for is_desc=" << is_desc;

    // Verify `SkipKeyCell` consumes the exact byte range cleanly.
    std::string_view skip_cursor(built);
    for (size_t i = 0; i < types.size(); ++i) {
      bool was_null = false;
      ASSERT_TRUE(
          KeyCodec::SkipKeyCell(types[i], is_desc, &skip_cursor, &was_null)
              .ok());
      EXPECT_EQ(was_null, vals[i].IsNull());
    }
    EXPECT_TRUE(skip_cursor.empty());

    // Verify `ForEachKeyCell` (including `std::vector<bool>` overload) matches
    // every decoded scalar, varlen, composite, and NULL cell.
    std::vector<bool> desc_flags(types.size(), is_desc);
    std::string_view read_cursor(built);
    size_t visited = 0;
    Status st = KeyCodec::ForEachKeyCell(
        &read_cursor, types, desc_flags,
        [&](size_t col, const KeyCodec::UnboxedKeyCell& cell) {
          ++visited;
          EXPECT_EQ(cell.is_null, vals[col].IsNull());
          if (cell.is_null) {
            return;
          }
          switch (types[col].id) {
            case TypeId::BOOLEAN:
              EXPECT_EQ(cell.bool_val, vals[col].GetBool());
              break;
            case TypeId::INT4:
              EXPECT_EQ(cell.i32_val, vals[col].GetInt4());
              break;
            case TypeId::DATE:
              EXPECT_EQ(cell.i32_val, vals[col].GetDate());
              break;
            case TypeId::INT8:
              EXPECT_EQ(cell.i64_val, vals[col].GetInt8());
              break;
            case TypeId::TIMESTAMP:
              EXPECT_EQ(cell.i64_val, vals[col].GetTimestamp());
              break;
            case TypeId::TIMESTAMPTZ:
              EXPECT_EQ(cell.i64_val, vals[col].GetTimestampTz());
              break;
            case TypeId::FLOAT8:
              EXPECT_DOUBLE_EQ(cell.f64_val, vals[col].GetFloat8());
              break;
            case TypeId::NUMERIC:
              EXPECT_EQ(cell.i128_val, vals[col].GetNumeric());
              break;
            case TypeId::INTERVAL:
              EXPECT_EQ(IntervalTotalUsecs(cell.interval_val),
                        IntervalTotalUsecs(vals[col].GetInterval()));
              break;
            case TypeId::UUID:
              EXPECT_EQ(cell.uuid_val, vals[col].GetUuid());
              break;
            case TypeId::TEXT:
              EXPECT_EQ(cell.bytes_val, vals[col].GetText());
              break;
            case TypeId::BYTEA:
              EXPECT_EQ(cell.bytes_val, vals[col].GetBytea());
              break;
            case TypeId::JSONB:
              EXPECT_EQ(cell.bytes_val, vals[col].GetJsonb());
              break;
            case TypeId::VECTOR:
              EXPECT_EQ(cell.bytes_val, vals[col].GetVectorBytes());
              break;
            case TypeId::GEOMETRY:
              EXPECT_EQ(cell.bytes_val, vals[col].GetGeometryBytes());
              break;
            case TypeId::ARRAY:
            case TypeId::STRUCT:
              ASSERT_NE(cell.composite_val, nullptr);
              EXPECT_EQ(*cell.composite_val, vals[col]);
              break;
            case TypeId::JSONPATH:
            case TypeId::SQL_NULL:
            case TypeId::INVALID:
              FAIL();
          }
        });
    ASSERT_TRUE(st.ok()) << st.message();
    EXPECT_EQ(visited, types.size());
    EXPECT_TRUE(read_cursor.empty());
  }
}

TEST(RocksEngineHtapTuningTest,
     PrefixExtractorForwardBackwardAndUpperBoundExactness) {
  const auto tmp = std::filesystem::temp_directory_path() /
                   "rocksql_rocks_prefix_bloom_test";
  std::filesystem::remove_all(tmp);

  auto eng_res = RocksEngine::Open(tmp.string());
  ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
  auto eng = std::move(eng_res).value();

  auto* db = RocksEngineTestAccess::Db(eng.get());
  ASSERT_NE(db, nullptr);

  // Verify fixed prefix extractors on `cf_data` (6B) and `cf_index` (9B), while
  // preserving whole-key Bloom filtering and leaving `cf_meta`/`cf_sys`
  // without a prefix extractor.
  {
    const rocksdb::Options data_opts =
        db->GetOptions(RocksEngineTestAccess::CfData(eng.get()));
    ASSERT_NE(data_opts.prefix_extractor, nullptr);
    EXPECT_FALSE(data_opts.prefix_extractor->InDomain(rocksdb::Slice("12345")));
    EXPECT_TRUE(data_opts.prefix_extractor->InDomain(rocksdb::Slice("123456")));
    EXPECT_EQ(
        data_opts.prefix_extractor->Transform(rocksdb::Slice("123456789")),
        rocksdb::Slice("123456"));
    const auto* data_bbto =
        data_opts.table_factory->GetOptions<rocksdb::BlockBasedTableOptions>();
    ASSERT_NE(data_bbto, nullptr);
    EXPECT_TRUE(data_bbto->whole_key_filtering);

    const rocksdb::Options index_opts =
        db->GetOptions(RocksEngineTestAccess::CfIndex(eng.get()));
    ASSERT_NE(index_opts.prefix_extractor, nullptr);
    EXPECT_FALSE(
        index_opts.prefix_extractor->InDomain(rocksdb::Slice("12345678")));
    EXPECT_TRUE(
        index_opts.prefix_extractor->InDomain(rocksdb::Slice("123456789")));
    EXPECT_EQ(
        index_opts.prefix_extractor->Transform(rocksdb::Slice("1234567890ab")),
        rocksdb::Slice("123456789"));
    const auto* index_bbto =
        index_opts.table_factory->GetOptions<rocksdb::BlockBasedTableOptions>();
    ASSERT_NE(index_bbto, nullptr);
    EXPECT_TRUE(index_bbto->whole_key_filtering);

    const rocksdb::Options meta_opts =
        db->GetOptions(RocksEngineTestAccess::CfMeta(eng.get()));
    EXPECT_EQ(meta_opts.prefix_extractor, nullptr);

    const rocksdb::Options sys_opts =
        db->GetOptions(RocksEngineTestAccess::CfSys(eng.get()));
    EXPECT_EQ(sys_opts.prefix_extractor, nullptr);
  }

  // Populate 3 tables (`cf_data`) and 3 secondary indexes (`cf_index`) flushed
  // across separate SSTs so prefix bloom filters are exercised on disk.
  struct KvPair {
    std::string key;
    std::string val;
  };
  constexpr uint32_t kTableIds[3] = {10, 11, 12};
  constexpr uint32_t kIndexIds[3] = {1, 2, 3};
  constexpr int32_t kRowsPerTable = 10;

  std::vector<std::vector<KvPair>> table_rows(3);
  std::vector<std::vector<KvPair>> index_rows(3);
  std::vector<KvPair> all_data_rows;

  TxnManager mgr(eng.get(), /*sync_wal=*/false);
  rocksdb::FlushOptions flush_opts;
  flush_opts.wait = true;

  for (size_t t = 0; t < 3; ++t) {
    auto txn = mgr.Begin();
    for (int32_t i = 0; i < kRowsPerTable; ++i) {
      std::string dk = KeyCodec::EncodeTableLogicalKey(
          kTableIds[t], std::vector<Value>{Value::MakeInt4(i)});
      std::string dv = RowCodec::EncodeLiveRow(
          1, std::vector<Value>{
                 Value::MakeInt4(i),
                 Value::MakeInt4(static_cast<int32_t>(t * 100 + i))});
      ASSERT_TRUE(txn->BufferPut(dk, dv, WriteIntent::INSERT).ok());
      table_rows[t].push_back({dk, dv});
      all_data_rows.push_back({std::move(dk), std::move(dv)});

      std::string ik = KeyCodec::EncodeNonUniqueIndexKey(
          kTableIds[t], kIndexIds[t],
          std::vector<Value>{Value::MakeInt4(i * 10)}, std::vector<bool>{false},
          std::vector<Value>{Value::MakeInt4(i)});
      std::string iv = KeyCodec::EncodeIndexValue(false, {});
      ASSERT_TRUE(txn->BufferPut(ik, iv, WriteIntent::INSERT).ok());
      index_rows[t].push_back({std::move(ik), std::move(iv)});
    }
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(txn.get()).ok());

    ASSERT_TRUE(
        db->Flush(flush_opts, RocksEngineTestAccess::CfData(eng.get())).ok());
    ASSERT_TRUE(
        db->Flush(flush_opts, RocksEngineTestAccess::CfIndex(eng.get())).ok());
  }

  // Also persist a catalog key in `cf_meta` to verify non-prefixed CF scans.
  const std::string meta_k = KeyCodec::EncodeMetaTableKey(10);
  {
    StorageWriteBatch wb = eng->NewWriteBatch();
    wb.PutUdt(meta_k, /*ts=*/1, "meta_payload");
    ASSERT_TRUE(eng->WriteBatch(&wb, /*sync_wal=*/false).ok());
  }

  const uint64_t read_ts = mgr.CurrentTimestamp();

  auto collect_storage_fwd =
      [&](std::string_view hint, std::string_view start_key,
          std::string_view end_key) -> std::vector<KvPair> {
    auto it =
        eng->NewStorageIterator(hint, read_ts, start_key, end_key,
                                kOltpScanReadOptions, ScanDirection::FORWARD);
    EXPECT_NE(it, nullptr);
    if (start_key.empty()) {
      it->SeekToFirst();
    } else {
      it->Seek(start_key);
    }
    std::vector<KvPair> out;
    while (it->Valid()) {
      out.push_back({std::string(it->Key()), std::string(it->Value())});
      it->Next();
    }
    EXPECT_TRUE(it->status().ok()) << it->status().message();
    return out;
  };

  auto collect_storage_bwd =
      [&](std::string_view hint, std::string_view start_key,
          std::string_view end_key) -> std::vector<KvPair> {
    auto it =
        eng->NewStorageIterator(hint, read_ts, start_key, end_key,
                                kOltpScanReadOptions, ScanDirection::BACKWARD);
    EXPECT_NE(it, nullptr);
    it->SeekToLast();
    std::vector<KvPair> out;
    while (it->Valid()) {
      out.push_back({std::string(it->Key()), std::string(it->Value())});
      it->Prev();
    }
    EXPECT_TRUE(it->status().ok()) << it->status().message();
    return out;
  };

  auto expect_kv_eq = [](const std::vector<KvPair>& actual,
                         const std::vector<KvPair>& expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
      EXPECT_EQ(actual[i].key, expected[i].key);
      EXPECT_EQ(actual[i].val, expected[i].val);
    }
  };

  // 1 & 2. Forward & backward full-table scans on all 3 tables (both direct
  // `NewStorageIterator` and `TxnIterator` via `Transaction::ScanRange`).
  auto reader =
      mgr.Begin(IsolationLevel::REPEATABLE_READ, AccessMode::READ_ONLY);
  for (size_t t = 0; t < 3; ++t) {
    const std::string pfx = KeyCodec::EncodeTablePrefix(kTableIds[t]);
    const std::string upper = KeyCodec::PrefixUpperBound(pfx);

    std::vector<KvPair> rev_expected = table_rows[t];
    std::reverse(rev_expected.begin(), rev_expected.end());

    expect_kv_eq(collect_storage_fwd(pfx, pfx, upper), table_rows[t]);
    expect_kv_eq(collect_storage_bwd(pfx, pfx, upper), rev_expected);

    // Intra-prefix sub-range forward & backward scans.
    const std::string sub_lo = table_rows[t][2].key;
    const std::string sub_hi = table_rows[t][7].key;
    std::vector<KvPair> sub_expected(table_rows[t].begin() + 2,
                                     table_rows[t].begin() + 7);
    std::vector<KvPair> sub_rev = sub_expected;
    std::reverse(sub_rev.begin(), sub_rev.end());
    expect_kv_eq(collect_storage_fwd(pfx, sub_lo, sub_hi), sub_expected);
    expect_kv_eq(collect_storage_bwd(pfx, sub_lo, sub_hi), sub_rev);

    auto txn_fwd = reader->ScanRange(pfx, upper, ScanDirection::FORWARD);
    std::vector<KvPair> txn_fwd_out;
    for (; txn_fwd->Valid(); txn_fwd->Next()) {
      txn_fwd_out.push_back(
          {std::string(txn_fwd->LogicalKey()), std::string(txn_fwd->Value())});
    }
    ASSERT_TRUE(txn_fwd->status().ok()) << txn_fwd->status().message();
    expect_kv_eq(txn_fwd_out, table_rows[t]);

    auto txn_bwd = reader->ScanRange(pfx, upper, ScanDirection::BACKWARD);
    std::vector<KvPair> txn_bwd_out;
    for (; txn_bwd->Valid(); txn_bwd->Next()) {
      txn_bwd_out.push_back(
          {std::string(txn_bwd->LogicalKey()), std::string(txn_bwd->Value())});
    }
    ASSERT_TRUE(txn_bwd->status().ok()) << txn_bwd->status().message();
    expect_kv_eq(txn_bwd_out, rev_expected);
  }

  // 3. Forward & backward full-index scans + point `GetAtTimestamp` /
  // `MultiGetAtTimestamp` / `HasPutInTimestampRange` exactness.
  for (size_t t = 0; t < 3; ++t) {
    const std::string ipfx =
        KeyCodec::EncodeIndexPrefix(kTableIds[t], kIndexIds[t]);
    const std::string iupper = KeyCodec::PrefixUpperBound(ipfx);

    std::vector<KvPair> rev_expected = index_rows[t];
    std::reverse(rev_expected.begin(), rev_expected.end());

    expect_kv_eq(collect_storage_fwd(ipfx, ipfx, iupper), index_rows[t]);
    expect_kv_eq(collect_storage_bwd(ipfx, ipfx, iupper), rev_expected);

    auto txn_bwd = reader->ScanRange(ipfx, iupper, ScanDirection::BACKWARD);
    std::vector<KvPair> txn_bwd_out;
    for (; txn_bwd->Valid(); txn_bwd->Next()) {
      txn_bwd_out.push_back(
          {std::string(txn_bwd->LogicalKey()), std::string(txn_bwd->Value())});
    }
    ASSERT_TRUE(txn_bwd->status().ok()) << txn_bwd->status().message();
    expect_kv_eq(txn_bwd_out, rev_expected);
  }

  {
    std::string val_out;
    uint64_t commit_ts = 0;
    auto got = eng->GetAtTimestamp(table_rows[1][4].key, read_ts, &val_out,
                                   &commit_ts);
    ASSERT_TRUE(got.ok()) << got.status().message();
    EXPECT_TRUE(got.value());
    EXPECT_EQ(val_out, table_rows[1][4].val);

    const std::string missing_key = KeyCodec::EncodeTableLogicalKey(
        kTableIds[1], std::vector<Value>{Value::MakeInt4(9999)});
    auto miss = eng->GetAtTimestamp(missing_key, read_ts, &val_out);
    ASSERT_TRUE(miss.ok());
    EXPECT_FALSE(miss.value());

    std::vector<std::string_view> mg_keys = {
        table_rows[0][3].key,
        missing_key,
        table_rows[2][7].key,
        index_rows[1][5].key,
    };
    std::vector<std::optional<std::string>> mg_vals;
    std::vector<uint64_t> mg_ts;
    std::vector<bool> mg_found;
    ASSERT_TRUE(
        eng->MultiGetAtTimestamp(mg_keys, read_ts, &mg_vals, &mg_ts, &mg_found)
            .ok());
    ASSERT_EQ(mg_found.size(), 4u);
    EXPECT_TRUE(mg_found[0] && mg_vals[0] == table_rows[0][3].val);
    EXPECT_FALSE(mg_found[1]);
    EXPECT_TRUE(mg_found[2] && mg_vals[2] == table_rows[2][7].val);
    EXPECT_TRUE(mg_found[3] && mg_vals[3] == index_rows[1][5].val);

    auto has_put =
        eng->HasPutInTimestampRange(table_rows[0][0].key, 1, read_ts);
    ASSERT_TRUE(has_put.ok());
    EXPECT_TRUE(has_put.value());
    auto no_put = eng->HasPutInTimestampRange(missing_key, 1, read_ts);
    ASSERT_TRUE(no_put.ok());
    EXPECT_FALSE(no_put.value());
  }

  // 4. Unbounded and cross-prefix scans across all 3 tables return all rows.
  {
    std::vector<KvPair> all_rev = all_data_rows;
    std::reverse(all_rev.begin(), all_rev.end());

    const std::string pfx0 = KeyCodec::EncodeTablePrefix(kTableIds[0]);
    const std::string upper2 =
        KeyCodec::PrefixUpperBound(KeyCodec::EncodeTablePrefix(kTableIds[2]));

    expect_kv_eq(collect_storage_fwd(pfx0, "", ""), all_data_rows);
    expect_kv_eq(collect_storage_bwd(pfx0, "", ""), all_rev);
    expect_kv_eq(collect_storage_fwd(pfx0, pfx0, upper2), all_data_rows);
    expect_kv_eq(collect_storage_bwd(pfx0, pfx0, upper2), all_rev);

    const std::string meta_pfx = KeyCodec::EncodeMetaPrefix();
    const std::string meta_upper = KeyCodec::EncodeMetaPrefixUpperBound();
    auto meta_res = collect_storage_fwd(meta_pfx, meta_pfx, meta_upper);
    ASSERT_EQ(meta_res.size(), 1u);
    EXPECT_EQ(meta_res[0].key, meta_k);
    EXPECT_EQ(meta_res[0].val, "meta_payload");
  }

  mgr.Abort(reader.get());
  eng.reset();
  std::filesystem::remove_all(tmp);
}

TEST(RocksEngineHtapTuningTest,
     ElasticBlockCacheResizeAndStorageStatsReporting) {
  const auto tmp =
      std::filesystem::temp_directory_path() / "rocksql_rocks_htap_stats_test";
  std::filesystem::remove_all(tmp);

  constexpr uint64_t kCache16MiB = 16ULL * 1024ULL * 1024ULL;
  constexpr uint64_t kCache8MiB = 8ULL * 1024ULL * 1024ULL;
  constexpr uint64_t kWbm16MiB = 16ULL * 1024ULL * 1024ULL;
  constexpr uint64_t kRate50MiBps = 50ULL * 1024ULL * 1024ULL;

  const RocksEngineOptions opts{
      .block_cache_bytes = kCache16MiB,
      .write_buffer_bytes = kWbm16MiB,
      .max_background_jobs = 4,
      .rate_limit_bytes_per_sec = kRate50MiBps,
  };
  auto eng_res = RocksEngine::Open(tmp.string(), opts);
  ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
  auto eng = std::move(eng_res).value();

  auto* db = RocksEngineTestAccess::Db(eng.get());
  ASSERT_NE(db, nullptr);
  const rocksdb::DBOptions db_opts = db->GetDBOptions();
  ASSERT_NE(db_opts.rate_limiter, nullptr);
  // With `auto_tuned = true`, RocksDB `GenericRateLimiter` starts at
  // `rate_limit / 2` and scales dynamically in `[rate_limit / 20, rate_limit]`.
  EXPECT_EQ(db_opts.rate_limiter->GetBytesPerSecond(),
            static_cast<int64_t>(kRate50MiBps / 2u));
  EXPECT_EQ(db_opts.bytes_per_sync, 1ULL << 20);
  EXPECT_EQ(db_opts.wal_bytes_per_sync, 1ULL << 20);
  ASSERT_NE(db_opts.statistics, nullptr);
  EXPECT_EQ(db_opts.statistics->get_stats_level(),
            rocksdb::StatsLevel::kExceptDetailedTimers);
  EXPECT_EQ(db_opts.max_background_jobs, 4);
  EXPECT_EQ(db_opts.max_subcompactions, 2u);

  for (rocksdb::ColumnFamilyHandle* cf : {
           RocksEngineTestAccess::CfData(eng.get()),
           RocksEngineTestAccess::CfIndex(eng.get()),
           RocksEngineTestAccess::CfMeta(eng.get()),
           RocksEngineTestAccess::CfSys(eng.get()),
       }) {
    const rocksdb::Options cf_opts = db->GetOptions(cf);
    const auto* bbto =
        cf_opts.table_factory->GetOptions<rocksdb::BlockBasedTableOptions>();
    ASSERT_NE(bbto, nullptr);
    EXPECT_TRUE(bbto->cache_index_and_filter_blocks);
    EXPECT_TRUE(bbto->cache_index_and_filter_blocks_with_high_priority);
    EXPECT_TRUE(bbto->pin_l0_filter_and_index_blocks_in_cache);
  }

  // Verify per-CF memtable sizing derived from `kWbm16MiB`.
  {
    const rocksdb::Options default_opts =
        db->GetOptions(db->DefaultColumnFamily());
    EXPECT_EQ(default_opts.write_buffer_size, 1ULL << 20);
    EXPECT_EQ(default_opts.max_write_buffer_number, 2);

    const rocksdb::Options sys_opts =
        db->GetOptions(RocksEngineTestAccess::CfSys(eng.get()));
    EXPECT_EQ(sys_opts.write_buffer_size, 1ULL << 20);
    EXPECT_EQ(sys_opts.max_write_buffer_number, 2);

    const rocksdb::Options meta_opts =
        db->GetOptions(RocksEngineTestAccess::CfMeta(eng.get()));
    EXPECT_EQ(meta_opts.write_buffer_size, 1ULL << 20);
    EXPECT_EQ(meta_opts.max_write_buffer_number, 2);

    const rocksdb::Options data_opts =
        db->GetOptions(RocksEngineTestAccess::CfData(eng.get()));
    EXPECT_EQ(data_opts.write_buffer_size, 4ULL << 20);
    EXPECT_EQ(data_opts.max_write_buffer_number, 4);

    const rocksdb::Options index_opts =
        db->GetOptions(RocksEngineTestAccess::CfIndex(eng.get()));
    EXPECT_EQ(index_opts.write_buffer_size, 4ULL << 20);
    EXPECT_EQ(index_opts.max_write_buffer_number, 4);
  }

  // Write rows, flush to L0 SSTs, and read rows to populate block cache stats.
  const std::string payload(256, 'A');
  {
    StorageWriteBatch wb = eng->NewWriteBatch();
    for (int32_t i = 0; i < 64; ++i) {
      std::string lk = KeyCodec::EncodeTableLogicalKey(
          1, std::vector<Value>{Value::MakeInt4(i)});
      std::string val = RowCodec::EncodeLiveRow(
          1, std::vector<Value>{Value::MakeInt4(i), Value::MakeText(payload)});
      wb.PutUdt(lk, /*ts=*/1, val);
    }
    ASSERT_TRUE(eng->WriteBatch(&wb, /*sync_wal=*/false).ok());
    rocksdb::FlushOptions fo;
    fo.wait = true;
    ASSERT_TRUE(db->Flush(fo, RocksEngineTestAccess::CfData(eng.get())).ok());
  }

  for (int pass = 0; pass < 2; ++pass) {
    for (int32_t i = 0; i < 64; ++i) {
      std::string lk = KeyCodec::EncodeTableLogicalKey(
          1, std::vector<Value>{Value::MakeInt4(i)});
      std::string val;
      auto res = eng->GetAtTimestamp(lk, /*read_ts=*/1, &val);
      ASSERT_TRUE(res.ok());
      ASSERT_TRUE(res.value());
    }
  }

  // Write one unflushed row so active memtable telemetry is also populated.
  {
    StorageWriteBatch wb = eng->NewWriteBatch();
    wb.PutUdt(KeyCodec::EncodeTableLogicalKey(
                  1, std::vector<Value>{Value::MakeInt4(999)}),
              /*ts=*/2,
              RowCodec::EncodeLiveRow(
                  1, std::vector<Value>{Value::MakeInt4(999),
                                        Value::MakeText(payload)}));
    ASSERT_TRUE(eng->WriteBatch(&wb, /*sync_wal=*/false).ok());
  }

  const RocksStorageStats stats = eng->GetStorageStats();
  EXPECT_EQ(stats.block_cache_capacity_bytes, kCache16MiB);
  EXPECT_EQ(stats.write_buffer_capacity_bytes, kWbm16MiB);
  EXPECT_GT(stats.block_cache_hits + stats.block_cache_misses, 0u);
  EXPECT_GT(stats.total_sst_bytes, 0u);
  EXPECT_GT(stats.l0_file_count, 0u);
  EXPECT_GT(stats.cur_size_all_mem_tables, 0u);
  EXPECT_FALSE(stats.is_write_stopped);

  eng->SetBlockCacheCapacity(kCache8MiB);
  EXPECT_EQ(eng->BlockCacheCapacityBytes(), kCache8MiB);
  EXPECT_EQ(eng->GetStorageStats().block_cache_capacity_bytes, kCache8MiB);

  eng.reset();
  std::filesystem::remove_all(tmp);
}

TEST(StorageCodecTest, ComputeMidpointKeyInt4Int8AdjacentAndPrefixFree) {
  auto is_prefix_free = [](std::string_view lo, std::string_view hi,
                           std::string_view mid) -> bool {
    for (size_t len = 1; len < mid.size(); ++len) {
      const std::string_view p = mid.substr(0, len);
      const bool pref_lo = (len < lo.size() && lo.substr(0, len) == p);
      const bool pref_hi = (len < hi.size() && hi.substr(0, len) == p);
      if (!pref_lo && !pref_hi) {
        return false;
      }
    }
    return true;
  };

  // Equal, reversed, and empty upper bounds return std::nullopt.
  EXPECT_FALSE(KeyCodec::ComputeMidpointKey("abc", "abc").has_value());
  EXPECT_FALSE(KeyCodec::ComputeMidpointKey("abd", "abc").has_value());
  EXPECT_FALSE(KeyCodec::ComputeMidpointKey("a", "").has_value());

  // Adjacent INT4 and INT8 primary keys (`gap == 1`) return std::nullopt.
  {
    const std::string k1 = KeyCodec::EncodeTableLogicalKey(
        7, std::vector<Value>{Value::MakeInt4(42)});
    const std::string k2 = KeyCodec::EncodeTableLogicalKey(
        7, std::vector<Value>{Value::MakeInt4(43)});
    EXPECT_FALSE(KeyCodec::ComputeMidpointKey(k1, k2).has_value());

    const std::string k255 = KeyCodec::EncodeTableLogicalKey(
        7, std::vector<Value>{Value::MakeInt4(255)});
    const std::string k256 = KeyCodec::EncodeTableLogicalKey(
        7, std::vector<Value>{Value::MakeInt4(256)});
    EXPECT_FALSE(KeyCodec::ComputeMidpointKey(k255, k256).has_value());

    const std::string i8_lo = KeyCodec::EncodeTableLogicalKey(
        7, std::vector<Value>{Value::MakeInt8(1000000000000LL)});
    const std::string i8_hi = KeyCodec::EncodeTableLogicalKey(
        7, std::vector<Value>{Value::MakeInt8(1000000000001LL)});
    EXPECT_FALSE(KeyCodec::ComputeMidpointKey(i8_lo, i8_hi).has_value());
  }

  // Balanced multi-byte big-endian averaging on INT4 keys where leading
  // differing byte has `b - a == 1`: `[65280, 130816]` must split near the
  // true midpoint `98048` (NOT skewed to `65408`).
  {
    const std::string lo = KeyCodec::EncodeTableLogicalKey(
        7, std::vector<Value>{Value::MakeInt4(65280)});
    const std::string hi = KeyCodec::EncodeTableLogicalKey(
        7, std::vector<Value>{Value::MakeInt4(130816)});
    const auto mid = KeyCodec::ComputeMidpointKey(lo, hi);
    ASSERT_TRUE(mid.has_value());
    EXPECT_LE(mid->size(), std::min(lo.size(), hi.size()));
    EXPECT_LT(lo, *mid);
    EXPECT_LT(*mid, hi);
    EXPECT_TRUE(is_prefix_free(lo, hi, *mid));

    // Compare against the encoded key at 90,000 and 105,000 to verify balance.
    const std::string k_low_check = KeyCodec::EncodeTableLogicalKey(
        7, std::vector<Value>{Value::MakeInt4(90000)});
    const std::string k_high_check = KeyCodec::EncodeTableLogicalKey(
        7, std::vector<Value>{Value::MakeInt4(105000)});
    EXPECT_GT(*mid, k_low_check);
    EXPECT_LT(*mid, k_high_check);
  }

  // Balanced multi-byte big-endian averaging on INT8 keys across byte
  // boundaries (`[0, 100000]` -> midpoint near `50000`, and `[0, 300]` -> exact
  // `150`).
  {
    const std::string lo = KeyCodec::EncodeTableLogicalKey(
        9, std::vector<Value>{Value::MakeInt8(0)});
    const std::string hi = KeyCodec::EncodeTableLogicalKey(
        9, std::vector<Value>{Value::MakeInt8(100000)});
    const auto mid = KeyCodec::ComputeMidpointKey(lo, hi);
    ASSERT_TRUE(mid.has_value());
    EXPECT_LE(mid->size(), std::min(lo.size(), hi.size()));
    EXPECT_LT(lo, *mid);
    EXPECT_LT(*mid, hi);
    EXPECT_TRUE(is_prefix_free(lo, hi, *mid));

    const std::string k45k = KeyCodec::EncodeTableLogicalKey(
        9, std::vector<Value>{Value::MakeInt8(45000)});
    const std::string k55k = KeyCodec::EncodeTableLogicalKey(
        9, std::vector<Value>{Value::MakeInt8(55000)});
    EXPECT_GT(*mid, k45k);
    EXPECT_LT(*mid, k55k);
  }
  {
    const std::string lo = KeyCodec::EncodeTableLogicalKey(
        9, std::vector<Value>{Value::MakeInt8(0)});
    const std::string hi = KeyCodec::EncodeTableLogicalKey(
        9, std::vector<Value>{Value::MakeInt8(300)});
    const auto mid = KeyCodec::ComputeMidpointKey(lo, hi);
    ASSERT_TRUE(mid.has_value());
    EXPECT_LE(mid->size(), std::min(lo.size(), hi.size()));
    const std::string k149 = KeyCodec::EncodeTableLogicalKey(
        9, std::vector<Value>{Value::MakeInt8(149)});
    const std::string k151 = KeyCodec::EncodeTableLogicalKey(
        9, std::vector<Value>{Value::MakeInt8(151)});
    EXPECT_GT(*mid, k149);
    EXPECT_LT(*mid, k151);
    EXPECT_TRUE(is_prefix_free(lo, hi, *mid));
  }

  // Table prefix lower bound and `PrefixUpperBound` upper bound remain
  // prefix-free and strictly ordered.
  {
    const std::string prefix = KeyCodec::EncodeTablePrefix(12);
    const std::string prefix_end = KeyCodec::PrefixUpperBound(prefix);
    const std::string key = KeyCodec::EncodeTableLogicalKey(
        12, std::vector<Value>{Value::MakeInt8(500000)});

    const auto mid_lo = KeyCodec::ComputeMidpointKey(prefix, key);
    ASSERT_TRUE(mid_lo.has_value());
    EXPECT_LT(prefix, *mid_lo);
    EXPECT_LT(*mid_lo, key);
    EXPECT_TRUE(is_prefix_free(prefix, key, *mid_lo));

    const auto mid_hi = KeyCodec::ComputeMidpointKey(key, prefix_end);
    ASSERT_TRUE(mid_hi.has_value());
    EXPECT_LT(key, *mid_hi);
    EXPECT_LT(*mid_hi, prefix_end);
    EXPECT_TRUE(is_prefix_free(key, prefix_end, *mid_hi));
  }
}

TEST(StorageCodecTest,
     EstimateRangesApproximateBytesIsolatedAcrossSharedSstsAndMemTables) {
  const auto tmp =
      std::filesystem::temp_directory_path() / "rocksql_approx_bytes_iso_test";
  std::filesystem::remove_all(tmp);

  auto eng_res = RocksEngine::Open(tmp.string());
  ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
  auto eng = std::move(eng_res).value();
  rocksdb::DB* db = RocksEngineTestAccess::Db(eng.get());
  ASSERT_NE(db, nullptr);

  // Build pseudo-random payloads so compression does not collapse SST blocks.
  auto make_payload = [](uint32_t seed, size_t len) -> std::string {
    std::string s(len, '\0');
    uint64_t x = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(seed);
    for (size_t i = 0; i < len; ++i) {
      x ^= x >> 12;
      x ^= x << 25;
      x ^= x >> 27;
      s[i] = static_cast<char>((x * 0x2545F4914F6CDD1DULL) >> 56);
    }
    return s;
  };

  // Write small Table 1 (16 rows) and large Table 2 (2,000 rows x 512B) into
  // the SAME flushed SST to verify strict table-scoped range isolation.
  {
    StorageWriteBatch wb = eng->NewWriteBatch();
    for (int32_t i = 1; i <= 16; ++i) {
      std::string lk = KeyCodec::EncodeTableLogicalKey(
          1, std::vector<Value>{Value::MakeInt4(i)});
      std::string val = RowCodec::EncodeLiveRow(
          1, std::vector<Value>{Value::MakeInt4(i),
                                Value::MakeText(make_payload(i, 64))});
      wb.PutUdt(lk, /*ts=*/1, val);
    }
    for (int32_t i = 1; i <= 2000; ++i) {
      std::string lk = KeyCodec::EncodeTableLogicalKey(
          2, std::vector<Value>{Value::MakeInt4(i)});
      std::string val = RowCodec::EncodeLiveRow(
          1, std::vector<Value>{Value::MakeInt4(i),
                                Value::MakeText(make_payload(10000 + i, 512))});
      wb.PutUdt(lk, /*ts=*/1, val);
    }
    ASSERT_TRUE(eng->WriteBatch(&wb, /*sync_wal=*/false).ok());
    rocksdb::FlushOptions fo;
    fo.wait = true;
    ASSERT_TRUE(db->Flush(fo, RocksEngineTestAccess::CfData(eng.get())).ok());
  }

  // Write Table 3 (1,000 rows x 256B) strictly into an unflushed MemTable.
  {
    StorageWriteBatch wb = eng->NewWriteBatch();
    for (int32_t i = 1; i <= 1000; ++i) {
      std::string lk = KeyCodec::EncodeTableLogicalKey(
          3, std::vector<Value>{Value::MakeInt4(i)});
      std::string val = RowCodec::EncodeLiveRow(
          1, std::vector<Value>{Value::MakeInt4(i),
                                Value::MakeText(make_payload(20000 + i, 256))});
      wb.PutUdt(lk, /*ts=*/2, val);
    }
    ASSERT_TRUE(eng->WriteBatch(&wb, /*sync_wal=*/false).ok());
  }

  auto table_range = [](uint32_t tid) {
    std::string lo = KeyCodec::EncodeTablePrefix(tid);
    std::string hi = KeyCodec::PrefixUpperBound(lo);
    return std::pair<std::string, std::string>{std::move(lo), std::move(hi)};
  };

  const auto r1 = table_range(1);
  const auto r2 = table_range(2);
  const auto r3 = table_range(3);
  const auto r_empty = table_range(99);

  const uint64_t b1 = eng->EstimateRangesApproximateBytes(std::span{&r1, 1});
  const uint64_t b2 = eng->EstimateRangesApproximateBytes(std::span{&r2, 1});
  const uint64_t b3 = eng->EstimateRangesApproximateBytes(std::span{&r3, 1});
  const uint64_t b_empty =
      eng->EstimateRangesApproximateBytes(std::span{&r_empty, 1});

  // Table 2 (~1 MiB) must be vastly larger than Table 1 (~1 KiB) despite
  // sharing the exact same SST file, and absent Table 99 must report 0 bytes.
  EXPECT_GT(b2, 500u * 1024u);
  EXPECT_LT(b1, 64u * 1024u);
  EXPECT_GT(b2, b1 * 10u);
  EXPECT_EQ(b_empty, 0u);

  // Unflushed MemTable Table 3 (~256 KiB) must be reflected via
  // `INCLUDE_MEMTABLES`.
  EXPECT_GT(b3, 100u * 1024u);

  // Mixed exclusive + inclusive `KeyRangeSpec` batch matches sum of parts and
  // handles closed single-key `[k, k]` intervals safely.
  const std::string t2_k1 = KeyCodec::EncodeTableLogicalKey(
      2, std::vector<Value>{Value::MakeInt4(1)});
  const std::string t2_k1000 = KeyCodec::EncodeTableLogicalKey(
      2, std::vector<Value>{Value::MakeInt4(1000)});
  const std::vector<KeyRangeSpec> mixed = {
      KeyRangeSpec{t2_k1, t2_k1000, /*inclusive_end=*/true},
      KeyRangeSpec{r3.first, r3.second, /*inclusive_end=*/false},
      KeyRangeSpec{t2_k1, t2_k1, /*inclusive_end=*/true},
  };
  const uint64_t mixed_bytes = eng->EstimateRangesApproximateBytes(mixed);
  EXPECT_GT(mixed_bytes, 300u * 1024u);

  eng.reset();
  std::filesystem::remove_all(tmp);
}

TEST(StorageCodecTest,
     PlanTableSampleRangesExactMultiSstAndSingleSstMemTableFallback) {
  const auto tmp =
      std::filesystem::temp_directory_path() / "rocksql_plan_sample_ranges";
  std::filesystem::remove_all(tmp);

  auto eng_res = RocksEngine::Open(tmp.string());
  ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
  auto eng = std::move(eng_res).value();
  rocksdb::DB* db = RocksEngineTestAccess::Db(eng.get());
  ASSERT_NE(db, nullptr);
  ASSERT_TRUE(db->SetOptions(RocksEngineTestAccess::CfData(eng.get()),
                             {{"disable_auto_compactions", "true"}})
                  .ok());

  auto make_payload = [](uint32_t seed, size_t len) -> std::string {
    std::string s(len, '\0');
    uint64_t x = 0x517cc1b727220a95ULL ^ static_cast<uint64_t>(seed);
    for (size_t i = 0; i < len; ++i) {
      x ^= x >> 12;
      x ^= x << 25;
      x ^= x >> 27;
      s[i] = static_cast<char>((x * 0x2545F4914F6CDD1DULL) >> 56);
    }
    return s;
  };

  rocksdb::FlushOptions fo;
  fo.wait = true;

  // Table 10: Multi-SST table (10 separate flushes, ~100 KiB each => ~1 MiB).
  for (int batch = 0; batch < 10; ++batch) {
    StorageWriteBatch wb = eng->NewWriteBatch();
    for (int32_t i = 0; i < 200; ++i) {
      const int32_t pk = batch * 200 + i + 1;
      std::string lk = KeyCodec::EncodeTableLogicalKey(
          10, std::vector<Value>{Value::MakeInt4(pk)});
      std::string val = RowCodec::EncodeLiveRow(
          1, std::vector<Value>{Value::MakeInt4(pk),
                                Value::MakeText(make_payload(pk, 512))});
      wb.PutUdt(lk, /*ts=*/static_cast<uint64_t>(batch + 1), val);
    }
    ASSERT_TRUE(eng->WriteBatch(&wb, /*sync_wal=*/false).ok());
    ASSERT_TRUE(db->Flush(fo, RocksEngineTestAccess::CfData(eng.get())).ok());
  }

  // Table 11: Single flushed L0 SST (~500 KiB, 0 interior SST boundaries).
  {
    StorageWriteBatch wb = eng->NewWriteBatch();
    for (int32_t pk = 1; pk <= 1000; ++pk) {
      std::string lk = KeyCodec::EncodeTableLogicalKey(
          11, std::vector<Value>{Value::MakeInt4(pk)});
      std::string val = RowCodec::EncodeLiveRow(
          1,
          std::vector<Value>{Value::MakeInt4(pk),
                             Value::MakeText(make_payload(50000 + pk, 512))});
      wb.PutUdt(lk, /*ts=*/20, val);
    }
    ASSERT_TRUE(eng->WriteBatch(&wb, /*sync_wal=*/false).ok());
    ASSERT_TRUE(db->Flush(fo, RocksEngineTestAccess::CfData(eng.get())).ok());
  }

  // Table 12: Unflushed MemTable-only table (~500 KiB, 0 SSTs).
  {
    StorageWriteBatch wb = eng->NewWriteBatch();
    for (int32_t pk = 1; pk <= 1000; ++pk) {
      std::string lk = KeyCodec::EncodeTableLogicalKey(
          12, std::vector<Value>{Value::MakeInt4(pk)});
      std::string val = RowCodec::EncodeLiveRow(
          1,
          std::vector<Value>{Value::MakeInt4(pk),
                             Value::MakeText(make_payload(90000 + pk, 512))});
      wb.PutUdt(lk, /*ts=*/21, val);
    }
    ASSERT_TRUE(eng->WriteBatch(&wb, /*sync_wal=*/false).ok());
  }

  auto verify_disjoint_ascending = [](const TableSamplePlan& plan,
                                      uint32_t tid) {
    const std::string pfx = KeyCodec::EncodeTablePrefix(tid);
    const std::string pfx_end = KeyCodec::PrefixUpperBound(pfx);
    ASSERT_FALSE(plan.ranges.empty());
    for (size_t i = 0; i < plan.ranges.size(); ++i) {
      EXPECT_GE(plan.ranges[i].first, pfx);
      EXPECT_LE(plan.ranges[i].second, pfx_end);
      EXPECT_LT(plan.ranges[i].first, plan.ranges[i].second);
      if (i > 0) {
        EXPECT_LE(plan.ranges[i - 1].second, plan.ranges[i].first);
      }
    }
  };

  // 1. Small-table / high-threshold exact single-range path.
  {
    const TableSamplePlan exact = eng->PlanTableSampleRanges(
        /*storage_id=*/10, /*target_buckets=*/8,
        /*min_bytes_for_sampling=*/64ULL * 1024ULL * 1024ULL);
    EXPECT_FALSE(exact.is_sampled);
    EXPECT_GT(exact.estimated_total_bytes, 500u * 1024u);
    EXPECT_DOUBLE_EQ(exact.estimated_sampling_fraction, 1.0);
    ASSERT_EQ(exact.ranges.size(), 1u);
    EXPECT_EQ(exact.ranges[0].first, KeyCodec::EncodeTablePrefix(10));
    EXPECT_EQ(exact.ranges[0].second,
              KeyCodec::PrefixUpperBound(KeyCodec::EncodeTablePrefix(10)));
  }

  // 2. Multi-SST byte-weighted deterministic selection path.
  {
    const TableSamplePlan p1 = eng->PlanTableSampleRanges(
        /*storage_id=*/10, /*target_buckets=*/4,
        /*min_bytes_for_sampling=*/64ULL * 1024ULL);
    const TableSamplePlan p2 = eng->PlanTableSampleRanges(
        /*storage_id=*/10, /*target_buckets=*/4,
        /*min_bytes_for_sampling=*/64ULL * 1024ULL);
    EXPECT_TRUE(p1.is_sampled);
    EXPECT_EQ(p1.ranges.size(), 4u);
    EXPECT_EQ(p1.ranges, p2.ranges);  // Deterministic selection
    EXPECT_GT(p1.estimated_sampling_fraction, 0.0);
    EXPECT_LT(p1.estimated_sampling_fraction, 0.95);
    verify_disjoint_ascending(p1, 10);
  }

  // 3. Single-L0 SST midpoint-bisection fallback path.
  {
    const TableSamplePlan single_sst = eng->PlanTableSampleRanges(
        /*storage_id=*/11, /*target_buckets=*/8,
        /*min_bytes_for_sampling=*/64ULL * 1024ULL);
    EXPECT_TRUE(single_sst.is_sampled);
    EXPECT_GE(single_sst.ranges.size(), 4u);
    EXPECT_LE(single_sst.ranges.size(), 8u);
    verify_disjoint_ascending(single_sst, 11);
  }

  // 4. Unflushed MemTable-only midpoint-bisection fallback path.
  {
    const TableSamplePlan mem_only = eng->PlanTableSampleRanges(
        /*storage_id=*/12, /*target_buckets=*/8,
        /*min_bytes_for_sampling=*/64ULL * 1024ULL);
    EXPECT_TRUE(mem_only.is_sampled);
    EXPECT_GE(mem_only.ranges.size(), 4u);
    EXPECT_LE(mem_only.ranges.size(), 8u);
    verify_disjoint_ascending(mem_only, 12);
  }

  eng.reset();
  std::filesystem::remove_all(tmp);
}

TEST(RocksEngineTest,
     ForEachRawDataDeltaInRangeNewestPutAndTombstoneFiltering) {
  const auto tmp = std::filesystem::temp_directory_path() /
                   "rocksql_for_each_raw_data_delta_test";
  std::filesystem::remove_all(tmp);

  auto eng = RocksEngine::Open(tmp.string()).value();

  constexpr uint32_t kTidA = 10;
  constexpr uint32_t kTidB = 20;
  const std::string k1 = KeyCodec::EncodeTableLogicalKey(
      kTidA, std::vector<Value>{Value::MakeInt4(1)});
  const std::string k2 = KeyCodec::EncodeTableLogicalKey(
      kTidA, std::vector<Value>{Value::MakeInt4(2)});
  const std::string k3 = KeyCodec::EncodeTableLogicalKey(
      kTidA, std::vector<Value>{Value::MakeInt4(3)});
  const std::string k4 = KeyCodec::EncodeTableLogicalKey(
      kTidA, std::vector<Value>{Value::MakeInt4(4)});
  const std::string kb = KeyCodec::EncodeTableLogicalKey(
      kTidB, std::vector<Value>{Value::MakeInt4(1)});

  auto write_put = [&](const std::string& key, uint64_t ts,
                       std::string_view val) {
    StorageWriteBatch b = eng->NewWriteBatch();
    b.PutUdt(key, ts, val);
    ASSERT_TRUE(eng->WriteBatch(&b, /*sync_wal=*/false).ok());
  };
  auto write_del = [&](const std::string& key, uint64_t ts) {
    StorageWriteBatch b = eng->NewWriteBatch();
    b.DeleteUdt(key, ts);
    ASSERT_TRUE(eng->WriteBatch(&b, /*sync_wal=*/false).ok());
  };

  // Multi-version history across `k1..k4` (table 10) and `kb` (table 20):
  //   k1: Put@2("v1_2"), Put@4("v1_4"), Put@6("v1_6")
  //   k2: Put@2("v2_2"), Put@4("v2_4"), Delete@6
  //   k3: Put@1("v3_1")             (strictly below [3, 7])
  //   k4: Put@8("v4_8")             (strictly above [3, 7])
  //   kb: Put@5("other_table")      (outside table 10 range)
  write_put(k3, 1, "v3_1");
  write_put(k1, 2, "v1_2");
  write_put(k2, 2, "v2_2");
  write_put(k1, 4, "v1_4");
  write_put(k2, 4, "v2_4");
  write_put(kb, 5, "other_table");
  write_put(k1, 6, "v1_6");
  write_del(k2, 6);
  write_put(k4, 8, "v4_8");

  struct DeltaRec {
    std::string key;
    uint64_t ts = 0;
    bool is_delete = false;
    std::string value;
  };

  const std::string pfx_a = KeyCodec::EncodeTablePrefix(kTidA);
  const std::string end_a = KeyCodec::PrefixUpperBound(pfx_a);

  auto collect = [&](uint64_t min_ts, uint64_t max_ts) {
    std::vector<DeltaRec> out;
    Status st = eng->ForEachRawDataDeltaInRange(
        pfx_a, end_a, min_ts, max_ts,
        [&](std::string_view lk, uint64_t ts, bool is_del,
            std::string_view val) -> Status {
          out.push_back(DeltaRec{
              std::string(lk),
              ts,
              is_del,
              std::string(val),
          });
          return Status::Ok();
        });
    EXPECT_TRUE(st.ok()) << st.message();
    return out;
  };

  // 1. Window [3, 7]: strictly newest entry per key — `k1` Put@6 (skipping
  //    shadowed Put@4) and `k2` Delete@6 (skipping shadowed Put@4); `k3`, `k4`,
  //    and table 20 `kb` excluded.
  {
    const auto recs = collect(3, 7);
    ASSERT_EQ(recs.size(), 2u);
    EXPECT_EQ(recs[0].key, k1);
    EXPECT_EQ(recs[0].ts, 6u);
    EXPECT_FALSE(recs[0].is_delete);
    EXPECT_EQ(recs[0].value, "v1_6");

    EXPECT_EQ(recs[1].key, k2);
    EXPECT_EQ(recs[1].ts, 6u);
    EXPECT_TRUE(recs[1].is_delete);
    EXPECT_TRUE(recs[1].value.empty());
  }

  // 2. Window [3, 5]: excludes ts=6 updates/tombstones and ts=2 older puts,
  //    surfacing `k1` Put@4 and `k2` Put@4 cleanly.
  {
    const auto recs = collect(3, 5);
    ASSERT_EQ(recs.size(), 2u);
    EXPECT_EQ(recs[0].key, k1);
    EXPECT_EQ(recs[0].ts, 4u);
    EXPECT_FALSE(recs[0].is_delete);
    EXPECT_EQ(recs[0].value, "v1_4");

    EXPECT_EQ(recs[1].key, k2);
    EXPECT_EQ(recs[1].ts, 4u);
    EXPECT_FALSE(recs[1].is_delete);
    EXPECT_EQ(recs[1].value, "v2_4");
  }

  // 3. Inverted window (`min_ts > max_ts`): immediate OK with 0 callbacks.
  {
    size_t calls = 0;
    Status st = eng->ForEachRawDataDeltaInRange(
        pfx_a, end_a, /*min_ts=*/10, /*max_ts=*/5,
        [&](std::string_view, uint64_t, bool, std::string_view) -> Status {
          ++calls;
          return Status::Ok();
        });
    EXPECT_TRUE(st.ok()) << st.message();
    EXPECT_EQ(calls, 0u);
  }

  // 4. Callback error stops iteration immediately and propagates status.
  {
    size_t calls = 0;
    Status st = eng->ForEachRawDataDeltaInRange(
        pfx_a, end_a, /*min_ts=*/1, /*max_ts=*/8,
        [&](std::string_view, uint64_t, bool, std::string_view) -> Status {
          ++calls;
          return Status::Error(SqlState::QUERY_CANCELED, "stop early");
        });
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::QUERY_CANCELED);
    EXPECT_EQ(calls, 1u);
  }

  // 5. Window predating `full_history_ts_low` fails cleanly with error rather
  //    than silently skipping GC-purged deltas.
  ASSERT_TRUE(eng->AdvanceFullHistoryTsLow(5).ok());
  {
    Status st = eng->ForEachRawDataDeltaInRange(
        pfx_a, end_a, /*min_ts=*/3, /*max_ts=*/8,
        [](std::string_view, uint64_t, bool, std::string_view) -> Status {
          return Status::Ok();
        });
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::INTERNAL_ERROR);
  }

  eng.reset();
  std::filesystem::remove_all(tmp);
}

namespace {

struct ScopedFormatTestDir {
  std::filesystem::path path;

  explicit ScopedFormatTestDir(std::string_view name)
      : path(std::filesystem::temp_directory_path() / name) {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }

  ~ScopedFormatTestDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

}  // namespace

TEST(RocksEngineTest, FormatVersionGuardFreshDbAndReopen) {
  ScopedFormatTestDir tmp("rocksql_format_version_fresh_reopen");
  RocksEngineOptions opts;
  opts.sync_wal = false;

  {
    auto engine_res = RocksEngine::Open(tmp.path.string(), opts);
    ASSERT_TRUE(engine_res.ok()) << engine_res.status().message();
    auto engine = std::move(engine_res).value();

    auto ver_res = engine->GetSys(RocksEngine::kSysFormatVersionKey);
    ASSERT_TRUE(ver_res.ok()) << ver_res.status().message();
    ASSERT_TRUE(ver_res.value().has_value());
    EXPECT_EQ(*ver_res.value(), RocksEngine::kCurrentOnDiskFormatVersion);
    EXPECT_EQ(*ver_res.value(), "2");
  }

  // Reopening an initialized v2 directory must succeed and retain the marker.
  {
    auto reopen_res = RocksEngine::Open(tmp.path.string(), opts);
    ASSERT_TRUE(reopen_res.ok()) << reopen_res.status().message();
    auto engine = std::move(reopen_res).value();

    auto ver_res = engine->GetSys(RocksEngine::kSysFormatVersionKey);
    ASSERT_TRUE(ver_res.ok()) << ver_res.status().message();
    ASSERT_TRUE(ver_res.value().has_value());
    EXPECT_EQ(*ver_res.value(), "2");
  }
}

TEST(RocksEngineTest, FormatVersionGuardRejectsPre020Db) {
  RocksEngineOptions opts;
  opts.sync_wal = false;

  // Case 1: existing DB containing `cf_sys` metadata (e.g., `blob_id:next_lease`
  // or `meta:schemas_initialized`) but missing `meta:format_version`.
  {
    ScopedFormatTestDir tmp("rocksql_format_version_pre020_sys");
    {
      auto engine_res = RocksEngine::Open(tmp.path.string(), opts);
      ASSERT_TRUE(engine_res.ok()) << engine_res.status().message();
      auto engine = std::move(engine_res).value();

      ASSERT_TRUE(engine->PutSys("meta:schemas_initialized", "1").ok());
      ASSERT_TRUE(engine->DeleteSys(RocksEngine::kSysFormatVersionKey).ok());
    }

    auto reopen_res = RocksEngine::Open(tmp.path.string(), opts);
    ASSERT_FALSE(reopen_res.ok());
    EXPECT_EQ(reopen_res.status().sql_state(), SqlState::INTERNAL_ERROR);
    EXPECT_NE(reopen_res.status().message().find("0.2.0"), std::string::npos)
        << reopen_res.status().message();
  }

  // Case 2: existing DB containing `cf_data` row data but missing
  // `meta:format_version` (and even with `blob_id:next_lease` absent).
  {
    ScopedFormatTestDir tmp("rocksql_format_version_pre020_data");
    {
      auto engine_res = RocksEngine::Open(tmp.path.string(), opts);
      ASSERT_TRUE(engine_res.ok()) << engine_res.status().message();
      auto engine = std::move(engine_res).value();

      const std::string key = KeyCodec::EncodeTableLogicalKey(
          100, std::vector<Value>{Value::MakeInt4(1)});
      StorageWriteBatch batch = engine->NewWriteBatch();
      batch.PutUdt(key, 1, "legacy_row");
      batch.DeleteSys(RocksEngine::kSysFormatVersionKey);
      batch.DeleteSys("blob_id:next_lease");
      ASSERT_TRUE(engine->WriteBatch(&batch, /*sync_wal=*/false).ok());
    }

    auto reopen_res = RocksEngine::Open(tmp.path.string(), opts);
    ASSERT_FALSE(reopen_res.ok());
    EXPECT_EQ(reopen_res.status().sql_state(), SqlState::INTERNAL_ERROR);
    EXPECT_NE(reopen_res.status().message().find("0.2.0"), std::string::npos)
        << reopen_res.status().message();
  }
}

TEST(RocksEngineTest, FormatVersionGuardRejectsMismatchedVersion) {
  RocksEngineOptions opts;
  opts.sync_wal = false;

  for (const std::string_view bad_version : {"1", "99"}) {
    ScopedFormatTestDir tmp(std::string("rocksql_format_version_bad_") +
                            std::string(bad_version));
    {
      auto engine_res = RocksEngine::Open(tmp.path.string(), opts);
      ASSERT_TRUE(engine_res.ok()) << engine_res.status().message();
      auto engine = std::move(engine_res).value();

      ASSERT_TRUE(
          engine->PutSys(RocksEngine::kSysFormatVersionKey, bad_version).ok());
    }

    auto reopen_res = RocksEngine::Open(tmp.path.string(), opts);
    ASSERT_FALSE(reopen_res.ok()) << "bad_version=" << bad_version;
    EXPECT_EQ(reopen_res.status().sql_state(), SqlState::INTERNAL_ERROR);
    EXPECT_NE(reopen_res.status().message().find("0.2.0"), std::string::npos)
        << reopen_res.status().message();
  }
}
