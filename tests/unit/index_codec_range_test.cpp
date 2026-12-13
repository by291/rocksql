// Unit tests for index key codec & range encoding:
//   - SQLSTATE mappings (25P02, 25001, 42704, 42710)
//   - KeyCodec DESC encoding/decoding (NULLS FIRST across all scalar types & multi-chunk TEXT)
//   - Secondary/unique index key & value codecs, PG NULL semantics, DecodeTablePkValues
//   - EncodeIndexSearchPrefix
//   - Transaction::ScanRange half-open [start_key, end_key) MVCC merge semantics

#include <gtest/gtest.h>
#include <rocksdb/comparator.h>
#include <rocksdb/write_batch.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

TEST(IndexCodecRangeTest, M2SqlStatesMapToExpectedPgCodes) {
  EXPECT_EQ(SqlStateCode(SqlState::IN_FAILED_SQL_TRANSACTION), "25P02");
  EXPECT_EQ(SqlStateCode(SqlState::ACTIVE_SQL_TRANSACTION), "25001");
  EXPECT_EQ(SqlStateCode(SqlState::UNDEFINED_OBJECT), "42704");
  EXPECT_EQ(SqlStateCode(SqlState::DUPLICATE_OBJECT), "42710");
}

TEST(IndexCodecRangeTest, DescEncodingOrdersNullsFirstAndReversesValues) {
  std::vector<Value> vals = {Value::Null(TypeId::INT4), Value::MakeInt4(100),
                             Value::MakeInt4(0), Value::MakeInt4(-50)};
  std::vector<std::string> enc;
  for (const auto& v : vals) {
    std::string s;
    KeyCodec::EncodeValueDesc(v, &s);
    enc.push_back(s);
    std::string_view cur = s;
    auto dec = KeyCodec::DecodeValueDesc(TypeId::INT4, &cur);
    ASSERT_TRUE(dec.ok()) << dec.status().message();
    EXPECT_TRUE(cur.empty());
    EXPECT_EQ(dec.value().IsNull(), v.IsNull());
    if (!v.IsNull())
      EXPECT_EQ(dec.value().GetInt4(), v.GetInt4());
  }
  // PG DESC default: NULLS FIRST, then 100 < 0 < -50 in key byte order
  for (size_t i = 0; i + 1 < enc.size(); ++i)
    EXPECT_LT(enc[i], enc[i + 1]);
}

TEST(IndexCodecRangeTest, DescEncodingAllTypesMultiChunkTextAndComposite) {
  using namespace std::string_literals;

  // BOOLEAN: NULL < true < false in DESC byte order
  {
    std::vector<Value> bools = {Value::Null(TypeId::BOOLEAN),
                                Value::MakeBool(true), Value::MakeBool(false)};
    std::vector<std::string> enc(bools.size());
    for (size_t i = 0; i < bools.size(); ++i) {
      KeyCodec::EncodeValueDesc(bools[i], &enc[i]);
      std::string_view cur = enc[i];
      auto dec = KeyCodec::DecodeValueDesc(TypeId::BOOLEAN, &cur);
      ASSERT_TRUE(dec.ok()) << dec.status().message();
      EXPECT_TRUE(cur.empty());
      EXPECT_EQ(dec.value(), bools[i]);
    }
    EXPECT_LT(enc[0], enc[1]);
    EXPECT_LT(enc[1], enc[2]);
  }

  // INT8 across signed extremes
  {
    std::vector<Value> ints = {
        Value::Null(TypeId::INT8), Value::MakeInt8(INT64_MAX),
        Value::MakeInt8(1),        Value::MakeInt8(0),
        Value::MakeInt8(-1),       Value::MakeInt8(INT64_MIN)};
    std::vector<std::string> enc(ints.size());
    for (size_t i = 0; i < ints.size(); ++i) {
      KeyCodec::EncodeValueDesc(ints[i], &enc[i]);
      std::string_view cur = enc[i];
      auto dec = KeyCodec::DecodeValueDesc(TypeId::INT8, &cur);
      ASSERT_TRUE(dec.ok()) << dec.status().message();
      EXPECT_TRUE(cur.empty());
      EXPECT_EQ(dec.value(), ints[i]);
    }
    for (size_t i = 0; i + 1 < enc.size(); ++i)
      EXPECT_LT(enc[i], enc[i + 1]);
  }

  // FLOAT8: NULL < NaN < +Inf < 1.5 < +0.0 == -0.0 < -1.5 < -Inf
  {
    std::vector<double> nums = {std::numeric_limits<double>::quiet_NaN(),
                                std::numeric_limits<double>::infinity(),
                                1.5,
                                0.0,
                                -0.0,
                                -1.5,
                                -std::numeric_limits<double>::infinity()};
    std::string null_enc;
    KeyCodec::EncodeValueDesc(Value::Null(TypeId::FLOAT8), &null_enc);
    std::vector<std::string> enc;
    for (double d : nums) {
      std::string s;
      KeyCodec::EncodeValueDesc(Value::MakeFloat8(d), &s);
      enc.push_back(s);
      std::string_view cur = s;
      auto dec = KeyCodec::DecodeValueDesc(TypeId::FLOAT8, &cur);
      ASSERT_TRUE(dec.ok()) << dec.status().message();
      EXPECT_TRUE(cur.empty());
      if (std::isnan(d)) {
        EXPECT_TRUE(std::isnan(dec.value().GetFloat8()));
      } else {
        EXPECT_EQ(dec.value().GetFloat8(), d);
      }
    }
    EXPECT_LT(null_enc, enc[0]);
    EXPECT_LT(enc[0], enc[1]);
    EXPECT_LT(enc[1], enc[2]);
    EXPECT_LT(enc[2], enc[3]);
    EXPECT_EQ(enc[3], enc[4]);  // -0.0 == +0.0
    EXPECT_LT(enc[4], enc[5]);
    EXPECT_LT(enc[5], enc[6]);
  }

  // TEXT: NULLS FIRST, embedded '\0', and multi-chunk strings (0, 8, 9, 17 bytes)
  {
    std::vector<std::string> desc_strs = {"b"s,
                                          "ab"s,
                                          "aaaaaaaaaaaaaaaa\0"s,
                                          "aaaaaaaaaaaaaaaa"s,
                                          "aaaaaaaa\0"s,
                                          "aaaaaaaa"s,
                                          "a\0b"s,
                                          "a\0"s,
                                          "a"s,
                                          "\0a"s,
                                          "\0"s,
                                          ""s};
    std::string null_enc;
    KeyCodec::EncodeValueDesc(Value::Null(TypeId::TEXT), &null_enc);
    std::vector<std::string> enc;
    for (const auto& str : desc_strs) {
      std::string s;
      KeyCodec::EncodeValueDesc(Value::MakeText(str), &s);
      enc.push_back(s);
      std::string_view cur = s;
      auto dec = KeyCodec::DecodeValueDesc(TypeId::TEXT, &cur);
      ASSERT_TRUE(dec.ok()) << dec.status().message();
      EXPECT_TRUE(cur.empty());
      EXPECT_EQ(dec.value().GetText(), str);
    }
    EXPECT_LT(null_enc, enc[0]);
    for (size_t i = 0; i + 1 < enc.size(); ++i) {
      EXPECT_LT(enc[i], enc[i + 1]) << "Mismatch at DESC TEXT index " << i;
    }

    // Back-to-back composite buffer [TEXT DESC][INT4 ASC] decodes exact lengths
    std::string composite;
    KeyCodec::EncodeValueDesc(Value::MakeText("aaaaaaaa\0x"s), &composite);
    KeyCodec::EncodeValueAsc(Value::MakeInt4(-42), &composite);
    std::string_view cur = composite;
    auto c0 = KeyCodec::DecodeValueDesc(TypeId::TEXT, &cur);
    auto c1 = KeyCodec::DecodeValueAsc(TypeId::INT4, &cur);
    ASSERT_TRUE(c0.ok()) << c0.status().message();
    ASSERT_TRUE(c1.ok()) << c1.status().message();
    EXPECT_TRUE(cur.empty());
    EXPECT_EQ(c0.value().GetText(), "aaaaaaaa\0x"s);
    EXPECT_EQ(c1.value().GetInt4(), -42);
  }

  // Corrupt DecodeValueDesc inputs
  {
    std::string_view empty_cur;
    EXPECT_FALSE(KeyCodec::DecodeValueDesc(TypeId::INT4, &empty_cur).ok());

    std::string bad_null = "\x01\x00\x00\x00\x00";
    std::string_view cur = bad_null;
    EXPECT_FALSE(KeyCodec::DecodeValueDesc(TypeId::INT4, &cur).ok());

    std::string short_int4 = std::string("\xFF\xAA\xBB", 3);
    cur = short_int4;
    EXPECT_FALSE(KeyCodec::DecodeValueDesc(TypeId::INT4, &cur).ok());

    // Inverted bad TEXT marker (~0x10 = 0xEF, where valid final markers are 0x01..0x08)
    std::string bad_marker =
        std::string("\xFF", 1) + std::string(8, '\xFF') + "\xEF";
    cur = bad_marker;
    EXPECT_FALSE(KeyCodec::DecodeValueDesc(TypeId::TEXT, &cur).ok());
  }
}

TEST(IndexCodecRangeTest, UniqueIndexNullsAreDistinctAndRoundTripPk) {
  bool has_null1 = false, has_null2 = false, has_null3 = false;
  std::vector<bool> desc = {false};
  std::vector<TypeId> idx_t = {TypeId::TEXT};
  std::vector<TypeId> pk_t = {TypeId::INT4};

  auto k_null1 = KeyCodec::EncodeUniqueIndexKey(
      1, 10, std::vector<Value>{Value::Null(TypeId::TEXT)}, desc,
      std::vector<Value>{Value::MakeInt4(1)}, &has_null1);
  auto k_null2 = KeyCodec::EncodeUniqueIndexKey(
      1, 10, std::vector<Value>{Value::Null(TypeId::TEXT)}, desc,
      std::vector<Value>{Value::MakeInt4(2)}, &has_null2);
  auto k_dup1 = KeyCodec::EncodeUniqueIndexKey(
      1, 10, std::vector<Value>{Value::MakeText("a")}, desc,
      std::vector<Value>{Value::MakeInt4(3)}, &has_null3);
  auto k_dup2 = KeyCodec::EncodeUniqueIndexKey(
      1, 10, std::vector<Value>{Value::MakeText("a")}, desc,
      std::vector<Value>{Value::MakeInt4(4)}, &has_null3);

  EXPECT_TRUE(has_null1);
  EXPECT_TRUE(has_null2);
  EXPECT_FALSE(has_null3);
  EXPECT_NE(k_null1, k_null2);  // PG: multiple NULLs distinct
  EXPECT_EQ(k_dup1, k_dup2);    // non-NULL duplicates collide on identical key

  auto val_non_null =
      KeyCodec::EncodeIndexValue(true, std::vector<Value>{Value::MakeInt4(3)});
  auto dec =
      KeyCodec::DecodeIndexEntry(k_dup1, val_non_null, true, idx_t, desc, pk_t);
  ASSERT_TRUE(dec.ok()) << dec.status().message();
  EXPECT_EQ(dec.value().idx_vals[0].GetText(), "a");
  EXPECT_EQ(dec.value().pk_vals[0].GetInt4(), 3);

  // NULL-containing unique index entry keeps PK inside key and stores empty 0-byte value
  auto val_null =
      KeyCodec::EncodeIndexValue(false, std::vector<Value>{Value::MakeInt4(2)});
  EXPECT_TRUE(val_null.empty());
  auto dec_null =
      KeyCodec::DecodeIndexEntry(k_null2, val_null, true, idx_t, desc, pk_t);
  ASSERT_TRUE(dec_null.ok()) << dec_null.status().message();
  EXPECT_TRUE(dec_null.value().idx_vals[0].IsNull());
  EXPECT_EQ(dec_null.value().pk_vals[0].GetInt4(), 2);

  // Composite unique index where only one column is NULL still keeps PKs distinct
  bool partial_null = false;
  std::vector<bool> desc2 = {true, false};
  std::vector<TypeId> idx_t2 = {TypeId::INT4, TypeId::TEXT};
  auto k_part1 = KeyCodec::EncodeUniqueIndexKey(
      1, 11, std::vector<Value>{Value::MakeInt4(7), Value::Null(TypeId::TEXT)},
      desc2, std::vector<Value>{Value::MakeInt4(10)}, &partial_null);
  ASSERT_TRUE(partial_null);
  auto k_part2 = KeyCodec::EncodeUniqueIndexKey(
      1, 11, std::vector<Value>{Value::MakeInt4(7), Value::Null(TypeId::TEXT)},
      desc2, std::vector<Value>{Value::MakeInt4(20)}, &partial_null);
  ASSERT_TRUE(partial_null);
  EXPECT_NE(k_part1, k_part2);
  auto dec_part =
      KeyCodec::DecodeIndexEntry(k_part2, val_null, true, idx_t2, desc2, pk_t);
  ASSERT_TRUE(dec_part.ok()) << dec_part.status().message();
  EXPECT_EQ(dec_part.value().idx_vals[0].GetInt4(), 7);
  EXPECT_TRUE(dec_part.value().idx_vals[1].IsNull());
  EXPECT_EQ(dec_part.value().pk_vals[0].GetInt4(), 20);
}

TEST(IndexCodecRangeTest, NonUniqueIndexSearchPrefixAndDecodeTablePk) {
  std::vector<bool> desc = {true, false};
  std::vector<TypeId> idx_t = {TypeId::INT4, TypeId::TEXT};
  std::vector<TypeId> pk_t = {TypeId::TEXT, TypeId::INT4};

  auto pfx = KeyCodec::EncodeIndexPrefix(5, 22);
  EXPECT_EQ(pfx.size(), 9u);
  EXPECT_EQ(static_cast<uint8_t>(pfx[0]), KeyCodec::kIndexPrefix);
  EXPECT_GT(pfx, KeyCodec::EncodeTablePrefix(5));

  // Non-unique keys with (score DESC, tag ASC) and composite PK (pk_s, pk_i)
  auto k_hi = KeyCodec::EncodeNonUniqueIndexKey(
      5, 22, std::vector<Value>{Value::MakeInt4(100), Value::MakeText("alpha")},
      desc, std::vector<Value>{Value::MakeText("p2"), Value::MakeInt4(2)});
  auto k_lo_pk1 = KeyCodec::EncodeNonUniqueIndexKey(
      5, 22, std::vector<Value>{Value::MakeInt4(50), Value::MakeText("beta")},
      desc, std::vector<Value>{Value::MakeText("p1"), Value::MakeInt4(1)});
  auto k_lo_pk2 = KeyCodec::EncodeNonUniqueIndexKey(
      5, 22, std::vector<Value>{Value::MakeInt4(50), Value::MakeText("beta")},
      desc, std::vector<Value>{Value::MakeText("p1"), Value::MakeInt4(2)});
  EXPECT_LT(k_hi, k_lo_pk1);
  EXPECT_LT(k_lo_pk1, k_lo_pk2);

  auto val = KeyCodec::EncodeIndexValue(
      false, std::vector<Value>{Value::MakeText("p2"), Value::MakeInt4(2)});
  EXPECT_TRUE(val.empty());
  auto dec = KeyCodec::DecodeIndexEntry(k_hi, val, false, idx_t, desc, pk_t);
  ASSERT_TRUE(dec.ok()) << dec.status().message();
  EXPECT_EQ(dec.value().idx_vals[0].GetInt4(), 100);
  EXPECT_EQ(dec.value().idx_vals[1].GetText(), "alpha");
  EXPECT_EQ(dec.value().pk_vals[0].GetText(), "p2");
  EXPECT_EQ(dec.value().pk_vals[1].GetInt4(), 2);

  // EncodeIndexSearchPrefix for non-unique (no 0x01 discriminator)
  // vs unique non-NULL (with 0x01 discriminator)
  auto nonuniq_search_1 = KeyCodec::EncodeIndexSearchPrefix(
      5, 22, false, std::vector<Value>{Value::MakeInt4(50)}, desc);
  auto nonuniq_search_2 = KeyCodec::EncodeIndexSearchPrefix(
      5, 22, false,
      std::vector<Value>{Value::MakeInt4(50), Value::MakeText("beta")}, desc);
  EXPECT_TRUE(k_lo_pk1.starts_with(nonuniq_search_1));
  EXPECT_TRUE(k_lo_pk1.starts_with(nonuniq_search_2));
  EXPECT_FALSE(k_hi.starts_with(nonuniq_search_1));

  bool has_null = false;
  auto uniq_null = KeyCodec::EncodeUniqueIndexKey(
      5, 23,
      std::vector<Value>{Value::Null(TypeId::INT4), Value::MakeText("a")}, desc,
      std::vector<Value>{Value::MakeText("p1"), Value::MakeInt4(1)}, &has_null);
  auto uniq_non_null = KeyCodec::EncodeUniqueIndexKey(
      5, 23, std::vector<Value>{Value::MakeInt4(50), Value::MakeText("beta")},
      desc, std::vector<Value>{Value::MakeText("p1"), Value::MakeInt4(1)},
      &has_null);
  auto uniq_search_empty =
      KeyCodec::EncodeIndexSearchPrefix(5, 23, true, {}, {});
  std::array<bool, 2> desc_arr = {true, false};
  auto uniq_search_1 = KeyCodec::EncodeIndexSearchPrefix(
      5, 23, true, std::vector<Value>{Value::MakeInt4(50)},
      std::span<const bool>(desc_arr));
  auto uniq_search_full = KeyCodec::EncodeIndexSearchPrefix(
      5, 23, true,
      std::vector<Value>{Value::MakeInt4(50), Value::MakeText("beta")},
      desc_arr);
  EXPECT_LT(uniq_null, uniq_search_empty);
  EXPECT_TRUE(uniq_non_null.starts_with(uniq_search_empty));
  EXPECT_TRUE(uniq_non_null.starts_with(uniq_search_1));
  EXPECT_EQ(uniq_non_null, uniq_search_full);

  // DecodeTablePkValues round-trips composite PK and rejects invalid keys
  auto tbl_lk = KeyCodec::EncodeTableLogicalKey(
      5, std::vector<Value>{Value::MakeText("row\0k"), Value::MakeInt4(99)});
  auto pk_dec = KeyCodec::DecodeTablePkValues(tbl_lk, pk_t);
  ASSERT_TRUE(pk_dec.ok()) << pk_dec.status().message();
  ASSERT_EQ(pk_dec.value().size(), 2u);
  EXPECT_EQ(pk_dec.value()[0].GetText(), "row\0k");
  EXPECT_EQ(pk_dec.value()[1].GetInt4(), 99);

  EXPECT_FALSE(KeyCodec::DecodeTablePkValues("short", pk_t).ok());
  EXPECT_FALSE(KeyCodec::DecodeTablePkValues(k_hi, pk_t).ok());
  EXPECT_FALSE(KeyCodec::DecodeTablePkValues(tbl_lk + "extra", pk_t).ok());
}

TEST(IndexCodecRangeTest, ScanRangeRespectsHalfOpenBoundsAndWriteSet) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_scan_range_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), false);

  auto t1 = mgr.Begin();
  for (int i = 1; i <= 5; ++i) {
    auto k = KeyCodec::EncodeTableLogicalKey(
        1, std::vector<Value>{Value::MakeInt4(i)});
    ASSERT_TRUE(t1->BufferPut(k,
                              RowCodec::EncodeLiveRow(
                                  1, std::vector<Value>{Value::MakeInt4(i)}),
                              WriteIntent::INSERT)
                    .ok());
  }
  ASSERT_TRUE(t1->CommitStatement().ok());
  ASSERT_TRUE(mgr.Commit(t1.get()).ok());

  auto t2 = mgr.Begin();
  // Buffer key 3 deleted and key 2 modified in txn_write_set_
  auto k2 = KeyCodec::EncodeTableLogicalKey(
      1, std::vector<Value>{Value::MakeInt4(2)});
  auto k3 = KeyCodec::EncodeTableLogicalKey(
      1, std::vector<Value>{Value::MakeInt4(3)});
  auto k5 = KeyCodec::EncodeTableLogicalKey(
      1, std::vector<Value>{Value::MakeInt4(5)});
  ASSERT_TRUE(t2->BufferDelete(k3).ok());
  ASSERT_TRUE(t2->CommitStatement().ok());

  // Half-open [k2, k5) should return k2 and k4 only (k3 deleted, k5 excluded)
  std::vector<int32_t> seen;
  {
    auto it = t2->ScanRange(k2, k5);
    while (it->Valid()) {
      auto pk = KeyCodec::DecodeTablePkValues(
          it->LogicalKey(), std::vector<TypeId>{TypeId::INT4});
      ASSERT_TRUE(pk.ok());
      seen.push_back(pk.value()[0].GetInt4());
      it->Next();
    }
    ASSERT_TRUE(it->status().ok());
  }
  EXPECT_EQ(seen, (std::vector<int32_t>{2, 4}));
  mgr.Abort(t2.get());
  std::filesystem::remove_all(tmp);
}

TEST(IndexCodecRangeTest, ScanRangeEdgeCasesUnboundedEmptyAndWriteSetBounds) {
  auto tmp =
      std::filesystem::temp_directory_path() / "rocksql_scan_range_edge_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), false);

  auto k1 = KeyCodec::EncodeTableLogicalKey(
      1, std::vector<Value>{Value::MakeInt4(1)});
  auto k2 = KeyCodec::EncodeTableLogicalKey(
      1, std::vector<Value>{Value::MakeInt4(2)});
  auto k3 = KeyCodec::EncodeTableLogicalKey(
      1, std::vector<Value>{Value::MakeInt4(3)});
  auto k4 = KeyCodec::EncodeTableLogicalKey(
      1, std::vector<Value>{Value::MakeInt4(4)});
  auto k5 = KeyCodec::EncodeTableLogicalKey(
      1, std::vector<Value>{Value::MakeInt4(5)});
  auto k_t2 = KeyCodec::EncodeTableLogicalKey(
      2, std::vector<Value>{Value::MakeInt4(1)});

  {
    auto t1 = mgr.Begin();
    ASSERT_TRUE(t1->BufferPut(k1,
                              RowCodec::EncodeLiveRow(
                                  1, std::vector<Value>{Value::MakeInt4(10)}),
                              WriteIntent::INSERT)
                    .ok());
    ASSERT_TRUE(t1->BufferPut(k3,
                              RowCodec::EncodeLiveRow(
                                  1, std::vector<Value>{Value::MakeInt4(30)}),
                              WriteIntent::INSERT)
                    .ok());
    ASSERT_TRUE(t1->BufferPut(k_t2,
                              RowCodec::EncodeLiveRow(
                                  1, std::vector<Value>{Value::MakeInt4(99)}),
                              WriteIntent::INSERT)
                    .ok());
    ASSERT_TRUE(t1->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t1.get()).ok());
  }

  auto t2 = mgr.Begin();
  // Write-set adds k2 (inside range), updates k3, adds k4 (at upper bound!), and keeps k5 in-flight
  ASSERT_TRUE(t2->BufferPut(k2,
                            RowCodec::EncodeLiveRow(
                                1, std::vector<Value>{Value::MakeInt4(200)}),
                            WriteIntent::INSERT)
                  .ok());
  ASSERT_TRUE(t2->BufferPut(k3,
                            RowCodec::EncodeLiveRow(
                                1, std::vector<Value>{Value::MakeInt4(300)}),
                            WriteIntent::UPDATE_OR_DELETE)
                  .ok());
  ASSERT_TRUE(t2->BufferPut(k4,
                            RowCodec::EncodeLiveRow(
                                1, std::vector<Value>{Value::MakeInt4(400)}),
                            WriteIntent::INSERT)
                  .ok());
  ASSERT_TRUE(t2->CommitStatement().ok());
  // In-flight stmt_write_set_ write must remain invisible to ScanRange
  ASSERT_TRUE(t2->BufferPut(k2,
                            RowCodec::EncodeLiveRow(
                                1, std::vector<Value>{Value::MakeInt4(999)}),
                            WriteIntent::UPDATE_OR_DELETE)
                  .ok());

  // 1. Half-open [k2, k4) returns k2=200 and k3=300, excluding k1 and write-set k4
  {
    auto it = t2->ScanRange(k2, k4);
    std::vector<std::string> keys;
    std::vector<int32_t> vals;
    for (; it->Valid(); it->Next()) {
      keys.emplace_back(it->LogicalKey());
      auto row = RowCodec::DecodeRow(it->Value(),
                                     std::vector<LogicalType>{{TypeId::INT4}},
                                     std::vector<uint32_t>{0});
      ASSERT_TRUE(row.ok());
      vals.push_back(row.value()[0].GetInt4());
    }
    ASSERT_TRUE(it->status().ok());
    EXPECT_EQ(keys, (std::vector<std::string>{k2, k3}));
    EXPECT_EQ(vals, (std::vector<int32_t>{200, 300}));
  }

  // 2. Empty and inverted bounds [k3, k3) and [k4, k2) yield zero entries cleanly
  for (const auto& [lo, hi] :
       std::vector<std::pair<std::string, std::string>>{{k3, k3}, {k4, k2}}) {
    auto it = t2->ScanRange(lo, hi);
    EXPECT_FALSE(it->Valid());
    EXPECT_TRUE(it->status().ok());
  }

  // 3. Unbounded upper end (end_key = "") yields from k3 through table 2's key
  {
    auto it = t2->ScanRange(k3, "");
    std::vector<std::string> keys;
    for (; it->Valid(); it->Next()) {
      keys.emplace_back(it->LogicalKey());
    }
    ASSERT_TRUE(it->status().ok());
    EXPECT_EQ(keys, (std::vector<std::string>{k3, k4, k_t2}));
  }

  t2->RollbackStatement();
  mgr.Abort(t2.get());
  std::filesystem::remove_all(tmp);
}

TEST(IndexCodecRangeTest, DecodeIndexEntryGuardsAndProperPrefixLowerBoundSkip) {
  using namespace std::string_literals;

  // 1. DecodeIndexEntry error guards
  {
    std::vector<TypeId> idx_t = {TypeId::INT4};
    std::vector<bool> desc = {false};
    std::vector<TypeId> pk_t = {TypeId::INT4};

    bool has_null = false;
    auto uniq_non_null = KeyCodec::EncodeUniqueIndexKey(
        1, 2, std::vector<Value>{Value::MakeInt4(7)}, desc,
        std::vector<Value>{Value::MakeInt4(1)}, &has_null);
    auto val_ok = KeyCodec::EncodeIndexValue(
        true, std::vector<Value>{Value::MakeInt4(1)});

    // Short / wrong-prefix key
    EXPECT_FALSE(
        KeyCodec::DecodeIndexEntry("short", val_ok, true, idx_t, desc, pk_t)
            .ok());
    EXPECT_FALSE(KeyCodec::DecodeIndexEntry(
                     KeyCodec::EncodeTableLogicalKey(
                         1, std::vector<Value>{Value::MakeInt4(7)}),
                     val_ok, true, idx_t, desc, pk_t)
                     .ok());
    // Empty value for non-NULL unique index (missing PK payload)
    EXPECT_FALSE(
        KeyCodec::DecodeIndexEntry(uniq_non_null, "", true, idx_t, desc, pk_t)
            .ok());
    // Invalid unique discriminator byte (0x02)
    std::string bad_disc = KeyCodec::EncodeIndexPrefix(1, 2) + "\x02"s;
    KeyCodec::EncodeValueAsc(Value::MakeInt4(7), &bad_disc);
    EXPECT_FALSE(
        KeyCodec::DecodeIndexEntry(bad_disc, val_ok, true, idx_t, desc, pk_t)
            .ok());
    // Unique nullability mismatch (0x00 discriminator with non-NULL idx_val)
    std::string bad_null_disc = KeyCodec::EncodeIndexPrefix(1, 2) + "\x00"s;
    KeyCodec::EncodeValueAsc(Value::MakeInt4(7), &bad_null_disc);
    KeyCodec::EncodeValueAsc(Value::MakeInt4(1), &bad_null_disc);
    EXPECT_FALSE(
        KeyCodec::DecodeIndexEntry(bad_null_disc, "", true, idx_t, desc, pk_t)
            .ok());
    // Trailing bytes in key or value
    EXPECT_FALSE(KeyCodec::DecodeIndexEntry(uniq_non_null + "\x00"s, val_ok,
                                            true, idx_t, desc, pk_t)
                     .ok());
    EXPECT_FALSE(KeyCodec::DecodeIndexEntry(uniq_non_null, val_ok + "\x00"s,
                                            true, idx_t, desc, pk_t)
                     .ok());
  }

  // 2. Proper-prefix logical key < start_key is cleanly excluded under UDT bounds.
  {
    auto tmp = std::filesystem::temp_directory_path() /
               "rocksql_scan_range_prefix_skip";
    std::filesystem::remove_all(tmp);
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), false);

    StorageWriteBatch batch = eng->NewWriteBatch();
    const std::string live_val =
        RowCodec::EncodeLiveRow(1, std::vector<Value>{Value::MakeInt4(1)});
    batch.PutUdt("a", /*ts=*/0, live_val);
    batch.PutUdt("a\x00"s, /*ts=*/0, live_val);
    batch.PutUdt("ab", /*ts=*/0, live_val);
    batch.PutUdt("b", /*ts=*/0, live_val);
    ASSERT_TRUE(eng->WriteBatch(&batch, false).ok());

    auto txn = mgr.Begin();
    std::vector<std::string> seen;
    {
      auto it = txn->ScanRange("a\x00"s, "b");
      for (; it->Valid(); it->Next()) {
        seen.emplace_back(it->LogicalKey());
      }
      ASSERT_TRUE(it->status().ok());
    }
    EXPECT_EQ(seen, (std::vector<std::string>{"a\x00"s, "ab"}));
    mgr.Abort(txn.get());
    std::filesystem::remove_all(tmp);
  }
}

TEST(IndexCodecRangeTest, ExtractEncodedPkAndBuildTableKeyParity) {
  using namespace std::string_literals;

  const uint32_t kTableId = 42;
  const uint32_t kIndexId = 7;
  const std::vector<LogicalType> idx_types = {LogicalType{TypeId::TEXT},
                                              LogicalType{TypeId::INT4},
                                              LogicalType::Numeric(10, 2)};
  const std::vector<bool> desc_flags = {true, false, true};
  const std::vector<LogicalType> pk_types = {LogicalType{TypeId::INT8},
                                             LogicalType{TypeId::TEXT}};

  const std::vector<Value> pk_vals = {Value::MakeInt8(99001LL),
                                      Value::MakeText("pk\0part"s)};
  const std::string expected_table_key =
      KeyCodec::EncodeTableLogicalKey(kTableId, pk_vals);

  // 1. Non-unique index entry: trailing `[pk_cols...]` inside `logical_key`.
  {
    const std::vector<Value> idx_vals = {
        Value::MakeText("alpha-beta-gamma"), Value::MakeInt4(-5),
        Value::MakeNumeric(Int128{12345}, 10, 2)};
    const std::string idx_key = KeyCodec::EncodeNonUniqueIndexKey(
        kTableId, kIndexId, idx_vals, desc_flags, pk_vals);
    const std::string idx_val = KeyCodec::EncodeIndexValue(false, pk_vals);

    std::string built_key;
    ASSERT_TRUE(KeyCodec::BuildTableLogicalKeyFromIndexEntry(
                    kTableId, idx_key, idx_val, /*is_unique=*/false, idx_types,
                    desc_flags, pk_types, &built_key)
                    .ok());
    EXPECT_EQ(built_key, expected_table_key);
  }

  // 2. Unique non-NULL index entry (`0x01` discriminator): PK in `encoded_val`.
  {
    const std::vector<Value> idx_vals = {
        Value::MakeText("unique-key"), Value::MakeInt4(100),
        Value::MakeNumeric(Int128{-50}, 10, 2)};
    bool has_null = false;
    const std::string idx_key = KeyCodec::EncodeUniqueIndexKey(
        kTableId, kIndexId, idx_vals, desc_flags, pk_vals, &has_null);
    ASSERT_FALSE(has_null);
    const std::string idx_val = KeyCodec::EncodeIndexValue(true, pk_vals);

    std::string built_key;
    ASSERT_TRUE(KeyCodec::BuildTableLogicalKeyFromIndexEntry(
                    kTableId, idx_key, idx_val, /*is_unique=*/true, idx_types,
                    desc_flags, pk_types, &built_key)
                    .ok());
    EXPECT_EQ(built_key, expected_table_key);

    // Reject corrupted trailing bytes or mismatched nullability discriminator.
    EXPECT_FALSE(
        KeyCodec::ExtractEncodedPkFromIndexEntry(
            idx_key + "\x00"s, idx_val, true, idx_types, desc_flags, pk_types)
            .ok());
    EXPECT_FALSE(
        KeyCodec::ExtractEncodedPkFromIndexEntry(
            idx_key, idx_val + "\x00"s, true, idx_types, desc_flags, pk_types)
            .ok());
    EXPECT_FALSE(KeyCodec::ExtractEncodedPkFromIndexEntry(
                     idx_key, "", true, idx_types, desc_flags, pk_types)
                     .ok());
  }

  // 3. Unique NULL-containing index entry (`0x00` discriminator): PK in key.
  {
    const std::vector<Value> idx_vals = {Value::Null(TypeId::TEXT),
                                         Value::MakeInt4(7),
                                         Value::MakeNumeric(Int128{0}, 10, 2)};
    bool has_null = false;
    const std::string idx_key = KeyCodec::EncodeUniqueIndexKey(
        kTableId, kIndexId, idx_vals, desc_flags, pk_vals, &has_null);
    ASSERT_TRUE(has_null);
    const std::string idx_val = KeyCodec::EncodeIndexValue(false, pk_vals);

    std::string built_key;
    ASSERT_TRUE(KeyCodec::BuildTableLogicalKeyFromIndexEntry(
                    kTableId, idx_key, idx_val, /*is_unique=*/true, idx_types,
                    desc_flags, pk_types, &built_key)
                    .ok());
    EXPECT_EQ(built_key, expected_table_key);

    // Flipping discriminator to `0x01` while idx_vals contains NULL must fail.
    std::string flipped = idx_key;
    flipped[9] = static_cast<char>(KeyCodec::kUniqueNonNullMarker);
    EXPECT_FALSE(KeyCodec::ExtractEncodedPkFromIndexEntry(
                     flipped, "", true, idx_types, desc_flags, pk_types)
                     .ok());
  }
}
