// =============================================================================
// tests/unit/txn_iterator_seek_test.cpp — Monotonic Forward Seek() Stack Tests
// =============================================================================
//
// Validates forward-only monotonic `Seek(target_key)` across:
//   1. `KeyCodec` GIN term prefix / posting key / base-table key round-trips.
//   2. Pure RocksDB `TxnIterator::Seek()` (jumps, monotonic no-ops, bounds).
//   3. In-memory `TxnWriteBuffer` RYOW puts, overwrites, and delete masking.
//   4. Spilled multi-run `SortedSpillFile` (> 64 KiB sparse-block anchor jumps,
//      eager `AdvanceMerge()` cache synchronization, and `ROLLBACK TO
//      SAVEPOINT` `ERASED` shadowing).
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "common/base/config.hpp"
#include "common/types/jsonb_gin.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"
#include "txn/txn_write_buffer.hpp"

namespace rocksql {
namespace {

class ScopedDir {
 public:
  explicit ScopedDir(const std::string& name)
      : path_(std::filesystem::temp_directory_path() / name) {
    std::filesystem::remove_all(path_);
    std::filesystem::create_directories(path_);
  }
  ~ScopedDir() { std::filesystem::remove_all(path_); }

  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

std::string MakeGinKey(uint32_t sid, uint32_t iid, std::string_view term,
                       int32_t pk) {
  const std::string gin_key = jsonb::EncodeGinKeyOrElemString(term);
  const std::vector<Value> pks = {Value::MakeInt4(pk)};
  return KeyCodec::EncodeGinIndexKey(sid, iid, gin_key, pks);
}

std::string MakePaddedVal(int idx, size_t min_len) {
  std::string out = "payload_" + std::to_string(idx) + "_";
  if (out.size() < min_len) {
    out.append(min_len - out.size(), 'x');
  }
  return out;
}

TEST(TxnIteratorSeekTest, KeyCodecGinEntryRoundTripMatchesTableLogicalKey) {
  constexpr uint32_t kSid = 77;
  constexpr uint32_t kIid = 12;
  const std::string gin_key = jsonb::EncodeGinKeyOrElemString("tag_alpha");
  const std::vector<Value> pk_vals = {Value::MakeInt4(12345),
                                      Value::MakeText("sub")};

  const std::string prefix = KeyCodec::EncodeGinTermPrefix(kSid, kIid, gin_key);
  const std::string entry =
      KeyCodec::EncodeGinIndexKey(kSid, kIid, gin_key, pk_vals);
  ASSERT_TRUE(entry.starts_with(prefix));

  const std::string_view encoded_pk_suffix =
      std::string_view(entry).substr(prefix.size());
  std::string rebuilt_table_key;
  KeyCodec::BuildTableLogicalKeyFromGinEntry(kSid, encoded_pk_suffix,
                                             &rebuilt_table_key);

  const std::string expected_table_key =
      KeyCodec::EncodeTableLogicalKey(kSid, pk_vals);
  EXPECT_EQ(rebuilt_table_key, expected_table_key);
}

TEST(TxnIteratorSeekTest, RocksDbAndInMemoryRyowSeekAndDeleteMasking) {
  ScopedDir dir("rocksql_txn_seek_ryow_test");
  auto eng = RocksEngine::Open(dir.path().string()).value();
  TxnManager mgr(eng.get(), true);

  constexpr uint32_t kSid = 10;
  constexpr uint32_t kIid = 1;
  const std::string term_key = jsonb::EncodeGinKeyOrElemString("rare");
  const std::string prefix = KeyCodec::EncodeGinTermPrefix(kSid, kIid, term_key);
  const std::string upper = KeyCodec::PrefixUpperBound(prefix);

  // Seed committed even PKs: 0, 2, 4, ..., 198 in RocksDB.
  {
    auto t1 = mgr.Begin();
    for (int pk = 0; pk < 200; pk += 2) {
      ASSERT_TRUE(
          t1->BufferPut(MakeGinKey(kSid, kIid, "rare", pk), "",
                        WriteIntent::INSERT)
              .ok());
    }
    ASSERT_TRUE(t1->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t1.get()).ok());
  }

  // Open a read-write txn: add odd PKs 55, 101; delete committed PKs 50, 100.
  auto t2 = mgr.Begin();
  ASSERT_TRUE(t2->BufferPut(MakeGinKey(kSid, kIid, "rare", 55), "",
                            WriteIntent::INSERT)
                  .ok());
  ASSERT_TRUE(t2->BufferPut(MakeGinKey(kSid, kIid, "rare", 101), "",
                            WriteIntent::INSERT)
                  .ok());
  ASSERT_TRUE(t2->BufferDelete(MakeGinKey(kSid, kIid, "rare", 50)).ok());
  ASSERT_TRUE(t2->BufferDelete(MakeGinKey(kSid, kIid, "rare", 100)).ok());
  ASSERT_TRUE(t2->CommitStatement().ok());

  {
    auto it = t2->ScanRange(prefix, upper, ScanDirection::FORWARD);
    ASSERT_TRUE(it->Valid());
    EXPECT_EQ(it->LogicalKey(), MakeGinKey(kSid, kIid, "rare", 0));

    // Seek to deleted PK 50 -> must land on 52 (next live key).
    it->Seek(MakeGinKey(kSid, kIid, "rare", 50));
    ASSERT_TRUE(it->Valid());
    EXPECT_EQ(it->LogicalKey(), MakeGinKey(kSid, kIid, "rare", 52));

    // Monotonic no-op: seeking backwards to 10 stays on 52.
    it->Seek(MakeGinKey(kSid, kIid, "rare", 10));
    ASSERT_TRUE(it->Valid());
    EXPECT_EQ(it->LogicalKey(), MakeGinKey(kSid, kIid, "rare", 52));

    // Seek directly to RYOW-inserted PK 55.
    it->Seek(MakeGinKey(kSid, kIid, "rare", 55));
    ASSERT_TRUE(it->Valid());
    EXPECT_EQ(it->LogicalKey(), MakeGinKey(kSid, kIid, "rare", 55));

    // Seek to deleted PK 100 -> must land on RYOW-inserted PK 101!
    it->Seek(MakeGinKey(kSid, kIid, "rare", 100));
    ASSERT_TRUE(it->Valid());
    EXPECT_EQ(it->LogicalKey(), MakeGinKey(kSid, kIid, "rare", 101));

    // Seek past end_key (`upper`) -> exhausted cleanly.
    it->Seek(upper);
    EXPECT_FALSE(it->Valid());
    EXPECT_TRUE(it->status().ok());
  }

  mgr.Abort(t2.get());
}

TEST(TxnIteratorSeekTest, SpilledWriteBufferMultiRunSparseAnchorAndSavepoint) {
  ScopedDir dir("rocksql_txn_seek_spilled_test");
  TxnBufferConfig cfg;
  cfg.spill_dir = dir.path().string();
  // Tiny RAM budget forces multiple 64 KiB+ runs on disk with sparse anchors.
  cfg.spill_bytes = 32 * 1024;
  cfg.max_write_bytes = 64 * 1024 * 1024;

  TxnWriteBuffer buf(/*txn_id=*/1, cfg);

  // Batch 1 (committed): 0..299 with 1 KiB payloads (~300 KiB -> multiple
  // spilled runs & > 4 sparse index blocks!).
  for (int i = 0; i < 300; ++i) {
    ASSERT_TRUE(buf.BufferPut(MakeGinKey(1, 1, "big", i), MakePaddedVal(i, 1024),
                              WriteIntent::INSERT)
                    .ok());
  }
  ASSERT_TRUE(
      buf.CommitStatement(/*stmt_read_ts=*/1, IsolationLevel::REPEATABLE_READ)
          .ok());

  // Savepoint + Batch 2: overwrite 150, insert 300..349, then ROLLBACK TO
  // SAVEPOINT so 300..349 become `ERASED` shadowing entries across spill runs!
  buf.Savepoint("sp1");
  for (int i = 300; i < 350; ++i) {
    ASSERT_TRUE(buf.BufferPut(MakeGinKey(1, 1, "big", i), MakePaddedVal(i, 1024),
                              WriteIntent::INSERT)
                    .ok());
  }
  ASSERT_TRUE(buf.BufferPut(MakeGinKey(1, 1, "big", 150),
                            MakePaddedVal(999, 1024),
                            WriteIntent::UPDATE_OR_DELETE)
                  .ok());
  ASSERT_TRUE(
      buf.CommitStatement(/*stmt_read_ts=*/1, IsolationLevel::REPEATABLE_READ)
          .ok());
  ASSERT_TRUE(buf.RollbackToSavepoint("sp1").ok());

  // Batch 3 (in-memory tail): insert 360 and 380 after rollback.
  ASSERT_TRUE(buf.BufferPut(MakeGinKey(1, 1, "big", 360),
                            MakePaddedVal(360, 64), WriteIntent::INSERT)
                  .ok());
  ASSERT_TRUE(buf.BufferPut(MakeGinKey(1, 1, "big", 380),
                            MakePaddedVal(380, 64), WriteIntent::INSERT)
                  .ok());
  ASSERT_TRUE(
      buf.CommitStatement(/*stmt_read_ts=*/1, IsolationLevel::REPEATABLE_READ)
          .ok());

  ASSERT_TRUE(buf.HasSpilledData())
      << "Expected TxnWriteBuffer to spill to disk";

  const std::string term_key = jsonb::EncodeGinKeyOrElemString("big");
  const std::string prefix = KeyCodec::EncodeGinTermPrefix(1, 1, term_key);
  const std::string upper = KeyCodec::PrefixUpperBound(prefix);

  auto it = buf.NewCommittedIterator(prefix, upper, ScanDirection::FORWARD);
  ASSERT_TRUE(it.Valid());
  EXPECT_EQ(it.Key(), MakeGinKey(1, 1, "big", 0));

  // Jump across > 150 KiB of spilled blocks to key 150 (must see original
  // pre-savepoint value, NOT 999!).
  it.Seek(MakeGinKey(1, 1, "big", 150));
  ASSERT_TRUE(it.Valid());
  EXPECT_EQ(it.Key(), MakeGinKey(1, 1, "big", 150));
  EXPECT_EQ(it.Entry().value, MakePaddedVal(150, 1024));

  // Monotonic no-op check on spilled iterator (checks `merge_->cur_key`).
  it.Seek(MakeGinKey(1, 1, "big", 50));
  ASSERT_TRUE(it.Valid());
  EXPECT_EQ(it.Key(), MakeGinKey(1, 1, "big", 150));

  // Seek to key 151 (which `AdvanceMerge()` had ALREADY pre-fetched into
  // `merge_->cursor`!). Must land cleanly on 151 without skipping it!
  it.Seek(MakeGinKey(1, 1, "big", 151));
  ASSERT_TRUE(it.Valid());
  EXPECT_EQ(it.Key(), MakeGinKey(1, 1, "big", 151));

  // Jump across 250+ KiB into the rolled-back `ERASED` zone (310): must skip
  // all `ERASED` 300..349 entries and land cleanly on live in-memory key 360!
  it.Seek(MakeGinKey(1, 1, "big", 310));
  ASSERT_TRUE(it.Valid());
  EXPECT_EQ(it.Key(), MakeGinKey(1, 1, "big", 360));
  EXPECT_EQ(it.Entry().value, MakePaddedVal(360, 64));

  // Seek to 380 and verify Next() exhausts cleanly.
  it.Seek(MakeGinKey(1, 1, "big", 380));
  ASSERT_TRUE(it.Valid());
  EXPECT_EQ(it.Key(), MakeGinKey(1, 1, "big", 380));
  it.Next();
  EXPECT_FALSE(it.Valid());
  EXPECT_TRUE(it.status().ok());
}

}  // namespace
}  // namespace rocksql
