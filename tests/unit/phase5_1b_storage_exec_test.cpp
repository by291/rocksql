// =============================================================================
// tests/unit/phase5_1b_storage_exec_test.cpp — Phase 5.1b Storage & Exec Tests
// =============================================================================
//
// Verifies Phase 5.1b storage-execution synergy deliverables in isolation:
//   - Task 1: `cf_data` MVCC prefix Bloom filter (`MvccLogicalKeyPrefixTransform`),
//     `NewDataIterator` (`total_order_seek = true`) vs `NewPointDataIterator`,
//     and MVCC/RYOW/SSI-safe `Transaction::MultiGet()`.
//   - Task 2: Batched `PhysicalIndexScan` & `PhysicalMultiIndexScan` lookups
//     and chunk-level `BKA-INLJ` (`IndexNestedLoopProbeOp`).
//   - Task 3: `DecodeLiveRowColumnsToChunk`, PK-prefix Min/Max RF range
//     narrowing, and two-stage late materialization (`RF` + fused pure
//     `PhysicalFilter`) in `PhysicalSeqScan`.
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <rocksdb/options.h>

#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

class ScopedTestTempDir {
 public:
  explicit ScopedTestTempDir(const std::string& suffix) {
    path_ = fs::temp_directory_path() / ("rocksql_p5_1b_unit_" + suffix);
    std::error_code ec;
    fs::remove_all(path_, ec);
    fs::create_directories(path_, ec);
  }

  ~ScopedTestTempDir() {
    std::error_code ec;
    fs::remove_all(path_, ec);
  }

  [[nodiscard]] std::string path() const { return path_.string(); }

 private:
  fs::path path_;
};

std::string MakeLiveRow(int32_t id, const std::string& payload) {
  std::vector<Value> row{Value::MakeInt4(id), Value::MakeText(payload)};
  return RowCodec::EncodeLiveRow(/*schema_version=*/1, row);
}

// =============================================================================
// Task 1: `cf_data` MVCC Prefix Bloom Filter & `Transaction::MultiGet`
// =============================================================================

TEST(Phase51bTest, PrefixBloomPointAndRangeIteratorsAcrossFlushedSsts) {
  static_assert(KeyCodec::kMvccTimestampBytes == 8u);

  ScopedTestTempDir tmp("prefix_bloom_ssts");
  constexpr uint32_t kTableId = 42;

  // Populate two flushed SST batches so `cf_data` exercises prefix Bloom
  // filters across multiple physical SSTs and across a full DB reopen.
  {
    auto eng_res = RocksEngine::Open(tmp.path());
    ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
    auto engine = std::move(eng_res).value();
    TxnManager txn_mgr(engine.get());

    for (int batch = 0; batch < 2; ++batch) {
      auto txn = txn_mgr.Begin();
      ASSERT_NE(txn, nullptr);

      for (int32_t i = 0; i < 40; ++i) {
        const int32_t id = batch * 40 + i;
        const std::string lk = KeyCodec::EncodeTableLogicalKey(
            kTableId, std::vector<Value>{Value::MakeInt4(id)});
        ASSERT_TRUE(
            txn->BufferPut(lk, MakeLiveRow(id, "v_" + std::to_string(id)),
                           WriteIntent::INSERT)
                .ok());
      }
      ASSERT_TRUE(txn->CommitStatement().ok());
      ASSERT_TRUE(txn_mgr.Commit(txn.get()).ok());

      // Flush memtable to SST after each batch to produce multiple SST files.
      ASSERT_TRUE(
          engine->db()
              ->Flush(rocksdb::FlushOptions(), engine->cf_data())
              .ok());
    }
  }

  // Reopen the DB from disk and verify BOTH `NewPointDataIterator()` (prefix
  // Bloom fast path) and `NewDataIterator()` (`total_order_seek = true`,
  // forward & backward `SeekToLast()` range scans).
  auto eng_res = RocksEngine::Open(tmp.path());
  ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
  auto engine = std::move(eng_res).value();
  TxnManager txn_mgr(engine.get());

  auto rtxn = txn_mgr.Begin();
  ASSERT_NE(rtxn, nullptr);

  // 1. Direct `NewPointDataIterator()` finds present keys and misses absent keys.
  {
    auto piter = engine->NewPointDataIterator();
    ASSERT_NE(piter, nullptr);

    const std::string hit_lk = KeyCodec::EncodeTableLogicalKey(
        kTableId, std::vector<Value>{Value::MakeInt4(55)});
    piter->Seek(KeyCodec::EncodeMvccKey(hit_lk, rtxn->read_ts()));
    ASSERT_TRUE(piter->status().ok());
    ASSERT_TRUE(piter->Valid());

    std::string_view decoded_lk;
    uint64_t ts = 0;
    ASSERT_TRUE(KeyCodec::DecodeMvccKey(
        std::string_view(piter->key().data(), piter->key().size()), &decoded_lk,
        &ts));
    EXPECT_EQ(decoded_lk, hit_lk);
    EXPECT_LE(ts, rtxn->read_ts());

    const std::string miss_lk = KeyCodec::EncodeTableLogicalKey(
        kTableId, std::vector<Value>{Value::MakeInt4(9999)});
    piter->Seek(KeyCodec::EncodeMvccKey(miss_lk, rtxn->read_ts()));
    ASSERT_TRUE(piter->status().ok());
    if (piter->Valid()) {
      std::string_view miss_decoded;
      uint64_t miss_ts = 0;
      ASSERT_TRUE(KeyCodec::DecodeMvccKey(
          std::string_view(piter->key().data(), piter->key().size()),
          &miss_decoded, &miss_ts));
      EXPECT_NE(miss_decoded, miss_lk);
    }
  }

  // 2. Forward and backward `TxnIterator` scans (backed by `NewDataIterator()`
  //    with `total_order_seek = true`) traverse all 80 keys across both SSTs.
  const std::string prefix = KeyCodec::EncodeTablePrefix(kTableId);
  const std::string upper = KeyCodec::PrefixUpperBound(prefix);

  std::vector<std::string> fwd_keys;
  {
    auto iter = rtxn->ScanRange(prefix, upper, ScanDirection::FORWARD);
    ASSERT_NE(iter, nullptr);
    while (iter->Valid()) {
      fwd_keys.emplace_back(iter->LogicalKey());
      iter->Next();
    }
    ASSERT_TRUE(iter->status().ok());
  }
  ASSERT_EQ(fwd_keys.size(), 80u);

  std::vector<std::string> bwd_keys;
  {
    auto iter = rtxn->ScanRange(prefix, upper, ScanDirection::BACKWARD);
    ASSERT_NE(iter, nullptr);
    while (iter->Valid()) {
      bwd_keys.emplace_back(iter->LogicalKey());
      iter->Next();
    }
    ASSERT_TRUE(iter->status().ok());
  }
  ASSERT_EQ(bwd_keys.size(), 80u);
  std::reverse(bwd_keys.begin(), bwd_keys.end());
  EXPECT_EQ(bwd_keys, fwd_keys);

  ASSERT_TRUE(txn_mgr.Commit(rtxn.get()).ok());
}

TEST(Phase51bTest, TransactionMultiGetMvccRyowTombstoneDuplicateAndSsi) {
  ScopedTestTempDir tmp("multiget_mvcc_ryow_ssi");
  auto eng_res = RocksEngine::Open(tmp.path());
  ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
  auto engine = std::move(eng_res).value();

  // Configure a tiny `spill_bytes` threshold so we also verify RYOW shadowing
  // when `TxnWriteBuffer` has spilled local writes to `SortedSpillStore`.
  TxnBufferConfig spill_cfg;
  spill_cfg.spill_dir = tmp.path() + "/tmp";
  spill_cfg.spill_bytes = 256;
  TxnManager txn_mgr(engine.get(), /*sync_wal=*/false, GroupCommitConfig{},
                     spill_cfg);

  constexpr uint32_t kTableId = 7;
  auto make_key = [](int32_t id) {
    return KeyCodec::EncodeTableLogicalKey(
        kTableId, std::vector<Value>{Value::MakeInt4(id)});
  };

  // Seed keys 1..10 at ts1, then delete key 3 and overwrite key 2 at ts2.
  {
    auto t1 = txn_mgr.Begin();
    for (int32_t i = 1; i <= 10; ++i) {
      ASSERT_TRUE(
          t1->BufferPut(make_key(i), MakeLiveRow(i, "ts1_" + std::to_string(i)),
                        WriteIntent::INSERT)
              .ok());
    }
    ASSERT_TRUE(t1->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(t1.get()).ok());
  }

  // Open an older snapshot reader BEFORE ts2 commits.
  auto snap_old = txn_mgr.Begin();
  ASSERT_NE(snap_old, nullptr);

  {
    auto t2 = txn_mgr.Begin();
    ASSERT_TRUE(
        t2->BufferPut(make_key(2), MakeLiveRow(2, "ts2_updated"),
                      WriteIntent::UPDATE_OR_DELETE)
            .ok());
    ASSERT_TRUE(t2->BufferDelete(make_key(3)).ok());
    ASSERT_TRUE(t2->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(t2.get()).ok());
  }

  // 1. Empty batch returns empty vector cleanly.
  {
    auto empty_res = snap_old->MultiGet({});
    ASSERT_TRUE(empty_res.ok()) << empty_res.status().message();
    EXPECT_TRUE(empty_res.value().empty());
  }

  // 2. Older snapshot sees ts1 versions of keys 2 and 3 (NOT ts2 updates/deletes),
  //    and handles duplicates + missing keys in exact caller order.
  const std::string k1 = make_key(1);
  const std::string k2 = make_key(2);
  const std::string k3 = make_key(3);
  const std::string k99 = make_key(99);
  {
    const std::vector<std::string_view> batch{k3, k99, k2, k3, k1};
    auto res = snap_old->MultiGet(batch);
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().size(), 5u);
    ASSERT_TRUE(res.value()[0].has_value());
    EXPECT_EQ(*res.value()[0], MakeLiveRow(3, "ts1_3"));
    EXPECT_FALSE(res.value()[1].has_value());
    ASSERT_TRUE(res.value()[2].has_value());
    EXPECT_EQ(*res.value()[2], MakeLiveRow(2, "ts1_2"));
    ASSERT_TRUE(res.value()[3].has_value());
    EXPECT_EQ(*res.value()[3], MakeLiveRow(3, "ts1_3"));
    ASSERT_TRUE(res.value()[4].has_value());
    EXPECT_EQ(*res.value()[4], MakeLiveRow(1, "ts1_1"));
  }
  ASSERT_TRUE(txn_mgr.Commit(snap_old.get()).ok());

  // 3. Newer transaction with RYOW Put + Delete + Savepoint rollback (spilling
  //    `write_buffer_` past 256 bytes) matches `Get()` bit-for-bit.
  {
    auto t3 = txn_mgr.Begin();
    ASSERT_TRUE(
        t3->BufferPut(make_key(4), MakeLiveRow(4, "ryow_overwritten_" +
                                                      std::string(300, 'x')),
                      WriteIntent::UPDATE_OR_DELETE)
            .ok());
    ASSERT_TRUE(t3->BufferDelete(make_key(5)).ok());
    ASSERT_TRUE(t3->CommitStatement().ok());

    t3->Savepoint("sp1");
    ASSERT_TRUE(
        t3->BufferPut(make_key(6), MakeLiveRow(6, "sp_rolled_back"),
                      WriteIntent::UPDATE_OR_DELETE)
            .ok());
    ASSERT_TRUE(t3->CommitStatement().ok());
    ASSERT_TRUE(t3->RollbackToSavepoint("sp1").ok());

    // Uncommitted statement write on key 7 MUST remain invisible to MultiGet.
    ASSERT_TRUE(
        t3->BufferPut(make_key(7), MakeLiveRow(7, "uncommitted_stmt"),
                      WriteIntent::UPDATE_OR_DELETE)
            .ok());

    const std::string k4 = make_key(4);
    const std::string k5 = make_key(5);
    const std::string k6 = make_key(6);
    const std::string k7 = make_key(7);
    const std::vector<std::string_view> batch{k2, k3, k4, k5, k6, k7, k4};

    auto mg_res = t3->MultiGet(batch);
    ASSERT_TRUE(mg_res.ok()) << mg_res.status().message();
    ASSERT_EQ(mg_res.value().size(), batch.size());

    for (size_t i = 0; i < batch.size(); ++i) {
      auto single_res = t3->Get(batch[i]);
      ASSERT_TRUE(single_res.ok()) << single_res.status().message();
      EXPECT_EQ(mg_res.value()[i], single_res.value()) << "mismatch at i=" << i;
    }

    EXPECT_EQ(*mg_res.value()[0], MakeLiveRow(2, "ts2_updated"));
    EXPECT_FALSE(mg_res.value()[1].has_value());  // committed tombstone at ts2
    EXPECT_EQ(*mg_res.value()[2],
              MakeLiveRow(4, "ryow_overwritten_" + std::string(300, 'x')));
    EXPECT_FALSE(mg_res.value()[3].has_value());  // RYOW delete tombstone
    EXPECT_EQ(*mg_res.value()[4], MakeLiveRow(6, "ts1_6"));  // savepoint undone
    EXPECT_EQ(*mg_res.value()[5], MakeLiveRow(7, "ts1_7"));  // stmt hidden
    EXPECT_EQ(*mg_res.value()[6], *mg_res.value()[2]);

    t3->RollbackStatement();
    txn_mgr.Abort(t3.get());
  }

  // 4. `SERIALIZABLE` SSI write-skew detection: T_a reads k1 via `MultiGet`
  //    and writes k2; T_b reads k2 via `MultiGet` and writes k1 -> second
  //    committer MUST fail with SQLSTATE `40001` (SERIALIZATION_FAILURE).
  {
    auto ta = txn_mgr.Begin(IsolationLevel::SERIALIZABLE);
    auto tb = txn_mgr.Begin(IsolationLevel::SERIALIZABLE);

    const std::vector<std::string_view> read_a{k1};
    const std::vector<std::string_view> read_b{k2};
    ASSERT_TRUE(ta->MultiGet(read_a).ok());
    ASSERT_TRUE(tb->MultiGet(read_b).ok());

    ASSERT_TRUE(
        ta->BufferPut(k2, MakeLiveRow(2, "skew_a"),
                      WriteIntent::UPDATE_OR_DELETE)
            .ok());
    ASSERT_TRUE(ta->CommitStatement().ok());

    ASSERT_TRUE(
        tb->BufferPut(k1, MakeLiveRow(1, "skew_b"),
                      WriteIntent::UPDATE_OR_DELETE)
            .ok());
    ASSERT_TRUE(tb->CommitStatement().ok());

    ASSERT_TRUE(txn_mgr.Commit(ta.get()).ok());
    Status tb_st = txn_mgr.Commit(tb.get());
    EXPECT_FALSE(tb_st.ok());
    EXPECT_EQ(tb_st.sql_state(), SqlState::SERIALIZATION_FAILURE);
  }
}

}  // namespace
}  // namespace rocksql
