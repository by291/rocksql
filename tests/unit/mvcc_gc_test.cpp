// =============================================================================
// tests/unit/mvcc_gc_test.cpp — Native RocksDB UDT MVCC GC & Background Vacuum
// =============================================================================
//
// Unit tests for RockSQL's native RocksDB 11.8.1 User-Defined Timestamp MVCC
// garbage collector (`MvccGc`, `RocksEngine::AdvanceFullHistoryTsLow`,
// `RocksEngine::CompactData`, and `Database::RunVacuum` / background GC loop):
//   - Pinned snapshot preservation & immediate idle reclamation of obsolete
//     versions and point tombstones (`num_entries`, `num_deletions` via
//     `DB::GetPropertiesOfAllTables`)
//   - Multi-version retention above `safe_gc_ts` and single live baseline
//   - Restart recovery of MANIFEST-persisted `full_history_ts_low` harmonized
//     with `TxnManager::watermark_` (zero `read_ts < full_history_ts_low` errors)
//   - `safe_gc_ts == 0` empty DB and pre-commit snapshot safety
//   - Bulk reclamation across BOTH `cf_data` and `cf_index`, plus immediate
//     idle `DROP TABLE` deferred-drop `DeleteRange` SST reclamation
//   - Multi-level SST zombie-resurrection safety under partial L0->L1 compaction
//   - Background GC zero-I/O idle gate, snapshot pinning, wakeups, and prompt
//     shutdown
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <rocksdb/db.h>
#include <rocksdb/metadata.h>
#include <rocksdb/options.h>
#include <rocksdb/table_properties.h>

#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/rocks_engine_test_access.hpp"
#include "storage/row_codec.hpp"
#include "txn/mvcc_gc.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

namespace {

struct TempDir {
  std::filesystem::path path;

  explicit TempDir(std::string_view name)
      : path(std::filesystem::temp_directory_path() / name) {
    std::filesystem::remove_all(path);
  }

  ~TempDir() { std::filesystem::remove_all(path); }
};

struct CfSstStats {
  uint64_t num_entries = 0;
  uint64_t num_deletions = 0;
  uint64_t num_range_deletions = 0;
  uint64_t file_count = 0;
};

CfSstStats InspectCfSstStats(RocksEngine* eng,
                             rocksdb::ColumnFamilyHandle* cf) {
  CfSstStats stats;
  rocksdb::TablePropertiesCollection props;
  EXPECT_TRUE(RocksEngineTestAccess::Db(eng)
                  ->GetPropertiesOfAllTables(cf, &props)
                  .ok());
  for (const auto& [name, tp] : props) {
    (void)name;
    stats.num_entries += tp->num_entries;
    stats.num_deletions += tp->num_deletions;
    stats.num_range_deletions += tp->num_range_deletions;
  }
  rocksdb::ColumnFamilyMetaData meta;
  RocksEngineTestAccess::Db(eng)->GetColumnFamilyMetaData(cf, &meta);
  stats.file_count = meta.file_count;
  return stats;
}

std::string MakeRowKey(uint32_t table_id, int32_t pk) {
  return KeyCodec::EncodeTableLogicalKey(
      table_id, std::vector<Value>{Value::MakeInt4(pk)});
}

std::string MakeRowVal(int32_t v) {
  return RowCodec::EncodeLiveRow(1, std::vector<Value>{Value::MakeInt4(v)});
}

}  // namespace

TEST(MvccGcTest,
     PreservesPinnedSnapshotAndReclaimsObsoleteVersionsAndTombstones) {
  TempDir tmp("rocksql_mvcc_gc_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  EXPECT_EQ(cfg.gc_interval_ms, 30000u);
  cfg.gc_interval_ms = 0;  // deterministic manual GC
  auto db = Database::Open(cfg).value();
  auto* mgr = db->txn_manager();
  auto* eng = db->engine();

  const std::string k = MakeRowKey(1, 1);
  const std::string v1 = MakeRowVal(10);
  const std::string v2 = MakeRowVal(20);

  // Commit v1 (ts=1), pin an old snapshot, commit v2 (ts=2), then delete (ts=3).
  {
    auto t = mgr->Begin();
    ASSERT_TRUE(t->BufferPut(k, v1, WriteIntent::INSERT).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  auto pinned = mgr->Begin();
  ASSERT_EQ(pinned->read_ts(), 1u);
  {
    auto t = mgr->Begin();
    ASSERT_TRUE(t->BufferPut(k, v2, WriteIntent::UPDATE_OR_DELETE).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  {
    auto t = mgr->Begin();
    ASSERT_TRUE(t->BufferDelete(k).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }

  // GC while `pinned` is active: `safe_gc_ts == 1`, so v1 (ts=1), v2 (ts=2),
  // and Delete (ts=3) are ALL >= 1 and must survive compaction.
  auto s1 = db->RunVacuum();
  ASSERT_TRUE(s1.ok()) << s1.status().message();
  EXPECT_EQ(s1.value().safe_gc_ts, 1u);
  EXPECT_EQ(eng->FullHistoryTsLow(), 1u);
  {
    const CfSstStats sst =
        InspectCfSstStats(eng, RocksEngineTestAccess::CfData(eng));
    EXPECT_EQ(sst.num_entries, 3u);
    EXPECT_EQ(sst.num_deletions, 1u);
  }
  EXPECT_EQ(pinned->Get(k).value().value(), v1);
  mgr->Abort(pinned.get());

  // Once `pinned` finishes and DB is idle, `RunVacuum()` advances idle
  // watermark `3 -> 4`, raises `full_history_ts_low = 4`, and physically drops
  // v1, v2, and the Delete tombstone in the exact same sweep!
  auto s2 = db->RunVacuum();
  ASSERT_TRUE(s2.ok()) << s2.status().message();
  EXPECT_EQ(s2.value().safe_gc_ts, 4u);
  EXPECT_EQ(eng->FullHistoryTsLow(), 4u);
  {
    const CfSstStats sst =
        InspectCfSstStats(eng, RocksEngineTestAccess::CfData(eng));
    EXPECT_EQ(sst.num_entries, 0u);
    EXPECT_EQ(sst.num_deletions, 0u);
  }

  auto post_reader = mgr->Begin();
  EXPECT_GE(post_reader->read_ts(), eng->FullHistoryTsLow());
  EXPECT_FALSE(post_reader->Get(k).value().has_value());
  mgr->Abort(post_reader.get());
}

TEST(MvccGcTest, RetainsVersionsAboveSafeTsAndSingleLiveBaseline) {
  TempDir tmp("rocksql_mvcc_gc_baseline");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto* mgr = db->txn_manager();
  auto* eng = db->engine();

  const std::string k = MakeRowKey(1, 7);
  const std::string v1 = MakeRowVal(1);
  const std::string v2 = MakeRowVal(2);
  const std::string v3 = MakeRowVal(3);
  const std::string v4 = MakeRowVal(4);

  {
    auto t = mgr->Begin();
    ASSERT_TRUE(t->BufferPut(k, v1, WriteIntent::INSERT).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  {
    auto t = mgr->Begin();
    ASSERT_TRUE(t->BufferPut(k, v2, WriteIntent::UPDATE_OR_DELETE).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  {
    auto t = mgr->Begin();
    ASSERT_TRUE(t->BufferPut(k, v3, WriteIntent::UPDATE_OR_DELETE).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }

  // Pin snapshot at read_ts == 3 so v3 is visible (ts=3 >= full_history_ts_low),
  // while BOTH v1 (ts=1 < 3) and v2 (ts=2 < 3) lie strictly below ts_low == 3
  // so RocksDB coalesces v1 into v2 (dropping v1) on compaction.
  auto pinned = mgr->Begin();
  ASSERT_EQ(pinned->read_ts(), 3u);

  {
    auto t = mgr->Begin();
    ASSERT_TRUE(t->BufferPut(k, v4, WriteIntent::UPDATE_OR_DELETE).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }

  // First VACUUM: `full_history_ts_low = 3` retains v4 (ts=4), v3 (ts=3), and
  // the single baseline below ts_low (v2 at ts=2) while dropping shadowed v1.
  auto s1 = db->RunVacuum();
  ASSERT_TRUE(s1.ok()) << s1.status().message();
  EXPECT_EQ(s1.value().safe_gc_ts, 3u);
  EXPECT_EQ(
      InspectCfSstStats(eng, RocksEngineTestAccess::CfData(eng)).num_entries,
      3u);
  EXPECT_EQ(pinned->Get(k).value().value(), v3);

  mgr->Abort(pinned.get());

  // Second VACUUM when idle: advances `full_history_ts_low = 5`, drops v3 and
  // v2, and retains only the single live baseline v4.
  auto s2 = db->RunVacuum();
  ASSERT_TRUE(s2.ok()) << s2.status().message();
  EXPECT_EQ(s2.value().safe_gc_ts, 5u);
  EXPECT_EQ(
      InspectCfSstStats(eng, RocksEngineTestAccess::CfData(eng)).num_entries,
      1u);

  auto reader = mgr->Begin();
  EXPECT_EQ(reader->Get(k).value().value(), v4);
  mgr->Abort(reader.get());
}

TEST(MvccGcTest,
     ReclaimsMultiTombstoneHistoryAndRestartRecoversFullHistoryTsLow) {
  TempDir tmp("rocksql_mvcc_gc_multi_tombstone_restart");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.gc_interval_ms = 0;

  const std::string k = MakeRowKey(2, 42);
  const std::string v1 = MakeRowVal(10);
  const std::string v2 = MakeRowVal(20);
  const std::string v3 = MakeRowVal(30);
  uint64_t expected_ts_low = 0;

  {
    auto db = Database::Open(cfg).value();
    auto* mgr = db->txn_manager();
    auto* eng = db->engine();

    // ts=1: v1, ts=2: del, ts=3: v2, ts=4: del, ts=5: v3, ts=6: del.
    auto put_v = [&](const std::string& val) {
      auto t = mgr->Begin();
      ASSERT_TRUE(t->BufferPut(k, val, WriteIntent::INSERT).ok());
      ASSERT_TRUE(t->CommitStatement().ok());
      ASSERT_TRUE(mgr->Commit(t.get()).ok());
    };
    auto del_k = [&]() {
      auto t = mgr->Begin();
      ASSERT_TRUE(t->BufferDelete(k).ok());
      ASSERT_TRUE(t->CommitStatement().ok());
      ASSERT_TRUE(mgr->Commit(t.get()).ok());
    };

    put_v(v1);
    del_k();
    put_v(v2);
    del_k();
    put_v(v3);
    del_k();
    ASSERT_EQ(mgr->CurrentTimestamp(), 6u);

    auto s = db->RunVacuum();
    ASSERT_TRUE(s.ok()) << s.status().message();
    expected_ts_low = s.value().safe_gc_ts;
    EXPECT_EQ(expected_ts_low, 7u);
    EXPECT_EQ(eng->FullHistoryTsLow(), 7u);

    const CfSstStats sst =
        InspectCfSstStats(eng, RocksEngineTestAccess::CfData(eng));
    EXPECT_EQ(sst.num_entries, 0u);
    EXPECT_EQ(sst.num_deletions, 0u);

    // A second idle VACUUM with no new writes must NOT wastefully advance
    // `watermark_` further (remains 7).
    auto s_noop = db->RunVacuum();
    ASSERT_TRUE(s_noop.ok());
    EXPECT_EQ(s_noop.value().safe_gc_ts, 7u);
    EXPECT_EQ(mgr->CurrentTimestamp(), 7u);
  }

  // Reopen from disk without any intermediate commit after the idle GC bump:
  // `RocksEngine::Open` recovers `full_history_ts_low == 7` from MANIFEST and
  // `TxnManager` initializes `watermark_ = max(cf_sys["meta:last_commit_ts"]=6,
  // full_history_ts_low=7) == 7`, so fresh readers NEVER hit InvalidArgument!
  {
    auto db = Database::Open(cfg).value();
    auto* mgr = db->txn_manager();
    auto* eng = db->engine();

    EXPECT_EQ(eng->FullHistoryTsLow(), expected_ts_low);
    EXPECT_EQ(mgr->CurrentTimestamp(), expected_ts_low);

    auto reader = mgr->Begin();
    EXPECT_EQ(reader->read_ts(), expected_ts_low);
    auto got = reader->Get(k);
    ASSERT_TRUE(got.ok()) << got.status().message();
    EXPECT_FALSE(got.value().has_value());
    mgr->Abort(reader.get());
  }
}

TEST(MvccGcTest, SafeGcTsZeroAndEmptyDbPreserveAllCommittedVersions) {
  TempDir tmp("rocksql_mvcc_gc_zero");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto* mgr = db->txn_manager();
  auto* eng = db->engine();

  // Empty DB at safe_gc_ts == 0
  auto empty_stats = db->RunVacuum();
  ASSERT_TRUE(empty_stats.ok());
  EXPECT_EQ(empty_stats.value().safe_gc_ts, 0u);
  EXPECT_EQ(eng->FullHistoryTsLow(), 0u);

  // Pin a reader BEFORE any commit (read_ts == 0)
  auto pre_commit_reader = mgr->Begin();
  ASSERT_EQ(pre_commit_reader->read_ts(), 0u);

  const std::string k = MakeRowKey(1, 1);
  {
    auto t = mgr->Begin();
    ASSERT_TRUE(t->BufferPut(k, MakeRowVal(100), WriteIntent::INSERT).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  {
    auto t = mgr->Begin();
    ASSERT_TRUE(t->BufferDelete(k).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }

  auto s1 = db->RunVacuum();
  ASSERT_TRUE(s1.ok());
  EXPECT_EQ(s1.value().safe_gc_ts, 0u);
  EXPECT_EQ(
      InspectCfSstStats(eng, RocksEngineTestAccess::CfData(eng)).num_entries,
      2u);
  EXPECT_FALSE(pre_commit_reader->Get(k).value().has_value());

  mgr->Abort(pre_commit_reader.get());
}

TEST(MvccGcTest, ReclaimsAcrossBothCfDataAndCfIndexAndDeferredDropDeleteRange) {
  TempDir tmp("rocksql_mvcc_gc_batch_and_drop");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto* mgr = db->txn_manager();
  auto* eng = db->engine();

  constexpr uint32_t kRawTableId = 100;
  constexpr int kKeyCount = 1200;
  {
    auto t1 = mgr->Begin();
    for (int i = 0; i < kKeyCount; ++i) {
      ASSERT_TRUE(t1->BufferPut(MakeRowKey(kRawTableId, i), MakeRowVal(i),
                                WriteIntent::INSERT)
                      .ok());
    }
    ASSERT_TRUE(t1->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t1.get()).ok());
  }
  {
    auto t2 = mgr->Begin();
    for (int i = 0; i < kKeyCount; ++i) {
      ASSERT_TRUE(t2->BufferPut(MakeRowKey(kRawTableId, i),
                                MakeRowVal(i + 10000),
                                WriteIntent::UPDATE_OR_DELETE)
                      .ok());
    }
    ASSERT_TRUE(t2->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t2.get()).ok());
  }

  // Also write secondary index entries into `cf_index` (`0x02` prefix) and
  // delete one of them to prove `MvccGc::RunOnce` reclaims BOTH `cf_data` AND
  // `cf_index`.
  const std::string live_idx_key = KeyCodec::EncodeNonUniqueIndexKey(
      kRawTableId, 10, std::vector<Value>{Value::MakeInt4(5)},
      std::vector<bool>{false}, std::vector<Value>{Value::MakeInt4(1)});
  const std::string dead_idx_key = KeyCodec::EncodeNonUniqueIndexKey(
      kRawTableId, 10, std::vector<Value>{Value::MakeInt4(6)},
      std::vector<bool>{false}, std::vector<Value>{Value::MakeInt4(2)});
  const std::string idx_val = KeyCodec::EncodeIndexValue(false, {});

  {
    auto t3 = mgr->Begin();
    ASSERT_TRUE(t3->BufferPut(live_idx_key, idx_val, WriteIntent::INSERT).ok());
    ASSERT_TRUE(t3->BufferPut(dead_idx_key, idx_val, WriteIntent::INSERT).ok());
    ASSERT_TRUE(t3->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t3.get()).ok());
  }
  {
    auto t4 = mgr->Begin();
    ASSERT_TRUE(t4->BufferDelete(dead_idx_key).ok());
    ASSERT_TRUE(t4->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t4.get()).ok());
  }

  auto stats = db->RunVacuum();
  ASSERT_TRUE(stats.ok()) << stats.status().message();
  {
    const CfSstStats data_sst =
        InspectCfSstStats(eng, RocksEngineTestAccess::CfData(eng));
    EXPECT_EQ(data_sst.num_entries, static_cast<uint64_t>(kKeyCount));
    EXPECT_EQ(data_sst.num_deletions, 0u);

    const CfSstStats idx_sst =
        InspectCfSstStats(eng, RocksEngineTestAccess::CfIndex(eng));
    EXPECT_EQ(idx_sst.num_entries, 1u);
    EXPECT_EQ(idx_sst.num_deletions, 0u);
  }

  auto verify_txn = mgr->Begin();
  for (int i = 0; i < kKeyCount; ++i) {
    auto got = verify_txn->Get(MakeRowKey(kRawTableId, i));
    ASSERT_TRUE(got.ok());
    ASSERT_TRUE(got.value().has_value());
    EXPECT_EQ(got.value().value(), MakeRowVal(i + 10000));
  }
  EXPECT_EQ(verify_txn->Get(live_idx_key).value().value(), idx_val);
  EXPECT_FALSE(verify_txn->Get(dead_idx_key).value().has_value());
  mgr->Abort(verify_txn.get());

  // Verify SQL `DROP TABLE` with a secondary index physically reclaims BOTH
  // `cf_data` and `cf_index` `DeleteRange` tombstones in ONE idle `VACUUM`.
  auto sess = db->CreateSession();
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE drop_me (id INT PRIMARY KEY, k INT)").ok());
  ASSERT_TRUE(sess->Execute("CREATE INDEX idx_drop_me_k ON drop_me(k)").ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO drop_me VALUES (1, 10), (2, 20), (3, 30)")
          .ok());
  ASSERT_TRUE(sess->Execute("DROP TABLE drop_me").ok());
  EXPECT_EQ(db->catalog()->PendingDeferredDropCount(), 1u);

  auto drop_vac = db->RunVacuum();
  ASSERT_TRUE(drop_vac.ok()) << drop_vac.status().message();
  EXPECT_EQ(db->catalog()->PendingDeferredDropCount(), 0u);
  {
    const CfSstStats data_sst =
        InspectCfSstStats(eng, RocksEngineTestAccess::CfData(eng));
    EXPECT_EQ(data_sst.num_entries, static_cast<uint64_t>(kKeyCount));
    EXPECT_EQ(data_sst.num_range_deletions, 0u);

    const CfSstStats idx_sst =
        InspectCfSstStats(eng, RocksEngineTestAccess::CfIndex(eng));
    EXPECT_EQ(idx_sst.num_entries, 1u);
    EXPECT_EQ(idx_sst.num_range_deletions, 0u);
  }
}

TEST(MvccGcTest, RejectsNullEngine) {
  auto res = MvccGc::RunOnce(nullptr, 10);
  EXPECT_FALSE(res.ok());
  EXPECT_EQ(res.status().sql_state(), SqlState::INTERNAL_ERROR);

  auto wm_res = MvccGc::AdvanceWatermark(nullptr, 10);
  EXPECT_FALSE(wm_res.ok());
  EXPECT_EQ(wm_res.status().sql_state(), SqlState::INTERNAL_ERROR);
}

TEST(MvccGcTest, BackgroundGcWorkerReclaimsAndWakesPromptlyOnShutdown) {
  // Part 1: Verify background GC thread runs periodically when gc_interval_ms > 0.
  {
    TempDir tmp("rocksql_mvcc_gc_bg");
    DbConfig cfg;
    cfg.data_dir = tmp.path.string();
    cfg.gc_interval_ms = 10;
    auto db = Database::Open(cfg).value();
    auto* mgr = db->txn_manager();
    auto* eng = db->engine();

    const std::string k = MakeRowKey(1, 5);
    {
      auto t = mgr->Begin();
      ASSERT_TRUE(t->BufferPut(k, MakeRowVal(1), WriteIntent::INSERT).ok());
      ASSERT_TRUE(t->CommitStatement().ok());
      ASSERT_TRUE(mgr->Commit(t.get()).ok());
    }
    {
      auto t = mgr->Begin();
      ASSERT_TRUE(
          t->BufferPut(k, MakeRowVal(2), WriteIntent::UPDATE_OR_DELETE).ok());
      ASSERT_TRUE(t->CommitStatement().ok());
      ASSERT_TRUE(mgr->Commit(t.get()).ok());
    }
    {
      auto t = mgr->Begin();
      ASSERT_TRUE(t->BufferDelete(k).ok());
      ASSERT_TRUE(t->CommitStatement().ok());
      ASSERT_TRUE(mgr->Commit(t.get()).ok());
    }

    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (eng->FullHistoryTsLow() < 4u &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    EXPECT_GE(eng->FullHistoryTsLow(), 4u);
    EXPECT_EQ(eng->manual_full_compactions(), 0u);
    EXPECT_EQ(eng->targeted_range_compactions(), 0u);
    ASSERT_TRUE(db->RunVacuum().ok());
    EXPECT_EQ(eng->manual_full_compactions(), 1u);
    EXPECT_EQ(
        InspectCfSstStats(eng, RocksEngineTestAccess::CfData(eng)).num_entries,
        0u);
    db.reset();
  }

  // Part 2: Verify long gc_interval_ms wakes immediately via condition_variable
  // on ~Database() instead of waiting for the full interval.
  {
    TempDir tmp("rocksql_mvcc_gc_bg_stop");
    DbConfig cfg;
    cfg.data_dir = tmp.path.string();
    cfg.gc_interval_ms = 60000;
    auto db = Database::Open(cfg).value();
    const auto start = std::chrono::steady_clock::now();
    db.reset();
    const auto elapsed = std::chrono::steady_clock::now() - start;
    EXPECT_LT(elapsed, std::chrono::seconds(2));
  }
}

TEST(MvccGcTest, MultiLevelSstZombieResurrectionSafety) {
  // Verifies RocksDB UDT preserves deletion tombstones across partial L0->L1
  // compactions when an older live version sits in an untouched lower-level SST,
  // preventing zombie resurrection until full bottommost compaction drops both.
  TempDir tmp("rocksql_mvcc_gc_zombie_resurrection");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto* mgr = db->txn_manager();
  auto* eng = db->engine();

  const std::string k = MakeRowKey(1, 77);
  const std::string v1 = MakeRowVal(100);
  const std::string v2 = MakeRowVal(200);

  // Step 1: Commit `(k, ts=1, v1)`, flush `cf_data`, and compact it down into a
  // lower-level SST (`>= 2`).
  {
    auto t = mgr->Begin();
    ASSERT_TRUE(t->BufferPut(k, v1, WriteIntent::INSERT).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }

  ASSERT_TRUE(
      RocksEngineTestAccess::Db(eng)
          ->Flush(rocksdb::FlushOptions{}, RocksEngineTestAccess::CfData(eng))
          .ok());
  ASSERT_TRUE(eng->CompactData().ok());

  rocksdb::ColumnFamilyMetaData meta_after_lower;
  RocksEngineTestAccess::Db(eng)->GetColumnFamilyMetaData(
      RocksEngineTestAccess::CfData(eng), &meta_after_lower);
  std::string lower_sst_file;
  int lower_sst_level = -1;
  for (const auto& lvl : meta_after_lower.levels) {
    if (lvl.level >= 2 && !lvl.files.empty()) {
      lower_sst_level = lvl.level;
      lower_sst_file = lvl.files.front().name;
      break;
    }
  }
  ASSERT_GE(lower_sst_level, 2);
  ASSERT_FALSE(lower_sst_file.empty());

  ASSERT_TRUE(RocksEngineTestAccess::Db(eng)
                  ->SetOptions(RocksEngineTestAccess::CfData(eng),
                               {{"disable_auto_compactions", "true"}})
                  .ok());

  // Step 2: Commit `(k, ts=2, v2)` and `(k, ts=3, Delete)` and flush to L0.
  {
    auto t = mgr->Begin();
    ASSERT_TRUE(t->BufferPut(k, v2, WriteIntent::UPDATE_OR_DELETE).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  {
    auto t = mgr->Begin();
    ASSERT_TRUE(t->BufferDelete(k).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  ASSERT_TRUE(
      RocksEngineTestAccess::Db(eng)
          ->Flush(rocksdb::FlushOptions{}, RocksEngineTestAccess::CfData(eng))
          .ok());

  rocksdb::ColumnFamilyMetaData meta_with_l0;
  RocksEngineTestAccess::Db(eng)->GetColumnFamilyMetaData(
      RocksEngineTestAccess::CfData(eng), &meta_with_l0);
  ASSERT_FALSE(meta_with_l0.levels.empty());
  ASSERT_EQ(meta_with_l0.levels[0].files.size(), 1u);
  const std::string l0_file = meta_with_l0.levels[0].files[0].name;
  ASSERT_NE(l0_file, lower_sst_file);

  // Step 3: Advance `full_history_ts_low` and partially compact ONLY L0 -> L1
  // (excluding the lower SST containing `v1`). RocksDB MUST preserve the
  // non-bottommost tombstone so `v1` NEVER resurrects!
  const uint64_t ts_low = mgr->TryAdvanceIdleWatermarkForGc(3u);
  ASSERT_EQ(ts_low, 4u);
  ASSERT_TRUE(eng->AdvanceFullHistoryTsLow(ts_low).ok());
  ASSERT_TRUE(RocksEngineTestAccess::Db(eng)
                  ->CompactFiles(rocksdb::CompactionOptions{},
                                 RocksEngineTestAccess::CfData(eng), {l0_file},
                                 /*output_level=*/1)
                  .ok());

  {
    auto reader = mgr->Begin();
    auto got = reader->Get(k);
    ASSERT_TRUE(got.ok()) << got.status().message();
    EXPECT_FALSE(got.value().has_value());
    mgr->Abort(reader.get());
  }

  // Step 4: Re-enable auto-compactions and run full `RunVacuum()` — both the
  // tombstone and `v1` are physically reclaimed with zero resurrection.
  ASSERT_TRUE(RocksEngineTestAccess::Db(eng)
                  ->SetOptions(RocksEngineTestAccess::CfData(eng),
                               {{"disable_auto_compactions", "false"}})
                  .ok());
  ASSERT_TRUE(db->RunVacuum().ok());
  EXPECT_EQ(
      InspectCfSstStats(eng, RocksEngineTestAccess::CfData(eng)).num_entries,
      0u);

  {
    auto reader = mgr->Begin();
    auto got = reader->Get(k);
    ASSERT_TRUE(got.ok());
    EXPECT_FALSE(got.value().has_value());
    mgr->Abort(reader.get());
  }
}

TEST(
    MvccGcTest,
    BackgroundGcLoopIsZeroIoWhenIdleAndWakesOnWriteSnapshotReleaseOrDropTable) {
  TempDir tmp("rocksql_mvcc_gc_idle_wakeup");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.gc_interval_ms = 10;
  cfg.sync_wal = false;
  auto db = Database::Open(cfg).value();
  auto* eng = db->engine();

  auto wait_until = [](auto&& pred, std::chrono::milliseconds timeout) -> bool {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!pred()) {
      if (std::chrono::steady_clock::now() >= deadline) {
        return false;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return true;
  };

  // Idle empty DB must never advance `full_history_ts_low` or flush SSTs.
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  EXPECT_EQ(eng->FullHistoryTsLow(), 0u);
  EXPECT_EQ(
      InspectCfSstStats(eng, RocksEngineTestAccess::CfData(eng)).file_count,
      0u);

  // DML commits wake background GC to advance `full_history_ts_low` with
  // zero manual full-DB compaction I/O.
  auto sess = db->CreateSession();
  ASSERT_TRUE(sess->Execute("CREATE TABLE t (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO t VALUES (1, 10)").ok());
  ASSERT_TRUE(sess->Execute("UPDATE t SET v = 20 WHERE id = 1").ok());
  const uint64_t ts_after_dml = db->txn_manager()->CurrentTimestamp();

  ASSERT_TRUE(
      wait_until([&]() { return eng->FullHistoryTsLow() > ts_after_dml; },
                 std::chrono::seconds(2)));
  EXPECT_EQ(eng->manual_full_compactions(), 0u);
  EXPECT_EQ(eng->targeted_range_compactions(), 0u);

  auto sel = sess->Execute("SELECT v FROM t");
  ASSERT_TRUE(sel.ok());
  ASSERT_EQ(sel.value()[0].rows.size(), 1u);
  EXPECT_EQ(sel.value()[0].rows[0][0].GetInt4(), 20);

  // Once settled while idle, `FullHistoryTsLow()` and `CurrentTimestamp()`
  // MUST stay constant (proving zero infinite background GC bump loop!).
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  const uint64_t settled_ts_low = eng->FullHistoryTsLow();
  const uint64_t settled_cur_ts = db->txn_manager()->CurrentTimestamp();
  std::this_thread::sleep_for(std::chrono::milliseconds(80));
  EXPECT_EQ(eng->FullHistoryTsLow(), settled_ts_low);
  EXPECT_EQ(db->txn_manager()->CurrentTimestamp(), settled_cur_ts);

  // Pin an OLAP snapshot and execute updates: background GC skips watermark
  // advancement while `safe_gc_ts` remains pinned at `settled_ts_low`.
  auto pinned = db->txn_manager()->Begin();
  ASSERT_TRUE(sess->Execute("UPDATE t SET v = 30 WHERE id = 1").ok());
  ASSERT_TRUE(sess->Execute("UPDATE t SET v = 40 WHERE id = 1").ok());
  const uint64_t ts_after_pinned_updates =
      db->txn_manager()->CurrentTimestamp();

  std::this_thread::sleep_for(std::chrono::milliseconds(80));
  EXPECT_EQ(eng->FullHistoryTsLow(), settled_ts_low);

  // Release the pinned snapshot: background GC wakes and advances the watermark
  // without running full-DB compaction; explicit `RunVacuum()` then collapses
  // all accumulated obsolete versions back down to 1 live SST entry.
  db->txn_manager()->Abort(pinned.get());
  pinned.reset();

  ASSERT_TRUE(wait_until(
      [&]() { return eng->FullHistoryTsLow() > ts_after_pinned_updates; },
      std::chrono::seconds(2)));
  EXPECT_EQ(eng->manual_full_compactions(), 0u);
  EXPECT_EQ(eng->targeted_range_compactions(), 0u);

  ASSERT_TRUE(db->RunVacuum().ok());
  EXPECT_EQ(eng->manual_full_compactions(), 1u);
  EXPECT_EQ(
      InspectCfSstStats(eng, RocksEngineTestAccess::CfData(eng)).num_entries,
      1u);

  // `DROP TABLE t` wakes background GC via `HasReclaimableDeferredDrops`,
  // emits UDT `DeleteRange`, bumps `ddl_delete_gen`, and physically compacts
  // the dropped range via `CompactKeyRanges` (`targeted_range_compactions`)
  // without issuing a full-DB compaction!
  const uint64_t ddl_gen_before = eng->ddl_delete_gen();
  const uint64_t full_before_drop = eng->manual_full_compactions();
  ASSERT_TRUE(sess->Execute("DROP TABLE t").ok());

  ASSERT_TRUE(wait_until(
      [&]() {
        const CfSstStats sst =
            InspectCfSstStats(eng, RocksEngineTestAccess::CfData(eng));
        return eng->ddl_delete_gen() >= ddl_gen_before + 1 &&
               db->catalog()->PendingDeferredDropCount() == 0u &&
               eng->targeted_range_compactions() >= 1u &&
               sst.num_entries == 0u && sst.num_range_deletions == 0u;
      },
      std::chrono::seconds(2)));
  EXPECT_EQ(eng->manual_full_compactions(), full_before_drop);
}

TEST(MvccGcTest,
     CompactKeyRangesRoutesAllThreeColumnFamiliesAndSupportsCancel) {
  TempDir tmp("rocksql_mvcc_gc_targeted_cf_routing");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.gc_interval_ms = 0;
  cfg.sync_wal = false;
  auto db = Database::Open(cfg).value();
  auto* eng = db->engine();

  // Empty range list is a no-op with zero counter increments.
  ASSERT_TRUE(eng->CompactKeyRanges({}).ok());
  EXPECT_EQ(eng->targeted_range_compactions(), 0u);
  EXPECT_EQ(eng->manual_full_compactions(), 0u);

  // Pre-canceled flag aborts immediately with `QUERY_CANCELED`.
  std::atomic<bool> pre_canceled{true};
  const std::string pfx_data = KeyCodec::EncodeTablePrefix(900);
  const std::string pfx_idx = KeyCodec::EncodeIndexPrefix(900, 1);
  const std::string pfx_meta = KeyCodec::EncodeMetaTableKey(900);
  const std::vector<std::pair<std::string, std::string>> ranges = {
      {pfx_data, KeyCodec::PrefixUpperBound(pfx_data)},
      {pfx_idx, KeyCodec::PrefixUpperBound(pfx_idx)},
      {pfx_meta, KeyCodec::PrefixUpperBound(pfx_meta)},
  };
  Status canceled_st = eng->CompactKeyRanges(ranges, &pre_canceled);
  ASSERT_FALSE(canceled_st.ok());
  EXPECT_EQ(canceled_st.sql_state(), SqlState::QUERY_CANCELED);
  EXPECT_EQ(eng->targeted_range_compactions(), 0u);

  // Populate 1 entry + DeleteRange in each of cf_data (0x01), cf_index (0x02),
  // and cf_meta (0x03), advance full_history_ts_low, and verify
  // `CompactKeyRanges` purges entries across all three CFs.
  const std::string k_data = MakeRowKey(900, 1);
  const std::string k_idx = KeyCodec::EncodeNonUniqueIndexKey(
      900, 1, std::vector<Value>{Value::MakeInt4(7)}, std::vector<bool>{false},
      std::vector<Value>{Value::MakeInt4(1)});
  const std::string k_meta = pfx_meta;

  StorageWriteBatch put_batch = eng->NewWriteBatch();
  put_batch.PutUdt(k_data, 1u, MakeRowVal(1));
  put_batch.PutUdt(k_idx, 1u, KeyCodec::EncodeIndexValue(false, {}));
  put_batch.PutUdt(k_meta, 1u, "meta_payload");
  ASSERT_TRUE(eng->WriteBatch(&put_batch, false).ok());

  StorageWriteBatch del_batch = eng->NewWriteBatch();
  for (const auto& [s, e] : ranges) {
    del_batch.DeleteRangeUdt(s, e, 2u);
  }
  ASSERT_TRUE(eng->WriteBatch(&del_batch, false).ok());
  ASSERT_TRUE(eng->AdvanceFullHistoryTsLow(3u).ok());

  ASSERT_TRUE(eng->CompactKeyRanges(ranges).ok());
  EXPECT_EQ(eng->targeted_range_compactions(), 3u);
  EXPECT_EQ(eng->manual_full_compactions(), 0u);

  EXPECT_FALSE(eng->GetAtTimestamp(k_data, 10u, nullptr).value());
  EXPECT_FALSE(eng->GetAtTimestamp(k_idx, 10u, nullptr).value());
  EXPECT_FALSE(eng->GetAtTimestamp(k_meta, 10u, nullptr).value());
  EXPECT_EQ(InspectCfSstStats(eng, RocksEngineTestAccess::CfData(eng))
                .num_range_deletions,
            0u);
  EXPECT_EQ(InspectCfSstStats(eng, RocksEngineTestAccess::CfIndex(eng))
                .num_range_deletions,
            0u);
  EXPECT_EQ(InspectCfSstStats(eng, RocksEngineTestAccess::CfMeta(eng))
                .num_range_deletions,
            0u);
}
