// Unit tests for RockSQL MVCC Garbage Collector (MvccGc) & Background GC / VACUUM:
//   - Pinned snapshot preservation & complete reclamation of obsolete versions/tombstones
//   - Multi-version retention above safe_gc_ts and single live baseline retention
//   - Tombstone reclamation safety (including older tombstones in version history)
//   - safe_gc_ts == 0 edge case (empty DB and snapshot opened before first commit)
//   - Periodic WriteBatch flush across > 1024 deleted versions
//   - Table (0x01) + secondary index (0x02) key grouping independence
//   - Background GC worker execution (gc_interval_ms > 0) & prompt CV wakeup shutdown

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <rocksdb/compaction_filter.h>
#include <rocksdb/slice.h>

#include "common/config.hpp"
#include "common/status.hpp"
#include "server/database.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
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

size_t CountRawVersions(RocksEngine* eng, std::string_view logical_key) {
  size_t count = 0;
  auto it = eng->NewDataIterator();
  for (it->Seek(logical_key); it->Valid(); it->Next()) {
    std::string_view lk;
    uint64_t ts = 0;
    if (!KeyCodec::DecodeMvccKey({it->key().data(), it->key().size()}, &lk,
                                 &ts) ||
        lk != logical_key) {
      break;
    }
    ++count;
  }
  return count;
}

size_t CountAllRawEntries(RocksEngine* eng) {
  size_t count = 0;
  auto it = eng->NewDataIterator();
  for (it->SeekToFirst(); it->Valid(); it->Next()) {
    ++count;
  }
  return count;
}

std::string MakeRowKey(uint32_t table_id, int32_t pk) {
  return KeyCodec::EncodeTableLogicalKey(
      table_id, std::vector<Value>{Value::MakeInt4(pk)});
}

std::string MakeRowVal(int32_t v) {
  return RowCodec::EncodeLiveRow(1, std::vector<Value>{Value::MakeInt4(v)});
}

rocksdb::CompactionFilter::Context MakeCompactionContext(
    bool is_full_compaction, bool is_manual_compaction) {
  rocksdb::CompactionFilter::Context ctx{};
  ctx.is_full_compaction = is_full_compaction;
  ctx.is_manual_compaction = is_manual_compaction;
  ctx.input_start_level =
      rocksdb::CompactionFilter::Context::kUnknownStartLevel;
  ctx.column_family_id = 0;
  ctx.reason = rocksdb::TableFileCreationReason::kCompaction;
  return ctx;
}

rocksdb::CompactionFilter::Decision FilterEntry(
    const rocksdb::CompactionFilter& filter, std::string_view raw_key,
    std::string_view raw_val,
    rocksdb::CompactionFilter::ValueType value_type =
        rocksdb::CompactionFilter::ValueType::kValue) {
  std::string new_value;
  std::string skip_until;
  return filter.FilterV2(
      /*level=*/0, rocksdb::Slice(raw_key.data(), raw_key.size()), value_type,
      rocksdb::Slice(raw_val.data(), raw_val.size()), &new_value, &skip_until);
}

}  // namespace

TEST(MvccGcTest, PreservesPinnedSnapshotAndReclaimsObsoleteVersionsAndTombstones) {
  TempDir tmp("rocksql_mvcc_gc_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  EXPECT_EQ(cfg.gc_interval_ms, 30000u);
  cfg.gc_interval_ms = 0;  // deterministic manual GC
  auto db = Database::Open(cfg).value();
  auto* mgr = db->txn_manager();
  auto* eng = db->engine();

  auto k = KeyCodec::EncodeTableLogicalKey(1, std::vector<Value>{Value::MakeInt4(1)});
  auto v1 = RowCodec::EncodeLiveRow(1, std::vector<Value>{Value::MakeInt4(10)});
  auto v2 = RowCodec::EncodeLiveRow(1, std::vector<Value>{Value::MakeInt4(20)});

  // Commit v1, pin an old snapshot, commit v2, then delete (tombstone)
  {
    auto t = mgr->Begin();
    t->BufferPut(k, v1, WriteIntent::INSERT);
    t->CommitStatement();
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  auto pinned = mgr->Begin();
  {
    auto t = mgr->Begin();
    t->BufferPut(k, v2, WriteIntent::UPDATE_OR_DELETE);
    t->CommitStatement();
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  {
    auto t = mgr->Begin();
    t->BufferDelete(k);
    t->CommitStatement();
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  EXPECT_EQ(CountRawVersions(eng, k), 3u);

  // GC while `pinned` is active: safe_gc_ts == pinned->read_ts(), so v1, v2,
  // and tombstone must all survive
  auto s1 = db->RunVacuum();
  ASSERT_TRUE(s1.ok());
  EXPECT_EQ(s1.value().versions_deleted, 0u);
  EXPECT_EQ(s1.value().tombstones_deleted, 0u);
  EXPECT_EQ(s1.value().safe_gc_ts, pinned->read_ts());
  EXPECT_EQ(pinned->Get(k).value().value(), v1);
  mgr->Abort(pinned.get());

  // Once `pinned` finishes, GC sees newest <= safe_gc_ts is Tombstone ->
  // reclaims all 3 versions!
  auto s2 = db->RunVacuum();
  ASSERT_TRUE(s2.ok());
  EXPECT_EQ(s2.value().keys_scanned, 1u);
  EXPECT_EQ(s2.value().versions_deleted, 3u);
  EXPECT_EQ(s2.value().tombstones_deleted, 1u);
  EXPECT_EQ(CountRawVersions(eng, k), 0u);

  db.reset();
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
    t->BufferPut(k, v1, WriteIntent::INSERT);
    t->CommitStatement();
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  {
    auto t = mgr->Begin();
    t->BufferPut(k, v2, WriteIntent::UPDATE_OR_DELETE);
    t->CommitStatement();
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }

  // Pin snapshot at read_ts == 2 so v2 is the visible baseline and v1 is dead.
  auto pinned = mgr->Begin();
  ASSERT_EQ(pinned->read_ts(), 2u);

  {
    auto t = mgr->Begin();
    t->BufferPut(k, v3, WriteIntent::UPDATE_OR_DELETE);
    t->CommitStatement();
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  {
    auto t = mgr->Begin();
    t->BufferPut(k, v4, WriteIntent::UPDATE_OR_DELETE);
    t->CommitStatement();
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  EXPECT_EQ(CountRawVersions(eng, k), 4u);

  // First VACUUM: retains v4 (>2), v3 (>2), and v2 (live baseline at <=2);
  // reclaims only v1 (ts=1).
  auto s1 = db->RunVacuum();
  ASSERT_TRUE(s1.ok());
  EXPECT_EQ(s1.value().keys_scanned, 1u);
  EXPECT_EQ(s1.value().versions_deleted, 1u);
  EXPECT_EQ(s1.value().tombstones_deleted, 0u);
  EXPECT_EQ(s1.value().safe_gc_ts, 2u);
  EXPECT_EQ(CountRawVersions(eng, k), 3u);
  EXPECT_EQ(pinned->Get(k).value().value(), v2);

  mgr->Abort(pinned.get());

  // Second VACUUM with no active snapshots: retains v4 and deletes v3, v2.
  auto s2 = db->RunVacuum();
  ASSERT_TRUE(s2.ok());
  EXPECT_EQ(s2.value().keys_scanned, 1u);
  EXPECT_EQ(s2.value().versions_deleted, 2u);
  EXPECT_EQ(s2.value().tombstones_deleted, 0u);
  EXPECT_EQ(s2.value().safe_gc_ts, 4u);
  EXPECT_EQ(CountRawVersions(eng, k), 1u);

  auto reader = mgr->Begin();
  EXPECT_EQ(reader->Get(k).value().value(), v4);
  mgr->Abort(reader.get());
}

TEST(MvccGcTest, CountsAndReclaimsMultipleTombstonesInVersionHistory) {
  TempDir tmp("rocksql_mvcc_gc_multi_tombstone");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto* mgr = db->txn_manager();
  auto* eng = db->engine();

  const std::string k = MakeRowKey(2, 42);
  const std::string v1 = MakeRowVal(10);
  const std::string v2 = MakeRowVal(20);
  const std::string v3 = MakeRowVal(30);

  // ts=1: v1, ts=2: tombstone, ts=3: v2, ts=4: tombstone, ts=5: v3
  {
    auto t = mgr->Begin();
    t->BufferPut(k, v1, WriteIntent::INSERT);
    t->CommitStatement();
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  {
    auto t = mgr->Begin();
    t->BufferDelete(k);
    t->CommitStatement();
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  {
    auto t = mgr->Begin();
    t->BufferPut(k, v2, WriteIntent::INSERT);
    t->CommitStatement();
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  {
    auto t = mgr->Begin();
    t->BufferDelete(k);
    t->CommitStatement();
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  {
    auto t = mgr->Begin();
    t->BufferPut(k, v3, WriteIntent::INSERT);
    t->CommitStatement();
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }

  // Sweep at safe_gc_ts = 2: keeps v3 (5), tombstone (4), v2 (3);
  // deletes tombstone (2) and v1 (1).
  auto s1 = MvccGc::RunOnce(eng, 2, false);
  ASSERT_TRUE(s1.ok());
  EXPECT_EQ(s1.value().versions_deleted, 2u);
  EXPECT_EQ(s1.value().tombstones_deleted, 1u);
  EXPECT_EQ(CountRawVersions(eng, k), 3u);

  // Sweep at safe_gc_ts = 5: keeps v3 (5), deletes tombstone (4) and v2 (3).
  auto s2 = MvccGc::RunOnce(eng, 5, false);
  ASSERT_TRUE(s2.ok());
  EXPECT_EQ(s2.value().versions_deleted, 2u);
  EXPECT_EQ(s2.value().tombstones_deleted, 1u);
  EXPECT_EQ(CountRawVersions(eng, k), 1u);

  // Now delete v3 (ts=6) and sweep all remaining versions including a
  // multi-tombstone tail on another key.
  const std::string k2 = MakeRowKey(2, 99);
  {
    auto t = mgr->Begin();
    t->BufferDelete(k);
    t->BufferPut(k2, v1, WriteIntent::INSERT);
    t->CommitStatement();
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  {
    auto t = mgr->Begin();
    t->BufferDelete(k2);
    t->CommitStatement();
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  // Manually inject an older tombstone at ts=1 for k2 to verify tombstones_deleted
  // counts older tombstones below another tombstone too.
  {
    rocksdb::WriteBatch extra;
    extra.Put(eng->cf_data(), KeyCodec::EncodeMvccKey(k2, 1),
              RowCodec::EncodeTombstone());
    ASSERT_TRUE(eng->WriteBatch(&extra, false).ok());
  }

  auto s3 = db->RunVacuum();
  ASSERT_TRUE(s3.ok());
  // k: ts=6 (tombstone) + ts=5 (v3) -> 2 deleted, 1 tombstone
  // k2: ts=7 (tombstone) + ts=6 (v1) + ts=1 (tombstone) -> 3 deleted, 2 tombstones
  EXPECT_EQ(s3.value().keys_scanned, 2u);
  EXPECT_EQ(s3.value().versions_deleted, 5u);
  EXPECT_EQ(s3.value().tombstones_deleted, 3u);
  EXPECT_EQ(CountAllRawEntries(eng), 0u);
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
  EXPECT_EQ(empty_stats.value().keys_scanned, 0u);
  EXPECT_EQ(empty_stats.value().versions_deleted, 0u);
  EXPECT_EQ(empty_stats.value().tombstones_deleted, 0u);
  EXPECT_EQ(empty_stats.value().safe_gc_ts, 0u);

  // Pin a reader BEFORE any commit (read_ts == 0)
  auto pre_commit_reader = mgr->Begin();
  ASSERT_EQ(pre_commit_reader->read_ts(), 0u);

  const std::string k = MakeRowKey(1, 1);
  {
    auto t = mgr->Begin();
    t->BufferPut(k, MakeRowVal(100), WriteIntent::INSERT);
    t->CommitStatement();
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  {
    auto t = mgr->Begin();
    t->BufferDelete(k);
    t->CommitStatement();
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }

  auto s1 = db->RunVacuum();
  ASSERT_TRUE(s1.ok());
  EXPECT_EQ(s1.value().safe_gc_ts, 0u);
  EXPECT_EQ(s1.value().keys_scanned, 1u);
  EXPECT_EQ(s1.value().versions_deleted, 0u);
  EXPECT_EQ(s1.value().tombstones_deleted, 0u);
  EXPECT_EQ(CountRawVersions(eng, k), 2u);
  EXPECT_FALSE(pre_commit_reader->Get(k).value().has_value());

  mgr->Abort(pre_commit_reader.get());
}

TEST(MvccGcTest, BatchesDeletesBeyond1024AndResetsStateAcrossTableAndIndexKeys) {
  TempDir tmp("rocksql_mvcc_gc_batch");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto* mgr = db->txn_manager();
  auto* eng = db->engine();

  constexpr int kKeyCount = 1200;
  {
    auto t1 = mgr->Begin();
    for (int i = 0; i < kKeyCount; ++i) {
      t1->BufferPut(MakeRowKey(1, i), MakeRowVal(i), WriteIntent::INSERT);
    }
    t1->CommitStatement();
    ASSERT_TRUE(mgr->Commit(t1.get()).ok());
  }
  {
    auto t2 = mgr->Begin();
    for (int i = 0; i < kKeyCount; ++i) {
      t2->BufferPut(MakeRowKey(1, i), MakeRowVal(i + 10000),
                    WriteIntent::UPDATE_OR_DELETE);
    }
    t2->CommitStatement();
    ASSERT_TRUE(mgr->Commit(t2.get()).ok());
  }

  // Also write a secondary index key (prefix 0x02) that gets updated and deleted
  // to verify index entries (tag 0x01) and tombstones (tag 0x00) share GC safely.
  const std::string live_idx_key = KeyCodec::EncodeNonUniqueIndexKey(
      1, 10, std::vector<Value>{Value::MakeInt4(5)}, std::vector<bool>{false},
      std::vector<Value>{Value::MakeInt4(1)});
  const std::string dead_idx_key = KeyCodec::EncodeNonUniqueIndexKey(
      1, 10, std::vector<Value>{Value::MakeInt4(6)}, std::vector<bool>{false},
      std::vector<Value>{Value::MakeInt4(2)});
  const std::string idx_val = KeyCodec::EncodeIndexValue(false, {});

  {
    auto t3 = mgr->Begin();
    t3->BufferPut(live_idx_key, idx_val, WriteIntent::INSERT);
    t3->BufferPut(dead_idx_key, idx_val, WriteIntent::INSERT);
    t3->CommitStatement();
    ASSERT_TRUE(mgr->Commit(t3.get()).ok());
  }
  {
    auto t4 = mgr->Begin();
    t4->BufferDelete(dead_idx_key);
    t4->CommitStatement();
    ASSERT_TRUE(mgr->Commit(t4.get()).ok());
  }

  auto stats = db->RunVacuum();
  ASSERT_TRUE(stats.ok());
  EXPECT_EQ(stats.value().keys_scanned, static_cast<uint64_t>(kKeyCount + 2));
  // 1200 old table versions + 2 versions of dead_idx_key
  EXPECT_EQ(stats.value().versions_deleted,
            static_cast<uint64_t>(kKeyCount + 2));
  EXPECT_EQ(stats.value().tombstones_deleted, 1u);
  EXPECT_EQ(CountAllRawEntries(eng), static_cast<size_t>(kKeyCount + 1));

  auto verify_txn = mgr->Begin();
  for (int i = 0; i < kKeyCount; ++i) {
    auto got = verify_txn->Get(MakeRowKey(1, i));
    ASSERT_TRUE(got.ok());
    ASSERT_TRUE(got.value().has_value());
    EXPECT_EQ(got.value().value(), MakeRowVal(i + 10000));
  }
  EXPECT_EQ(verify_txn->Get(live_idx_key).value().value(), idx_val);
  EXPECT_FALSE(verify_txn->Get(dead_idx_key).value().has_value());
  mgr->Abort(verify_txn.get());
}

TEST(MvccGcTest, RejectsNullEngine) {
  auto res = MvccGc::RunOnce(nullptr, 10, false);
  EXPECT_FALSE(res.ok());
  EXPECT_EQ(res.status().sql_state(), SqlState::INTERNAL_ERROR);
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
      t->BufferPut(k, MakeRowVal(1), WriteIntent::INSERT);
      t->CommitStatement();
      ASSERT_TRUE(mgr->Commit(t.get()).ok());
    }
    {
      auto t = mgr->Begin();
      t->BufferPut(k, MakeRowVal(2), WriteIntent::UPDATE_OR_DELETE);
      t->CommitStatement();
      ASSERT_TRUE(mgr->Commit(t.get()).ok());
    }
    {
      auto t = mgr->Begin();
      t->BufferDelete(k);
      t->CommitStatement();
      ASSERT_TRUE(mgr->Commit(t.get()).ok());
    }

    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (CountRawVersions(eng, k) > 0 &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    EXPECT_EQ(CountRawVersions(eng, k), 0u);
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

TEST(MvccGcTest,
     CompactionFilterPartialCompactionPreservesTopTombstoneToPreventZombieResurrection) {
  using Decision = rocksdb::CompactionFilter::Decision;

  auto state = std::make_shared<GcState>();
  state->live_safe_gc_ts.store(20, std::memory_order_release);
  auto factory = CreateMvccCompactionFilterFactory(state);

  const std::string k1 = MakeRowKey(1, 1);
  const std::string k2 = MakeRowKey(1, 2);
  const std::string live = MakeRowVal(100);
  const std::string tomb = RowCodec::EncodeTombstone();

  {
    auto filter = factory->CreateCompactionFilter(
        MakeCompactionContext(/*is_full_compaction=*/false,
                              /*is_manual_compaction=*/false));
    ASSERT_NE(filter, nullptr);

    // k1:
    //   ts=25 (> safe_ts=20)   -> kKeep (visible to future/newer snapshots)
    //   ts=15 (top tombstone)   -> kKeep CRITICAL: partial compaction may sit
    //                              above an older live SST!
    //   ts=10 (older tombstone) -> kRemove (shadowed by ts=15 tombstone)
    //   ts=5  (older live)      -> kRemove (shadowed by ts=15 tombstone)
    EXPECT_EQ(FilterEntry(*filter, KeyCodec::EncodeMvccKey(k1, 25), live),
              Decision::kKeep);
    EXPECT_EQ(FilterEntry(*filter, KeyCodec::EncodeMvccKey(k1, 15), tomb),
              Decision::kKeep);
    EXPECT_EQ(FilterEntry(*filter, KeyCodec::EncodeMvccKey(k1, 10), tomb),
              Decision::kRemove);
    EXPECT_EQ(FilterEntry(*filter, KeyCodec::EncodeMvccKey(k1, 5), live),
              Decision::kRemove);

    // k2:
    //   ts=12 (live baseline)   -> kKeep
    //   ts=8  (older live)      -> kRemove
    //   ts=3  (older tombstone) -> kRemove
    EXPECT_EQ(FilterEntry(*filter, KeyCodec::EncodeMvccKey(k2, 12), live),
              Decision::kKeep);
    EXPECT_EQ(FilterEntry(*filter, KeyCodec::EncodeMvccKey(k2, 8), live),
              Decision::kRemove);
    EXPECT_EQ(FilterEntry(*filter, KeyCodec::EncodeMvccKey(k2, 3), tomb),
              Decision::kRemove);
  }

  // Filter destructor flushes job-local counters into GcState.
  EXPECT_EQ(state->total_compactions.load(std::memory_order_acquire), 1u);
  EXPECT_EQ(state->total_keys_scanned.load(std::memory_order_acquire), 2u);
  EXPECT_EQ(state->total_versions_deleted.load(std::memory_order_acquire), 4u);
  EXPECT_EQ(state->total_tombstones_deleted.load(std::memory_order_acquire), 2u);

  // Background compaction must not increment manual-compaction counters.
  EXPECT_EQ(state->manual_keys_scanned.load(std::memory_order_acquire), 0u);
  EXPECT_EQ(state->manual_versions_deleted.load(std::memory_order_acquire), 0u);
  EXPECT_EQ(state->manual_tombstones_deleted.load(std::memory_order_acquire), 0u);
}

TEST(MvccGcTest,
     CompactionFilterFullCompactionReclaimsTopTombstoneAndOlderHistory) {
  using Decision = rocksdb::CompactionFilter::Decision;

  auto state = std::make_shared<GcState>();
  state->live_safe_gc_ts.store(20, std::memory_order_release);
  auto factory = CreateMvccCompactionFilterFactory(state);

  const std::string k1 = MakeRowKey(1, 1);
  const std::string live = MakeRowVal(200);
  const std::string tomb = RowCodec::EncodeTombstone();

  {
    auto filter = factory->CreateCompactionFilter(
        MakeCompactionContext(/*is_full_compaction=*/true,
                              /*is_manual_compaction=*/true));
    ASSERT_NE(filter, nullptr);

    // Because `is_full_compaction == true`, every SST in `cf_data` is part of
    // this job, so the top tombstone at ts=15 can be safely dropped too.
    EXPECT_EQ(FilterEntry(*filter, KeyCodec::EncodeMvccKey(k1, 25), live),
              Decision::kKeep);
    EXPECT_EQ(FilterEntry(*filter, KeyCodec::EncodeMvccKey(k1, 15), tomb),
              Decision::kRemove);
    EXPECT_EQ(FilterEntry(*filter, KeyCodec::EncodeMvccKey(k1, 5), live),
              Decision::kRemove);
  }

  EXPECT_EQ(state->total_compactions.load(std::memory_order_acquire), 1u);
  EXPECT_EQ(state->total_keys_scanned.load(std::memory_order_acquire), 1u);
  EXPECT_EQ(state->total_versions_deleted.load(std::memory_order_acquire), 2u);
  EXPECT_EQ(state->total_tombstones_deleted.load(std::memory_order_acquire), 1u);

  EXPECT_EQ(state->manual_keys_scanned.load(std::memory_order_acquire), 1u);
  EXPECT_EQ(state->manual_versions_deleted.load(std::memory_order_acquire), 2u);
  EXPECT_EQ(state->manual_tombstones_deleted.load(std::memory_order_acquire), 1u);
}

TEST(MvccGcTest, CompactionFilterOverrideAppliesOnlyToManualCompactions) {
  using Decision = rocksdb::CompactionFilter::Decision;

  auto state = std::make_shared<GcState>();
  state->live_safe_gc_ts.store(5, std::memory_order_release);

  // Without an override, both background and manual jobs see live_safe_gc_ts.
  EXPECT_EQ(state->EffectiveSafeGcTs(/*is_manual_compaction=*/false), 5u);
  EXPECT_EQ(state->EffectiveSafeGcTs(/*is_manual_compaction=*/true), 5u);

  state->override_safe_gc_ts.store(20, std::memory_order_release);
  EXPECT_EQ(state->EffectiveSafeGcTs(/*is_manual_compaction=*/false), 5u);
  EXPECT_EQ(state->EffectiveSafeGcTs(/*is_manual_compaction=*/true), 20u);

  auto factory = CreateMvccCompactionFilterFactory(state);
  const std::string k = MakeRowKey(1, 9);
  const std::string tomb = RowCodec::EncodeTombstone();

  // Background compaction (even full) must ignore `override_safe_gc_ts == 20`
  // and honor `live_safe_gc_ts == 5`, so ts=10 > 5 MUST be kept.
  {
    auto bg_filter = factory->CreateCompactionFilter(
        MakeCompactionContext(/*is_full_compaction=*/true,
                              /*is_manual_compaction=*/false));
    ASSERT_NE(bg_filter, nullptr);
    EXPECT_EQ(FilterEntry(*bg_filter, KeyCodec::EncodeMvccKey(k, 10), tomb),
              Decision::kKeep);
  }

  // Manual full compaction applies `override_safe_gc_ts == 20`, so ts=10 <= 20
  // is reclaimed.
  {
    auto manual_filter = factory->CreateCompactionFilter(
        MakeCompactionContext(/*is_full_compaction=*/true,
                              /*is_manual_compaction=*/true));
    ASSERT_NE(manual_filter, nullptr);
    EXPECT_EQ(FilterEntry(*manual_filter, KeyCodec::EncodeMvccKey(k, 10), tomb),
              Decision::kRemove);
  }

  EXPECT_EQ(state->total_compactions.load(std::memory_order_acquire), 2u);
  EXPECT_EQ(state->total_versions_deleted.load(std::memory_order_acquire), 1u);
  EXPECT_EQ(state->manual_versions_deleted.load(std::memory_order_acquire), 1u);
}

TEST(MvccGcTest, CompactionFilterHandlesMalformedKeysAndNonValueTypesSafely) {
  using Decision = rocksdb::CompactionFilter::Decision;
  using ValueType = rocksdb::CompactionFilter::ValueType;

  auto state = std::make_shared<GcState>();
  state->live_safe_gc_ts.store(20, std::memory_order_release);
  auto factory = CreateMvccCompactionFilterFactory(state);

  EXPECT_FALSE(factory->ShouldFilterTableFileCreation(
      rocksdb::TableFileCreationReason::kFlush));
  EXPECT_FALSE(factory->ShouldFilterTableFileCreation(
      rocksdb::TableFileCreationReason::kRecovery));
  EXPECT_FALSE(factory->ShouldFilterTableFileCreation(
      rocksdb::TableFileCreationReason::kMisc));
  EXPECT_TRUE(factory->ShouldFilterTableFileCreation(
      rocksdb::TableFileCreationReason::kCompaction));

  const std::string k1 = MakeRowKey(1, 1);
  const std::string live = MakeRowVal(42);

  {
    auto filter = factory->CreateCompactionFilter(
        MakeCompactionContext(/*is_full_compaction=*/true,
                              /*is_manual_compaction=*/false));
    ASSERT_NE(filter, nullptr);

    // Non-kValue entries (e.g., MergeOperand) are preserved unconditionally.
    EXPECT_EQ(FilterEntry(*filter, KeyCodec::EncodeMvccKey(k1, 15), live,
                          ValueType::kMergeOperand),
              Decision::kKeep);

    // Malformed keys shorter than the 8-byte ~commit_ts suffix must neither
    // throw nor corrupt tracking state for subsequent valid keys.
    EXPECT_EQ(FilterEntry(*filter, "bad!", live), Decision::kKeep);
    EXPECT_EQ(FilterEntry(*filter, "", ""), Decision::kKeep);

    // Subsequent valid logical key starts cleanly: ts=10 kept as baseline,
    // ts=5 dropped as shadowed.
    EXPECT_EQ(FilterEntry(*filter, KeyCodec::EncodeMvccKey(k1, 10), live),
              Decision::kKeep);
    EXPECT_EQ(FilterEntry(*filter, KeyCodec::EncodeMvccKey(k1, 5), live),
              Decision::kRemove);

    // If a malformed key follows a live baseline, tracking state resets so
    // an entry arriving afterward is conservatively kept rather than treated as
    // shadowed.
    EXPECT_EQ(FilterEntry(*filter, "short", live), Decision::kKeep);
    EXPECT_EQ(FilterEntry(*filter, KeyCodec::EncodeMvccKey(k1, 3), live),
              Decision::kKeep);
  }

  EXPECT_EQ(state->total_compactions.load(std::memory_order_acquire), 1u);
  EXPECT_EQ(state->total_keys_scanned.load(std::memory_order_acquire), 2u);
  EXPECT_EQ(state->total_versions_deleted.load(std::memory_order_acquire), 1u);
  EXPECT_EQ(state->total_tombstones_deleted.load(std::memory_order_acquire), 0u);
}
