// Unit tests for RockSQL LSM-Native MVCC Garbage Collector (MvccGc,
// MvccCompactionFilterFactory) & Background GC / VACUUM:
//   - Direct CompactionFilter unit tests (partial vs full zombie-resurrection
//     guard, manual-only override scoping, malformed key & non-value safety)
//   - Pinned snapshot preservation & complete reclamation of obsolete versions/tombstones
//   - Multi-version retention above safe_gc_ts and single live baseline retention
//   - Tombstone reclamation safety (including older tombstones in version history)
//   - safe_gc_ts == 0 edge case (empty DB and snapshot opened before first commit)
//   - Bulk >1024-key compaction & table (0x01) + secondary index (0x02) grouping
//   - Automatic live_safe_gc_ts publishing & natural RocksDB compaction GC
//   - Multi-level SST partial/full zombie-resurrection safety
//   - Idle-zero-I/O background GC worker (write / snapshot / DROP TABLE wakeups)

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
#include <rocksdb/db.h>
#include <rocksdb/metadata.h>
#include <rocksdb/options.h>
#include <rocksdb/slice.h>

#include "common/config.hpp"
#include "common/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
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
    ASSERT_TRUE(t->BufferPut(k, v1, WriteIntent::INSERT).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  auto pinned = mgr->Begin();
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

  // Pin snapshot at read_ts == 2 so v2 is the visible baseline and v1 is dead.
  auto pinned = mgr->Begin();
  ASSERT_EQ(pinned->read_ts(), 2u);

  {
    auto t = mgr->Begin();
    ASSERT_TRUE(t->BufferPut(k, v3, WriteIntent::UPDATE_OR_DELETE).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  {
    auto t = mgr->Begin();
    ASSERT_TRUE(t->BufferPut(k, v4, WriteIntent::UPDATE_OR_DELETE).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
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
    ASSERT_TRUE(t->BufferPut(k, v1, WriteIntent::INSERT).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  {
    auto t = mgr->Begin();
    ASSERT_TRUE(t->BufferDelete(k).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  {
    auto t = mgr->Begin();
    ASSERT_TRUE(t->BufferPut(k, v2, WriteIntent::INSERT).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  {
    auto t = mgr->Begin();
    ASSERT_TRUE(t->BufferDelete(k).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  {
    auto t = mgr->Begin();
    ASSERT_TRUE(t->BufferPut(k, v3, WriteIntent::INSERT).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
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
    ASSERT_TRUE(t->BufferDelete(k).ok());
    ASSERT_TRUE(t->BufferPut(k2, v1, WriteIntent::INSERT).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  {
    auto t = mgr->Begin();
    ASSERT_TRUE(t->BufferDelete(k2).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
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
      ASSERT_TRUE(
          t1->BufferPut(MakeRowKey(1, i), MakeRowVal(i), WriteIntent::INSERT)
              .ok());
    }
    ASSERT_TRUE(t1->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t1.get()).ok());
  }
  {
    auto t2 = mgr->Begin();
    for (int i = 0; i < kKeyCount; ++i) {
      ASSERT_TRUE(t2->BufferPut(MakeRowKey(1, i), MakeRowVal(i + 10000),
                                WriteIntent::UPDATE_OR_DELETE)
                      .ok());
    }
    ASSERT_TRUE(t2->CommitStatement().ok());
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
    ASSERT_TRUE(
        t3->BufferPut(live_idx_key, idx_val, WriteIntent::INSERT).ok());
    ASSERT_TRUE(
        t3->BufferPut(dead_idx_key, idx_val, WriteIntent::INSERT).ok());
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

  // Even an explicit override of `0` (strictly stricter than `live_safe_gc_ts`)
  // applies ONLY to manual compactions (`0 != kNoOverride`), while background
  // compactions ignore it and continue honoring `live_safe_gc_ts`.
  state->live_safe_gc_ts.store(20, std::memory_order_release);
  state->override_safe_gc_ts.store(0, std::memory_order_release);
  EXPECT_EQ(state->EffectiveSafeGcTs(/*is_manual_compaction=*/false), 20u);
  EXPECT_EQ(state->EffectiveSafeGcTs(/*is_manual_compaction=*/true), 0u);

  {
    auto manual_zero_override = factory->CreateCompactionFilter(
        MakeCompactionContext(/*is_full_compaction=*/true,
                              /*is_manual_compaction=*/true));
    ASSERT_NE(manual_zero_override, nullptr);
    EXPECT_EQ(FilterEntry(*manual_zero_override,
                          KeyCodec::EncodeMvccKey(k, 10), tomb),
              Decision::kKeep);
  }

  {
    auto bg_live_filter = factory->CreateCompactionFilter(
        MakeCompactionContext(/*is_full_compaction=*/true,
                              /*is_manual_compaction=*/false));
    ASSERT_NE(bg_live_filter, nullptr);
    EXPECT_EQ(
        FilterEntry(*bg_live_filter, KeyCodec::EncodeMvccKey(k, 10), tomb),
        Decision::kRemove);
  }

  EXPECT_EQ(state->total_compactions.load(std::memory_order_acquire), 4u);
  EXPECT_EQ(state->total_versions_deleted.load(std::memory_order_acquire), 2u);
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
  const std::string tomb = RowCodec::EncodeTombstone();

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

  // A factory constructed with a null `GcState` safely defaults `safe_gc_ts`
  // to 0 (keeping all committed versions `commit_ts >= 1`) and skips counter
  // updates on filter destruction without dereferencing null.
  auto null_state_factory = CreateMvccCompactionFilterFactory(nullptr);
  ASSERT_NE(null_state_factory, nullptr);
  {
    auto keep_all_filter = null_state_factory->CreateCompactionFilter(
        MakeCompactionContext(/*is_full_compaction=*/true,
                              /*is_manual_compaction=*/true));
    ASSERT_NE(keep_all_filter, nullptr);
    EXPECT_EQ(
        FilterEntry(*keep_all_filter, KeyCodec::EncodeMvccKey(k1, 10), live),
        Decision::kKeep);
    EXPECT_EQ(
        FilterEntry(*keep_all_filter, KeyCodec::EncodeMvccKey(k1, 5), live),
        Decision::kKeep);
    EXPECT_EQ(
        FilterEntry(*keep_all_filter, KeyCodec::EncodeMvccKey(k1, 1), tomb),
        Decision::kKeep);
  }
}

TEST(MvccGcTest, LiveWatermarkUpdatesAutomaticallyAndDrivesNaturalCompaction) {
  TempDir tmp("rocksql_mvcc_gc_live_watermark");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto* mgr = db->txn_manager();
  auto* eng = db->engine();
  const std::shared_ptr<GcState> gc_state = eng->gc_state();
  ASSERT_NE(gc_state, nullptr);

  // On a fresh database, `live_safe_gc_ts` starts at 0 (preserving all
  // committed versions) and no manual override is active.
  EXPECT_EQ(gc_state->live_safe_gc_ts.load(std::memory_order_acquire), 0u);
  EXPECT_EQ(gc_state->override_safe_gc_ts.load(std::memory_order_acquire),
            GcState::kNoOverride);

  const std::string k = MakeRowKey(1, 1);
  const std::string k2 = MakeRowKey(1, 2);
  const std::string v1 = MakeRowVal(10);
  const std::string v2 = MakeRowVal(20);
  const std::string v3 = MakeRowVal(30);

  // Phase 1: Committing with no active readers advances `live_safe_gc_ts`
  // immediately to `commit_ts == 1`.
  {
    auto t = mgr->Begin();
    ASSERT_TRUE(t->BufferPut(k, v1, WriteIntent::INSERT).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }
  EXPECT_EQ(gc_state->live_safe_gc_ts.load(std::memory_order_acquire), 1u);

  // Phase 2: Pinning a REPEATABLE_READ snapshot at `read_ts == 1` keeps
  // `live_safe_gc_ts` pinned at `1` across subsequent commits (`ts=2`, `ts=3`),
  // protecting `v1` for the active reader until it finishes.
  {
    auto pinned = mgr->Begin(IsolationLevel::REPEATABLE_READ);
    ASSERT_EQ(pinned->read_ts(), 1u);

    {
      auto t = mgr->Begin();
      ASSERT_TRUE(t->BufferPut(k, v2, WriteIntent::UPDATE_OR_DELETE).ok());
      ASSERT_TRUE(t->CommitStatement().ok());
      ASSERT_TRUE(mgr->Commit(t.get()).ok());
    }
    EXPECT_EQ(gc_state->live_safe_gc_ts.load(std::memory_order_acquire), 1u);

    {
      auto t = mgr->Begin();
      ASSERT_TRUE(t->BufferPut(k, v3, WriteIntent::UPDATE_OR_DELETE).ok());
      ASSERT_TRUE(t->CommitStatement().ok());
      ASSERT_TRUE(mgr->Commit(t.get()).ok());
    }
    EXPECT_EQ(gc_state->live_safe_gc_ts.load(std::memory_order_acquire), 1u);

    // Phase 3: Letting `pinned` go out of scope triggers `~Transaction()` RAII
    // unregistration, advancing `live_safe_gc_ts` atomically to `3`.
  }
  EXPECT_EQ(gc_state->live_safe_gc_ts.load(std::memory_order_acquire), 3u);

  // Phase 4: Verify READ_COMMITTED `BeginStatement()` advances `live_safe_gc_ts`
  // once the sole active reader moves to a newer statement snapshot.
  {
    auto rc = mgr->Begin(IsolationLevel::READ_COMMITTED);
    ASSERT_EQ(rc->read_ts(), 3u);

    {
      auto t = mgr->Begin();
      ASSERT_TRUE(
          t->BufferPut(k2, MakeRowVal(100), WriteIntent::INSERT).ok());
      ASSERT_TRUE(t->CommitStatement().ok());
      ASSERT_TRUE(mgr->Commit(t.get()).ok());
    }
    EXPECT_EQ(gc_state->live_safe_gc_ts.load(std::memory_order_acquire), 3u);

    mgr->BeginStatement(rc.get());
    EXPECT_EQ(rc->read_ts(), 4u);
    EXPECT_EQ(gc_state->live_safe_gc_ts.load(std::memory_order_acquire), 4u);
    ASSERT_TRUE(mgr->Commit(rc.get()).ok());
  }

  // Phase 5: Verify `SetTransactionCharacteristics()` advances `live_safe_gc_ts`
  // only when isolation level is specified (refreshing `read_ts_`), not when
  // changing `AccessMode` alone.
  {
    auto txn =
        mgr->Begin(IsolationLevel::REPEATABLE_READ, AccessMode::READ_WRITE);
    ASSERT_EQ(txn->read_ts(), 4u);

    {
      auto t = mgr->Begin();
      ASSERT_TRUE(
          t->BufferPut(k2, MakeRowVal(200), WriteIntent::UPDATE_OR_DELETE)
              .ok());
      ASSERT_TRUE(t->CommitStatement().ok());
      ASSERT_TRUE(mgr->Commit(t.get()).ok());
    }
    EXPECT_EQ(gc_state->live_safe_gc_ts.load(std::memory_order_acquire), 4u);

    ASSERT_TRUE(mgr->SetTransactionCharacteristics(txn.get(), std::nullopt,
                                                   AccessMode::READ_ONLY)
                    .ok());
    EXPECT_EQ(gc_state->live_safe_gc_ts.load(std::memory_order_acquire), 4u);

    ASSERT_TRUE(mgr->SetTransactionCharacteristics(
                       txn.get(), IsolationLevel::READ_COMMITTED, std::nullopt)
                    .ok());
    EXPECT_EQ(txn->read_ts(), 5u);
    EXPECT_EQ(gc_state->live_safe_gc_ts.load(std::memory_order_acquire), 5u);
    mgr->Abort(txn.get());
  }

  // Phase 6: Without ever invoking `MvccGc::RunOnce()`, `override_safe_gc_ts`
  // remains `kNoOverride`, so a direct RocksDB compaction on `cf_data` reads
  // `live_safe_gc_ts` automatically and reclaims `v1` and `v2` while keeping
  // `v3` intact.
  EXPECT_EQ(gc_state->override_safe_gc_ts.load(std::memory_order_acquire),
            GcState::kNoOverride);
  EXPECT_EQ(CountRawVersions(eng, k), 3u);
  EXPECT_EQ(CountRawVersions(eng, k2), 2u);

  const uint64_t compactions_before =
      gc_state->total_compactions.load(std::memory_order_acquire);
  rocksdb::CompactRangeOptions natural_opts;
  natural_opts.max_subcompactions = 1;
  ASSERT_TRUE(
      eng->db()->CompactRange(natural_opts, eng->cf_data(), nullptr, nullptr)
          .ok());

  EXPECT_GT(gc_state->total_compactions.load(std::memory_order_acquire),
            compactions_before);
  EXPECT_EQ(gc_state->override_safe_gc_ts.load(std::memory_order_acquire),
            GcState::kNoOverride);
  EXPECT_EQ(CountRawVersions(eng, k), 1u);
  EXPECT_EQ(CountRawVersions(eng, k2), 1u);

  auto reader = mgr->Begin();
  EXPECT_EQ(reader->Get(k).value().value(), v3);
  EXPECT_EQ(reader->Get(k2).value().value(), MakeRowVal(200));
  mgr->Abort(reader.get());
}

TEST(MvccGcTest, MultiLevelSstZombieResurrectionSafety) {
  // Why this scenario matters:
  //   In a leveled LSM-tree, an older live version `(k, ts=1, v1)` may sit in
  //   a lower SST while a newer deletion tombstone `(k, ts=3, tombstone)` and
  //   shadowed intermediate `(k, ts=2, v2)` sit in an upper L0 SST. When a
  //   partial compaction (`context.is_full_compaction == false`) compacts only
  //   the L0 SST without including the lower SST, `MvccCompactionFilter` MUST
  //   drop `(k, ts=2, v2)` while PRESERVING `(k, ts=3, tombstone)`. Dropping
  //   that top tombstone prematurely would cause "zombie resurrection": later
  //   reads would fall through to `(k, ts=1, v1)` in the untouched lower SST!
  TempDir tmp("rocksql_mvcc_gc_zombie_resurrection");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto* mgr = db->txn_manager();
  auto* eng = db->engine();
  const std::shared_ptr<GcState> gc_state = eng->gc_state();
  ASSERT_NE(gc_state, nullptr);

  const std::string k = MakeRowKey(1, 77);
  const std::string v1 = MakeRowVal(100);
  const std::string v2 = MakeRowVal(200);

  // Step 1: Commit `(k, ts=1, v1)`, flush `cf_data`, and compact it down into a
  // bottommost lower-level SST (`>= 2`) so subsequent L0->L1 partial
  // compactions leave this older SST completely untouched.
  {
    auto t = mgr->Begin();
    ASSERT_TRUE(t->BufferPut(k, v1, WriteIntent::INSERT).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr->Commit(t.get()).ok());
  }

  ASSERT_TRUE(eng->db()->Flush(rocksdb::FlushOptions{}, eng->cf_data()).ok());
  {
    rocksdb::CompactRangeOptions lower_opts;
    lower_opts.bottommost_level_compaction =
        rocksdb::BottommostLevelCompaction::kForceOptimized;
    lower_opts.max_subcompactions = 1;
    ASSERT_TRUE(
        eng->db()->CompactRange(lower_opts, eng->cf_data(), nullptr, nullptr)
            .ok());
  }

  rocksdb::ColumnFamilyMetaData meta_after_lower;
  eng->db()->GetColumnFamilyMetaData(eng->cf_data(), &meta_after_lower);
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

  // Disable automatic background compactions during Steps 2-3 so the flushed
  // L0 SST and L1 CompactFiles output remain deterministically separated from
  // the bottommost SST until `db->RunVacuum()` runs in Step 4.
  ASSERT_TRUE(
      eng->db()
          ->SetOptions(eng->cf_data(), {{"disable_auto_compactions", "true"}})
          .ok());

  // Step 2: Commit `(k, ts=2, v2)` and `(k, ts=3, tombstone)` and flush them
  // into a brand-new L0 SST while `(k, ts=1, v1)` stays isolated in the lower
  // SST.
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
  ASSERT_EQ(CountRawVersions(eng, k), 3u);
  ASSERT_TRUE(eng->db()->Flush(rocksdb::FlushOptions{}, eng->cf_data()).ok());

  rocksdb::ColumnFamilyMetaData meta_with_l0;
  eng->db()->GetColumnFamilyMetaData(eng->cf_data(), &meta_with_l0);
  ASSERT_FALSE(meta_with_l0.levels.empty());
  ASSERT_EQ(meta_with_l0.levels[0].files.size(), 1u);
  const std::string l0_file = meta_with_l0.levels[0].files[0].name;
  ASSERT_NE(l0_file, lower_sst_file);

  // Step 3: Trigger a partial compaction of ONLY the newly flushed L0 SST into
  // L1 via `CompactFiles(..., output_level=1)` so RocksDB sets
  // `context.is_full_compaction == false` while the lower SST holding `v1` is
  // excluded.
  const uint64_t compactions_before =
      gc_state->total_compactions.load(std::memory_order_acquire);
  ASSERT_TRUE(eng->db()
                  ->CompactFiles(rocksdb::CompactionOptions{}, eng->cf_data(),
                                 {l0_file}, /*output_level=*/1)
                  .ok());

  // Confirm the filter executed on the partial compaction, dropped shadowed
  // `(k, ts=2, v2)`, and KEPT `(k, ts=3, tombstone)` alongside untouched
  // `(k, ts=1, v1)` in the lower SST.
  EXPECT_GT(gc_state->total_compactions.load(std::memory_order_acquire),
            compactions_before);
  EXPECT_EQ(CountRawVersions(eng, k), 2u);

  {
    auto reader = mgr->Begin();
    auto got = reader->Get(k);
    ASSERT_TRUE(got.ok());
    EXPECT_FALSE(got.value().has_value());
    mgr->Abort(reader.get());
  }

  // Step 4: Re-enable auto-compactions and run `db->RunVacuum()` (full
  // compaction across all levels) and verify BOTH the top tombstone and `v1`
  // are physically reclaimed with zero resurrection.
  ASSERT_TRUE(
      eng->db()
          ->SetOptions(eng->cf_data(), {{"disable_auto_compactions", "false"}})
          .ok());
  auto vacuum_res = db->RunVacuum();
  ASSERT_TRUE(vacuum_res.ok());
  EXPECT_EQ(vacuum_res.value().versions_deleted, 2u);
  EXPECT_EQ(vacuum_res.value().tombstones_deleted, 1u);
  EXPECT_EQ(CountRawVersions(eng, k), 0u);

  {
    auto reader = mgr->Begin();
    auto got = reader->Get(k);
    ASSERT_TRUE(got.ok());
    EXPECT_FALSE(got.value().has_value());
    mgr->Abort(reader.get());
  }
}

TEST(MvccGcTest,
     BackgroundGcLoopIsZeroIoWhenIdleAndWakesOnWriteSnapshotReleaseOrDropTable) {
  // Why this scenario matters:
  //   Periodic background GC must incur strictly zero RocksDB compaction I/O
  //   when a database is idle (including while waiting on a long-lived active
  //   snapshot), yet wake promptly whenever:
  //     1. New DML commits advance `TxnManager::global_ts_`,
  //     2. An active snapshot releases and advances `OldestActiveReadTs()`, or
  //     3. DDL (`DROP TABLE` / `DROP INDEX`) writes `DeleteRange` tombstones
  //        into `cf_data` without advancing `global_ts_`.
  TempDir tmp("rocksql_mvcc_gc_idle_wakeup");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.gc_interval_ms = 10;
  cfg.sync_wal = false;
  auto db = Database::Open(cfg).value();
  auto* eng = db->engine();
  const std::shared_ptr<GcState> gc_state = eng->gc_state();
  ASSERT_NE(gc_state, nullptr);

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

  auto wait_settled = [&]() -> bool {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
    while (std::chrono::steady_clock::now() < deadline) {
      const uint64_t before =
          gc_state->total_compactions.load(std::memory_order_acquire);
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
      uint64_t running = 0;
      (void)eng->db()->GetIntProperty(
          eng->cf_data(), rocksdb::DB::Properties::kNumRunningCompactions,
          &running);
      if (running == 0u &&
          gc_state->total_compactions.load(std::memory_order_acquire) ==
              before) {
        return true;
      }
    }
    return false;
  };

  // Phase 1: Idle empty DB must execute strictly zero background compactions.
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  EXPECT_EQ(gc_state->total_compactions.load(std::memory_order_acquire), 0u);

  // Phase 2: Create a table, insert a row, and update it; verify background GC
  // wakes up, compacts at least once, and reclaims the obsolete row version.
  auto sess = db->CreateSession();
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE t (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO t VALUES (1, 10)").ok());
  ASSERT_TRUE(sess->Execute("UPDATE t SET v = 20 WHERE id = 1").ok());

  ASSERT_TRUE(wait_until(
      [&]() {
        return gc_state->total_compactions.load(std::memory_order_acquire) >=
                   1u &&
               gc_state->total_versions_deleted.load(
                   std::memory_order_acquire) >= 1u &&
               CountAllRawEntries(eng) == 1u;
      },
      std::chrono::seconds(2)));

  auto sel = sess->Execute("SELECT v FROM t");
  ASSERT_TRUE(sel.ok());
  ASSERT_EQ(sel.value().size(), 1u);
  ASSERT_EQ(sel.value()[0].rows.size(), 1u);
  EXPECT_EQ(sel.value()[0].rows[0][0].GetInt4(), 20);

  // Allow any in-flight background tick to finish updating `last_gc_*`
  // watermarks before verifying strictly zero I/O while idle.
  ASSERT_TRUE(wait_settled());
  const uint64_t compactions_after_dml =
      gc_state->total_compactions.load(std::memory_order_acquire);
  std::this_thread::sleep_for(std::chrono::milliseconds(80));
  EXPECT_EQ(gc_state->total_compactions.load(std::memory_order_acquire),
            compactions_after_dml);

  // Phase 3: Open a pinned snapshot, execute another UPDATE, verify one
  // background sweep runs for the new `global_ts_` (retaining the pinned older
  // version), and verify zero repeated spinning while the snapshot stays open.
  auto pinned = db->txn_manager()->Begin();
  ASSERT_TRUE(sess->Execute("UPDATE t SET v = 30 WHERE id = 1").ok());

  ASSERT_TRUE(wait_until(
      [&]() {
        return gc_state->total_compactions.load(std::memory_order_acquire) >
               compactions_after_dml;
      },
      std::chrono::seconds(2)));
  ASSERT_TRUE(wait_settled());

  const uint64_t compactions_while_pinned =
      gc_state->total_compactions.load(std::memory_order_acquire);
  EXPECT_EQ(CountAllRawEntries(eng), 2u);
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  EXPECT_EQ(gc_state->total_compactions.load(std::memory_order_acquire),
            compactions_while_pinned);

  // Phase 4: Releasing the pinned snapshot advances `OldestActiveReadTs()`
  // without any new writes; background GC must wake immediately and reclaim
  // the newly unpinned obsolete version.
  const uint64_t deleted_before_release =
      gc_state->total_versions_deleted.load(std::memory_order_acquire);
  db->txn_manager()->Abort(pinned.get());
  pinned.reset();

  ASSERT_TRUE(wait_until(
      [&]() {
        return gc_state->total_compactions.load(std::memory_order_acquire) >
                   compactions_while_pinned &&
               gc_state->total_versions_deleted.load(
                   std::memory_order_acquire) > deleted_before_release &&
               CountAllRawEntries(eng) == 1u;
      },
      std::chrono::seconds(2)));

  // Phase 5: Executing `DROP TABLE t` writes DDL `DeleteRange` tombstones
  // directly into `cf_data` without advancing `global_ts_`; verify
  // `ddl_delete_gen` increments and wakes background GC to compact away the
  // dropped table's range.
  ASSERT_TRUE(wait_settled());
  const uint64_t compactions_before_drop =
      gc_state->total_compactions.load(std::memory_order_acquire);
  const uint64_t ddl_gen_before =
      gc_state->ddl_delete_gen.load(std::memory_order_acquire);

  ASSERT_TRUE(sess->Execute("DROP TABLE t").ok());
  EXPECT_EQ(gc_state->ddl_delete_gen.load(std::memory_order_acquire),
            ddl_gen_before + 1);

  ASSERT_TRUE(wait_until(
      [&]() {
        return gc_state->total_compactions.load(std::memory_order_acquire) >
               compactions_before_drop;
      },
      std::chrono::seconds(2)));
  ASSERT_TRUE(wait_settled());
  EXPECT_EQ(CountAllRawEntries(eng), 0u);

  // Also verify physical SST reclamation of the dropped table's key range
  // (not merely logical suppression by the `DeleteRange` tombstone).
  rocksdb::ColumnFamilyMetaData drop_meta;
  eng->db()->GetColumnFamilyMetaData(eng->cf_data(), &drop_meta);
  EXPECT_EQ(drop_meta.file_count, 0u);
}
