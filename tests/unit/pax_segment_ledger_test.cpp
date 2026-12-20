// =============================================================================
// tests/unit/pax_segment_ledger_test.cpp — Stage 2A cf_sys PaxSegmentLedger,
//                                          Allocator, SSI & GC Unit Tests
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/catalog_codec.hpp"
#include "catalog/pax_segment_ledger.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/ssi_manager.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

struct LedgerTestEnv {
  fs::path dir;
  std::unique_ptr<RocksEngine> engine;
  std::unique_ptr<TxnManager> txn_mgr;
  std::unique_ptr<Catalog> catalog;

  explicit LedgerTestEnv(std::string_view tag, GroupCommitConfig gc_cfg = {}) {
    const auto now_ns = std::chrono::steady_clock::now()
                            .time_since_epoch()
                            .count();
    dir = fs::temp_directory_path() /
          ("rocksql_pax_ledger_test_" + std::string(tag) + "_" +
           std::to_string(now_ns));
    fs::remove_all(dir);
    fs::create_directories(dir);
    Open(gc_cfg);
  }

  ~LedgerTestEnv() {
    Close();
    std::error_code ec;
    fs::remove_all(dir, ec);
  }

  void Open(GroupCommitConfig gc_cfg = {}) {
    auto eng_res = RocksEngine::Open(dir.string());
    ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
    engine = std::move(eng_res).value();

    txn_mgr = std::make_unique<TxnManager>(engine.get(), /*sync_wal=*/false,
                                           gc_cfg);
    ASSERT_TRUE(txn_mgr->init_status().ok())
        << txn_mgr->init_status().message();

    auto cat_res = Catalog::Load(engine.get(), /*sync_wal=*/false);
    ASSERT_TRUE(cat_res.ok()) << cat_res.status().message();
    catalog = std::move(cat_res).value();

    PaxSegmentLedger* ledger = catalog->pax_segment_ledger();
    txn_mgr->SetPaxLedgerCallbacks(
        [ledger](std::span<const StagedPaxSegmentOp> ops, uint64_t commit_ts,
                 StorageWriteBatch* batch) -> Status {
          return ledger->StageOpsIntoBatch(ops, commit_ts, batch);
        },
        [ledger](std::span<const StagedPaxSegmentOp> ops, uint64_t commit_ts) {
          ledger->PublishCommittedOps(ops, commit_ts);
        });
  }

  void Close() {
    if (txn_mgr) {
      txn_mgr->SetPaxLedgerCallbacks(nullptr, nullptr);
    }
    catalog.reset();
    txn_mgr.reset();
    engine.reset();
  }

  void Reopen(GroupCommitConfig gc_cfg = {}) {
    Close();
    Open(gc_cfg);
  }
};

StagedPaxSegmentOp MakeReg(uint64_t artifact_id, uint64_t seg_id,
                           uint32_t table_id, uint32_t order_col_id = 1,
                           std::string min_k = "aaa",
                           std::string max_k = "zzz") {
  StagedPaxSegmentOp op;
  op.op = PaxLedgerOpKind::REGISTER_SEGMENT;
  op.artifact_id = artifact_id;
  op.segment_id = seg_id;
  op.table_id = table_id;
  op.storage_id = table_id;
  op.pax_filename = "seg_" + std::to_string(seg_id) + ".pax";
  op.row_count = 1024;
  op.file_size_bytes = 8192;
  op.is_sorted = (order_col_id != 0);
  op.uses_ledger_commit_ts = true;
  op.order_by_col_id = order_col_id;
  op.min_order_key = std::move(min_k);
  op.max_order_key = std::move(max_k);
  op.schema_version = 3;
  return op;
}

TEST(PaxSegmentLedgerTest, KeyFormatCodecRoundTripAndMonotonicAllocator) {
  const std::string key = PaxSegmentLedger::EncodeKey(7, 42);
  EXPECT_EQ(key, "pax_seg:00000000000000000007:00000000000000000042");
  uint64_t art = 0;
  uint64_t seg = 0;
  ASSERT_TRUE(PaxSegmentLedger::ParseKey(key, &art, &seg));
  EXPECT_EQ(art, 7u);
  EXPECT_EQ(seg, 42u);
  EXPECT_FALSE(PaxSegmentLedger::ParseKey("pax_seg:0:1", &art, &seg));
  EXPECT_FALSE(PaxSegmentLedger::ParseKey("bad_key", &art, &seg));

  PaxLedgerEntry e;
  e.artifact_id = 7;
  e.segment_id = 42;
  e.table_id = 11;
  e.storage_id = 12;
  e.pax_filename = "seg_00000000000000000042.pax";
  e.row_count = 65536;
  e.file_size_bytes = 262144;
  e.created_commit_ts = 100;
  e.retired_commit_ts = 250;
  e.is_sorted = true;
  e.uses_ledger_commit_ts = true;
  e.order_by_col_id = 4;
  e.min_order_key = std::string("\x00\x01\x02", 3);
  e.max_order_key = std::string("\x00\xFE\xFF", 3);
  e.schema_version = 5;

  auto enc = catalog_detail::SerializePaxLedgerEntryProto(e);
  ASSERT_TRUE(enc.ok()) << enc.status().message();
  auto dec = catalog_detail::DeserializePaxLedgerEntryProto(enc.value(), 7, 42);
  ASSERT_TRUE(dec.ok()) << dec.status().message();
  EXPECT_EQ(dec.value(), e);

  // Verify `AllocatePaxSegmentId()` is strictly monotonic across reopen.
  LedgerTestEnv env("allocator");
  auto id1 = env.catalog->AllocatePaxSegmentId();
  auto id2 = env.catalog->AllocatePaxSegmentId();
  ASSERT_TRUE(id1.ok() && id2.ok());
  EXPECT_EQ(id1.value(), 1u);
  EXPECT_EQ(id2.value(), 2u);

  env.Reopen();
  auto id3 = env.catalog->AllocatePaxSegmentId();
  ASSERT_TRUE(id3.ok());
  EXPECT_GT(id3.value(), id2.value());
}

TEST(PaxSegmentLedgerTest,
     MvccVisibilityDoubleRetireGuardReloadAndGcReclamation) {
  LedgerTestEnv env("mvcc_gc");
  PaxSegmentLedger* ledger = env.catalog->pax_segment_ledger();

  // 1. Register seg 1 at ts1 and seg 2 at ts2 via non-barrier Group Commit.
  const uint64_t ts0 = env.txn_mgr->CurrentTimestamp();
  auto seg1 = env.catalog->AllocatePaxSegmentId().value();
  {
    auto txn = env.txn_mgr->Begin();
    ASSERT_TRUE(txn->StagePaxSegmentOp(MakeReg(100, seg1, 5, 2, "a", "m")).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(env.txn_mgr->Commit(txn.get(), env.catalog.get()).ok());
  }
  const uint64_t ts1 = env.txn_mgr->CurrentTimestamp();

  auto seg2 = env.catalog->AllocatePaxSegmentId().value();
  {
    auto txn = env.txn_mgr->Begin();
    ASSERT_TRUE(txn->StagePaxSegmentOp(MakeReg(100, seg2, 5, 2, "n", "z")).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(env.txn_mgr->Commit(txn.get(), env.catalog.get()).ok());
  }
  const uint64_t ts2 = env.txn_mgr->CurrentTimestamp();

  EXPECT_EQ(ledger->GetActiveSegments(100, ts0).size(), 0u);
  EXPECT_EQ(ledger->GetActiveSegments(100, ts1).size(), 1u);
  EXPECT_EQ(ledger->GetActiveSegments(100, ts2).size(), 2u);

  // Pin an older snapshot at `ts2` while barrier compaction retires seg1+seg2
  // and registers merged seg3 at `ts3`.
  auto pinned_reader = env.txn_mgr->Begin(IsolationLevel::REPEATABLE_READ);
  ASSERT_EQ(pinned_reader->read_ts(), ts2);

  auto seg3 = env.catalog->AllocatePaxSegmentId().value();
  {
    auto compact_txn = env.txn_mgr->Begin();
    compact_txn->ddl_journal().RecordPaxSegmentOp(
        MakeReg(100, seg3, 5, 2, "a", "z"));
    for (StagedPaxSegmentOp& ret : ledger->BuildRetireAllOpsForArtifact(100)) {
      compact_txn->ddl_journal().RecordPaxSegmentOp(std::move(ret));
    }
    ASSERT_TRUE(
        env.txn_mgr->Commit(compact_txn.get(), env.catalog.get()).ok());
  }
  const uint64_t ts3 = env.txn_mgr->CurrentTimestamp();

  // Exact MVCC visibility across `ts1`, `ts2`, and `ts3`!
  auto vis_at_ts2 = ledger->GetActiveSegments(100, ts2);
  ASSERT_EQ(vis_at_ts2.size(), 2u);
  EXPECT_EQ(vis_at_ts2[0].segment_id, seg1);
  EXPECT_EQ(vis_at_ts2[1].segment_id, seg2);

  auto vis_at_ts3 = ledger->GetActiveSegments(100, ts3);
  ASSERT_EQ(vis_at_ts3.size(), 1u);
  EXPECT_EQ(vis_at_ts3[0].segment_id, seg3);
  EXPECT_EQ(vis_at_ts3[0].order_by_col_id, 2u);
  EXPECT_TRUE(vis_at_ts3[0].uses_ledger_commit_ts);

  // Double-retire of already-retired `seg1` MUST fail with `40001`!
  {
    auto racing_compact = env.txn_mgr->Begin();
    StagedPaxSegmentOp dup_retire;
    dup_retire.op = PaxLedgerOpKind::RETIRE_SEGMENT;
    dup_retire.artifact_id = 100;
    dup_retire.segment_id = seg1;
    dup_retire.table_id = 5;
    racing_compact->ddl_journal().RecordPaxSegmentOp(std::move(dup_retire));
    Status st = env.txn_mgr->Commit(racing_compact.get(), env.catalog.get());
    ASSERT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::SERIALIZATION_FAILURE);
    env.txn_mgr->Abort(racing_compact.get());
  }

  // While `pinned_reader` holds `read_ts == ts2 < ts3`, GC MUST NOT reclaim
  // seg1 or seg2.
  std::vector<uint64_t> unlinked_ids;
  auto gc_blocked = ledger->ReclaimRetiredSegments(
      env.txn_mgr->OldestActiveReadTs(),
      [&](uint64_t /*art*/, uint64_t seg, std::string_view /*fn*/) {
        unlinked_ids.push_back(seg);
      });
  ASSERT_TRUE(gc_blocked.ok());
  EXPECT_EQ(gc_blocked.value(), 0u);
  EXPECT_TRUE(unlinked_ids.empty());

  // Release `pinned_reader` -> GC reclaims seg1 and seg2 and persists deletion.
  env.txn_mgr->Abort(pinned_reader.get());
  auto gc_ok = ledger->ReclaimRetiredSegments(
      env.txn_mgr->OldestActiveReadTs(),
      [&](uint64_t /*art*/, uint64_t seg, std::string_view /*fn*/) {
        unlinked_ids.push_back(seg);
      });
  ASSERT_TRUE(gc_ok.ok());
  EXPECT_EQ(gc_ok.value(), 2u);
  EXPECT_EQ(unlinked_ids.size(), 2u);
  EXPECT_EQ(ledger->GetAllEntries(100).size(), 1u);

  // Reopen from RocksDB `cf_sys`: only `seg3` survives with all fields intact!
  env.Reopen();
  auto reloaded = env.catalog->pax_segment_ledger()->GetAllEntries(100);
  ASSERT_EQ(reloaded.size(), 1u);
  EXPECT_EQ(reloaded[0].segment_id, seg3);
  EXPECT_EQ(reloaded[0].created_commit_ts, ts3);
  EXPECT_EQ(reloaded[0].retired_commit_ts, 0u);
  EXPECT_EQ(reloaded[0].order_by_col_id, 2u);
  EXPECT_EQ(reloaded[0].min_order_key, "a");
  EXPECT_EQ(reloaded[0].max_order_key, "z");
}

TEST(PaxSegmentLedgerTest,
     CrossTableOltpPlusPaxAtomicityCoalescingAndSsiConflict) {
  GroupCommitConfig gc_cfg;
  gc_cfg.delay_us = 2000;
  gc_cfg.max_batch_size = 16;
  LedgerTestEnv env("cross_table_ssi", gc_cfg);

  // 1. Cross-table OLTP row write + PAX ledger REGISTER in ONE transaction.
  const std::string row_key = KeyCodec::EncodeTablePrefix(10) + "pk1";
  const uint64_t seg_id = env.catalog->AllocatePaxSegmentId().value();
  {
    auto txn = env.txn_mgr->Begin();
    ASSERT_TRUE(
        txn->BufferPut(row_key, "row_payload", WriteIntent::INSERT).ok());
    ASSERT_TRUE(txn->StagePaxSegmentOp(MakeReg(200, seg_id, 20)).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(env.txn_mgr->Commit(txn.get(), env.catalog.get()).ok());
  }

  // Reopen and verify both row-store KV and PAX ledger survived atomically.
  env.Reopen(gc_cfg);
  {
    auto rtxn = env.txn_mgr->Begin();
    auto r = rtxn->Get(row_key);
    ASSERT_TRUE(r.ok() && r.value().has_value());
    EXPECT_EQ(*r.value(), "row_payload");
    auto segs = env.catalog->pax_segment_ledger()->GetActiveSegments(
        200, rtxn->read_ts());
    ASSERT_EQ(segs.size(), 1u);
    EXPECT_EQ(segs[0].segment_id, seg_id);
    env.txn_mgr->Abort(rtxn.get());
  }

  // 2. SERIALIZABLE SSI rw-antidependency write-skew between a table-level
  //    SIReadLock on PAX table 20 and an OLTP table 10:
  //      T1 (SERIALIZABLE): reads PAX table 20 (SIReadLock), writes OLTP 10
  //      T2 (SERIALIZABLE): reads OLTP table 10 (SIReadLock), writes PAX 20
  //    One MUST abort with `40001 SERIALIZATION_FAILURE`!
  const std::string t10_prefix = KeyCodec::EncodeTablePrefix(10);
  const std::string t20_prefix = KeyCodec::EncodeTablePrefix(20);
  const std::string t10_end = KeyCodec::EncodeTablePrefix(11);
  const std::string t20_end = KeyCodec::EncodeTablePrefix(21);

  auto t1 = env.txn_mgr->Begin(IsolationLevel::SERIALIZABLE);
  auto t2 = env.txn_mgr->Begin(IsolationLevel::SERIALIZABLE);

  ASSERT_TRUE(t1->RecordSsiReadRange(t20_prefix, t20_end).ok());
  ASSERT_TRUE(t2->RecordSsiReadRange(t10_prefix, t10_end).ok());

  ASSERT_TRUE(t1->BufferPut(KeyCodec::EncodeTablePrefix(10) + "pk2", "v2",
                            WriteIntent::INSERT)
                  .ok());
  ASSERT_TRUE(t1->CommitStatement().ok());

  const uint64_t seg_t2 = env.catalog->AllocatePaxSegmentId().value();
  ASSERT_TRUE(t2->StagePaxSegmentOp(MakeReg(200, seg_t2, 20)).ok());
  ASSERT_TRUE(t2->CommitStatement().ok());

  Status s1 = env.txn_mgr->Commit(t1.get(), env.catalog.get());
  Status s2 = env.txn_mgr->Commit(t2.get(), env.catalog.get());
  EXPECT_TRUE(s1.ok()) << s1.message();
  ASSERT_FALSE(s2.ok());
  EXPECT_EQ(s2.sql_state(), SqlState::SERIALIZATION_FAILURE);
  env.txn_mgr->Abort(t2.get());
}

TEST(PaxSegmentLedgerTest, ThawStagingOrphanSweepAndSysDeleteCommit) {
  LedgerTestEnv env("thaw_staging_sweep");

  // 1. Atomic `TxnDdlJournal::RecordSysDelete` removes a `thaw_staging:` key
  //    at commit time inside `CatalogStore::ValidateStageAndCommitDdl()`.
  const std::string committed_key =
      std::string(Catalog::kThawStagingKeyPrefix) + "777";
  ASSERT_TRUE(env.engine->PutSys(committed_key, "10", /*sync_wal=*/true).ok());
  {
    auto txn = env.txn_mgr->Begin();
    txn->ddl_journal().RecordSysDelete(committed_key);
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(env.txn_mgr->Commit(txn.get(), env.catalog.get()).ok());
  }
  auto gone = env.engine->GetSys(committed_key);
  ASSERT_TRUE(gone.ok());
  EXPECT_FALSE(gone.value().has_value());

  // 2. Orphan `thaw_staging:888` left by a crashed Phase-1 thaw (with rows
  //    pre-populated in `0x01[888]` and a blob in `0x04[888]`) is swept cleanly
  //    on `Catalog::Load()`.
  const uint32_t orphan_sid = 888;
  const std::string orphan_marker =
      std::string(Catalog::kThawStagingKeyPrefix) + std::to_string(orphan_sid);
  const std::string orphan_row_key = KeyCodec::EncodeTableLogicalKey(
      orphan_sid, std::vector<Value>{Value::MakeInt4(42)});
  const std::string orphan_blob_key =
      KeyCodec::EncodeBlobKey(orphan_sid, /*col_id=*/1, /*blob_id=*/99);
  {
    StorageWriteBatch b = env.engine->NewWriteBatch();
    b.PutSys(orphan_marker, "5");
    b.PutUdt(orphan_row_key, /*ts=*/5, "partial_thaw_row");
    b.PutUdt(orphan_blob_key, /*ts=*/5, "partial_thaw_blob");
    ASSERT_TRUE(env.engine->WriteBatch(&b, /*sync_wal=*/true).ok());
  }

  env.Reopen();

  auto marker_after = env.engine->GetSys(orphan_marker);
  ASSERT_TRUE(marker_after.ok());
  EXPECT_FALSE(marker_after.value().has_value());

  std::string val;
  const uint64_t max_ts = std::numeric_limits<uint64_t>::max();
  auto row_after = env.engine->GetAtTimestamp(orphan_row_key, max_ts, &val);
  ASSERT_TRUE(row_after.ok());
  EXPECT_FALSE(row_after.value());

  auto blob_after = env.engine->GetBlobAtTimestamp(orphan_blob_key, max_ts);
  ASSERT_TRUE(blob_after.ok());
  EXPECT_FALSE(blob_after.value().has_value());
}

}  // namespace
}  // namespace rocksql
