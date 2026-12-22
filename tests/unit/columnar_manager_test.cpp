// =============================================================================
// tests/unit/columnar_manager_test.cpp — PAX DeleteMap, DeltaStore, Sync,
//                                        Recovery & Compaction Tests
// =============================================================================
//
// Sibling suites: `columnar_replica_residency_test.cpp` and
// `columnar_scan_session_test.cpp`.
// =============================================================================

#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/deferred_drop_queue.hpp"
#include "catalog/pax_segment_ledger.hpp"
#include "catalog/table_row_codec.hpp"
#include "columnar/columnar_manager.hpp"
#include "columnar/columnar_manifest.hpp"
#include "columnar/columnar_replica.hpp"
#include "columnar/delta_store.hpp"
#include "columnar/pax_format.hpp"
#include "columnar/pax_segment_reader.hpp"
#include "columnar/pax_segment_writer.hpp"
#include "columnar/segment_delete_map.hpp"
#include "common/base/config.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "execution/scan/columnar_scan_session.hpp"
#include "execution/scan/table_scan_session.hpp"
#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "tests/common/test_db_fixture.hpp"
#include "tests/unit/columnar_manager_test_helpers.hpp"
#include "txn/change_stream.hpp"
#include "txn/ssi_manager.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

using test_helpers::CommitRowDelete;
using test_helpers::CommitRowPut;
using test_helpers::CreateTableWithReplicaInCatalog;
using test_helpers::DrainColumnarSession;
using test_helpers::MakeCol;
using test_helpers::MakePred;
using test_helpers::TempDirGuard;

// =============================================================================
// 1. SegmentDeleteMap: MVCC Visibility, Lazy PK Index & Binary `.del` Reload
// =============================================================================

TEST(ColumnarManagerTest, SegmentDeleteMapMvccVisibilityAndPersistence) {
  TempDirGuard tmp("col_del_map");
  RootMemoryPool pool;

  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 101;
  tbl->storage_id = 101;
  tbl->schema_name = "public";
  tbl->table_name = "del_test";
  tbl->schema_version = 1;
  tbl->columns = {
      MakeCol(0, "id", LogicalType{TypeId::INT4}, /*nullable=*/false),
      MakeCol(1, "v", LogicalType{TypeId::INT8}, /*nullable=*/true),
  };
  tbl->pk_col_indices = {0};

  // Write 8 rows across 2 RowGroups (`row_group_target_rows = 4`).
  PaxWriterOptions opts;
  opts.row_group_target_rows = 4;
  opts.mini_block_rows = 4;
  opts.compression = ColumnarCompression::LZ4;
  const std::string pax_path = tmp.File("seg_1.pax");

  {
    PaxSegmentWriter writer(tbl, /*segment_id=*/1, pax_path, opts, &pool);
    ASSERT_TRUE(writer.Open().ok());
    for (int32_t i = 0; i < 8; ++i) {
      std::string pk;
      KeyCodec::EncodeValueAsc(Value::MakeInt4(i), &pk);
      const uint64_t commit_ts = 10 + static_cast<uint64_t>(i);
      ASSERT_TRUE(writer
                      .AppendRow(pk, commit_ts,
                                 std::vector<Value>{Value::MakeInt4(i),
                                                    Value::MakeInt8(i * 10)})
                      .ok());
    }
    auto meta_res = writer.Finish();
    ASSERT_TRUE(meta_res.ok()) << meta_res.status().message();
    EXPECT_EQ(meta_res.value().row_group_count, 2u);
  }

  const std::string del_path = tmp.File("seg_1.del");
  {
    auto reader_res = PaxSegmentReader::Open(pax_path, &pool);
    ASSERT_TRUE(reader_res.ok());
    auto reader = std::move(reader_res).value();

    SegmentDeleteMap del_map(&pool);
    EXPECT_FALSE(del_map.HasPkIndex());

    // Self-delete prevention: row 2 was committed at ts=12; marking deleted at
    // ts=12 must NOT delete it (`commit_ts < delete_ts` invariant).
    std::string pk2;
    KeyCodec::EncodeValueAsc(Value::MakeInt4(2), &pk2);
    auto self_res = del_map.MarkPkDeleted(*reader, pk2, /*delete_ts=*/12);
    ASSERT_TRUE(self_res.ok());
    EXPECT_EQ(self_res.value(), 0u);
    EXPECT_TRUE(del_map.HasPkIndex());
    EXPECT_EQ(del_map.DeletedRowCount(), 0u);

    // Delete row 2 at ts=25 and row 6 (in RowGroup 1) at ts=35.
    auto m2 = del_map.MarkPkDeleted(*reader, pk2, /*delete_ts=*/25);
    ASSERT_TRUE(m2.ok());
    EXPECT_EQ(m2.value(), 1u);

    std::string pk6;
    KeyCodec::EncodeValueAsc(Value::MakeInt4(6), &pk6);
    auto m6 = del_map.MarkPkDeleted(*reader, pk6, /*delete_ts=*/35);
    ASSERT_TRUE(m6.ok());
    EXPECT_EQ(m6.value(), 1u);

    // Later delete timestamp must NOT overwrite earlier delete timestamp.
    auto m2_later = del_map.MarkPkDeleted(*reader, pk2, /*delete_ts=*/99);
    ASSERT_TRUE(m2_later.ok());
    EXPECT_EQ(m2_later.value(), 0u);
    EXPECT_EQ(del_map.FindDeleteTs(2), std::optional<uint64_t>{25});

    // Verify exact MVCC visibility across historical vs current snapshots.
    EXPECT_FALSE(del_map.IsRowVisible(2, /*commit_ts=*/12, /*read_ts=*/11));
    EXPECT_TRUE(del_map.IsRowVisible(2, /*commit_ts=*/12, /*read_ts=*/12));
    EXPECT_TRUE(del_map.IsRowVisible(2, /*commit_ts=*/12, /*read_ts=*/24));
    EXPECT_FALSE(del_map.IsRowVisible(2, /*commit_ts=*/12, /*read_ts=*/25));
    EXPECT_TRUE(del_map.IsRowVisible(6, /*commit_ts=*/16, /*read_ts=*/34));
    EXPECT_FALSE(del_map.IsRowVisible(6, /*commit_ts=*/16, /*read_ts=*/35));
    EXPECT_EQ(del_map.CountDeletedAtOrBefore(30), 1u);
    EXPECT_EQ(del_map.CountDeletedAtOrBefore(35), 2u);

    // Persist atomically to `.del` and reload.
    ASSERT_TRUE(del_map.SaveAtomic(del_path).ok());
    EXPECT_GT(pool.ColumnarCacheBytes(), 0u);
  }

  // Reload `.del` and verify identical entries.
  {
    auto reloaded_res = SegmentDeleteMap::Load(del_path, &pool);
    ASSERT_TRUE(reloaded_res.ok()) << reloaded_res.status().message();
    auto reloaded = std::move(reloaded_res).value();
    EXPECT_EQ(reloaded->DeletedRowCount(), 2u);
    EXPECT_EQ(reloaded->FindDeleteTs(2), std::optional<uint64_t>{25});
    EXPECT_EQ(reloaded->FindDeleteTs(6), std::optional<uint64_t>{35});
    EXPECT_TRUE(reloaded->IsRowVisible(2, 12, 24));
    EXPECT_FALSE(reloaded->IsRowVisible(2, 12, 25));
  }

  // Corrupt 1 byte inside `.del` and verify checksum rejection.
  {
    std::fstream f(del_path, std::ios::in | std::ios::out | std::ios::binary);
    ASSERT_TRUE(f.is_open());
    f.seekp(14);
    char c = 0;
    f.read(&c, 1);
    f.seekp(14);
    c ^= 0x5A;
    f.write(&c, 1);
    f.flush();
  }
  auto corrupt_res = SegmentDeleteMap::Load(del_path, &pool);
  EXPECT_FALSE(corrupt_res.ok());

  // All `COLUMNAR_CACHE` reservations must return cleanly to 0.
  EXPECT_EQ(pool.ColumnarCacheBytes(), 0u);
}

// =============================================================================
// 2. DeltaStore: Mixed Schema-Evolution Decoding, Multi-Version Flush & Parity
// =============================================================================

TEST(ColumnarManagerTest, DeltaStoreMixedEvolutionFlushAndRead) {
  TempDirGuard tmp("col_delta_evo");
  RootMemoryPool pool;

  // Build v1 -> v2 (ADD COLUMN tag DEFAULT 'v2_def') -> v3 (DROP COLUMN mid).
  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 202;
  tbl->storage_id = 202;
  tbl->schema_name = "public";
  tbl->table_name = "evo_tbl";
  tbl->schema_version = 3;
  tbl->columns = {
      MakeCol(0, "id", LogicalType{TypeId::INT4}, /*nullable=*/false),
      MakeCol(2, "note", LogicalType{TypeId::TEXT}, /*nullable=*/true),
      MakeCol(3, "tag", LogicalType{TypeId::TEXT}, /*nullable=*/true,
              Value::MakeText("v2_def")),
  };
  tbl->pk_col_indices = {0};

  // Populate historical schema layouts for v1 and v2.
  SchemaVersionEntry h1;
  h1.schema_version = 1;
  h1.physical_col_ids = {0, 1, 2};
  SchemaVersionEntry h2;
  h2.schema_version = 2;
  h2.physical_col_ids = {0, 1, 2, 3};
  tbl->schema_history = {h1, h2};
  tbl->RefreshEvolutionLayouts();

  const std::string pax_path = tmp.File("evo_seg.pax");
  {
    DeltaStore delta(&pool);

    std::string pk1, pk2, pk3;
    KeyCodec::EncodeValueAsc(Value::MakeInt4(1), &pk1);
    KeyCodec::EncodeValueAsc(Value::MakeInt4(2), &pk2);
    KeyCodec::EncodeValueAsc(Value::MakeInt4(3), &pk3);

    // PK 1: v1 row at ts=10, then updated with v3 row at ts=30!
    const std::string r1_v1 = RowCodec::EncodeLiveRow(
        /*schema_version=*/1,
        std::vector<Value>{Value::MakeInt4(1), Value::MakeInt4(999),
                           Value::MakeText("old_note")});
    const std::string r1_v3 = RowCodec::EncodeLiveRow(
        /*schema_version=*/3,
        std::vector<Value>{Value::MakeInt4(1), Value::MakeText("new_note"),
                           Value::MakeText("v3_tag")});

    // PK 2: v2 row at ts=20 (dropped col_id=1 must be skipped cleanly).
    const std::string r2_v2 = RowCodec::EncodeLiveRow(
        /*schema_version=*/2,
        std::vector<Value>{Value::MakeInt4(2), Value::MakeInt4(777),
                           Value::MakeText("n2"),
                           Value::MakeText("custom_t2")});

    // PK 3: v1 row at ts=15, deleted at ts=25.
    const std::string r3_v1 = RowCodec::EncodeLiveRow(
        /*schema_version=*/1,
        std::vector<Value>{Value::MakeInt4(3), Value::MakeInt4(555),
                           Value::MakeText("gone")});

    delta.AppendPut(pk1, 10, r1_v1);
    delta.AppendPut(pk3, 15, r3_v1);
    delta.AppendPut(pk2, 20, r2_v2);
    delta.AppendDelete(pk3, 25);
    delta.AppendPut(pk1, 30, r1_v3);

    EXPECT_EQ(delta.RowCount(), 5u);
    EXPECT_EQ(delta.DistinctPkCount(), 3u);
    EXPECT_GT(delta.ApproxBytes(), 0u);
    EXPECT_GT(pool.ColumnarCacheBytes(), 0u);

    // Verify `BuildSnapshotAt` at ts=15 vs ts=30.
    const DeltaSnapshot snap15 = delta.BuildSnapshotAt(15);
    EXPECT_EQ(snap15.override_pks.size(), 2u);
    EXPECT_EQ(snap15.visible_rows.size(), 2u);

    const DeltaSnapshot snap30 = delta.BuildSnapshotAt(30);
    EXPECT_EQ(snap30.override_pks.size(), 3u);
    EXPECT_EQ(snap30.visible_rows.size(), 2u);  // PK 3 deleted at ts=25.

    // Flush `DeltaStore` to `.pax` + `SegmentDeleteMap`.
    SegmentDeleteMap del_map(&pool);
    auto meta_res = delta.FlushToPaxSegment(
        tbl, /*segment_id=*/1, pax_path, PaxWriterOptions{}, &pool, &del_map);
    ASSERT_TRUE(meta_res.ok()) << meta_res.status().message();
    ASSERT_TRUE(meta_res.value().has_value());
    // 4 PUT versions written: PK1@10, PK1@30, PK2@20, PK3@15.
    EXPECT_EQ(meta_res.value()->total_rows, 4u);
    // Superseded rows: PK1@10 (del_ts=30) and PK3@15 (del_ts=25).
    EXPECT_EQ(del_map.DeletedRowCount(), 2u);

    // Read back flushed `.pax` segment and verify both historical (ts=15) and
    // current (ts=30) MVCC views with evolution-synthesized defaults!
    auto reader_res = PaxSegmentReader::Open(pax_path, &pool);
    ASSERT_TRUE(reader_res.ok());
    auto reader = std::move(reader_res).value();

    std::vector<uint64_t> ts_buf;
    ASSERT_TRUE(reader->DecodeMiniBlockCommitTs(0, 0, &ts_buf).ok());
    Vector id_vec(LogicalType{TypeId::INT4}, 4);
    Vector note_vec(LogicalType{TypeId::TEXT}, 4);
    Vector tag_vec(LogicalType{TypeId::TEXT}, 4);
    ASSERT_TRUE(
        reader
            ->DecodeMiniBlockColumn(0, 0, 0, LogicalType{TypeId::INT4}, &id_vec)
            .ok());
    ASSERT_TRUE(reader
                    ->DecodeMiniBlockColumn(0, 0, 2, LogicalType{TypeId::TEXT},
                                            &note_vec)
                    .ok());
    ASSERT_TRUE(reader
                    ->DecodeMiniBlockColumn(0, 0, 3, LogicalType{TypeId::TEXT},
                                            &tag_vec)
                    .ok());

    auto collect_at = [&](uint64_t read_ts) {
      std::vector<std::tuple<int32_t, std::string, std::string>> rows;
      for (uint32_t r = 0; r < 4; ++r) {
        if (del_map.IsRowVisible(r, ts_buf[r], read_ts)) {
          rows.emplace_back(id_vec.GetValue(r).GetInt4(),
                            note_vec.GetValue(r).GetText(),
                            tag_vec.GetValue(r).GetText());
        }
      }
      return rows;
    };

    const auto rows15 = collect_at(15);
    ASSERT_EQ(rows15.size(), 2u);
    EXPECT_EQ(rows15[0], std::make_tuple(1, "old_note", "v2_def"));
    EXPECT_EQ(rows15[1], std::make_tuple(3, "gone", "v2_def"));

    const auto rows30 = collect_at(30);
    ASSERT_EQ(rows30.size(), 2u);
    EXPECT_EQ(rows30[0], std::make_tuple(1, "new_note", "v3_tag"));
    EXPECT_EQ(rows30[1], std::make_tuple(2, "n2", "custom_t2"));

    delta.Clear();
    EXPECT_TRUE(delta.Empty());
  }

  EXPECT_EQ(pool.ColumnarCacheBytes(), 0u);
}

// =============================================================================
// 3. ReplicaSyncWorker: Live ChangeStream Catch-Up, TRUNCATE & RESYNC_REQUIRED
// =============================================================================

TEST(ColumnarManagerTest, ReplicaSyncWorkerLiveCatchUpAndResync) {
  TempDirGuard tmp("col_sync_resync");
  DbConfig cfg;
  cfg.data_dir = tmp.Dir();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto table = CreateTableWithReplicaInCatalog(
      db->catalog(), db->txn_manager(), "items",
      {
          MakeCol(0, "id", LogicalType{TypeId::INT4}, /*nullable=*/false),
          MakeCol(1, "val", LogicalType{TypeId::INT4}, /*nullable=*/true),
      },
      {"id"});

  ASSERT_TRUE(db->columnar_manager()->OnReplicaCommitted(table).ok());

  // Commit PUTs, an UPDATE, and a DELETE through `TxnManager`.
  const uint64_t ts1 =
      CommitRowPut(db->txn_manager(), *table, {Value::MakeInt4(1)},
                   {Value::MakeInt4(1), Value::MakeInt4(100)});
  const uint64_t ts2 =
      CommitRowPut(db->txn_manager(), *table, {Value::MakeInt4(2)},
                   {Value::MakeInt4(2), Value::MakeInt4(200)});
  ASSERT_GT(ts2, ts1);

  // Pin an active historical `REPEATABLE READ` snapshot at `ts2` BEFORE update
  // & delete!
  auto hist_txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                           AccessMode::READ_ONLY);
  EXPECT_EQ(hist_txn->read_ts(), ts2);

  // Update id=1 -> 150, delete id=2, insert id=3 -> 300.
  (void)CommitRowPut(db->txn_manager(), *table, {Value::MakeInt4(1)},
                     {Value::MakeInt4(1), Value::MakeInt4(150)});
  (void)CommitRowDelete(db->txn_manager(), *table, {Value::MakeInt4(2)});
  const uint64_t ts_latest =
      CommitRowPut(db->txn_manager(), *table, {Value::MakeInt4(3)},
                   {Value::MakeInt4(3), Value::MakeInt4(300)});

  // Cooperative `WaitForVisibleTs` catches up live via `ChangeStream`.
  auto wait_res = db->columnar_manager()->WaitForVisibleTs(
      table->table_id, table->columnar_replica->replica_id, ts_latest,
      /*timeout_ms=*/2000);
  ASSERT_TRUE(wait_res.ok());
  EXPECT_TRUE(wait_res.value());

  // Historical snapshot at `ts2` sees `(1, 100)` and `(2, 200)`!
  {
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {0, 1};
    req.txn = hist_txn.get();
    ASSERT_TRUE(sess.Open(req).ok());
    ASSERT_FALSE(sess.NeedsRowStoreFallback());
    auto rows = DrainColumnarSession(&sess);
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
      return a[0].GetInt4() < b[0].GetInt4();
    });
    ASSERT_EQ(rows.size(), 2u);
    EXPECT_EQ(rows[0][0].GetInt4(), 1);
    EXPECT_EQ(rows[0][1].GetInt4(), 100);
    EXPECT_EQ(rows[1][0].GetInt4(), 2);
    EXPECT_EQ(rows[1][1].GetInt4(), 200);
  }
  db->txn_manager()->Abort(hist_txn.get());

  // Latest snapshot sees `(1, 150)` and `(3, 300)`!
  {
    auto cur_txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                            AccessMode::READ_ONLY);
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {0, 1};
    req.txn = cur_txn.get();
    ASSERT_TRUE(sess.Open(req).ok());
    ASSERT_FALSE(sess.NeedsRowStoreFallback());
    auto rows = DrainColumnarSession(&sess);
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
      return a[0].GetInt4() < b[0].GetInt4();
    });
    ASSERT_EQ(rows.size(), 2u);
    EXPECT_EQ(rows[0][0].GetInt4(), 1);
    EXPECT_EQ(rows[0][1].GetInt4(), 150);
    EXPECT_EQ(rows[1][0].GetInt4(), 3);
    EXPECT_EQ(rows[1][1].GetInt4(), 300);
    db->txn_manager()->Abort(cur_txn.get());
  }

  // Trigger `RESYNC_REQUIRED` via `PublishOversized` after inserting row 4,
  // verifying automatic `ResetCursorToLatest` + clean snapshot rebuild!
  const uint64_t ts4 =
      CommitRowPut(db->txn_manager(), *table, {Value::MakeInt4(4)},
                   {Value::MakeInt4(4), Value::MakeInt4(400)});
  db->change_stream()->PublishOversized(ts4, ts4);
  ASSERT_TRUE(db->columnar_manager()->SyncTableNow(table->table_id).ok());

  auto rep = db->columnar_manager()->GetReplica(table->table_id);
  ASSERT_NE(rep, nullptr);
  EXPECT_GE(rep->applied_ts(), ts4);
  EXPECT_GE(rep->visible_ts(), ts4);

  {
    auto cur_txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                            AccessMode::READ_ONLY);
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {0, 1};
    req.txn = cur_txn.get();
    ASSERT_TRUE(sess.Open(req).ok());
    ASSERT_FALSE(sess.NeedsRowStoreFallback());
    auto rows = DrainColumnarSession(&sess);
    ASSERT_EQ(rows.size(), 3u);
    db->txn_manager()->Abort(cur_txn.get());
  }

  // Verify `ChangeOp::TRUNCATE` clears live rows while keeping old snapshots safe.
  const uint64_t pre_trunc_ts = db->txn_manager()->CurrentTimestamp();
  auto pre_trunc_txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                                AccessMode::READ_ONLY);
  auto pinned_before_trunc = rep->PinSnapshot();

  ChangeEvent trunc_ev;
  trunc_ev.table_id = table->table_id;
  trunc_ev.commit_ts = pre_trunc_ts + 1;
  trunc_ev.op = ChangeOp::TRUNCATE;
  ASSERT_TRUE(rep->ApplySingleEvent(trunc_ev).ok());

  EXPECT_EQ(rep->PinSnapshot()->segments.size(), 0u);
  // Old pinned snapshot remains valid until released.
  EXPECT_EQ(pinned_before_trunc->segments.size(), 1u);
  pinned_before_trunc.reset();
  db->txn_manager()->Abort(pre_trunc_txn.get());
}

// =============================================================================
// 4. Zero-WAL Startup Recovery: Tail Replay `(applied_ts, recovered_ts]` &
//    Automatic Full Rebuild on Corrupt Manifest / History Gap
// =============================================================================

TEST(ColumnarManagerTest, ZeroWalStartupRecoveryTailReplayAndFullRebuild) {
  TempDirGuard tmp("col_zero_wal_recovery");
  uint32_t table_id = 0;
  uint64_t replica_id = 0;
  std::string replica_dir;

  // Phase 1: Populate rows 1..5, flush manifest at `ts_flushed`, then commit
  // additional puts (6, 7), update (2 -> 222), and delete (4) directly into
  // RocksDB WITHOUT flushing the columnar manifest (simulating unclean crash!).
  {
    auto engine_res = RocksEngine::Open(tmp.Dir());
    ASSERT_TRUE(engine_res.ok());
    auto engine = std::move(engine_res).value();
    RootMemoryPool pool;
    TxnManager txn_mgr(engine.get(), /*sync_wal=*/false);
    ASSERT_TRUE(txn_mgr.init_status().ok());
    auto cat_res = Catalog::Load(engine.get(), /*sync_wal=*/false);
    ASSERT_TRUE(cat_res.ok());
    auto catalog = std::move(cat_res).value();

    auto table = CreateTableWithReplicaInCatalog(
        catalog.get(), &txn_mgr, "rec_tbl",
        {
            MakeCol(0, "id", LogicalType{TypeId::INT4}, /*nullable=*/false),
            MakeCol(1, "v", LogicalType{TypeId::INT4}, /*nullable=*/true),
        },
        {"id"});
    table_id = table->table_id;
    replica_id = table->columnar_replica->replica_id;

    ColumnarManager col_mgr(engine.get(), &txn_mgr, catalog.get(), &pool,
                            /*scheduler=*/nullptr);
    ASSERT_TRUE(col_mgr.OnReplicaCommitted(table).ok());
    replica_dir = col_mgr.ReplicaDirPath(replica_id);

    for (int32_t i = 1; i <= 5; ++i) {
      (void)CommitRowPut(&txn_mgr, *table, {Value::MakeInt4(i)},
                         {Value::MakeInt4(i), Value::MakeInt4(i * 10)});
    }
    ASSERT_TRUE(col_mgr.FlushAllReplicas().ok());
    const uint64_t flushed_ts = col_mgr.MinDurableAppliedTs();
    EXPECT_EQ(flushed_ts, txn_mgr.CurrentTimestamp());

    // Stop `col_mgr` BEFORE committing post-flush writes so `manifest.pb` stays
    // strictly at `flushed_ts` while RocksDB advances!
    col_mgr.Stop();

    // Commit post-flush tail mutations: PUT 6, PUT 7, UPDATE 2 -> 222, DELETE 4.
    (void)CommitRowPut(&txn_mgr, *table, {Value::MakeInt4(6)},
                       {Value::MakeInt4(6), Value::MakeInt4(60)});
    (void)CommitRowPut(&txn_mgr, *table, {Value::MakeInt4(7)},
                       {Value::MakeInt4(7), Value::MakeInt4(70)});
    (void)CommitRowPut(&txn_mgr, *table, {Value::MakeInt4(2)},
                       {Value::MakeInt4(2), Value::MakeInt4(222)});
    (void)CommitRowDelete(&txn_mgr, *table, {Value::MakeInt4(4)});

    // Plant an unowned orphan replica dir + stray `.tmp` file to verify cleanup.
    fs::create_directories(fs::path(tmp.Dir()) / "columnar" / "r_999999");
    {
      std::ofstream f(fs::path(tmp.Dir()) / "columnar" / "stray.tmp");
      f << "orphan";
    }
    {
      std::ofstream f(fs::path(replica_dir) / "seg_777.pax.tmp.1");
      f << "partial";
    }
  }

  // Phase 2: Reopen via `Database::Open()` -> `RecoverOnOpen()` replays
  // `(flushed_ts, recovered_ts]` via `ForEachRawDataDeltaInRange`!
  {
    DbConfig cfg;
    cfg.data_dir = tmp.Dir();
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();

    // Stray `.tmp` files and orphan `r_999999` directory must be removed.
    EXPECT_FALSE(fs::exists(fs::path(tmp.Dir()) / "columnar" / "r_999999"));
    EXPECT_FALSE(fs::exists(fs::path(tmp.Dir()) / "columnar" / "stray.tmp"));
    EXPECT_FALSE(fs::exists(fs::path(replica_dir) / "seg_777.pax.tmp.1"));

    auto tbl_res = db->catalog()->GetTableById(table_id);
    ASSERT_TRUE(tbl_res.ok());
    auto rep = db->columnar_manager()->GetReplica(table_id);
    ASSERT_NE(rep, nullptr);
    EXPECT_EQ(rep->applied_ts(), db->txn_manager()->CurrentTimestamp());

    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_ONLY);
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = tbl_res.value();
    req.projected_col_indices = {0, 1};
    req.txn = txn.get();
    ASSERT_TRUE(sess.Open(req).ok());
    ASSERT_FALSE(sess.NeedsRowStoreFallback());
    auto rows = DrainColumnarSession(&sess);
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
      return a[0].GetInt4() < b[0].GetInt4();
    });

    // Expected surviving rows: (1,10), (2,222), (3,30), (5,50), (6,60), (7,70).
    ASSERT_EQ(rows.size(), 6u);
    EXPECT_EQ(rows[0][0].GetInt4(), 1);
    EXPECT_EQ(rows[0][1].GetInt4(), 10);
    EXPECT_EQ(rows[1][0].GetInt4(), 2);
    EXPECT_EQ(rows[1][1].GetInt4(), 222);
    EXPECT_EQ(rows[2][0].GetInt4(), 3);
    EXPECT_EQ(rows[3][0].GetInt4(), 5);
    EXPECT_EQ(rows[4][0].GetInt4(), 6);
    EXPECT_EQ(rows[5][0].GetInt4(), 7);
    db->txn_manager()->Abort(txn.get());
  }

  // Phase 3: Corrupt `manifest.pb` and verify automatic full rebuild on reopen!
  {
    std::ofstream f(fs::path(replica_dir) / kColumnarManifestFilename,
                    std::ios::binary | std::ios::trunc);
    f << "corrupt_manifest_bytes!!!";
  }

  {
    DbConfig cfg;
    cfg.data_dir = tmp.Dir();
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();

    auto tbl_res = db->catalog()->GetTableById(table_id);
    ASSERT_TRUE(tbl_res.ok());
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_ONLY);
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = tbl_res.value();
    req.projected_col_indices = {0, 1};
    req.txn = txn.get();
    ASSERT_TRUE(sess.Open(req).ok());
    ASSERT_FALSE(sess.NeedsRowStoreFallback());
    auto rows = DrainColumnarSession(&sess);
    EXPECT_EQ(rows.size(), 6u);
    db->txn_manager()->Abort(txn.get());
  }

  // Phase 4: Advance `FullHistoryTsLow()` strictly past `manifest.applied_ts +
  // 1` and verify automatic full rebuild on reopen!
  {
    auto engine_res = RocksEngine::Open(tmp.Dir());
    ASSERT_TRUE(engine_res.ok());
    auto engine = std::move(engine_res).value();
    TxnManager txn_mgr(engine.get(), /*sync_wal=*/false);
    auto cat_res = Catalog::Load(engine.get(), /*sync_wal=*/false);
    ASSERT_TRUE(cat_res.ok());
    auto catalog = std::move(cat_res).value();
    auto tbl_res = catalog->GetTableById(table_id);
    ASSERT_TRUE(tbl_res.ok());

    // Commit 3 more rows without updating `manifest.pb`, then advance
    // `full_history_ts_low` beyond `old_applied_ts + 1`.
    for (int32_t i = 8; i <= 10; ++i) {
      (void)CommitRowPut(&txn_mgr, *tbl_res.value(), {Value::MakeInt4(i)},
                         {Value::MakeInt4(i), Value::MakeInt4(i * 10)});
    }
    const uint64_t new_ts = txn_mgr.CurrentTimestamp();
    ASSERT_TRUE(engine->AdvanceFullHistoryTsLow(new_ts).ok());
  }

  {
    DbConfig cfg;
    cfg.data_dir = tmp.Dir();
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();

    auto tbl_res = db->catalog()->GetTableById(table_id);
    ASSERT_TRUE(tbl_res.ok());
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_ONLY);
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = tbl_res.value();
    req.projected_col_indices = {0, 1};
    req.txn = txn.get();
    ASSERT_TRUE(sess.Open(req).ok());
    ASSERT_FALSE(sess.NeedsRowStoreFallback());
    auto rows = DrainColumnarSession(&sess);
    EXPECT_EQ(rows.size(), 9u);  // 6 previous + rows 8, 9, 10.
    db->txn_manager()->Abort(txn.get());
  }
}

// =============================================================================
// 5. Background Compactor: Purging `<= safe_gc_ts` While Preserving `> safe_gc_ts`
// =============================================================================

TEST(ColumnarManagerTest,
     CompactorPurgesOldDeletesAndPreservesActiveSnapshots) {
  TempDirGuard tmp("col_compactor");
  DbConfig cfg;
  cfg.data_dir = tmp.Dir();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto table = CreateTableWithReplicaInCatalog(
      db->catalog(), db->txn_manager(), "compact_tbl",
      {
          MakeCol(0, "id", LogicalType{TypeId::INT4}, /*nullable=*/false),
          MakeCol(1, "payload", LogicalType{TypeId::TEXT}, /*nullable=*/true),
      },
      {"id"});

  ASSERT_TRUE(db->columnar_manager()->OnReplicaCommitted(table).ok());

  // Produce 2 distinct `.pax` segments: seg1 (ids 1..5), seg2 (ids 6..10).
  for (int32_t i = 1; i <= 5; ++i) {
    (void)CommitRowPut(
        db->txn_manager(), *table, {Value::MakeInt4(i)},
        {Value::MakeInt4(i), Value::MakeText("p_" + std::to_string(i))});
  }
  ASSERT_TRUE(db->columnar_manager()->FlushReplica(table->table_id).ok());

  for (int32_t i = 6; i <= 10; ++i) {
    (void)CommitRowPut(
        db->txn_manager(), *table, {Value::MakeInt4(i)},
        {Value::MakeInt4(i), Value::MakeText("p_" + std::to_string(i))});
  }
  ASSERT_TRUE(db->columnar_manager()->FlushReplica(table->table_id).ok());

  auto rep = db->columnar_manager()->GetReplica(table->table_id);
  ASSERT_NE(rep, nullptr);
  EXPECT_EQ(rep->PinSnapshot()->segments.size(), 2u);

  // Delete ids 1, 2, 3 at `ts_old`.
  uint64_t ts_old = 0;
  for (int32_t i = 1; i <= 3; ++i) {
    ts_old = CommitRowDelete(db->txn_manager(), *table, {Value::MakeInt4(i)});
  }

  // Open an active historical `REPEATABLE READ` snapshot at `ts_old`!
  auto hist_txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                           AccessMode::READ_ONLY);
  EXPECT_EQ(hist_txn->read_ts(), ts_old);

  // Delete ids 6, 7 AFTER `ts_old` (`ts_new > ts_old`).
  uint64_t ts_new = 0;
  for (int32_t i = 6; i <= 7; ++i) {
    ts_new = CommitRowDelete(db->txn_manager(), *table, {Value::MakeInt4(i)});
  }
  ASSERT_GT(ts_new, ts_old);
  ASSERT_TRUE(db->columnar_manager()->FlushReplica(table->table_id).ok());

  // Pin an older `ReplicaSnapshot` to verify RAII deferred file unlink!
  auto pinned_pre_compact = rep->PinSnapshot();
  ASSERT_EQ(pinned_pre_compact->segments.size(), 2u);
  const std::string old_pax_path = pinned_pre_compact->segments[0]->pax_path;
  EXPECT_TRUE(fs::exists(old_pax_path));

  // Compact with `safe_gc_ts = ts_old`:
  //   - ids 1, 2, 3 (`del_ts <= ts_old`) MUST be physically purged!
  //   - ids 6, 7 (`del_ts = ts_new > ts_old`) MUST be preserved with their
  //     timestamped deletes intact!
  ASSERT_TRUE(db->columnar_manager()
                  ->CompactReplica(table->table_id, /*safe_gc_ts=*/ts_old,
                                   /*force=*/true)
                  .ok());

  EXPECT_EQ(rep->compaction_count(), 1u);
  auto post_compact = rep->PinSnapshot();
  ASSERT_EQ(post_compact->segments.size(), 1u);
  // 10 original - 3 purged = 7 physical rows (5 live + 2 preserved future deletes).
  EXPECT_EQ(post_compact->segments[0]->row_count, 7u);
  EXPECT_EQ(post_compact->segments[0]->delete_map->DeletedRowCount(), 2u);

  // Old `.pax` file stays alive while `pinned_pre_compact` is held, and is
  // unlinked automatically the instant the last reference drops!
  EXPECT_TRUE(fs::exists(old_pax_path));
  pinned_pre_compact.reset();
  EXPECT_FALSE(fs::exists(old_pax_path));

  // Historical `REPEATABLE READ` snapshot at `ts_old` STILL sees ids 4..10 (7 rows)!
  {
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {0};
    req.txn = hist_txn.get();
    ASSERT_TRUE(sess.Open(req).ok());
    auto rows = DrainColumnarSession(&sess);
    EXPECT_EQ(rows.size(), 7u);
  }
  db->txn_manager()->Abort(hist_txn.get());

  // Current snapshot at `ts_new` sees strictly 5 live rows (4, 5, 8, 9, 10)!
  {
    auto cur_txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                            AccessMode::READ_ONLY);
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {0};
    req.txn = cur_txn.get();
    ASSERT_TRUE(sess.Open(req).ok());
    auto rows = DrainColumnarSession(&sess);
    EXPECT_EQ(rows.size(), 5u);
    db->txn_manager()->Abort(cur_txn.get());
  }
}

// =============================================================================
// 11. Lock-Free Compaction Outside `mutate_mu_`: Concurrent Delete Carry-Over &
//     Concurrent DeltaStore Preservation
// =============================================================================

TEST(ColumnarManagerTest, LockFreeCompactionPreservesConcurrentDeletesAndPuts) {
  TempDirGuard tmp("col_lockfree_compact");
  DbConfig cfg;
  cfg.data_dir = tmp.Dir();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto table = CreateTableWithReplicaInCatalog(
      db->catalog(), db->txn_manager(), "lf_compact_tbl",
      {
          MakeCol(0, "id", LogicalType{TypeId::INT4}, /*nullable=*/false),
          MakeCol(1, "v", LogicalType{TypeId::INT4}, /*nullable=*/false),
      },
      {"id"});

  ASSERT_TRUE(db->columnar_manager()->OnReplicaCommitted(table).ok());

  // Flush 2 segments: seg1 (1..5), seg2 (6..10).
  for (int32_t i = 1; i <= 5; ++i) {
    (void)CommitRowPut(db->txn_manager(), *table, {Value::MakeInt4(i)},
                       {Value::MakeInt4(i), Value::MakeInt4(i * 10)});
  }
  ASSERT_TRUE(db->columnar_manager()->FlushReplica(table->table_id).ok());

  for (int32_t i = 6; i <= 10; ++i) {
    (void)CommitRowPut(db->txn_manager(), *table, {Value::MakeInt4(i)},
                       {Value::MakeInt4(i), Value::MakeInt4(i * 10)});
  }
  ASSERT_TRUE(db->columnar_manager()->FlushReplica(table->table_id).ok());

  // Delete ids 1, 2 before compaction (`safe_gc_ts = ts_old`).
  (void)CommitRowDelete(db->txn_manager(), *table, {Value::MakeInt4(1)});
  const uint64_t ts_old =
      CommitRowDelete(db->txn_manager(), *table, {Value::MakeInt4(2)});
  ASSERT_TRUE(db->columnar_manager()->FlushReplica(table->table_id).ok());

  // Pin an active historical snapshot at `ts_old` (where id=4 and id=8=80 are
  // STILL live!).
  auto hist_txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                           AccessMode::READ_ONLY);
  ASSERT_EQ(hist_txn->read_ts(), ts_old);

  // Run compaction with a deterministic hook between Phase 2 (I/O) and Phase 3
  // (commit): calling `SyncTableNow` right inside the hook proves `mutate_mu_`
  // is NOT held across Phase 2 AND exercises concurrent `DELETE` (id=4),
  // `UPDATE` (id=8 -> 888), and `INSERT` (id=11 -> 110) carry-over!
  uint64_t ts_concurrent = 0;
  ASSERT_TRUE(
      db->columnar_manager()
          ->CompactReplica(
              table->table_id, /*safe_gc_ts=*/ts_old, /*force=*/true,
              [&]() {
                (void)CommitRowDelete(db->txn_manager(), *table,
                                      {Value::MakeInt4(4)});
                (void)CommitRowPut(db->txn_manager(), *table,
                                   {Value::MakeInt4(8)},
                                   {Value::MakeInt4(8), Value::MakeInt4(888)});
                ts_concurrent = CommitRowPut(
                    db->txn_manager(), *table, {Value::MakeInt4(11)},
                    {Value::MakeInt4(11), Value::MakeInt4(110)});
                ASSERT_TRUE(
                    db->columnar_manager()->SyncTableNow(table->table_id).ok());
              })
          .ok());

  auto rep = db->columnar_manager()->GetReplica(table->table_id);
  ASSERT_NE(rep, nullptr);
  EXPECT_EQ(rep->compaction_count(), 1u);
  auto post_snap = rep->PinSnapshot();
  ASSERT_EQ(post_snap->segments.size(), 1u);
  // 10 original - 2 purged (1, 2) = 8 physical rows in compacted segment;
  // 2 concurrent deletes (id=4 deleted, id=8 updated) carried over!
  EXPECT_EQ(post_snap->segments[0]->row_count, 8u);
  EXPECT_EQ(post_snap->segments[0]->delete_map->DeletedRowCount(), 2u);

  // Historical `REPEATABLE READ` snapshot at `ts_old` STILL sees ids 3..10
  // with original values (`id=4 -> 40`, `id=8 -> 80`)!
  {
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {0, 1};
    req.txn = hist_txn.get();
    ASSERT_TRUE(sess.Open(req).ok());
    auto rows = DrainColumnarSession(&sess);
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
      return a[0].GetInt4() < b[0].GetInt4();
    });
    ASSERT_EQ(rows.size(), 8u);
    EXPECT_EQ(rows[1][0].GetInt4(), 4);
    EXPECT_EQ(rows[1][1].GetInt4(), 40);
    EXPECT_EQ(rows[5][0].GetInt4(), 8);
    EXPECT_EQ(rows[5][1].GetInt4(), 80);
  }
  db->txn_manager()->Abort(hist_txn.get());

  // Current snapshot at `ts_concurrent` sees 8 live rows:
  // (3,30), (5,50), (6,60), (7,70), (8,888), (9,90), (10,100), (11,110) —
  // id=4 is deleted, id=8 is 888, id=11 is 110!
  {
    auto cur_txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                            AccessMode::READ_ONLY);
    EXPECT_GE(cur_txn->read_ts(), ts_concurrent);
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {0, 1};
    req.txn = cur_txn.get();
    ASSERT_TRUE(sess.Open(req).ok());
    auto rows = DrainColumnarSession(&sess);
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
      return a[0].GetInt4() < b[0].GetInt4();
    });
    ASSERT_EQ(rows.size(), 8u);
    std::vector<std::pair<int32_t, int32_t>> actual;
    for (const auto& r : rows) {
      actual.emplace_back(r[0].GetInt4(), r[1].GetInt4());
    }
    const std::vector<std::pair<int32_t, int32_t>> expected = {
        {3, 30},  {5, 50}, {6, 60},   {7, 70},
        {8, 888}, {9, 90}, {10, 100}, {11, 110},
    };
    EXPECT_EQ(actual, expected);
    db->txn_manager()->Abort(cur_txn.get());
  }
}

TEST(ColumnarManagerTest,
     AppendOnlySegmentStreamCompactionAndTruncateRyowFilter) {
  TempDirGuard tmp("ao_stream_compact_ryow");
  DbConfig cfg;
  cfg.data_dir = tmp.Dir();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  // Create a concrete standalone `APPEND_ONLY` table with `columnar_order_by`
  // on column `ts` (`col_id = 0`) + hidden `_rowid`.
  CreateTableRequest creq;
  creq.schema_name = "public";
  creq.table_name = "ao_stream_tbl";
  creq.columns = {
      MakeCol(0, "ts", LogicalType{TypeId::INT4}, /*nullable=*/false),
      MakeCol(1, "val", LogicalType{TypeId::TEXT}, /*nullable=*/true),
  };
  creq.columnar_mode = ColumnarStorageMode::APPEND_ONLY;
  ColumnarStorageOptions opts;
  opts.order_by_col_ids = {0u};
  opts.order_by_desc = {false};
  creq.columnar_options = opts;

  {
    auto txn = db->txn_manager()->Begin();
    ASSERT_TRUE(db->catalog()->CreateTableInTxn(creq, txn.get()).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get(), db->catalog()).ok());
  }

  auto tbl = db->catalog()->GetTable("public", "ao_stream_tbl").value();
  ASSERT_TRUE(tbl->IsAppendOnly());
  ASSERT_TRUE(tbl->has_hidden_rowid);
  ASSERT_NE(tbl->pax_ledger_artifact_id, 0u);
  const uint64_t aid = tbl->pax_ledger_artifact_id;

  auto make_rowid_pk = [](int64_t rid) {
    std::string out;
    KeyCodec::EncodeValueAsc(Value::MakeInt8(rid), &out);
    return out;
  };

  auto stage_and_commit_batch = [&](int32_t ts_start, int32_t ts_step,
                                    int count, int64_t rowid_base,
                                    uint64_t* out_seg_id) {
    auto stream_res = db->columnar_manager()->OpenAppendOnlySegmentStream(
        tbl, aid, db->memory_pool());
    ASSERT_TRUE(stream_res.ok()) << stream_res.status().message();
    auto stream = std::move(stream_res).value();
    for (int i = 0; i < count; ++i) {
      const int32_t ts = ts_start + i * ts_step;
      const int64_t rid = rowid_base + i;
      const std::string pk = make_rowid_pk(rid);
      const std::vector<Value> row = {
          Value::MakeInt4(ts), Value::MakeText("v_" + std::to_string(ts)),
          Value::MakeInt8(rid)};
      ASSERT_TRUE(stream->AppendRow(pk, row).ok());
    }
    auto built_res = stream->FinishAll();
    ASSERT_TRUE(built_res.ok()) << built_res.status().message();
    ASSERT_EQ(built_res.value().size(), 1u);
    const BuiltColdSegment& seg = built_res.value()[0];
    EXPECT_TRUE(seg.meta.is_sorted);
    EXPECT_EQ(seg.meta.total_rows, static_cast<uint64_t>(count));

    auto txn = db->txn_manager()->Begin();
    StagedPaxSegmentOp op;
    op.op = PaxLedgerOpKind::REGISTER_SEGMENT;
    op.artifact_id = aid;
    op.segment_id = seg.segment_id;
    op.table_id = tbl->table_id;
    op.storage_id = tbl->effective_storage_id();
    op.pax_filename = seg.pax_filename;
    op.staging_file_path = seg.full_path;
    op.row_count = seg.meta.total_rows;
    op.file_size_bytes = seg.meta.file_size_bytes;
    op.is_sorted = seg.meta.is_sorted;
    op.uses_ledger_commit_ts = true;
    op.order_by_col_id = seg.meta.order_by_col_id;
    op.min_order_key = seg.meta.min_order_key;
    op.max_order_key = seg.meta.max_order_key;
    op.schema_version = tbl->schema_version;
    ASSERT_TRUE(txn->StagePaxSegmentOp(std::move(op)).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get(), db->catalog()).ok());
    *out_seg_id = seg.segment_id;
  };

  // 1. Write 3 overlapping sorted segments (descending input order) -> verify
  //    selective compaction merges strictly the first 2 segments into 1 sorted
  //    segment while leaving segment 3 untouched.
  uint64_t s1 = 0;
  uint64_t s2 = 0;
  uint64_t s3 = 0;
  ASSERT_NO_FATAL_FAILURE(
      stage_and_commit_batch(/*ts_start=*/300, -10, 10, 1, &s1));
  ASSERT_NO_FATAL_FAILURE(
      stage_and_commit_batch(/*ts_start=*/205, -10, 10, 100, &s2));
  ASSERT_NO_FATAL_FAILURE(
      stage_and_commit_batch(/*ts_start=*/50, -2, 5, 200, &s3));
  (void)s3;

  const uint64_t snap_ts = db->txn_manager()->CurrentTimestamp();
  const std::array<uint64_t, 2> compact_ids = {s1, s2};
  auto comp_res = db->columnar_manager()->BuildCompactedSegmentsFromSegmentIds(
      tbl, aid, compact_ids, snap_ts);
  ASSERT_TRUE(comp_res.ok()) << comp_res.status().message();
  ASSERT_EQ(comp_res.value().size(), 1u);
  EXPECT_EQ(comp_res.value()[0].meta.total_rows, 20u);
  EXPECT_TRUE(comp_res.value()[0].meta.is_sorted);

  // Clean up test compacted file (not registered in ledger).
  std::error_code rm_ec;
  fs::remove(comp_res.value()[0].full_path, rm_ec);

  // 2. Verify `AbortAndUnlinkAll()` leaves zero orphan files on disk.
  {
    auto stream = db->columnar_manager()
                      ->OpenAppendOnlySegmentStream(tbl, aid, db->memory_pool())
                      .value();
    const std::string pk = make_rowid_pk(999);
    const std::vector<Value> row = {
        Value::MakeInt4(999), Value::MakeText("aborted"), Value::MakeInt8(999)};
    ASSERT_TRUE(stream->AppendRow(pk, row).ok());
    stream->AbortAndUnlinkAll();
  }

  // 3. Verify `PinLedgerSegments` filters out pre-`TRUNCATE` RYOW segments
  //    whose `storage_id` is in `ddl_journal().dropped_data_prefixes()`, while
  //    keeping post-`TRUNCATE` RYOW segments carrying a fresh `storage_id`.
  {
    auto build_ryow_seg = [&](int32_t ts, int64_t rid) {
      auto strm = db->columnar_manager()
                      ->OpenAppendOnlySegmentStream(tbl, aid, db->memory_pool())
                      .value();
      const std::string pk = make_rowid_pk(rid);
      const std::vector<Value> row = {
          Value::MakeInt4(ts), Value::MakeText("ryow"), Value::MakeInt8(rid)};
      EXPECT_TRUE(strm->AppendRow(pk, row).ok());
      return strm->FinishAll().value()[0];
    };
    BuiltColdSegment pre_seg = build_ryow_seg(1111, 1001);
    BuiltColdSegment post_seg = build_ryow_seg(2222, 1002);

    auto txn = db->txn_manager()->Begin();
    auto make_op = [&](const BuiltColdSegment& b, uint32_t sid) {
      StagedPaxSegmentOp op;
      op.op = PaxLedgerOpKind::REGISTER_SEGMENT;
      op.artifact_id = aid;
      op.segment_id = b.segment_id;
      op.table_id = tbl->table_id;
      op.storage_id = sid;
      op.pax_filename = b.pax_filename;
      op.staging_file_path = b.full_path;
      op.row_count = b.meta.total_rows;
      op.file_size_bytes = b.meta.file_size_bytes;
      op.is_sorted = b.meta.is_sorted;
      op.uses_ledger_commit_ts = true;
      op.order_by_col_id = b.meta.order_by_col_id;
      op.min_order_key = b.meta.min_order_key;
      op.max_order_key = b.meta.max_order_key;
      op.schema_version = tbl->schema_version;
      return op;
    };

    const uint32_t old_sid = tbl->effective_storage_id();
    const uint32_t new_sid = old_sid + 100u;
    ASSERT_TRUE(txn->StagePaxSegmentOp(make_op(pre_seg, old_sid)).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());

    // Simulate `TRUNCATE`: drop `old_sid` prefix & retire committed segments.
    txn->ddl_journal().RecordDroppedTableDataPrefix(old_sid);
    for (const auto& ret :
         db->catalog()->pax_segment_ledger()->BuildRetireAllOpsForArtifact(
             aid)) {
      txn->ddl_journal().RecordPaxSegmentOp(ret);
    }

    ASSERT_TRUE(txn->StagePaxSegmentOp(make_op(post_seg, new_sid)).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());

    auto pinned_res = db->columnar_manager()->PinLedgerSegments(
        aid, txn->read_ts(), txn.get());
    ASSERT_TRUE(pinned_res.ok()) << pinned_res.status().message();
    ASSERT_EQ(pinned_res.value().size(), 1u);
    EXPECT_EQ(pinned_res.value()[0].entry.segment_id, post_seg.segment_id);

    db->txn_manager()->Abort(txn.get());
    EXPECT_FALSE(fs::exists(pre_seg.full_path));
    EXPECT_FALSE(fs::exists(post_seg.full_path));
  }
}

}  // namespace
}  // namespace rocksql
