// =============================================================================
// tests/unit/columnar_replica_residency_test.cpp — Columnar Replica Telemetry,
//                                                  Activation & Residency Tests
// =============================================================================
//
// Verifies `pg_catalog.rocksql_columnar_replicas`, parallel prebuilt replica
// activation, deferred drop reclamation, historical snapshot fallback,
// `MinDurableAppliedTs` pinning, orphan sweeps, and drop tombstones.
//
// Sibling suites: `columnar_manager_test.cpp` and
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
// 7. SQL Telemetry View: 18-Column `pg_catalog.rocksql_columnar_replicas`
// =============================================================================

TEST(ColumnarManagerTest, PgCatalogRocksqlColumnarReplicasView) {
  TempDirGuard tmp("col_pg_catalog_view");
  DbConfig cfg;
  cfg.data_dir = tmp.Dir();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto table = CreateTableWithReplicaInCatalog(
      db->catalog(), db->txn_manager(), "telemetry_tbl",
      {
          MakeCol(0, "id", LogicalType{TypeId::INT4}, /*nullable=*/false),
          MakeCol(1, "name", LogicalType{TypeId::TEXT}, /*nullable=*/true),
      },
      {"id"}, /*rg_rows=*/8192, ColumnarCompression::LZ4);

  ASSERT_TRUE(db->columnar_manager()->OnReplicaCommitted(table).ok());

  for (int32_t i = 1; i <= 5; ++i) {
    (void)CommitRowPut(
        db->txn_manager(), *table, {Value::MakeInt4(i)},
        {Value::MakeInt4(i), Value::MakeText("n" + std::to_string(i))});
  }
  ASSERT_TRUE(db->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());
  // Add 1 buffered delta row (unflushed) and 1 delete of an existing row.
  (void)CommitRowPut(db->txn_manager(), *table, {Value::MakeInt4(6)},
                     {Value::MakeInt4(6), Value::MakeText("n6")});
  (void)CommitRowDelete(db->txn_manager(), *table, {Value::MakeInt4(1)});
  ASSERT_TRUE(db->columnar_manager()->SyncAllNow().ok());

  auto session = db->CreateSession();
  auto res =
      session->Execute("SELECT * FROM pg_catalog.rocksql_columnar_replicas");
  ASSERT_TRUE(res.ok()) << res.status().message();
  ASSERT_EQ(res.value().size(), 1u);
  const QueryResult& qr = res.value()[0];

  const std::vector<std::string> expected_cols = {
      "table_id",
      "schema_name",
      "table_name",
      "replica_id",
      "state",
      "compression",
      "row_group_target_rows",
      "applied_ts",
      "visible_ts",
      "lag_ts",
      "segment_count",
      "row_group_count",
      "live_rows",
      "deleted_rows",
      "delta_rows",
      "compressed_bytes",
      "uncompressed_bytes",
      "compaction_count",
      "order_by",
      "sorted_segments",
      "ledger_segments",
  };
  std::vector<std::string> actual_cols;
  actual_cols.reserve(qr.columns.size());
  for (const ColumnSchema& col : qr.columns) {
    actual_cols.push_back(col.name);
  }
  ASSERT_EQ(actual_cols, expected_cols);
  ASSERT_EQ(qr.rows.size(), 1u);

  const auto& row = qr.rows[0];
  EXPECT_EQ(row[0].GetInt4(), static_cast<int32_t>(table->table_id));
  EXPECT_EQ(row[1].GetText(), "public");
  EXPECT_EQ(row[2].GetText(), "telemetry_tbl");
  EXPECT_EQ(row[3].GetInt8(),
            static_cast<int64_t>(table->columnar_replica->replica_id));
  EXPECT_EQ(row[4].GetText(), "READY");
  EXPECT_EQ(row[5].GetText(), "lz4");
  EXPECT_EQ(row[6].GetInt4(), 8192);
  EXPECT_GT(row[7].GetInt8(), 0);                 // applied_ts
  EXPECT_GE(row[8].GetInt8(), row[7].GetInt8());  // visible_ts >= applied_ts
  EXPECT_EQ(row[9].GetInt8(), 0);                 // lag_ts == 0 after sync
  EXPECT_EQ(row[10].GetInt8(), 1);                // segment_count
  EXPECT_EQ(row[11].GetInt8(), 1);                // row_group_count
  EXPECT_EQ(row[12].GetInt8(), 4);                // live_rows (5 - 1 deleted)
  EXPECT_EQ(row[13].GetInt8(), 1);                // deleted_rows
  EXPECT_EQ(row[14].GetInt8(), 2);  // delta_rows (1 PUT + 1 DELETE)
  EXPECT_GT(row[15].GetInt8(), 0);  // compressed_bytes
  EXPECT_GT(row[16].GetInt8(), 0);  // uncompressed_bytes
  EXPECT_EQ(row[17].GetInt8(), 0);  // compaction_count
}

// =============================================================================
// 8. Parallel Multi-Worker ColumnarScanSession, ActivatePrebuiltReplica &
//    DeferredDropQueue Columnar Directory Reclamation
// =============================================================================

TEST(ColumnarManagerTest, ParallelWorkersActivatePrebuiltAndDeferredReclaim) {
  TempDirGuard tmp("col_parallel_prebuilt");
  DbConfig cfg;
  cfg.data_dir = tmp.Dir();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto table = CreateTableWithReplicaInCatalog(
      db->catalog(), db->txn_manager(), "par_tbl",
      {
          MakeCol(0, "id", LogicalType{TypeId::INT4}, /*nullable=*/false),
          MakeCol(1, "v", LogicalType{TypeId::INT4}, /*nullable=*/false),
      },
      {"id"}, /*rg_rows=*/256, ColumnarCompression::ZSTD);

  // Pre-insert 1,000 rows BEFORE subscribing/building prebuilt replica.
  {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_WRITE);
    for (int32_t i = 0; i < 1000; ++i) {
      const std::string key = KeyCodec::EncodeTableLogicalKey(
          table->effective_storage_id(),
          std::vector<Value>{Value::MakeInt4(i)});
      const std::string val = RowCodec::EncodeLiveRow(
          table->schema_version,
          std::vector<Value>{Value::MakeInt4(i), Value::MakeInt4(i * 2)});
      ASSERT_TRUE(txn->BufferPut(key, val, WriteIntent::INSERT).ok());
    }
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
  }

  // Simulate online `ALTER TABLE SET (columnar_mode = 'replica')` backfill:
  // 1. Subscribe BEFORE opening backfill snapshot.
  ChangeStream::Subscription pre_sub =
      db->change_stream()->Subscribe({table->table_id});
  const uint64_t backfill_read_ts = db->txn_manager()->CurrentTimestamp();
  const std::string replica_dir = db->columnar_manager()->ReplicaDirPath(
      table->columnar_replica->replica_id);
  uint64_t next_seg_id = 1;
  auto segs_res = ColumnarReplica::BuildSnapshotSegmentsToDir(
      table, db->storage_access(), replica_dir,
      table->columnar_replica->replica_id, backfill_read_ts, &next_seg_id,
      /*generation=*/1, db->memory_pool());
  ASSERT_TRUE(segs_res.ok()) << segs_res.status().message();

  // 2. Commit concurrent OLTP writes during backfill AND force `RESYNC_REQUIRED`
  //    on `pre_sub` to test `ForEachRawDataDeltaInRange` tail fallback!
  (void)CommitRowPut(db->txn_manager(), *table, {Value::MakeInt4(1000)},
                     {Value::MakeInt4(1000), Value::MakeInt4(2000)});
  (void)CommitRowDelete(db->txn_manager(), *table, {Value::MakeInt4(0)});
  const uint64_t commit_ts = db->txn_manager()->CurrentTimestamp();
  db->change_stream()->PublishOversized(commit_ts, commit_ts);

  // 3. Activate prebuilt replica — preserves pre-written `.pax` and replays
  //    `(backfill_read_ts, commit_ts]` via `ForEachRawDataDeltaInRange`!
  ASSERT_TRUE(db->columnar_manager()
                  ->ActivatePrebuiltReplica(table, std::move(pre_sub),
                                            backfill_read_ts, commit_ts)
                  .ok());

  // 4. Scan across 4 parallel workers simultaneously with 1 RYOW insert!
  {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_WRITE);
    const std::string ryow_k = KeyCodec::EncodeTableLogicalKey(
        table->effective_storage_id(),
        std::vector<Value>{Value::MakeInt4(1001)});
    const std::string ryow_v = RowCodec::EncodeLiveRow(
        table->schema_version,
        std::vector<Value>{Value::MakeInt4(1001), Value::MakeInt4(2002)});
    ASSERT_TRUE(txn->BufferPut(ryow_k, ryow_v, WriteIntent::INSERT).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());

    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {0, 1};
    req.txn = txn.get();
    ASSERT_TRUE(sess.Open(req).ok());
    ASSERT_FALSE(sess.NeedsRowStoreFallback());
    const size_t nworkers = sess.RecommendedWorkers(4);
    EXPECT_EQ(nworkers, 4u);

    std::vector<std::vector<int32_t>> per_worker_ids(nworkers);
    std::vector<std::thread> threads;
    threads.reserve(nworkers);
    for (size_t w = 0; w < nworkers; ++w) {
      ASSERT_TRUE(sess.OpenWorker(w, nworkers).ok());
    }
    for (size_t w = 0; w < nworkers; ++w) {
      threads.emplace_back([&, w]() {
        DataChunk chunk;
        for (;;) {
          const Status st = sess.NextChunk(w, &chunk);
          EXPECT_TRUE(st.ok()) << st.message();
          if (chunk.size() == 0) {
            break;
          }
          for (size_t r = 0; r < chunk.size(); ++r) {
            const int32_t id = chunk.data(0).GetValue(r).GetInt4();
            const int32_t v = chunk.data(1).GetValue(r).GetInt4();
            EXPECT_EQ(v, id * 2);
            per_worker_ids[w].push_back(id);
          }
        }
        sess.CloseWorker(w);
      });
    }
    for (std::thread& th : threads) {
      th.join();
    }

    std::set<int32_t> all_ids;
    size_t total_seen = 0;
    for (const auto& vec : per_worker_ids) {
      total_seen += vec.size();
      all_ids.insert(vec.begin(), vec.end());
    }
    // 1..1001 (id=0 deleted, id=1000 replayed via tail, id=1001 via RYOW) = 1001 rows.
    EXPECT_EQ(total_seen, 1001u);
    EXPECT_EQ(all_ids.size(), 1001u);
    EXPECT_FALSE(all_ids.contains(0));
    EXPECT_TRUE(all_ids.contains(1000));
    EXPECT_TRUE(all_ids.contains(1001));
    db->txn_manager()->Abort(txn.get());
  }

  // 5. Verify `ReclaimRetiredReplicaDir` removes retired directory cleanly!
  EXPECT_TRUE(fs::exists(replica_dir));
  const uint64_t old_rid = table->columnar_replica->replica_id;
  db->columnar_manager()->OnReplicaDisabledOrDropped(table->table_id, old_rid);
  db->columnar_manager()->ReclaimRetiredReplicaDir(old_rid);
  EXPECT_FALSE(fs::exists(replica_dir));
}

// =============================================================================
// 9. Historical Snapshot Fallback Across TRUNCATE, Storage History &
//    `min_compatible_read_ts`
// =============================================================================

TEST(ColumnarManagerTest,
     HistoricalRepeatableReadAfterTruncateAndMinCompatibleTsFallsBack) {
  TempDirGuard tmp("col_hist_truncate_fallback");
  DbConfig cfg;
  cfg.data_dir = tmp.Dir();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto table = CreateTableWithReplicaInCatalog(
      db->catalog(), db->txn_manager(), "trunc_hist_tbl",
      {
          MakeCol(0, "id", LogicalType{TypeId::INT4}, /*nullable=*/false),
          MakeCol(1, "v", LogicalType{TypeId::INT4}, /*nullable=*/false),
      },
      {"id"});

  ASSERT_TRUE(db->columnar_manager()->OnReplicaCommitted(table).ok());

  const uint64_t ts1 =
      CommitRowPut(db->txn_manager(), *table, {Value::MakeInt4(1)},
                   {Value::MakeInt4(1), Value::MakeInt4(10)});
  ASSERT_TRUE(db->columnar_manager()->FlushReplica(table->table_id).ok());

  // Open a historical `REPEATABLE READ` snapshot BEFORE `ChangeOp::TRUNCATE`.
  auto hist_txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                           AccessMode::READ_ONLY);
  ASSERT_EQ(hist_txn->read_ts(), ts1);

  auto rep = db->columnar_manager()->GetReplica(table->table_id);
  ASSERT_NE(rep, nullptr);

  // Apply `ChangeOp::TRUNCATE` at `ts1 + 1` -> advances
  // `snapshot->min_visible_snapshot_ts` to `ts1 + 1`.
  ChangeEvent trunc_ev;
  trunc_ev.table_id = table->table_id;
  trunc_ev.commit_ts = ts1 + 1;
  trunc_ev.op = ChangeOp::TRUNCATE;
  ASSERT_TRUE(rep->ApplySingleEvent(trunc_ev).ok());
  EXPECT_EQ(rep->PinSnapshot()->min_visible_snapshot_ts, ts1 + 1);

  // Historical `REPEATABLE READ` scan at `read_ts = ts1 < ts1 + 1` MUST fall
  // back cleanly to RowStore instead of reading empty post-truncate segments!
  {
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {0, 1};
    req.txn = hist_txn.get();
    ASSERT_TRUE(sess.Open(req).ok());
    EXPECT_TRUE(sess.NeedsRowStoreFallback());
    EXPECT_TRUE(sess.Telemetry().fell_back_to_row_store);
  }

  // Also verify fallback when `table->min_compatible_read_ts > read_ts`.
  {
    auto incompatible_tbl = std::make_shared<TableCatalogEntry>(*table);
    incompatible_tbl->min_compatible_read_ts = ts1 + 5;
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = incompatible_tbl;
    req.projected_col_indices = {0, 1};
    req.txn = hist_txn.get();
    ASSERT_TRUE(sess.Open(req).ok());
    EXPECT_TRUE(sess.NeedsRowStoreFallback());
    EXPECT_TRUE(sess.Telemetry().fell_back_to_row_store);
  }

  // Also verify fallback when `effective_storage_id_for_read_ts(read_ts)`
  // resolves to a prior pre-truncate `storage_history` generation.
  {
    auto hist_sid_tbl = std::make_shared<TableCatalogEntry>(*table);
    hist_sid_tbl->storage_history.push_back(StorageGenerationEntry{
        .storage_id = 999999u,
        .replaced_commit_ts = ts1 + 1,
        .pending_commit_ts_stamp = false,
    });
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = hist_sid_tbl;
    req.projected_col_indices = {0, 1};
    req.txn = hist_txn.get();
    ASSERT_TRUE(sess.Open(req).ok());
    EXPECT_TRUE(sess.NeedsRowStoreFallback());
    EXPECT_TRUE(sess.Telemetry().fell_back_to_row_store);
  }

  db->txn_manager()->Abort(hist_txn.get());
}

// =============================================================================
// 12. ActivatePrebuiltReplica RESYNC_REQUIRED -> RebuildFromStorage Preserves
//     `next_segment_id` & `min_visible_snapshot_ts`, and `RegisterReplica`
//     Rejects Retired Replica IDs (Post-MDL TOCTOU Guard)
// =============================================================================

TEST(ColumnarManagerTest,
     ActivatePrebuiltRebuildPreservesSegmentIdMinVisibleTsAndRejectsRetired) {
  TempDirGuard tmp("col_prebuilt_rebuild_toctou");
  DbConfig cfg;
  cfg.data_dir = tmp.Dir();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();

  auto table = CreateTableWithReplicaInCatalog(
      db->catalog(), db->txn_manager(), "prebuilt_rebuild_t",
      {
          MakeCol(0, "id", LogicalType{TypeId::INT4}, false),
          MakeCol(1, "v", LogicalType{TypeId::INT4}, false),
      },
      {"id"}, /*rg_rows=*/256, ColumnarCompression::ZSTD);

  // Seed rows 1..5 before opening the pre-backfill subscription.
  for (int32_t i = 1; i <= 5; ++i) {
    (void)CommitRowPut(db->txn_manager(), *table, {Value::MakeInt4(i)},
                       {Value::MakeInt4(i), Value::MakeInt4(i * 10)});
  }

  ChangeStream::Subscription pre_sub =
      db->change_stream()->Subscribe({table->table_id});
  const uint64_t backfill_read_ts = db->txn_manager()->CurrentTimestamp();
  const uint64_t rid = table->columnar_replica->replica_id;
  const std::string replica_dir = db->columnar_manager()->ReplicaDirPath(rid);
  uint64_t next_seg_id = 1;
  auto segs_res = ColumnarReplica::BuildSnapshotSegmentsToDir(
      table, db->storage_access(), replica_dir, rid, backfill_read_ts,
      &next_seg_id, /*generation=*/1, db->memory_pool());
  ASSERT_TRUE(segs_res.ok()) << segs_res.status().message();
  ASSERT_EQ(next_seg_id, 2u);
  segs_res.value().clear();

  // Advance `FullHistoryTsLow()` strictly past `backfill_read_ts + 1` via
  // `VACUUM` while no snapshot is open, so a `RESYNC_REQUIRED` during
  // `ActivatePrebuiltReplica` MUST fall back to `RebuildFromStorage`.
  (void)CommitRowPut(db->txn_manager(), *table, {Value::MakeInt4(6)},
                     {Value::MakeInt4(6), Value::MakeInt4(60)});
  (void)CommitRowPut(db->txn_manager(), *table, {Value::MakeInt4(7)},
                     {Value::MakeInt4(7), Value::MakeInt4(70)});
  ASSERT_TRUE(db->RunVacuum().ok());
  ASSERT_GT(db->storage_access()->FullHistoryTsLow(), backfill_read_ts + 1);

  // Open a historical `REPEATABLE READ` snapshot BEFORE deleting id=1 and
  // forcing `RESYNC_REQUIRED` via `PublishOversized`.
  auto hist_rr = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                          AccessMode::READ_ONLY);
  ASSERT_NE(hist_rr, nullptr);

  (void)CommitRowDelete(db->txn_manager(), *table, {Value::MakeInt4(1)});
  const uint64_t commit_ts = db->txn_manager()->CurrentTimestamp();
  db->change_stream()->PublishOversized(commit_ts, commit_ts);

  // Activate prebuilt replica: hits `RESYNC_REQUIRED` -> `RebuildFromStorage`
  // (allocating `seg_2.pax` with `next_segment_id_ = 3` and advancing
  // `min_visible_snapshot_ts_ = commit_ts`).
  ASSERT_TRUE(db->columnar_manager()
                  ->ActivatePrebuiltReplica(table, std::move(pre_sub),
                                            backfill_read_ts, commit_ts)
                  .ok());

  auto active_rep = db->columnar_manager()->GetReplica(table->table_id);
  ASSERT_NE(active_rep, nullptr);
  const auto snap_after_activate = active_rep->PinSnapshot();
  ASSERT_EQ(snap_after_activate->segments.size(), 1u);
  const uint64_t rebuilt_seg_id = snap_after_activate->segments[0]->segment_id;
  EXPECT_GE(rebuilt_seg_id, 2u);
  EXPECT_GE(snap_after_activate->min_visible_snapshot_ts, commit_ts);

  // Historical `REPEATABLE READ` snapshot predating `RebuildFromStorage` MUST
  // cleanly request RowStore fallback (proving `min_visible_snapshot_ts` was
  // preserved on the registered live replica!).
  {
    ColumnarScanSession hist_sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {0, 1};
    req.txn = hist_rr.get();
    ASSERT_TRUE(hist_sess.Open(req).ok());
    EXPECT_TRUE(hist_sess.NeedsRowStoreFallback());
  }
  db->txn_manager()->Abort(hist_rr.get());

  // Subsequent write + `FlushReplica` MUST allocate a strictly higher
  // `segment_id > rebuilt_seg_id` without overwriting `seg_<rebuilt_seg_id>.pax`!
  (void)CommitRowPut(db->txn_manager(), *table, {Value::MakeInt4(8)},
                     {Value::MakeInt4(8), Value::MakeInt4(80)});
  ASSERT_TRUE(db->columnar_manager()->FlushReplica(table->table_id).ok());

  const auto snap_after_flush = active_rep->PinSnapshot();
  ASSERT_EQ(snap_after_flush->segments.size(), 2u);
  EXPECT_EQ(snap_after_flush->segments[0]->segment_id, rebuilt_seg_id);
  EXPECT_GT(snap_after_flush->segments[1]->segment_id, rebuilt_seg_id);

  // Scan all live rows (ids 2..8 = 7 rows) cleanly through `ColumnarScanSession`.
  {
    auto cur_txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                            AccessMode::READ_ONLY);
    ColumnarScanSession cur_sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {0, 1};
    req.txn = cur_txn.get();
    ASSERT_TRUE(cur_sess.Open(req).ok());
    ASSERT_FALSE(cur_sess.NeedsRowStoreFallback());
    auto rows = DrainColumnarSession(&cur_sess);
    EXPECT_EQ(rows.size(), 7u);
    db->txn_manager()->Abort(cur_txn.get());
  }

  // Post-MDL TOCTOU guard: once `OnReplicaDisabledOrDropped` retires `rid`, a
  // stale/delayed `RegisterReplica` for `rid` MUST be rejected instead of
  // installing a zombie replica!
  db->columnar_manager()->OnReplicaDisabledOrDropped(table->table_id, rid);
  EXPECT_EQ(db->columnar_manager()->GetReplica(table->table_id), nullptr);
  ASSERT_TRUE(db->columnar_manager()->OnReplicaCommitted(table).ok());
  EXPECT_EQ(db->columnar_manager()->GetReplica(table->table_id), nullptr);
}

// =============================================================================
// Control-Plane Durability & Safety Parity Tests
// =============================================================================

TEST(ColumnarManagerTest,
     MinDurableAppliedTsPinsBackfillingAndResyncingReplicas) {
  TempDirGuard tmp("col_min_ts_pin");
  DbConfig cfg;
  cfg.data_dir = tmp.Dir();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto table = CreateTableWithReplicaInCatalog(
      db->catalog(), db->txn_manager(), "pin_tbl",
      {
          MakeCol(0, "id", LogicalType{TypeId::INT4}, /*nullable=*/false),
          MakeCol(1, "v", LogicalType{TypeId::INT4}, /*nullable=*/false),
      },
      {"id"});
  ASSERT_TRUE(db->columnar_manager()->OnReplicaCommitted(table).ok());

  (void)CommitRowPut(db->txn_manager(), *table, {Value::MakeInt4(1)},
                     {Value::MakeInt4(1), Value::MakeInt4(10)});
  ASSERT_TRUE(db->columnar_manager()->FlushReplica(table->table_id).ok());

  auto rep = db->columnar_manager()->GetReplica(table->table_id);
  ASSERT_NE(rep, nullptr);
  const uint64_t expected_ts = rep->applied_ts();
  ASSERT_GT(expected_ts, 0u);
  EXPECT_EQ(db->columnar_manager()->MinDurableAppliedTs(), expected_ts);

  // BACKFILLING replicas MUST still pin `MinDurableAppliedTs()`.
  rep->SetStateForTest(ColumnarReplicaState::BACKFILLING);
  EXPECT_EQ(db->columnar_manager()->MinDurableAppliedTs(), expected_ts);

  // READY + `resyncing_` replicas MUST also pin `MinDurableAppliedTs()`.
  rep->SetStateForTest(ColumnarReplicaState::READY);
  rep->SetResyncing(true);
  EXPECT_EQ(db->columnar_manager()->MinDurableAppliedTs(), expected_ts);
  rep->SetResyncing(false);

  // DROPPING replicas MUST be excluded so GC can proceed.
  rep->MarkDropping();
  EXPECT_EQ(db->columnar_manager()->MinDurableAppliedTs(),
            std::numeric_limits<uint64_t>::max());
}

TEST(ColumnarManagerTest,
     ReclaimRetiredArtifactWaitsOnIoGateAndEvictsLedgerReaders) {
  TempDirGuard tmp("col_reclaim_io_gate");
  DbConfig cfg;
  cfg.data_dir = tmp.Dir();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  CreateTableRequest creq;
  creq.schema_name = "public";
  creq.table_name = "gate_tbl";
  creq.columns = {
      MakeCol(0, "id", LogicalType{TypeId::INT4}, /*nullable=*/false),
      MakeCol(1, "v", LogicalType{TypeId::INT4}, /*nullable=*/false),
  };
  creq.columnar_mode = ColumnarStorageMode::APPEND_ONLY;
  {
    auto txn = db->txn_manager()->Begin();
    auto cres = db->catalog()->CreateTableInTxn(creq, txn.get());
    ASSERT_TRUE(cres.ok()) << cres.status().message();
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get(), db->catalog()).ok());
  }
  auto tbl = db->catalog()->GetTable("public", "gate_tbl").value();
  const uint64_t aid = tbl->pax_ledger_artifact_id;
  const uint64_t other_aid = aid + 1000u;

  auto write_one_seg = [&](uint64_t target_aid) {
    auto strm_res = db->columnar_manager()->OpenAppendOnlySegmentStream(
        tbl, target_aid, db->memory_pool());
    EXPECT_TRUE(strm_res.ok()) << strm_res.status().message();
    auto strm = std::move(strm_res).value();
    std::string pk;
    KeyCodec::EncodeValueAsc(Value::MakeInt8(1), &pk);
    const std::vector<Value> row = {Value::MakeInt4(1), Value::MakeInt4(42),
                                    Value::MakeInt8(1)};
    EXPECT_TRUE(strm->AppendRow(pk, row).ok());
    auto segs_res = strm->FinishAll();
    EXPECT_TRUE(segs_res.ok()) << segs_res.status().message();
    return segs_res.value()[0];
  };

  const BuiltColdSegment seg = write_one_seg(aid);
  const BuiltColdSegment other_seg = write_one_seg(other_aid);
  const std::string dir_aid = db->columnar_manager()->ReplicaDirPath(aid);
  ASSERT_TRUE(fs::exists(dir_aid));

  // Populate `ledger_readers_` for both `aid` and `other_aid`, retaining only
  // `std::weak_ptr` handles so we can observe cache eviction directly.
  std::weak_ptr<PaxSegmentReader> weak_reader;
  std::weak_ptr<PaxSegmentReader> weak_other_reader;
  {
    auto r1 = db->columnar_manager()->OpenOrGetLedgerReader(aid, seg.segment_id,
                                                            seg.pax_filename);
    ASSERT_TRUE(r1.ok()) << r1.status().message();
    weak_reader = r1.value();

    auto r2 = db->columnar_manager()->OpenOrGetLedgerReader(
        other_aid, other_seg.segment_id, other_seg.pax_filename);
    ASSERT_TRUE(r2.ok()) << r2.status().message();
    weak_other_reader = r2.value();
  }
  ASSERT_FALSE(weak_reader.expired());
  ASSERT_FALSE(weak_other_reader.expired());

  // Acquire an active writer guard on `aid` before spawning reclaim.
  auto io_guard =
      db->columnar_manager()->artifact_io_gate()->TryBeginWrite(aid);
  ASSERT_TRUE(io_guard);

  std::atomic<bool> reclaim_done{false};
  std::thread reclaimer([&]() {
    db->columnar_manager()->ReclaimRetiredArtifact(aid);
    reclaim_done.store(true, std::memory_order_release);
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_FALSE(reclaim_done.load(std::memory_order_acquire));
  EXPECT_TRUE(fs::exists(dir_aid));
  EXPECT_FALSE(weak_reader.expired());

  // Release writer guard: reclaim must finish, evict `aid`'s reader only, and
  // unlink `dir_aid`.
  io_guard.Release();
  reclaimer.join();

  EXPECT_TRUE(reclaim_done.load(std::memory_order_acquire));
  EXPECT_FALSE(fs::exists(dir_aid));
  EXPECT_TRUE(weak_reader.expired());
  EXPECT_FALSE(weak_other_reader.expired());
}

TEST(ColumnarManagerTest,
     RecoverOnOpenSweepsOrphansViaAtomicFileAndRetainsDeferredDrop) {
  TempDirGuard tmp("col_recover_deferred_drop");
  const fs::path col_root = fs::path(tmp.Dir()) / "columnar";
  const fs::path orphan_dir = col_root / "r_999999";
  const fs::path pending_dir = col_root / "r_888888";
  const fs::path stray_tmp = col_root / "stray.tmp";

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

    fs::create_directories(orphan_dir);
    fs::create_directories(pending_dir);
    {
      std::ofstream f(stray_tmp);
      f << "partial";
    }
    {
      std::ofstream f(pending_dir / "keep.txt");
      f << "pending_drop";
    }

    // Persist a pending `DeferredDropQueue` entry referencing `r_888888`.
    DeferredDropQueue* drop_q = catalog->deferred_drop_queue();
    ASSERT_NE(drop_q, nullptr);
    StorageWriteBatch batch = engine->NewWriteBatch();
    DeferredDropEntry staged;
    ASSERT_TRUE(drop_q
                    ->StageDeferredDrop(
                        /*drop_ts=*/100, /*ranges=*/{}, &batch, &staged,
                        {RetiredSidecarArtifact{SidecarKind::COLUMNAR_REPLICA,
                                                888888u}})
                    .ok());
    ASSERT_TRUE(engine->WriteBatch(&batch, /*sync_wal=*/false).ok());
    drop_q->OnCommitted(std::move(staged));

    ColumnarManager col_mgr(engine.get(), &txn_mgr, catalog.get(), &pool,
                            /*scheduler=*/nullptr);
    ASSERT_TRUE(col_mgr.RecoverOnOpen().ok());
  }

  EXPECT_FALSE(fs::exists(orphan_dir));
  EXPECT_FALSE(fs::exists(stray_tmp));
  EXPECT_TRUE(fs::exists(pending_dir));
  EXPECT_TRUE(fs::exists(pending_dir / "keep.txt"));
}

TEST(ColumnarManagerTest,
     DropTableTombstoneFencesLateRegistrationAndAllowsDisableReenable) {
  TempDirGuard tmp("col_drop_tombstone");
  DbConfig cfg;
  cfg.data_dir = tmp.Dir();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto dropped_tbl = CreateTableWithReplicaInCatalog(
      db->catalog(), db->txn_manager(), "drop_fence_tbl",
      {
          MakeCol(0, "id", LogicalType{TypeId::INT4}, /*nullable=*/false),
      },
      {"id"});
  const uint64_t dropped_rid = dropped_tbl->columnar_replica->replica_id;

  // Deliver `DROP_TABLE` for `dropped_tbl`: future registration on that
  // `table_id` must be fenced even if a stale catalog handle is passed in.
  const SidecarDdlOp drop_op{
      .kind = SidecarKind::COLUMNAR_REPLICA,
      .action = SidecarDdlAction::DROP_TABLE,
      .table_id = dropped_tbl->table_id,
      .new_artifact_id = 0,
      .old_artifact_id = dropped_rid,
  };
  db->columnar_manager()->OnDdlOpsCommitted(std::span(&drop_op, 1),
                                            /*commit_ts=*/10);
  EXPECT_EQ(db->columnar_manager()->GetReplica(dropped_tbl->table_id), nullptr);

  // Even a brand-new `replica_id` on the dropped `table_id` must be rejected.
  auto new_rid_res = db->catalog()->AllocateSidecarArtifactId();
  ASSERT_TRUE(new_rid_res.ok());
  auto late_tbl = std::make_shared<TableCatalogEntry>(*dropped_tbl);
  late_tbl->columnar_replica->replica_id = new_rid_res.value();
  {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_WRITE);
    TableOverlayMutationFlags flags;
    flags.replica_only = true;
    flags.prebuilt_columnar_replica_activated = true;
    ASSERT_TRUE(db->catalog()
                    ->StageTableMutationInTxn(txn.get(), late_tbl, flags)
                    .ok());
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get(), db->catalog()).ok());
  }
  ASSERT_TRUE(db->columnar_manager()->OnReplicaCommitted(late_tbl).ok());
  EXPECT_EQ(db->columnar_manager()->GetReplica(dropped_tbl->table_id), nullptr);

  // Disable (`DISABLE_OR_DROP_REPLICA`) followed by re-enable on the SAME
  // `table_id` with a new `replica_id` MUST succeed.
  auto toggle_tbl = CreateTableWithReplicaInCatalog(
      db->catalog(), db->txn_manager(), "toggle_tbl",
      {
          MakeCol(0, "id", LogicalType{TypeId::INT4}, /*nullable=*/false),
      },
      {"id"});
  const uint64_t old_rid = toggle_tbl->columnar_replica->replica_id;
  ASSERT_TRUE(db->columnar_manager()->OnReplicaCommitted(toggle_tbl).ok());
  ASSERT_NE(db->columnar_manager()->GetReplica(toggle_tbl->table_id), nullptr);

  const SidecarDdlOp disable_op{
      .kind = SidecarKind::COLUMNAR_REPLICA,
      .action = SidecarDdlAction::DISABLE_OR_DROP_REPLICA,
      .table_id = toggle_tbl->table_id,
      .new_artifact_id = 0,
      .old_artifact_id = old_rid,
  };
  db->columnar_manager()->OnDdlOpsCommitted(std::span(&disable_op, 1),
                                            /*commit_ts=*/20);
  EXPECT_EQ(db->columnar_manager()->GetReplica(toggle_tbl->table_id), nullptr);

  auto reen_rid_res = db->catalog()->AllocateSidecarArtifactId();
  ASSERT_TRUE(reen_rid_res.ok());
  auto reen_tbl = std::make_shared<TableCatalogEntry>(*toggle_tbl);
  reen_tbl->columnar_replica->replica_id = reen_rid_res.value();
  {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_WRITE);
    TableOverlayMutationFlags flags;
    flags.replica_only = true;
    flags.prebuilt_columnar_replica_activated = true;
    ASSERT_TRUE(db->catalog()
                    ->StageTableMutationInTxn(txn.get(), reen_tbl, flags)
                    .ok());
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get(), db->catalog()).ok());
  }
  ASSERT_TRUE(db->columnar_manager()->OnReplicaCommitted(reen_tbl).ok());
  auto active = db->columnar_manager()->GetReplica(toggle_tbl->table_id);
  ASSERT_NE(active, nullptr);
  EXPECT_EQ(active->replica_id(), reen_rid_res.value());
}

}  // namespace
}  // namespace rocksql
