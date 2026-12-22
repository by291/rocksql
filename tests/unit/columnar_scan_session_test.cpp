// =============================================================================
// tests/unit/columnar_scan_session_test.cpp — Columnar ScanSession, Stage-1/2
//                                             Handoff & Tiered Scan Tests
// =============================================================================
//
// Verifies `ColumnarScanSession` SSI locking, ZoneMap/RF pruning, late
// materialization, zero-column `COUNT(*)`, O(1) `_commit_ts` skip,
// Stage-1 -> Stage-2 projected filter handoff, tiered cold scan merge/RYOW,
// and append-only three-layer scanning.
//
// Sibling suites: `columnar_manager_test.cpp` and
// `columnar_replica_residency_test.cpp`.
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
// 6. ColumnarScanSession: SSI Lock, ZoneMap + RF + Late Mat, COUNT(*), RYOW &
//    Fallback Guarantees
// =============================================================================

TEST(ColumnarManagerTest,
     ScanSessionSsiPruningLateMatCountStarRyowAndFallback) {
  TempDirGuard tmp("col_scan_session");
  DbConfig cfg;
  cfg.data_dir = tmp.Dir();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  // Small RowGroup target (1024 rows) so 3,000 rows span 3 RowGroups with clean
  // disjoint ZoneMaps on `k`.
  auto table = CreateTableWithReplicaInCatalog(
      db->catalog(), db->txn_manager(), "wide_t",
      {
          MakeCol(0, "id", LogicalType{TypeId::INT4}, /*nullable=*/false),
          MakeCol(1, "k", LogicalType{TypeId::INT4}, /*nullable=*/false),
          MakeCol(2, "wide_blob", LogicalType{TypeId::TEXT},
                  /*nullable=*/false),
      },
      {"id"}, /*rg_rows=*/1024, ColumnarCompression::NONE);

  ASSERT_TRUE(db->columnar_manager()->OnReplicaCommitted(table).ok());

  // Bulk-insert 3,000 rows in one transaction (`k = id`, wide 256-byte text).
  const std::string wide_str(256, 'W');
  {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_WRITE);
    for (int32_t i = 0; i < 3000; ++i) {
      const std::string key = KeyCodec::EncodeTableLogicalKey(
          table->effective_storage_id(),
          std::vector<Value>{Value::MakeInt4(i)});
      const std::string val = RowCodec::EncodeLiveRow(
          table->schema_version,
          std::vector<Value>{Value::MakeInt4(i), Value::MakeInt4(i),
                             Value::MakeText(wide_str)});
      ASSERT_TRUE(txn->BufferPut(key, val, WriteIntent::INSERT).ok());
    }
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
  }
  ASSERT_TRUE(db->columnar_manager()->FlushReplica(table->table_id).ok());

  // 6a. Mandatory `SERIALIZABLE` SSI range lock even when ZoneMaps prune 100%!
  {
    auto ssi_txn = db->txn_manager()->Begin(IsolationLevel::SERIALIZABLE,
                                            AccessMode::READ_WRITE);
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {0, 1};
    req.txn = ssi_txn.get();
    // Predicate `k = 999999` prunes all 3 RowGroups via ZoneMap.
    req.pushed_predicates = {
        MakePred(1, 1, LogicalType{TypeId::INT4}, ScanPredOp::EQ,
                 Value::MakeInt4(999999)),
    };
    ASSERT_TRUE(sess.Open(req).ok());
    ASSERT_FALSE(sess.NeedsRowStoreFallback());
    const auto rows = DrainColumnarSession(&sess);
    EXPECT_TRUE(rows.empty());
    const TableScanTelemetry t = sess.Telemetry();
    EXPECT_EQ(t.row_groups_total, 3u);
    EXPECT_EQ(t.row_groups_pruned_zonemap, 3u);

    // Verify `SsiManager` recorded the SIRead range lock for `ssi_txn`!
    const auto locks = db->txn_manager()->ssi_manager()->Snapshot();
    bool found_range_lock = false;
    for (const auto& lk : locks) {
      if (lk.txn_id == ssi_txn->txn_id() && lk.table_id == table->table_id) {
        found_range_lock = true;
        break;
      }
    }
    EXPECT_TRUE(found_range_lock);
    db->txn_manager()->Abort(ssi_txn.get());
  }

  // 6b. ZoneMap + Mini-Block Late Materialization skipping `wide_blob` I/O!
  uint64_t full_scan_bytes = 0;
  {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_ONLY);
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {0, 1, 2};
    req.txn = txn.get();
    ASSERT_TRUE(sess.Open(req).ok());
    const auto rows = DrainColumnarSession(&sess);
    EXPECT_EQ(rows.size(), 3000u);
    full_scan_bytes = sess.Telemetry().pax_bytes_read;
    db->txn_manager()->Abort(txn.get());
  }

  // Selective predicate hitting an empty gap inside RowGroup 1 via RF +
  // predicate skipping `wide_blob` completely via Late Materialization.
  {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_ONLY);
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {0, 1, 2};
    req.txn = txn.get();
    // Predicate `k >= 1024 AND k < 2048` prunes RG 0 and RG 2 via ZoneMap;
    // single-column RF rejects all rows inside RG 1 at Stage 1 so `wide_blob`
    // is NEVER read!
    req.pushed_predicates = {
        MakePred(1, 1, LogicalType{TypeId::INT4}, ScanPredOp::GE,
                 Value::MakeInt4(1024)),
        MakePred(1, 1, LogicalType{TypeId::INT4}, ScanPredOp::LT,
                 Value::MakeInt4(2048)),
    };
    PushedRuntimeFilter rf;
    rf.col_idx = 1;
    rf.col_id = 1;
    rf.eval_fn = [](const DataChunk& /*chunk*/, SelectionVector* sel,
                    uint32_t* count) {
      sel->indices.clear();
      *count = 0;
    };
    req.pushed_rfs = {std::move(rf)};

    ASSERT_TRUE(sess.Open(req).ok());
    const auto rows = DrainColumnarSession(&sess);
    EXPECT_TRUE(rows.empty());
    const TableScanTelemetry t = sess.Telemetry();
    EXPECT_EQ(t.row_groups_pruned_zonemap, 2u);
    EXPECT_GE(t.mini_blocks_skipped_late_mat, 1u);
    EXPECT_LT(t.pax_bytes_read * 10u, full_scan_bytes);
    db->txn_manager()->Abort(txn.get());
  }

  // 6c. Zero-column `COUNT(*)` (`projected_col_indices = {}`) with zero
  //     wide-column reads!
  {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_ONLY);
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {};
    req.txn = txn.get();
    ASSERT_TRUE(sess.Open(req).ok());
    ASSERT_TRUE(sess.OpenWorker(0, 1).ok());
    uint64_t total_count = 0;
    DataChunk chunk;
    for (;;) {
      ASSERT_TRUE(sess.NextChunk(0, &chunk).ok());
      if (chunk.size() == 0) {
        break;
      }
      EXPECT_EQ(chunk.column_count(), 0u);
      total_count += chunk.size();
    }
    sess.CloseWorker(0);
    EXPECT_EQ(total_count, 3000u);
    EXPECT_LT(sess.Telemetry().pax_bytes_read * 10u, full_scan_bytes);
    db->txn_manager()->Abort(txn.get());
  }

  // 6d. Halloween-safe RYOW overlay: committed-statement writes override `.pax`
  //     while uncommitted in-flight statement writes remain strictly invisible!
  {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_WRITE);
    // Committed statement 1: update id=10 -> k=1010, delete id=20, insert id=5000.
    {
      const std::string k10 = KeyCodec::EncodeTableLogicalKey(
          table->effective_storage_id(),
          std::vector<Value>{Value::MakeInt4(10)});
      const std::string v10 = RowCodec::EncodeLiveRow(
          table->schema_version,
          std::vector<Value>{Value::MakeInt4(10), Value::MakeInt4(1010),
                             Value::MakeText("ryow_upd")});
      ASSERT_TRUE(txn->BufferPut(k10, v10, WriteIntent::UPDATE_OR_DELETE).ok());

      const std::string k20 = KeyCodec::EncodeTableLogicalKey(
          table->effective_storage_id(),
          std::vector<Value>{Value::MakeInt4(20)});
      ASSERT_TRUE(txn->BufferDelete(k20).ok());

      const std::string k5000 = KeyCodec::EncodeTableLogicalKey(
          table->effective_storage_id(),
          std::vector<Value>{Value::MakeInt4(5000)});
      const std::string v5000 = RowCodec::EncodeLiveRow(
          table->schema_version,
          std::vector<Value>{Value::MakeInt4(5000), Value::MakeInt4(5000),
                             Value::MakeText("ryow_ins")});
      ASSERT_TRUE(txn->BufferPut(k5000, v5000, WriteIntent::INSERT).ok());
      ASSERT_TRUE(txn->CommitStatement().ok());
    }

    // In-flight statement 2 (NOT promoted via `CommitStatement()`): insert id=6000.
    // Must be invisible during scan (Halloween immunity)!
    {
      const std::string k6000 = KeyCodec::EncodeTableLogicalKey(
          table->effective_storage_id(),
          std::vector<Value>{Value::MakeInt4(6000)});
      const std::string v6000 = RowCodec::EncodeLiveRow(
          table->schema_version,
          std::vector<Value>{Value::MakeInt4(6000), Value::MakeInt4(6000),
                             Value::MakeText("halloween_invisible")});
      ASSERT_TRUE(txn->BufferPut(k6000, v6000, WriteIntent::INSERT).ok());
    }

    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {0, 1};
    req.txn = txn.get();
    ASSERT_TRUE(sess.Open(req).ok());
    ASSERT_FALSE(sess.NeedsRowStoreFallback());
    const auto rows = DrainColumnarSession(&sess);
    // 3000 - 1 deleted (20) + 1 inserted (5000) = 3000 rows (6000 NOT visible!).
    EXPECT_EQ(rows.size(), 3000u);

    bool saw_10_updated = false;
    bool saw_20 = false;
    bool saw_5000 = false;
    bool saw_6000 = false;
    for (const auto& r : rows) {
      const int32_t id = r[0].GetInt4();
      const int32_t k = r[1].GetInt4();
      if (id == 10 && k == 1010)
        saw_10_updated = true;
      if (id == 20)
        saw_20 = true;
      if (id == 5000 && k == 5000)
        saw_5000 = true;
      if (id == 6000)
        saw_6000 = true;
    }
    EXPECT_TRUE(saw_10_updated);
    EXPECT_FALSE(saw_20);
    EXPECT_TRUE(saw_5000);
    EXPECT_FALSE(saw_6000);
    db->txn_manager()->Abort(txn.get());
  }

  // 6e. Oversized RYOW (`> 65,536` entries) triggers clean fallback signal!
  {
    auto big_txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                            AccessMode::READ_WRITE);
    const std::string small_val = RowCodec::EncodeLiveRow(
        table->schema_version,
        std::vector<Value>{Value::MakeInt4(0), Value::MakeInt4(0),
                           Value::MakeText("x")});
    for (int32_t i = 0; i < 65537; ++i) {
      const std::string key = KeyCodec::EncodeTableLogicalKey(
          table->effective_storage_id(),
          std::vector<Value>{Value::MakeInt4(100000 + i)});
      ASSERT_TRUE(big_txn->BufferPut(key, small_val, WriteIntent::INSERT).ok());
    }
    ASSERT_TRUE(big_txn->CommitStatement().ok());

    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {0};
    req.txn = big_txn.get();
    ASSERT_TRUE(sess.Open(req).ok());
    EXPECT_TRUE(sess.NeedsRowStoreFallback());
    EXPECT_TRUE(sess.Telemetry().fell_back_to_row_store);
    db->txn_manager()->Abort(big_txn.get());
  }

  // 6f. Dropping replica triggers clean fallback signal!
  {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_ONLY);
    db->columnar_manager()->OnReplicaDisabledOrDropped(
        table->table_id, table->columnar_replica->replica_id);
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {0};
    req.txn = txn.get();
    req.catchup_timeout_ms = 0;
    ASSERT_TRUE(sess.Open(req).ok());
    EXPECT_TRUE(sess.NeedsRowStoreFallback());
    EXPECT_TRUE(sess.Telemetry().fell_back_to_row_store);
    db->txn_manager()->Abort(txn.get());
  }
}

// =============================================================================
// 10. Zero-Column Scan (`SELECT COUNT(*)`) With Single-Column & Composite RFs
// =============================================================================

TEST(ColumnarManagerTest, ZeroColumnScanWithSingleAndCompositeRuntimeFilters) {
  TempDirGuard tmp("col_zero_col_rf");
  DbConfig cfg;
  cfg.data_dir = tmp.Dir();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto table = CreateTableWithReplicaInCatalog(
      db->catalog(), db->txn_manager(), "zero_col_rf_tbl",
      {
          MakeCol(0, "id", LogicalType{TypeId::INT4}, /*nullable=*/false),
          MakeCol(1, "tag", LogicalType{TypeId::TEXT}, /*nullable=*/false),
      },
      {"id"});

  ASSERT_TRUE(db->columnar_manager()->OnReplicaCommitted(table).ok());

  // 1..10 flushed into `.pax` segment.
  for (int32_t i = 1; i <= 10; ++i) {
    (void)CommitRowPut(db->txn_manager(), *table, {Value::MakeInt4(i)},
                       {Value::MakeInt4(i), Value::MakeText("pax")});
  }
  ASSERT_TRUE(db->columnar_manager()->FlushReplica(table->table_id).ok());

  // 11..15 buffered in `DeltaStore` (unflushed).
  for (int32_t i = 11; i <= 15; ++i) {
    (void)CommitRowPut(db->txn_manager(), *table, {Value::MakeInt4(i)},
                       {Value::MakeInt4(i), Value::MakeText("delta")});
  }
  ASSERT_TRUE(db->columnar_manager()->SyncTableNow(table->table_id).ok());

  // 16..20 uncommitted in `RYOW` (`CommitStatement()`).
  auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                      AccessMode::READ_WRITE);
  for (int32_t i = 16; i <= 20; ++i) {
    const std::string key = KeyCodec::EncodeTableLogicalKey(
        table->effective_storage_id(), std::vector<Value>{Value::MakeInt4(i)});
    const std::string val = RowCodec::EncodeLiveRow(
        table->schema_version,
        std::vector<Value>{Value::MakeInt4(i), Value::MakeText("ryow")});
    ASSERT_TRUE(txn->BufferPut(key, val, WriteIntent::INSERT).ok());
  }
  ASSERT_TRUE(txn->CommitStatement().ok());

  // 10a. Single-column RF on `id` (`id % 2 == 0`) with ZERO projected columns!
  //      Must filter `.pax` (5), `DeltaStore` (2), AND `RYOW` (3) -> 10 total!
  {
    PushedRuntimeFilter even_rf;
    even_rf.col_idx = 0;
    even_rf.col_id = 0;
    even_rf.eval_fn = [](const DataChunk& chunk, SelectionVector* sel,
                         uint32_t* count) {
      ASSERT_EQ(chunk.column_count(), 1u);
      UnifiedVectorFormat uf;
      chunk.data(0).ToUnifiedFormat(chunk.size(), &uf);
      const auto* data = uf.GetData<int32_t>();
      SelectionVector next_sel;
      next_sel.indices.reserve(*count);
      for (uint32_t i = 0; i < *count; ++i) {
        const uint32_t row = sel->empty() ? i : sel->get_index(i);
        const uint32_t phys = uf.get_index(row);
        if (uf.IsValid(phys) && (data[phys] % 2 == 0)) {
          next_sel.indices.push_back(row);
        }
      }
      *count = static_cast<uint32_t>(next_sel.indices.size());
      sel->indices = std::move(next_sel.indices);
    };

    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {};
    req.txn = txn.get();
    req.pushed_rfs = {std::move(even_rf)};
    ASSERT_TRUE(sess.Open(req).ok());
    ASSERT_FALSE(sess.NeedsRowStoreFallback());

    ASSERT_TRUE(sess.OpenWorker(0, 1).ok());
    uint64_t total_count = 0;
    DataChunk out;
    for (;;) {
      ASSERT_TRUE(sess.NextChunk(0, &out).ok());
      if (out.size() == 0) {
        break;
      }
      EXPECT_EQ(out.column_count(), 0u);
      total_count += out.size();
    }
    sess.CloseWorker(0);

    EXPECT_EQ(total_count, 10u);
    const TableScanTelemetry t = sess.Telemetry();
    EXPECT_EQ(t.rows_filtered_rf, 10u);
    EXPECT_EQ(t.delta_rows_merged, 2u);
  }

  // 10b. Composite RF (`col_idx == kCompositeColSentinel`) on zero-column scan
  //      cleanly signals RowStore fallback.
  {
    PushedRuntimeFilter comp_rf;
    comp_rf.col_idx = PushedRuntimeFilter::kCompositeColSentinel;
    comp_rf.col_id = PushedRuntimeFilter::kCompositeColSentinel;
    comp_rf.eval_fn = [](const DataChunk&, SelectionVector*, uint32_t*) {
    };

    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {};
    req.txn = txn.get();
    req.pushed_rfs = {std::move(comp_rf)};
    ASSERT_TRUE(sess.Open(req).ok());
    EXPECT_TRUE(sess.NeedsRowStoreFallback());
    EXPECT_TRUE(sess.Telemetry().fell_back_to_row_store);
  }

  db->txn_manager()->Abort(txn.get());
}

// =============================================================================
// 13. ColumnarScanSession: O(1) `_commit_ts` Skip, `rf_chunk` Swap, and
//     Multi-Group Stage-1 -> Stage-2 Projected Filter Column Handoff
// =============================================================================

TEST(ColumnarManagerTest,
     ScanSessionSkipsCommitTsAndRespectsHistoricalSnapshotsAndDeletes) {
  TempDirGuard tmp("col_skip_commit_ts");
  DbConfig cfg;
  cfg.data_dir = tmp.Dir();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto table = CreateTableWithReplicaInCatalog(
      db->catalog(), db->txn_manager(), "commit_ts_skip_tbl",
      {
          MakeCol(0, "id", LogicalType{TypeId::INT4}, /*nullable=*/false),
          MakeCol(1, "v", LogicalType{TypeId::INT8}, /*nullable=*/false),
      },
      {"id"}, /*rg_rows=*/65536, ColumnarCompression::ZSTD);

  ASSERT_TRUE(db->columnar_manager()->OnReplicaCommitted(table).ok());

  // Batch 1: insert rows 0..199 at `ts_10`.
  {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_WRITE);
    for (int32_t i = 0; i < 200; ++i) {
      const std::string key = KeyCodec::EncodeTableLogicalKey(
          table->effective_storage_id(),
          std::vector<Value>{Value::MakeInt4(i)});
      const std::string val = RowCodec::EncodeLiveRow(
          table->schema_version,
          std::vector<Value>{Value::MakeInt4(i), Value::MakeInt8(i * 10LL)});
      ASSERT_TRUE(txn->BufferPut(key, val, WriteIntent::INSERT).ok());
    }
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
  }
  const uint64_t ts_10 = db->txn_manager()->CurrentTimestamp();

  // Pin a historical snapshot at `ts_15 = ts_10` before batch 2 commits.
  auto hist_txn_15 = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                              AccessMode::READ_ONLY);
  ASSERT_EQ(hist_txn_15->read_ts(), ts_10);

  // Batch 2: insert rows 200..399 at `ts_20 > ts_10`.
  {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_WRITE);
    for (int32_t i = 200; i < 400; ++i) {
      const std::string key = KeyCodec::EncodeTableLogicalKey(
          table->effective_storage_id(),
          std::vector<Value>{Value::MakeInt4(i)});
      const std::string val = RowCodec::EncodeLiveRow(
          table->schema_version,
          std::vector<Value>{Value::MakeInt4(i), Value::MakeInt8(i * 10LL)});
      ASSERT_TRUE(txn->BufferPut(key, val, WriteIntent::INSERT).ok());
    }
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
  }
  const uint64_t ts_20 = db->txn_manager()->CurrentTimestamp();
  ASSERT_GT(ts_20, ts_10);

  ASSERT_TRUE(db->columnar_manager()->FlushReplica(table->table_id).ok());

  auto rep = db->columnar_manager()->GetReplica(table->table_id);
  ASSERT_NE(rep, nullptr);
  auto snap = rep->PinSnapshot();
  ASSERT_EQ(snap->segments.size(), 1u);
  const auto& reader = *snap->segments[0]->reader;
  ASSERT_EQ(reader.Footer().max_commit_ts, ts_20);
  const ColumnChunkMeta* commit_ts_meta =
      reader.FindColumn(0, kSystemCommitTsColId);
  ASSERT_NE(commit_ts_meta, nullptr);
  ASSERT_EQ(commit_ts_meta->mini_blocks.size(), 1u);
  const uint64_t commit_ts_bytes =
      commit_ts_meta->mini_blocks[0].compressed_size;
  ASSERT_GT(commit_ts_bytes, 0u);

  // Direct `SegmentDeleteMap::FilterVisibleMiniBlockRows` null-`commit_ts`
  // checks (empty map vs non-empty map).
  {
    SegmentDeleteMap local_del_map;
    SelectionVector sel;
    uint32_t out_count = 0;
    sel.indices = {99u};
    local_del_map.FilterVisibleMiniBlockRows(
        /*base_row_id=*/0, /*row_count=*/10, /*commit_ts=*/nullptr,
        /*read_ts=*/100, &sel, &out_count);
    EXPECT_TRUE(sel.empty());
    EXPECT_EQ(out_count, 10u);

    local_del_map.MarkRowDeleted(2, 50);
    local_del_map.MarkRowDeleted(7, 150);
    local_del_map.FilterVisibleMiniBlockRows(
        /*base_row_id=*/0, /*row_count=*/10, /*commit_ts=*/nullptr,
        /*read_ts=*/100, &sel, &out_count);
    EXPECT_EQ(out_count, 9u);
    EXPECT_EQ(sel.indices, (std::vector<uint32_t>{0, 1, 3, 4, 5, 6, 7, 8, 9}));
  }

  // Pin `txn_25` (`read_ts >= max_commit_ts`, before deletes).
  auto txn_25 = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                         AccessMode::READ_ONLY);
  ASSERT_GE(txn_25->read_ts(), ts_20);

  // Scan at historical snapshot `read_ts = ts_10 < max_commit_ts`: must decode
  // `_commit_ts` and return only batch 1 (200 rows).
  uint64_t bytes_at_15 = 0;
  {
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {0, 1};
    req.txn = hist_txn_15.get();
    ASSERT_TRUE(sess.Open(req).ok());
    ASSERT_FALSE(sess.NeedsRowStoreFallback());
    auto rows = DrainColumnarSession(&sess);
    ASSERT_EQ(rows.size(), 200u);
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
      return a[0].GetInt4() < b[0].GetInt4();
    });
    for (int32_t i = 0; i < 200; ++i) {
      EXPECT_EQ(rows[i][0].GetInt4(), i);
      EXPECT_EQ(rows[i][1].GetInt8(), i * 10LL);
    }
    bytes_at_15 = sess.Telemetry().pax_bytes_read;
  }

  // Scan at `read_ts >= max_commit_ts` (no deletes): returns all 400 rows and
  // skips `_commit_ts` I/O completely!
  uint64_t bytes_at_25 = 0;
  {
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {0, 1};
    req.txn = txn_25.get();
    ASSERT_TRUE(sess.Open(req).ok());
    ASSERT_FALSE(sess.NeedsRowStoreFallback());
    auto rows = DrainColumnarSession(&sess);
    ASSERT_EQ(rows.size(), 400u);
    bytes_at_25 = sess.Telemetry().pax_bytes_read;
    EXPECT_LT(bytes_at_25, bytes_at_15);
    EXPECT_EQ(bytes_at_15 - bytes_at_25, commit_ts_bytes);
  }

  // Soft-delete all even rows (`id % 2 == 0`) at `ts_30 > txn_25->read_ts()`.
  {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_WRITE);
    for (int32_t i = 0; i < 400; i += 2) {
      const std::string key = KeyCodec::EncodeTableLogicalKey(
          table->effective_storage_id(),
          std::vector<Value>{Value::MakeInt4(i)});
      ASSERT_TRUE(txn->BufferDelete(key).ok());
    }
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
  }
  const uint64_t ts_30 = db->txn_manager()->CurrentTimestamp();
  ASSERT_GT(ts_30, txn_25->read_ts());
  ASSERT_TRUE(db->columnar_manager()->FlushReplica(table->table_id).ok());

  // Scan at `read_ts = txn_25->read_ts()` after deletes exist in `delete_map`:
  // all 400 rows still visible AND `_commit_ts` I/O still skipped!
  {
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {0, 1};
    req.txn = txn_25.get();
    ASSERT_TRUE(sess.Open(req).ok());
    ASSERT_FALSE(sess.NeedsRowStoreFallback());
    auto rows = DrainColumnarSession(&sess);
    EXPECT_EQ(rows.size(), 400u);
    EXPECT_EQ(sess.Telemetry().pax_bytes_read, bytes_at_25);
  }

  // Scan at `read_ts = txn_35->read_ts() >= ts_30`: deleted even rows hidden
  // via `commit_ts == nullptr` path AND `_commit_ts` I/O still skipped!
  {
    auto txn_35 = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                           AccessMode::READ_ONLY);
    ASSERT_GE(txn_35->read_ts(), ts_30);
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {0, 1};
    req.txn = txn_35.get();
    ASSERT_TRUE(sess.Open(req).ok());
    ASSERT_FALSE(sess.NeedsRowStoreFallback());
    auto rows = DrainColumnarSession(&sess);
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
      return a[0].GetInt4() < b[0].GetInt4();
    });
    ASSERT_EQ(rows.size(), 200u);
    for (int32_t idx = 0; idx < 200; ++idx) {
      const int32_t expected_id = idx * 2 + 1;
      EXPECT_EQ(rows[idx][0].GetInt4(), expected_id);
      EXPECT_EQ(rows[idx][1].GetInt8(), expected_id * 10LL);
    }
    EXPECT_LT(sess.Telemetry().pax_bytes_read, bytes_at_15);
    EXPECT_EQ(sess.Telemetry().pax_bytes_read, bytes_at_25);
    db->txn_manager()->Abort(txn_35.get());
  }

  snap.reset();
  db->txn_manager()->Abort(hist_txn_15.get());
  db->txn_manager()->Abort(txn_25.get());
}

TEST(ColumnarManagerTest, ScanSessionMultiPredicateStage1ToStage2Handoff) {
  TempDirGuard tmp("col_stage1_stage2_handoff");
  DbConfig cfg;
  cfg.data_dir = tmp.Dir();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto table = CreateTableWithReplicaInCatalog(
      db->catalog(), db->txn_manager(), "handoff_tbl",
      {
          MakeCol(0, "id", LogicalType{TypeId::INT8}, /*nullable=*/false),
          MakeCol(1, "k1", LogicalType{TypeId::INT4}, /*nullable=*/true),
          MakeCol(2, "k2", LogicalType{TypeId::TEXT}, /*nullable=*/true),
          MakeCol(3, "payload", LogicalType{TypeId::TEXT}, /*nullable=*/true),
      },
      {"id"}, /*rg_rows=*/65536, ColumnarCompression::ZSTD);

  ASSERT_TRUE(db->columnar_manager()->OnReplicaCommitted(table).ok());

  // Insert 5,000 rows spanning 2 Mini-Blocks (4096 + 904), including NULLs in
  // `k1` and `k2` and heap-allocated TEXT payloads.
  constexpr int64_t kNumRows = 5000;
  auto make_k2 = [](int64_t i) -> Value {
    if (i % 41 == 0) {
      return Value::Null(TypeId::TEXT);
    }
    return Value::MakeText("k2_" + std::to_string(i % 10) + "_" +
                           std::string(24, static_cast<char>('a' + (i % 26))));
  };
  auto make_payload = [](int64_t i) -> Value {
    return Value::MakeText("pay_" + std::to_string(i) + "_" +
                           std::string(40, static_cast<char>('A' + (i % 26))));
  };

  {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_WRITE);
    for (int64_t i = 0; i < kNumRows; ++i) {
      const std::string key = KeyCodec::EncodeTableLogicalKey(
          table->effective_storage_id(),
          std::vector<Value>{Value::MakeInt8(i)});
      const Value k1_val = (i % 37 == 0)
                               ? Value::Null(TypeId::INT4)
                               : Value::MakeInt4(static_cast<int32_t>(i % 20));
      const std::string val = RowCodec::EncodeLiveRow(
          table->schema_version,
          std::vector<Value>{Value::MakeInt8(i), k1_val, make_k2(i),
                             make_payload(i)});
      ASSERT_TRUE(txn->BufferPut(key, val, WriteIntent::INSERT).ok());
    }
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
  }
  ASSERT_TRUE(db->columnar_manager()->FlushReplica(table->table_id).ok());

  auto rep = db->columnar_manager()->GetReplica(table->table_id);
  ASSERT_NE(rep, nullptr);
  auto snap = rep->PinSnapshot();
  ASSERT_EQ(snap->segments.size(), 1u);
  const auto& reader = *snap->segments[0]->reader;
  ASSERT_EQ(reader.RowGroupCount(), 1u);
  ASSERT_EQ(reader.RowGroup(0).MiniBlockCount(), 2u);

  auto sum_col_bytes = [&](uint32_t col_id) -> uint64_t {
    const ColumnChunkMeta* meta = reader.FindColumn(0, col_id);
    EXPECT_NE(meta, nullptr);
    uint64_t total = 0;
    for (const MiniBlockMeta& mb : meta->mini_blocks) {
      total += mb.compressed_size;
    }
    return total;
  };
  const uint64_t id_bytes = sum_col_bytes(0);
  const uint64_t k1_bytes = sum_col_bytes(1);
  const uint64_t k2_bytes = sum_col_bytes(2);
  const uint64_t payload_bytes = sum_col_bytes(3);
  const uint64_t single_read_bytes =
      id_bytes + k1_bytes + k2_bytes + payload_bytes;
  const uint64_t double_filter_read_bytes =
      single_read_bytes + k1_bytes + k2_bytes;

  // 13a. Two narrowing projected Stage-1 groups (`k1` pred + RF, and `k2` pred)
  //      with chunks retained across Mini-Block boundaries to catch any stale
  //      `string_view`s or buffer aliasing.
  {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_ONLY);
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {0, 1, 2, 3};
    req.txn = txn.get();
    req.max_batch_rows = 512;
    req.pushed_predicates = {
        MakePred(1, 1, LogicalType{TypeId::INT4}, ScanPredOp::GE,
                 Value::MakeInt4(5)),
        MakePred(1, 1, LogicalType{TypeId::INT4}, ScanPredOp::LE,
                 Value::MakeInt4(15)),
        MakePred(2, 2, LogicalType{TypeId::TEXT}, ScanPredOp::GE,
                 Value::MakeText("k2_2_")),
        MakePred(2, 2, LogicalType{TypeId::TEXT}, ScanPredOp::LT,
                 Value::MakeText("k2_8_")),
    };

    PushedRuntimeFilter rf;
    rf.col_idx = 1;
    rf.col_id = 1;
    rf.eval_fn = [](const DataChunk& chunk, SelectionVector* sel,
                    uint32_t* count) {
      UnifiedVectorFormat uf;
      chunk.data(1).ToUnifiedFormat(chunk.size(), &uf);
      const auto* data = uf.GetData<int32_t>();
      SelectionVector next_sel;
      next_sel.indices.reserve(*count);
      for (uint32_t i = 0; i < *count; ++i) {
        const uint32_t row = sel->empty() ? i : sel->get_index(i);
        const uint32_t phys = uf.get_index(row);
        if (uf.IsValid(phys) && (data[phys] % 2 == 0)) {
          next_sel.indices.push_back(row);
        }
      }
      *count = static_cast<uint32_t>(next_sel.indices.size());
      sel->indices = std::move(next_sel.indices);
    };
    req.pushed_rfs = {std::move(rf)};

    ASSERT_TRUE(sess.Open(req).ok());
    ASSERT_FALSE(sess.NeedsRowStoreFallback());
    ASSERT_TRUE(sess.OpenWorker(0, 1).ok());

    std::vector<DataChunk> retained_chunks;
    for (;;) {
      DataChunk chunk;
      ASSERT_TRUE(sess.NextChunk(0, &chunk).ok());
      if (chunk.size() == 0) {
        break;
      }
      retained_chunks.push_back(std::move(chunk));
    }
    sess.CloseWorker(0);

    // Verify all retained chunks AFTER scanning all Mini-Blocks!
    std::vector<int64_t> actual_ids;
    for (const DataChunk& chunk : retained_chunks) {
      for (size_t r = 0; r < chunk.size(); ++r) {
        const int64_t id = chunk.data(0).GetValue(r).GetInt8();
        const int32_t k1 = chunk.data(1).GetValue(r).GetInt4();
        const std::string k2 = chunk.data(2).GetValue(r).GetText();
        const std::string payload = chunk.data(3).GetValue(r).GetText();
        EXPECT_EQ(k1, static_cast<int32_t>(id % 20));
        EXPECT_EQ(k2, make_k2(id).GetText());
        EXPECT_EQ(payload, make_payload(id).GetText());
        actual_ids.push_back(id);
      }
    }

    std::vector<int64_t> expected_ids;
    for (int64_t i = 0; i < kNumRows; ++i) {
      if (i % 37 == 0 || i % 41 == 0) {
        continue;
      }
      const int64_t k1 = i % 20;
      const int64_t k2_digit = i % 10;
      if (k1 >= 5 && k1 <= 15 && (k1 % 2 == 0) && k2_digit >= 2 &&
          k2_digit <= 7) {
        expected_ids.push_back(i);
      }
    }
    std::sort(actual_ids.begin(), actual_ids.end());
    EXPECT_EQ(actual_ids, expected_ids);

    const TableScanTelemetry t = sess.Telemetry();
    EXPECT_EQ(t.pax_bytes_read, single_read_bytes);
    EXPECT_LT(t.pax_bytes_read, double_filter_read_bytes);
    db->txn_manager()->Abort(txn.get());
  }

  // 13b. Group 0 (`k1`) narrows while Group 1 (`k2`) passes 100% of remaining
  //      rows (testing mixed gather + zero-copy `std::swap` handoff +
  //      pass-through RF `FilterChunk`-style selection vector)!
  {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_ONLY);
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {0, 1, 2, 3};
    req.txn = txn.get();
    req.pushed_predicates = {
        MakePred(1, 1, LogicalType{TypeId::INT4}, ScanPredOp::EQ,
                 Value::MakeInt4(7)),
        MakePred(2, 2, LogicalType{TypeId::TEXT}, ScanPredOp::GE,
                 Value::MakeText("k2_0_")),
    };

    // Pass-through RF on `k2` that populates `sel` with all indices (matching
    // `RuntimeFilterState::FilterChunk` behavior on 100% pass-through).
    PushedRuntimeFilter pass_all_rf;
    pass_all_rf.col_idx = 2;
    pass_all_rf.col_id = 2;
    pass_all_rf.eval_fn = [](const DataChunk& chunk, SelectionVector* sel,
                             uint32_t* count) {
      SelectionVector next_sel;
      next_sel.indices.reserve(*count);
      for (uint32_t i = 0; i < *count; ++i) {
        const uint32_t row = sel->empty() ? i : sel->get_index(i);
        if (!chunk.data(2).IsNull(row)) {
          next_sel.indices.push_back(row);
        }
      }
      *count = static_cast<uint32_t>(next_sel.indices.size());
      sel->indices = std::move(next_sel.indices);
    };
    req.pushed_rfs = {std::move(pass_all_rf)};

    ASSERT_TRUE(sess.Open(req).ok());
    ASSERT_FALSE(sess.NeedsRowStoreFallback());
    const auto rows = DrainColumnarSession(&sess);

    size_t expected_count = 0;
    for (int64_t i = 0; i < kNumRows; ++i) {
      if (i % 37 != 0 && i % 41 != 0 && (i % 20) == 7) {
        ++expected_count;
      }
    }
    EXPECT_EQ(rows.size(), expected_count);
    for (const auto& r : rows) {
      const int64_t id = r[0].GetInt8();
      EXPECT_EQ(r[1].GetInt4(), 7);
      EXPECT_EQ(r[2].GetText(), make_k2(id).GetText());
      EXPECT_EQ(r[3].GetText(), make_payload(id).GetText());
    }
    EXPECT_EQ(sess.Telemetry().pax_bytes_read, single_read_bytes);
    db->txn_manager()->Abort(txn.get());
  }

  snap.reset();
}

TEST(ColumnarManagerTest,
     ScanSessionStage1ToStage2GatherHandlesCompositeTypesAndBinaryVarlen) {
  TempDirGuard tmp("col_stage1_stage2_composite");
  DbConfig cfg;
  cfg.data_dir = tmp.Dir();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  const LogicalType arr_i4 = LogicalType::Array(LogicalType{TypeId::INT4});
  const LogicalType struct_t =
      LogicalType::Struct({StructField{"a", LogicalType{TypeId::INT4}},
                           StructField{"b", LogicalType{TypeId::TEXT}}},
                          "pair_t", 0);

  auto table = CreateTableWithReplicaInCatalog(
      db->catalog(), db->txn_manager(), "comp_handoff_tbl",
      {
          MakeCol(0, "id", LogicalType{TypeId::INT4}, /*nullable=*/false),
          MakeCol(1, "k_bytea", LogicalType{TypeId::BYTEA}, /*nullable=*/true),
          MakeCol(2, "k_jsonb", LogicalType{TypeId::JSONB}, /*nullable=*/true),
          MakeCol(3, "k_arr", arr_i4, /*nullable=*/true),
          MakeCol(4, "k_struct", struct_t, /*nullable=*/true),
      },
      {"id"}, /*rg_rows=*/65536, ColumnarCompression::ZSTD);

  ASSERT_TRUE(db->columnar_manager()->OnReplicaCommitted(table).ok());

  constexpr int32_t kNumRows = 4500;
  auto make_bytea = [](int32_t i) -> Value {
    if (i % 19 == 0) {
      return Value::Null(TypeId::BYTEA);
    }
    std::string bin("b\0", 2);
    bin.append(std::to_string(i));
    return Value::MakeBytea(std::move(bin));
  };
  auto make_jsonb = [](int32_t i) -> Value {
    if (i % 23 == 0) {
      return Value::Null(TypeId::JSONB);
    }
    auto res = Value::ParseFromText(TypeId::JSONB,
                                    "{\"n\":" + std::to_string(i) + "}");
    EXPECT_TRUE(res.ok());
    return std::move(res).value();
  };
  auto make_arr = [&](int32_t i) -> Value {
    if (i % 17 == 0) {
      return Value::Null(arr_i4);
    }
    return Value::MakeArray(arr_i4,
                            {Value::MakeInt4(i), Value::Null(TypeId::INT4),
                             Value::MakeInt4(i * 2)});
  };
  auto make_struct = [&](int32_t i) -> Value {
    if (i % 13 == 0) {
      return Value::Null(struct_t);
    }
    return Value::MakeStruct(
        struct_t, {Value::MakeInt4(i),
                   (i % 3 == 0) ? Value::Null(TypeId::TEXT)
                                : Value::MakeText("st_" + std::to_string(i))});
  };

  {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_WRITE);
    for (int32_t i = 0; i < kNumRows; ++i) {
      const std::string key = KeyCodec::EncodeTableLogicalKey(
          table->effective_storage_id(),
          std::vector<Value>{Value::MakeInt4(i)});
      const std::string val = RowCodec::EncodeLiveRow(
          table->schema_version,
          std::vector<Value>{Value::MakeInt4(i), make_bytea(i), make_jsonb(i),
                             make_arr(i), make_struct(i)});
      ASSERT_TRUE(txn->BufferPut(key, val, WriteIntent::INSERT).ok());
    }
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
  }
  ASSERT_TRUE(db->columnar_manager()->FlushReplica(table->table_id).ok());

  auto rep = db->columnar_manager()->GetReplica(table->table_id);
  ASSERT_NE(rep, nullptr);
  auto snap = rep->PinSnapshot();
  ASSERT_EQ(snap->segments.size(), 1u);
  const auto& reader = *snap->segments[0]->reader;
  uint64_t single_read_bytes = 0;
  for (uint32_t c = 0; c < 5; ++c) {
    const ColumnChunkMeta* meta = reader.FindColumn(0, c);
    ASSERT_NE(meta, nullptr);
    for (const MiniBlockMeta& mb : meta->mini_blocks) {
      single_read_bytes += mb.compressed_size;
    }
  }

  // Run Stage-1 RFs on `k_bytea` (`row % 2 == 0`), `k_jsonb`, `k_arr`, `k_struct`
  // (pass-through keeping NULLs intact!) followed by `id >= 100`, so Stage-1 ->
  // Stage-2 gather compacts BOTH valid values AND NULLs across Mini-Block 0
  // while Mini-Block 1 (`id >= 4096`) exercises 100%-pass-through `std::swap`!
  {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_ONLY);
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = table;
    req.projected_col_indices = {0, 1, 2, 3, 4};
    req.txn = txn.get();

    auto make_pass_rf = [](uint32_t col_idx, bool even_rows_only) {
      PushedRuntimeFilter rf;
      rf.col_idx = col_idx;
      rf.col_id = col_idx;
      rf.eval_fn = [even_rows_only](const DataChunk& /*chunk*/,
                                    SelectionVector* sel, uint32_t* count) {
        if (!even_rows_only) {
          return;
        }
        SelectionVector next_sel;
        next_sel.indices.reserve(*count);
        for (uint32_t i = 0; i < *count; ++i) {
          const uint32_t row = sel->empty() ? i : sel->get_index(i);
          if (row % 2 == 0) {
            next_sel.indices.push_back(row);
          }
        }
        *count = static_cast<uint32_t>(next_sel.indices.size());
        sel->indices = std::move(next_sel.indices);
      };
      return rf;
    };

    req.pushed_rfs = {
        make_pass_rf(1, /*even_rows_only=*/true),
        make_pass_rf(2, /*even_rows_only=*/false),
        make_pass_rf(3, /*even_rows_only=*/false),
        make_pass_rf(4, /*even_rows_only=*/false),
    };
    req.pushed_predicates = {
        MakePred(0, 0, LogicalType{TypeId::INT4}, ScanPredOp::GE,
                 Value::MakeInt4(100)),
    };
    ASSERT_TRUE(sess.Open(req).ok());
    ASSERT_FALSE(sess.NeedsRowStoreFallback());

    ASSERT_TRUE(sess.OpenWorker(0, 1).ok());
    std::vector<DataChunk> retained_chunks;
    for (;;) {
      DataChunk chunk;
      ASSERT_TRUE(sess.NextChunk(0, &chunk).ok());
      if (chunk.size() == 0) {
        break;
      }
      retained_chunks.push_back(std::move(chunk));
    }
    sess.CloseWorker(0);

    std::vector<int32_t> actual_ids;
    size_t saw_null_bytea = 0;
    size_t saw_null_jsonb = 0;
    size_t saw_null_arr = 0;
    size_t saw_null_struct = 0;
    for (const DataChunk& chunk : retained_chunks) {
      for (size_t r = 0; r < chunk.size(); ++r) {
        const int32_t id = chunk.data(0).GetValue(r).GetInt4();
        const Value v_bytea = chunk.data(1).GetValue(r);
        const Value v_jsonb = chunk.data(2).GetValue(r);
        const Value v_arr = chunk.data(3).GetValue(r);
        const Value v_struct = chunk.data(4).GetValue(r);
        if (v_bytea.IsNull())
          ++saw_null_bytea;
        if (v_jsonb.IsNull())
          ++saw_null_jsonb;
        if (v_arr.IsNull())
          ++saw_null_arr;
        if (v_struct.IsNull())
          ++saw_null_struct;
        EXPECT_EQ(v_bytea, make_bytea(id));
        EXPECT_EQ(v_jsonb, make_jsonb(id));
        EXPECT_EQ(v_arr, make_arr(id));
        EXPECT_EQ(v_struct, make_struct(id));
        actual_ids.push_back(id);
      }
    }

    EXPECT_GT(saw_null_bytea, 0u);
    EXPECT_GT(saw_null_jsonb, 0u);
    EXPECT_GT(saw_null_arr, 0u);
    EXPECT_GT(saw_null_struct, 0u);

    std::vector<int32_t> expected_ids;
    for (int32_t i = 100; i < kNumRows; ++i) {
      if ((i % 2) == 0) {
        expected_ids.push_back(i);
      }
    }
    std::sort(actual_ids.begin(), actual_ids.end());
    EXPECT_EQ(actual_ids, expected_ids);
    EXPECT_EQ(sess.Telemetry().pax_bytes_read, single_read_bytes);
    db->txn_manager()->Abort(txn.get());
  }

  snap.reset();
}

TEST(ColumnarManagerTest,
     TieredColdScanSessionFastPathPatchMergeRyowAndStreamingFallback) {
  TempDirGuard tmp("tiered_cold_scan");
  DbConfig cfg;
  cfg.data_dir = tmp.Dir();
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  const uint32_t hot_sid = 900;
  const uint32_t patch_sid = 901;
  const uint64_t artifact_id = 88;
  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 900;
  tbl->storage_id = patch_sid;
  tbl->schema_name = "public";
  tbl->table_name = "cold_scan_child";
  tbl->schema_version = 1;
  tbl->columnar_mode = ColumnarStorageMode::TIERED;
  tbl->storage_tier = PartitionStorageTier::COLD;
  tbl->pax_ledger_artifact_id = artifact_id;
  tbl->columns = {
      MakeCol(1, "id", LogicalType{TypeId::INT4}, /*nullable=*/false),
      MakeCol(2, "val", LogicalType{TypeId::TEXT}, /*nullable=*/true),
  };
  tbl->pk_col_indices = {0};

  // Seed 60 rows in `hot_sid` and seal into 2 cold `.pax` segments (30 rows
  // each) via `BuildColdSegmentsFromRowStore()`.
  {
    StorageWriteBatch batch = db->engine()->NewWriteBatch();
    for (int32_t i = 1; i <= 60; ++i) {
      const std::string k = KeyCodec::EncodeTableLogicalKey(
          hot_sid, std::vector<Value>{Value::MakeInt4(i)});
      const std::string v = RowCodec::EncodeLiveRow(
          1, std::vector<Value>{Value::MakeInt4(i),
                                Value::MakeText("cold_" + std::to_string(i))});
      batch.PutUdt(k, /*ts=*/5, v);
    }
    ASSERT_TRUE(db->engine()->WriteBatch(&batch, /*sync_wal=*/true).ok());
  }

  uint64_t next_seg_id = 1;
  ColdSegmentBuildOptions bopts;
  bopts.target_segment_rows = 30;
  auto built = db->columnar_manager()->BuildColdSegmentsFromRowStore(
      tbl, hot_sid, artifact_id, /*snapshot_ts=*/5, &next_seg_id, bopts);
  ASSERT_TRUE(built.ok()) << built.status().message();
  ASSERT_EQ(built.value().size(), 2u);

  {
    auto reg_txn = db->txn_manager()->Begin();
    for (const BuiltColdSegment& seg : built.value()) {
      StagedPaxSegmentOp op;
      op.op = PaxLedgerOpKind::REGISTER_SEGMENT;
      op.artifact_id = artifact_id;
      op.segment_id = seg.segment_id;
      op.table_id = tbl->table_id;
      op.storage_id = patch_sid;
      op.pax_filename = seg.pax_filename;
      op.row_count = seg.meta.total_rows;
      op.file_size_bytes = seg.meta.file_size_bytes;
      op.uses_ledger_commit_ts = true;
      op.schema_version = tbl->schema_version;
      reg_txn->ddl_journal().RecordPaxSegmentOp(std::move(op));
    }
    ASSERT_TRUE(reg_txn->CommitStatement().ok());
    ASSERT_TRUE(db->txn_manager()->Commit(reg_txn.get(), db->catalog()).ok());
  }

  // 1. Fast path: empty `S_patch` + empty RYOW -> 0 patch rows, parallel > 1.
  {
    auto rtxn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                         AccessMode::READ_ONLY);
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = tbl;
    req.projected_col_indices = {0, 1};
    req.txn = rtxn.get();
    req.memory_pool = db->memory_pool();
    ASSERT_TRUE(sess.Open(req).ok());
    EXPECT_FALSE(sess.NeedsRowStoreFallback());
    EXPECT_FALSE(sess.IsStreamingPatchFallback());
    EXPECT_EQ(sess.RecommendedWorkers(4), 2u);

    const auto rows = DrainColumnarSession(&sess);
    EXPECT_EQ(rows.size(), 60u);
    const TableScanTelemetry tel = sess.Telemetry();
    EXPECT_EQ(tel.patch_rows_merged, 0u);
    EXPECT_EQ(tel.cold_tombstones_applied, 0u);
    sess.Close();
    db->txn_manager()->Abort(rtxn.get());
  }

  // 2. Commit `S_patch` mutations: update id=10, cold-tombstone id=20 & id=45,
  //    insert id=100 & id=101.
  {
    auto dml = db->txn_manager()->Begin();
    auto put_row = [&](int32_t id, std::string payload, WriteIntent intent) {
      const std::string k = KeyCodec::EncodeTableLogicalKey(
          patch_sid, std::vector<Value>{Value::MakeInt4(id)});
      ASSERT_TRUE(dml->BufferPut(k, std::move(payload), intent).ok());
    };
    put_row(10,
            RowCodec::EncodeLiveRow(
                1, std::vector<Value>{Value::MakeInt4(10),
                                      Value::MakeText("patched_10")}),
            WriteIntent::UPDATE_OR_DELETE);
    put_row(20, std::string(RowCodec::ColdPatchTombstoneView()),
            WriteIntent::COLD_DELETE);
    put_row(45, std::string(RowCodec::ColdPatchTombstoneView()),
            WriteIntent::COLD_DELETE);
    put_row(100,
            RowCodec::EncodeLiveRow(
                1, std::vector<Value>{Value::MakeInt4(100),
                                      Value::MakeText("new_100")}),
            WriteIntent::INSERT);
    put_row(101,
            RowCodec::EncodeLiveRow(
                1, std::vector<Value>{Value::MakeInt4(101),
                                      Value::MakeText("new_101")}),
            WriteIntent::INSERT);
    ASSERT_TRUE(dml->CommitStatement().ok());
    ASSERT_TRUE(db->txn_manager()->Commit(dml.get(), db->catalog()).ok());
  }

  // Helper verifying identical merged results for both in-memory merge and
  // forced O(1)-RAM streaming fallback (including uncommitted same-txn RYOW!).
  auto run_merged_check = [&](uint64_t patch_cap_bytes, bool expect_streaming) {
    auto txn = db->txn_manager()->Begin();
    // Same-txn RYOW: cold-delete id=5 and insert id=200 (committed statement).
    const std::string k5 = KeyCodec::EncodeTableLogicalKey(
        patch_sid, std::vector<Value>{Value::MakeInt4(5)});
    const std::string k200 = KeyCodec::EncodeTableLogicalKey(
        patch_sid, std::vector<Value>{Value::MakeInt4(200)});
    ASSERT_TRUE(txn->BufferPut(k5,
                               std::string(RowCodec::ColdPatchTombstoneView()),
                               WriteIntent::COLD_DELETE)
                    .ok());
    ASSERT_TRUE(
        txn->BufferPut(k200,
                       RowCodec::EncodeLiveRow(
                           1, std::vector<Value>{Value::MakeInt4(200),
                                                 Value::MakeText("ryow_200")}),
                       WriteIntent::INSERT)
            .ok());
    ASSERT_TRUE(txn->CommitStatement().ok());

    const uint64_t mem_before = db->memory_pool()->QueryCurrentBytes();
    {
      ColumnarScanSession sess(db->columnar_manager());
      TableScanRequest req;
      req.table = tbl;
      req.projected_col_indices = {0, 1};
      req.txn = txn.get();
      req.memory_pool = db->memory_pool();
      req.max_in_memory_patch_bytes = patch_cap_bytes;
      ASSERT_TRUE(sess.Open(req).ok());
      EXPECT_FALSE(sess.NeedsRowStoreFallback());
      EXPECT_EQ(sess.IsStreamingPatchFallback(), expect_streaming);
      if (expect_streaming) {
        EXPECT_EQ(sess.RecommendedWorkers(8), 1u);
      } else {
        EXPECT_GE(sess.RecommendedWorkers(8), 2u);
      }

      const auto rows = DrainColumnarSession(&sess);
      // 60 cold - 3 deleted (5, 20, 45) + 3 inserted (100, 101, 200) = 60 rows.
      ASSERT_EQ(rows.size(), 60u);
      std::unordered_map<int32_t, std::string> by_id;
      for (const auto& r : rows) {
        by_id.emplace(r[0].GetInt4(), r[1].GetText());
      }
      EXPECT_EQ(by_id.size(), 60u);
      EXPECT_EQ(by_id.count(5), 0u);
      EXPECT_EQ(by_id.count(20), 0u);
      EXPECT_EQ(by_id.count(45), 0u);
      EXPECT_EQ(by_id.at(10), "patched_10");
      EXPECT_EQ(by_id.at(11), "cold_11");
      EXPECT_EQ(by_id.at(100), "new_100");
      EXPECT_EQ(by_id.at(101), "new_101");
      EXPECT_EQ(by_id.at(200), "ryow_200");

      const TableScanTelemetry tel = sess.Telemetry();
      EXPECT_EQ(tel.patch_rows_merged, 4u);
      EXPECT_EQ(tel.cold_tombstones_applied, 3u);
      sess.Close();
    }
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), mem_before);

    // Zero-column `SELECT COUNT(*)` parity on the exact same session config.
    {
      ColumnarScanSession sess(db->columnar_manager());
      TableScanRequest req;
      req.table = tbl;
      req.projected_col_indices = {};
      req.txn = txn.get();
      req.memory_pool = db->memory_pool();
      req.max_in_memory_patch_bytes = patch_cap_bytes;
      ASSERT_TRUE(sess.Open(req).ok());
      ASSERT_TRUE(sess.OpenWorker(0, 1).ok());
      size_t count = 0;
      DataChunk chunk;
      for (;;) {
        ASSERT_TRUE(sess.NextChunk(0, &chunk).ok());
        if (chunk.size() == 0) {
          break;
        }
        count += chunk.size();
      }
      EXPECT_EQ(count, 60u);
      sess.CloseWorker(0);
      sess.Close();
    }
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), mem_before);
    db->txn_manager()->Abort(txn.get());
  };

  run_merged_check(/*patch_cap_bytes=*/0, /*expect_streaming=*/false);
  run_merged_check(/*patch_cap_bytes=*/1, /*expect_streaming=*/true);
}

TEST(ColumnarManagerTest, AppendOnlyThreeLayerScanRyowCrossSwapAndHalloween) {
  TempDirGuard tmp("ao_three_layer_scan");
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
  creq.table_name = "ao_scan_tbl";
  creq.columns = {
      MakeCol(0, "id", LogicalType{TypeId::INT4}, /*nullable=*/false),
      MakeCol(1, "tag", LogicalType{TypeId::TEXT}, /*nullable=*/true),
  };
  creq.columnar_mode = ColumnarStorageMode::APPEND_ONLY;
  {
    auto txn = db->txn_manager()->Begin();
    auto cres = db->catalog()->CreateTableInTxn(creq, txn.get());
    ASSERT_TRUE(cres.ok()) << cres.status().message();
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get(), db->catalog()).ok());
  }

  auto tbl = db->catalog()->GetTable("public", "ao_scan_tbl").value();
  const uint64_t aid = tbl->pax_ledger_artifact_id;
  const uint32_t s_old = tbl->effective_storage_id();

  auto make_rowid_pk = [](int64_t rid) {
    std::string out;
    KeyCodec::EncodeValueAsc(Value::MakeInt8(rid), &out);
    return out;
  };

  auto build_pax_op = [&](int32_t id_start, int count, int64_t rid_base,
                          std::string_view tag, uint32_t sid) {
    auto strm = db->columnar_manager()
                    ->OpenAppendOnlySegmentStream(tbl, aid, db->memory_pool())
                    .value();
    for (int i = 0; i < count; ++i) {
      const int64_t rid = rid_base + i;
      const std::vector<Value> row = {Value::MakeInt4(id_start + i),
                                      Value::MakeText(std::string(tag)),
                                      Value::MakeInt8(rid)};
      EXPECT_TRUE(strm->AppendRow(make_rowid_pk(rid), row).ok());
    }
    BuiltColdSegment seg = strm->FinishAll().value()[0];
    StagedPaxSegmentOp op;
    op.op = PaxLedgerOpKind::REGISTER_SEGMENT;
    op.artifact_id = aid;
    op.segment_id = seg.segment_id;
    op.table_id = tbl->table_id;
    op.storage_id = sid;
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
    return op;
  };

  auto stage_row_put = [&](Transaction* txn, uint32_t sid, int32_t id,
                           std::string_view tag, int64_t rid) {
    txn->RecordStorageTableMapping(sid, tbl->table_id);
    const std::string key = KeyCodec::EncodeTableLogicalKey(
        sid, std::vector<Value>{Value::MakeInt8(rid)});
    const std::string val = RowCodec::EncodeLiveRow(
        tbl->schema_version,
        std::vector<Value>{Value::MakeInt4(id),
                           Value::MakeText(std::string(tag)),
                           Value::MakeInt8(rid)});
    ASSERT_TRUE(txn->BufferPut(key, val, WriteIntent::INSERT).ok());
  };

  auto scan_ids = [&](Transaction* txn,
                      const std::shared_ptr<const TableCatalogEntry>& t_entry,
                      std::vector<PushedColumnPredicate> preds,
                      TableScanTelemetry* out_tel) {
    std::vector<int32_t> ids;
    ColumnarScanSession sess(db->columnar_manager());
    TableScanRequest req;
    req.table = t_entry;
    req.projected_col_indices = {0u};
    req.pushed_predicates = std::move(preds);
    req.txn = txn;
    req.memory_pool = db->memory_pool();
    EXPECT_TRUE(sess.Open(req).ok());
    EXPECT_TRUE(sess.OpenWorker(0, 1).ok());
    DataChunk chunk;
    for (;;) {
      EXPECT_TRUE(sess.NextChunk(0, &chunk).ok());
      if (chunk.size() == 0) {
        break;
      }
      for (size_t r = 0; r < chunk.size(); ++r) {
        ids.push_back(chunk.data(0).GetValue(r).GetInt4());
      }
    }
    sess.CloseWorker(0);
    if (out_tel != nullptr) {
      *out_tel = sess.Telemetry();
    }
    sess.Close();
    std::sort(ids.begin(), ids.end());
    return ids;
  };

  // 1. Commit 5 rows directly to `.pax` with empty `S_stage` -> verify O(1)
  //    fast path (`stage_rows_scanned == 0`).
  {
    auto txn = db->txn_manager()->Begin();
    ASSERT_TRUE(
        txn->StagePaxSegmentOp(build_pax_op(1, 5, 1, "pax_base", s_old)).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get(), db->catalog()).ok());
  }
  {
    auto rtxn = db->txn_manager()->Begin();
    TableScanTelemetry tel{};
    const auto ids = scan_ids(rtxn.get(), tbl, {}, &tel);
    EXPECT_EQ(ids, (std::vector<int32_t>{1, 2, 3, 4, 5}));
    EXPECT_EQ(tel.stage_rows_scanned, 0u);
    db->txn_manager()->Abort(rtxn.get());
  }

  // 2. Commit 2 rows into `S_old` (`id = 10, 11`), open REPEATABLE READ `t1`,
  //    then simulate a background `storage_id` swap `s_old -> s_new` and a
  //    concurrent `t2` committing future rows (`id = 900, 901`) into `s_new`.
  {
    auto txn = db->txn_manager()->Begin();
    stage_row_put(txn.get(), s_old, 10, "stage_old", 10);
    stage_row_put(txn.get(), s_old, 11, "stage_old", 11);
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get(), db->catalog()).ok());
  }

  auto t1 = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                     AccessMode::READ_WRITE);

  // Simulate background `S_old -> S_new` swap (`storage_gen_only = true`).
  const uint32_t s_new = db->catalog()->AllocateStorageId().value();
  {
    auto swap_txn = db->txn_manager()->Begin();
    auto updated = std::make_shared<TableCatalogEntry>(*tbl);
    updated->storage_history.push_back(StorageGenerationEntry{
        .storage_id = s_old,
        .replaced_commit_ts = 0,
        .pending_commit_ts_stamp = true,
    });
    updated->storage_id = s_new;
    ASSERT_TRUE(db->catalog()
                    ->StageTableMutationInTxn(
                        swap_txn.get(), updated,
                        TableOverlayMutationFlags{.storage_gen_only = true})
                    .ok());
    ASSERT_TRUE(swap_txn->CommitStatement().ok());
    ASSERT_TRUE(db->txn_manager()->Commit(swap_txn.get(), db->catalog()).ok());
  }

  // Concurrent `t2` commits future rows (`id = 900, 901`) into `s_new`.
  {
    auto t2 = db->txn_manager()->Begin();
    stage_row_put(t2.get(), s_new, 900, "future_t2", 900);
    stage_row_put(t2.get(), s_new, 901, "future_t2", 901);
    ASSERT_TRUE(t2->CommitStatement().ok());
    ASSERT_TRUE(db->txn_manager()->Commit(t2.get(), db->catalog()).ok());
  }

  // Inside `t1`:
  //   - Committed stmt 1: RYOW `.pax` (`id = 20, 21`) + cross-swap RYOW in
  //     `s_new` (`id = 30, 31`).
  //   - Uncommitted stmt 2 (active statement): RYOW `.pax` (`id = 500`) +
  //     RYOW in `s_new` (`id = 501`) -> MUST be hidden (Halloween immunity)!
  ASSERT_TRUE(
      t1->StagePaxSegmentOp(build_pax_op(20, 2, 20, "ryow_pax", s_new)).ok());
  stage_row_put(t1.get(), s_new, 30, "ryow_snew", 30);
  stage_row_put(t1.get(), s_new, 31, "ryow_snew", 31);
  ASSERT_TRUE(t1->CommitStatement().ok());

  ASSERT_TRUE(
      t1->StagePaxSegmentOp(build_pax_op(500, 1, 500, "uncommitted_pax", s_new))
          .ok());
  stage_row_put(t1.get(), s_new, 501, "uncommitted_snew", 501);

  auto latest_tbl = db->catalog()->GetTable("public", "ao_scan_tbl").value();
  TableScanTelemetry tel{};
  const auto visible_ids = scan_ids(t1.get(), latest_tbl, {}, &tel);
  // Expect: pax_base (1..5) + stage_old (10,11) + ryow_pax (20,21) +
  //         ryow_snew (30,31). Zero future `t2` (900,901), zero uncommitted
  //         Halloween rows (500,501)!
  EXPECT_EQ(visible_ids,
            (std::vector<int32_t>{1, 2, 3, 4, 5, 10, 11, 20, 21, 30, 31}));
  EXPECT_EQ(tel.stage_rows_scanned, 4u);

  // Also verify pushed predicate (`id >= 20`) filters uniformly across all 3
  // layers.
  PushedColumnPredicate ge20 = MakePred(
      /*col_idx=*/0, /*col_id=*/0, LogicalType{TypeId::INT4}, ScanPredOp::GE,
      Value::MakeInt4(20));
  const auto filtered_ids = scan_ids(t1.get(), latest_tbl, {ge20}, nullptr);
  EXPECT_EQ(filtered_ids, (std::vector<int32_t>{20, 21, 30, 31}));

  db->txn_manager()->Abort(t1.get());
}

}  // namespace
}  // namespace rocksql
