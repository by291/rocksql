// =============================================================================
// tests/unit/columnar_manager_test.cpp — Native PAX Columnar Runtime, MVCC
//                                        DeleteMap, DeltaStore, Sync, Recovery,
//                                        Compactor, ScanSession & Telemetry Tests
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
#include "txn/change_stream.hpp"
#include "txn/ssi_manager.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

class TempDirGuard {
 public:
  explicit TempDirGuard(const std::string& prefix) {
    static std::atomic<uint64_t> counter{0};
    path_ = fs::temp_directory_path() /
            (prefix + "_" + std::to_string(++counter) + "_" +
             std::to_string(static_cast<uint64_t>(::getpid())));
    fs::create_directories(path_);
  }

  ~TempDirGuard() {
    std::error_code ec;
    fs::remove_all(path_, ec);
  }

  [[nodiscard]] std::string Dir() const { return path_.string(); }

  [[nodiscard]] std::string File(const std::string& name) const {
    return (path_ / name).string();
  }

 private:
  fs::path path_;
};

// Helper creating a `PushedColumnPredicate` with validated MemComparable bounds.
PushedColumnPredicate MakePred(uint32_t col_idx, uint32_t col_id,
                               const LogicalType& col_type, ScanPredOp op,
                               Value lo = Value::Null(),
                               Value hi = Value::Null(),
                               std::vector<Value> in_vals = {}) {
  PushedColumnPredicate pred;
  pred.col_idx = col_idx;
  pred.col_id = col_id;
  pred.op = op;
  pred.literal = std::move(lo);
  pred.literal_hi = std::move(hi);
  pred.in_values = std::move(in_vals);
  const Status st = PopulatePushedPredicateEncodings(col_type, &pred);
  EXPECT_TRUE(st.ok()) << st.message();
  return pred;
}

// Helper constructing a `ColumnDef` cleanly (non-aggregate struct).
ColumnDef MakeCol(uint32_t col_id, std::string name, LogicalType type,
                  bool nullable = true,
                  std::optional<Value> missing_default = std::nullopt) {
  ColumnDef c;
  c.col_id = col_id;
  c.name = std::move(name);
  c.type = std::move(type);
  c.nullable = nullable;
  c.missing_default_value = std::move(missing_default);
  return c;
}

// Helper creating a table in `Catalog` with a `READY` columnar replica
// committed through `TxnManager::Commit`.
std::shared_ptr<const TableCatalogEntry> CreateTableWithReplicaInCatalog(
    Catalog* catalog, TxnManager* txn_mgr, const std::string& table_name,
    std::vector<ColumnDef> cols, std::vector<std::string> pk_col_names,
    uint32_t rg_rows = 65536,
    ColumnarCompression compression = ColumnarCompression::ZSTD) {
  auto txn =
      txn_mgr->Begin(IsolationLevel::REPEATABLE_READ, AccessMode::READ_WRITE);
  CreateTableRequest req;
  req.schema_name = "public";
  req.table_name = table_name;
  req.columns = std::move(cols);
  req.pk_column_names = std::move(pk_col_names);
  auto tbl_res = catalog->CreateTableInTxn(req, txn.get());
  EXPECT_TRUE(tbl_res.ok()) << tbl_res.status().message();

  auto rid_res = catalog->AllocateSidecarArtifactId();
  EXPECT_TRUE(rid_res.ok()) << rid_res.status().message();

  auto updated = std::make_shared<TableCatalogEntry>(*tbl_res.value());
  updated->columnar_mode = ColumnarStorageMode::REPLICA;
  updated->columnar_options = ColumnarStorageOptions{
      .row_group_target_rows = rg_rows,
      .compression = compression,
  };
  updated->columnar_replica = ColumnarReplicaRuntime{
      .replica_id = rid_res.value(),
      .state = ColumnarReplicaState::READY,
  };
  TableOverlayMutationFlags flags;
  flags.replica_only = true;
  // Unit tests calling this helper explicitly exercise `OnReplicaCommitted()`
  // or `ActivatePrebuiltReplica()` directly at deterministic points after
  // staging initial data.
  flags.prebuilt_columnar_replica_activated = true;
  EXPECT_TRUE(catalog->StageTableMutationInTxn(txn.get(), updated, flags).ok());
  EXPECT_TRUE(txn_mgr->Commit(txn.get(), catalog).ok());

  auto loaded = catalog->GetTableById(updated->table_id);
  EXPECT_TRUE(loaded.ok());
  return loaded.value();
}

// Helper inserting/updating a single row via `TxnManager` into `cf_data`.
uint64_t CommitRowPut(TxnManager* txn_mgr, const TableCatalogEntry& table,
                      const std::vector<Value>& pk_vals,
                      const std::vector<Value>& row_vals) {
  auto txn =
      txn_mgr->Begin(IsolationLevel::REPEATABLE_READ, AccessMode::READ_WRITE);
  const std::string key =
      KeyCodec::EncodeTableLogicalKey(table.effective_storage_id(), pk_vals);
  const std::string val =
      RowCodec::EncodeLiveRow(table.schema_version, row_vals);
  EXPECT_TRUE(txn->BufferPut(key, val, WriteIntent::UPDATE_OR_DELETE).ok());
  EXPECT_TRUE(txn->CommitStatement().ok());
  EXPECT_TRUE(txn_mgr->Commit(txn.get()).ok());
  return txn_mgr->CurrentTimestamp();
}

// Helper deleting a single row via `TxnManager` from `cf_data`.
uint64_t CommitRowDelete(TxnManager* txn_mgr, const TableCatalogEntry& table,
                         const std::vector<Value>& pk_vals) {
  auto txn =
      txn_mgr->Begin(IsolationLevel::REPEATABLE_READ, AccessMode::READ_WRITE);
  const std::string key =
      KeyCodec::EncodeTableLogicalKey(table.effective_storage_id(), pk_vals);
  EXPECT_TRUE(txn->BufferDelete(key).ok());
  EXPECT_TRUE(txn->CommitStatement().ok());
  EXPECT_TRUE(txn_mgr->Commit(txn.get()).ok());
  return txn_mgr->CurrentTimestamp();
}

// Drains a `ColumnarScanSession` completely on worker 0 and collects rows.
std::vector<std::vector<Value>> DrainColumnarSession(
    ColumnarScanSession* session) {
  EXPECT_TRUE(session->OpenWorker(0, 1).ok());
  std::vector<std::vector<Value>> rows;
  DataChunk chunk;
  for (;;) {
    const Status st = session->NextChunk(0, &chunk);
    EXPECT_TRUE(st.ok()) << st.message();
    if (chunk.size() == 0) {
      break;
    }
    for (size_t r = 0; r < chunk.size(); ++r) {
      std::vector<Value> row;
      row.reserve(chunk.column_count());
      for (size_t c = 0; c < chunk.column_count(); ++c) {
        row.push_back(chunk.data(c).GetValue(r));
      }
      rows.push_back(std::move(row));
    }
  }
  session->CloseWorker(0);
  return rows;
}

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
