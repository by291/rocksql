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
#include "catalog/table_row_codec.hpp"
#include "columnar/columnar_manager.hpp"
#include "columnar/columnar_manifest.hpp"
#include "columnar/columnar_replica.hpp"
#include "columnar/columnar_scan_session.hpp"
#include "columnar/delta_store.hpp"
#include "columnar/pax_format.hpp"
#include "columnar/pax_segment_reader.hpp"
#include "columnar/pax_segment_writer.hpp"
#include "columnar/segment_delete_map.hpp"
#include "columnar/table_scan_session.hpp"
#include "common/config.hpp"
#include "common/memory_pool.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "runtime/data_chunk.hpp"
#include "runtime/vector.hpp"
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

// Helper creating a table in `Catalog` with a `READY` `ColumnarReplicaSpec`
// committed through `TxnManager::Commit`.
std::shared_ptr<const TableCatalogEntry> CreateTableWithReplicaInCatalog(
    Catalog* catalog, TxnManager* txn_mgr, const std::string& table_name,
    std::vector<ColumnDef> cols, std::vector<std::string> pk_col_names,
    uint32_t rg_rows = 65536,
    ColumnarCompression compression = ColumnarCompression::ZSTD) {
  auto txn = txn_mgr->Begin(IsolationLevel::REPEATABLE_READ,
                            AccessMode::READ_WRITE);
  CreateTableRequest req;
  req.schema_name = "public";
  req.table_name = table_name;
  req.columns = std::move(cols);
  req.pk_column_names = std::move(pk_col_names);
  auto tbl_res = catalog->CreateTableInTxn(req, txn.get());
  EXPECT_TRUE(tbl_res.ok()) << tbl_res.status().message();

  auto rid_res = catalog->AllocateColumnarReplicaId();
  EXPECT_TRUE(rid_res.ok()) << rid_res.status().message();

  auto updated = std::make_shared<TableCatalogEntry>(*tbl_res.value());
  updated->columnar_replica = ColumnarReplicaSpec{
      .replica_id = rid_res.value(),
      .state = ColumnarReplicaState::READY,
      .row_group_target_rows = rg_rows,
      .compression = compression,
      .auto_managed = false,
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
  auto txn = txn_mgr->Begin(IsolationLevel::REPEATABLE_READ,
                            AccessMode::READ_WRITE);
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
  auto txn = txn_mgr->Begin(IsolationLevel::REPEATABLE_READ,
                            AccessMode::READ_WRITE);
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
                           Value::MakeText("n2"), Value::MakeText("custom_t2")});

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
    auto meta_res = delta.FlushToPaxSegment(tbl, /*segment_id=*/1, pax_path,
                                            PaxWriterOptions{}, &pool,
                                            &del_map);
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
        reader->DecodeMiniBlockColumn(0, 0, 0, LogicalType{TypeId::INT4}, &id_vec)
            .ok());
    ASSERT_TRUE(
        reader
            ->DecodeMiniBlockColumn(0, 0, 2, LogicalType{TypeId::TEXT}, &note_vec)
            .ok());
    ASSERT_TRUE(
        reader
            ->DecodeMiniBlockColumn(0, 0, 3, LogicalType{TypeId::TEXT}, &tag_vec)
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
  const uint64_t ts1 = CommitRowPut(
      db->txn_manager(), *table, {Value::MakeInt4(1)},
      {Value::MakeInt4(1), Value::MakeInt4(100)});
  const uint64_t ts2 = CommitRowPut(
      db->txn_manager(), *table, {Value::MakeInt4(2)},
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
  const uint64_t ts_latest = CommitRowPut(
      db->txn_manager(), *table, {Value::MakeInt4(3)},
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
  const uint64_t ts4 = CommitRowPut(
      db->txn_manager(), *table, {Value::MakeInt4(4)},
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
    EXPECT_FALSE(
        fs::exists(fs::path(tmp.Dir()) / "columnar" / "r_999999"));
    EXPECT_FALSE(
        fs::exists(fs::path(tmp.Dir()) / "columnar" / "stray.tmp"));
    EXPECT_FALSE(
        fs::exists(fs::path(replica_dir) / "seg_777.pax.tmp.1"));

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

TEST(ColumnarManagerTest, CompactorPurgesOldDeletesAndPreservesActiveSnapshots) {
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
    (void)CommitRowPut(db->txn_manager(), *table, {Value::MakeInt4(i)},
                       {Value::MakeInt4(i), Value::MakeText("p_" + std::to_string(i))});
  }
  ASSERT_TRUE(db->columnar_manager()->FlushReplica(table->table_id).ok());

  for (int32_t i = 6; i <= 10; ++i) {
    (void)CommitRowPut(db->txn_manager(), *table, {Value::MakeInt4(i)},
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

TEST(ColumnarManagerTest, ScanSessionSsiPruningLateMatCountStarRyowAndFallback) {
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
      ASSERT_TRUE(
          txn->BufferPut(k10, v10, WriteIntent::UPDATE_OR_DELETE).ok());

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
      if (id == 10 && k == 1010) saw_10_updated = true;
      if (id == 20) saw_20 = true;
      if (id == 5000 && k == 5000) saw_5000 = true;
      if (id == 6000) saw_6000 = true;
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
    (void)CommitRowPut(db->txn_manager(), *table, {Value::MakeInt4(i)},
                       {Value::MakeInt4(i), Value::MakeText("n" + std::to_string(i))});
  }
  ASSERT_TRUE(db->FlushColumnarReplicas().ok());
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
      "table_id",        "schema_name",      "table_name",
      "replica_id",      "state",            "compression",
      "row_group_target_rows", "applied_ts", "visible_ts",
      "lag_ts",          "segment_count",    "row_group_count",
      "live_rows",       "deleted_rows",     "delta_rows",
      "compressed_bytes", "uncompressed_bytes", "compaction_count",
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
  EXPECT_GT(row[7].GetInt8(), 0);  // applied_ts
  EXPECT_GE(row[8].GetInt8(), row[7].GetInt8());  // visible_ts >= applied_ts
  EXPECT_EQ(row[9].GetInt8(), 0);  // lag_ts == 0 after sync
  EXPECT_EQ(row[10].GetInt8(), 1);  // segment_count
  EXPECT_EQ(row[11].GetInt8(), 1);  // row_group_count
  EXPECT_EQ(row[12].GetInt8(), 4);  // live_rows (5 - 1 deleted)
  EXPECT_EQ(row[13].GetInt8(), 1);  // deleted_rows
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

  // Simulate online `ALTER TABLE SET (columnar_replica = on)` backfill:
  // 1. Subscribe BEFORE opening backfill snapshot.
  ChangeStream::Subscription pre_sub =
      db->change_stream()->Subscribe({table->table_id});
  const uint64_t backfill_read_ts = db->txn_manager()->CurrentTimestamp();
  const std::string replica_dir =
      db->columnar_manager()->ReplicaDirPath(table->columnar_replica->replica_id);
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

  const uint64_t ts1 = CommitRowPut(
      db->txn_manager(), *table, {Value::MakeInt4(1)},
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
        table->effective_storage_id(),
        std::vector<Value>{Value::MakeInt4(i)});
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
    comp_rf.eval_fn = [](const DataChunk&, SelectionVector*, uint32_t*) {};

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
                (void)CommitRowPut(
                    db->txn_manager(), *table, {Value::MakeInt4(8)},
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
        {3, 30}, {5, 50}, {6, 60}, {7, 70},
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

}  // namespace
}  // namespace rocksql
