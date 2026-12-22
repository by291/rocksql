// =============================================================================
// tests/unit/catalog_codec_history_test.cpp — Codec, History & Backfill Tests
// =============================================================================
//
// Exercises:
//   - Protobuf binary round-trips for deferred drops, stats, composite types,
//     schema history, columnar options/replicas, storage_id history, graph
//     index specs, and spatial column statistics (plus material-change checks)
//   - MVCC catalog UDT cf_meta GC and mixed DDL/DML savepoints
//   - Bounded-spill UNIQUE index backfill, dedup, cleanup & cancellation
//   - 64-chunk SequenceManager rollover across abort and restart
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/catalog_codec.hpp"
#include "catalog/deferred_drop_queue.hpp"
#include "catalog/index_am.hpp"
#include "catalog/table_row_codec.hpp"
#include "common/obs/session_activity.hpp"
#include "common/types/geometry_types.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "tests/common/catalog_test_helpers.hpp"
#include "tests/common/test_temp_dir.hpp"
#include "txn/mvcc_gc.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

TEST(CatalogTest, ProtobufBinaryDeferredDropStatsAndCompositeTypeRoundTrip) {
  // 1. `DeferredDropEntry` preserves arbitrary non-UTF-8 binary key range bytes.
  DeferredDropEntry drop;
  drop.drop_id = 77;
  drop.drop_ts = 12345;
  drop.data_delete_ranges = {
      {std::string("\x01\x00\x00\x00\x07\xff\x80", 7),
       std::string("\x01\x00\x00\x00\x08\x00\xfe", 7)},
      {std::string("\x02\x00\x00\x00\x07\x00\x00\x00\x01", 9),
       std::string("\x02\x00\x00\x00\x07\x00\x00\x00\x02", 9)},
  };
  auto drop_pb = catalog_detail::SerializeDeferredDropProto(drop);
  ASSERT_TRUE(drop_pb.ok()) << drop_pb.status().message();
  auto drop_dec =
      catalog_detail::DeserializeDeferredDropProto(drop_pb.value(), 77);
  ASSERT_TRUE(drop_dec.ok()) << drop_dec.status().message();
  EXPECT_EQ(drop_dec.value(), drop);
  EXPECT_FALSE(
      catalog_detail::DeserializeDeferredDropProto(drop_pb.value(), 78).ok());

  // 2. Binary `TableStats` round-trip preserves `TIMESTAMPTZ`, `BYTEA`,
  //    `NUMERIC`, and `ARRAY` values without text formatting or TZ drift.
  TableCatalogEntry tbl;
  tbl.table_id = 12;
  tbl.storage_id = 12;
  tbl.schema_name = "public";
  tbl.table_name = "binary_stats_t";
  tbl.pk_constraint_name = "binary_stats_t_pkey";
  tbl.schema_version = 1;
  tbl.columns = {
      ColumnDef{0, "ts", LogicalType{TypeId::TIMESTAMPTZ}, false},
      ColumnDef{1, "raw", LogicalType{TypeId::BYTEA}, true},
      ColumnDef{2, "num", LogicalType::Numeric(12, 3), true},
      ColumnDef{3, "arr", LogicalType::Array(LogicalType{TypeId::INT4}), true},
  };
  tbl.pk_col_indices = {0};

  TableStats stats;
  stats.table_id = 12;
  stats.row_count = 100;
  stats.column_stats = {
      ColumnStats{.col_id = 0,
                  .null_frac = 0.0,
                  .ndv = 100,
                  .min_val = Value::MakeTimestampTz(1'700'000'000'123'456LL),
                  .max_val = Value::MakeTimestampTz(1'700'000'999'654'321LL),
                  .mcv = {},
                  .histogram_bounds = {},
                  .avg_width = 8},
      ColumnStats{
          .col_id = 1,
          .null_frac = 0.1,
          .ndv = 50,
          .min_val = Value::MakeBytea(std::string("\x00\xfe\x80\xff", 4)),
          .max_val = Value::MakeBytea(std::string("\xff\x01", 2)),
          .mcv = {},
          .histogram_bounds = {},
          .avg_width = 6},
      ColumnStats{.col_id = 2,
                  .null_frac = 0.0,
                  .ndv = 20,
                  .min_val = Value::ParseFromText(LogicalType::Numeric(12, 3),
                                                  "-12.345")
                                 .value(),
                  .max_val = Value::ParseFromText(LogicalType::Numeric(12, 3),
                                                  "98765.432")
                                 .value(),
                  .mcv = {},
                  .histogram_bounds = {},
                  .avg_width = 16},
      ColumnStats{.col_id = 3,
                  .null_frac = 0.2,
                  .ndv = 10,
                  .min_val = Value::MakeArray(
                      LogicalType::Array(LogicalType{TypeId::INT4}),
                      {Value::MakeInt4(1), Value::Null(TypeId::INT4),
                       Value::MakeInt4(3)}),
                  .max_val = Value::MakeArray(
                      LogicalType::Array(LogicalType{TypeId::INT4}),
                      {Value::MakeInt4(9)}),
                  .mcv = {},
                  .histogram_bounds = {},
                  .avg_width = 24},
  };

  auto stats_pb = catalog_detail::SerializeTableStatsProto(stats);
  ASSERT_TRUE(stats_pb.ok()) << stats_pb.status().message();
  auto stats_dec =
      catalog_detail::DeserializeTableStatsProto(stats_pb.value(), tbl);
  ASSERT_TRUE(stats_dec.ok()) << stats_dec.status().message();
  EXPECT_EQ(stats_dec.value().row_count, 100u);
  ASSERT_EQ(stats_dec.value().column_stats.size(), 4u);
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(stats_dec.value().column_stats[i], stats.column_stats[i])
        << "column_stats mismatch at index " << i;
  }

  // 3. `SequenceCatalogEntry`, `SequenceValueState`, and `CompositeTypeEntry`
  //    round-trips + ID mismatch rejection.
  SequenceCatalogEntry seq;
  seq.seq_id = 9;
  seq.schema_name = "public";
  seq.seq_name = "order_seq";
  seq.data_type = LogicalType{TypeId::INT8};
  seq.increment = 5;
  seq.min_value = 1;
  seq.max_value = 100000;
  seq.start_value = 10;
  seq.cache_size = 32;
  seq.cycle = true;
  seq.owned_by_table_id = 12;
  seq.owned_by_col_id = 0;
  auto seq_pb = catalog_detail::SerializeSequenceProto(seq);
  ASSERT_TRUE(seq_pb.ok()) << seq_pb.status().message();
  auto seq_dec = catalog_detail::DeserializeSequenceProto(seq_pb.value(), 9);
  ASSERT_TRUE(seq_dec.ok()) << seq_dec.status().message();
  EXPECT_EQ(seq_dec.value(), seq);
  EXPECT_FALSE(
      catalog_detail::DeserializeSequenceProto(seq_pb.value(), 10).ok());

  auto sv_pb = catalog_detail::SerializeSequenceValueProto(-42, true);
  ASSERT_TRUE(sv_pb.ok()) << sv_pb.status().message();
  auto sv_dec = catalog_detail::DeserializeSequenceValueProto(sv_pb.value());
  ASSERT_TRUE(sv_dec.ok()) << sv_dec.status().message();
  EXPECT_EQ(sv_dec.value().first, -42);
  EXPECT_TRUE(sv_dec.value().second);

  CompositeTypeEntry ctype;
  ctype.type_id = Catalog::kFirstUserTypeId;
  ctype.schema_name = "public";
  ctype.type_name = "addr_t";
  ctype.fields = {
      StructField{"city", LogicalType{TypeId::TEXT}},
      StructField{"zip", LogicalType{TypeId::INT4}},
  };
  auto ct_pb = catalog_detail::SerializeCompositeTypeProto(ctype);
  ASSERT_TRUE(ct_pb.ok()) << ct_pb.status().message();
  auto ct_dec = catalog_detail::DeserializeCompositeTypeProto(
      ct_pb.value(), Catalog::kFirstUserTypeId);
  ASSERT_TRUE(ct_dec.ok()) << ct_dec.status().message();
  EXPECT_EQ(ct_dec.value(), ctype);
  EXPECT_FALSE(catalog_detail::DeserializeCompositeTypeProto(
                   ct_pb.value(), Catalog::kFirstUserTypeId + 1)
                   .ok());
}

// =============================================================================
// Option B Regression Tests (UDT cf_meta GC, Bounded Spill Backfill,
// 64-Chunk Sequence Rollover & Cooperative Cancellation)
// =============================================================================

TEST(CatalogTest, MvccCatalogOptionBUdtGcAndMixedSavepoints) {
  test::ScopedTempDir tmp("rocksql_catalog_optionb_udt_gc_test");
  uint32_t drop_tid = 0;
  uint32_t keep_tid = 0;
  uint64_t drop_commit_ts = 0;

  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), true);
    auto cat = Catalog::Load(eng.get(), true).value();

    // 1. Create `t_gc` (ts1), add an index (ts2), and drop `t_gc` (ts3), then
    //    create a surviving table `t_keep` with stats.
    CreateTableRequest req;
    req.table_name = "t_gc";
    req.columns = {{0, "id", {TypeId::INT4}, false},
                   {1, "v", {TypeId::INT4}, true}};
    req.pk_column_names = {"id"};
    drop_tid =
        test_helpers::TestCreateTable(cat.get(), &mgr, req).value()->table_id;

    CreateIndexRequest ireq{.schema_name = "public",
                            .index_name = "idx_t_gc_v",
                            .table_name = "t_gc",
                            .is_unique = false,
                            .if_not_exists = false,
                            .key_columns = {{1, false}}};
    ASSERT_TRUE(test_helpers::TestCreateIndex(cat.get(), &mgr, ireq).ok());
    ASSERT_TRUE(
        test_helpers::TestDropTable(cat.get(), &mgr, "public", "t_gc", false)
            .ok());
    drop_commit_ts = mgr.CurrentTimestamp();

    CreateTableRequest keep_req;
    keep_req.table_name = "t_keep";
    keep_req.columns = {{0, "id", {TypeId::INT4}, false}};
    keep_req.pk_column_names = {"id"};
    keep_tid = test_helpers::TestCreateTable(cat.get(), &mgr, keep_req)
                   .value()
                   ->table_id;

    TableStats keep_stats;
    keep_stats.table_id = keep_tid;
    keep_stats.row_count = 42;
    keep_stats.column_stats = {ColumnStats{.col_id = 0,
                                           .null_frac = 0.0,
                                           .ndv = 42,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(42)}};
    ASSERT_TRUE(cat->UpdateTableStats(keep_stats).ok());

    // 2. Mixed DML + DDL + DROP TABLE + ClearTableStats + CREATE SEQUENCE
    //    inside nested savepoint -> ROLLBACK TO SAVEPOINT unwinds all inner
    //    `0x03` writes and `TxnDdlJournal` records cleanly while preserving
    //    outer changes.
    auto txn = mgr.Begin();
    {
      const CatalogView view = cat->View(txn.get());
      txn->Savepoint("sp_outer");

      ASSERT_TRUE(cat->CreateSchemaInTxn("survive_sch", false, txn.get()).ok());

      txn->Savepoint("sp_inner");

      ASSERT_TRUE(
          cat->DropTableInTxn("public", "t_keep", false, txn.get()).ok());
      ASSERT_TRUE(cat->ClearTableStatsInTxn(keep_tid, txn.get()).ok());
      CreateSequenceRequest sreq;
      sreq.seq_name = "ephemeral_seq";
      ASSERT_TRUE(cat->CreateSequenceInTxn(sreq, txn.get()).ok());

      EXPECT_FALSE(view.GetTable("public", "t_keep").ok());
      EXPECT_EQ(view.GetTableStats(keep_tid), nullptr);
      EXPECT_TRUE(view.GetSequence("public", "ephemeral_seq").ok());

      // Roll back inner savepoint: `t_keep` + its stats return, `ephemeral_seq`
      // vanishes, and `survive_sch` stays staged!
      ASSERT_TRUE(txn->RollbackToSavepoint("sp_inner").ok());
      EXPECT_TRUE(view.GetTable("public", "t_keep").ok());
      ASSERT_NE(view.GetTableStats(keep_tid), nullptr);
      EXPECT_EQ(view.GetTableStats(keep_tid)->row_count, 42u);
      EXPECT_FALSE(view.GetSequence("public", "ephemeral_seq").ok());
      EXPECT_TRUE(view.SchemaExists("survive_sch"));

      ASSERT_TRUE(txn->ReleaseSavepoint("sp_outer").ok());
    }
    ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());

    // Reclaim deferred drop for `t_gc`, advance `full_history_ts_low` past
    // `drop_commit_ts`, and compact all 3 UDT CFs (`cf_data`, `cf_index`,
    // `cf_meta`) so obsolete `cf_meta` versions/tombstones for `drop_tid` are
    // physically purged.
    ASSERT_EQ(cat->PendingDeferredDropCount(), 1u);
    ASSERT_EQ(
        cat->ReclaimDeferredDrops(drop_commit_ts).value().reclaimed_entries,
        1u);
    ASSERT_TRUE(eng->AdvanceFullHistoryTsLow(drop_commit_ts + 1).ok());
    ASSERT_TRUE(eng->CompactData().ok());

    std::string raw_val;
    EXPECT_FALSE(eng->GetAtTimestamp(KeyCodec::EncodeMetaTableKey(drop_tid),
                                     std::numeric_limits<uint64_t>::max(),
                                     &raw_val)
                     .value());
    EXPECT_TRUE(eng->GetAtTimestamp(KeyCodec::EncodeMetaTableKey(keep_tid),
                                    std::numeric_limits<uint64_t>::max(),
                                    &raw_val)
                    .value());
  }

  // Reopen and confirm `t_gc` is gone, `t_keep` + its stats + `survive_sch`
  // survived, and `ephemeral_seq` never existed.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), true).value();
    EXPECT_FALSE(cat->GetTableById(drop_tid).ok());
    EXPECT_TRUE(cat->GetTable("public", "t_keep").ok());
    ASSERT_NE(cat->GetTableStats(keep_tid), nullptr);
    EXPECT_EQ(cat->GetTableStats(keep_tid)->row_count, 42u);
    EXPECT_TRUE(cat->SchemaExists("survive_sch"));
    EXPECT_FALSE(cat->GetSequence("public", "ephemeral_seq").ok());
    EXPECT_EQ(cat->PendingDeferredDropCount(), 0u);
  }
}

TEST(CatalogTest, CreateIndexInTxnBoundedSpillUniqueDetectionAndCancellation) {
  test::ScopedTempDir tmp("rocksql_catalog_spill_cancel_idx_test");
  auto eng = RocksEngine::Open(tmp.string()).value();

  // Force `TxnWriteBuffer` to spill `stmt_mem_` to `stmt_spill_` after 512 B
  // so `CreateIndexInTxn` UNIQUE duplicate detection exercises spilled SSTs.
  TxnBufferConfig buf_cfg;
  buf_cfg.spill_bytes = 512;
  buf_cfg.spill_dir = (tmp.path() / "spill").string();

  TxnManager mgr(eng.get(), /*sync_wal=*/false, GroupCommitConfig{}, buf_cfg);
  auto cat = Catalog::Load(eng.get(), /*sync_wal=*/false).value();

  CreateTableRequest treq;
  treq.table_name = "big_u";
  treq.columns = {{0, "id", {TypeId::INT4}, false},
                  {1, "k", {TypeId::TEXT}, true}};
  treq.pk_column_names = {"id"};
  const uint32_t tid =
      test_helpers::TestCreateTable(cat.get(), &mgr, treq).value()->table_id;

  // Insert 120 rows where row #115 duplicates row #1's key (`"key_1_..."`).
  {
    auto txn = mgr.Begin();
    for (int32_t i = 1; i <= 120; ++i) {
      const std::string key_str =
          (i == 115)
              ? "key_1_padding_to_exceed_512_bytes"
              : ("key_" + std::to_string(i) + "_padding_to_exceed_512_bytes");
      const std::string pk = KeyCodec::EncodeTableLogicalKey(
          tid, std::vector<Value>{Value::MakeInt4(i)});
      const std::string row_val = RowCodec::EncodeLiveRow(
          1, std::vector<Value>{Value::MakeInt4(i), Value::MakeText(key_str)});
      ASSERT_TRUE(txn->BufferPut(pk, row_val, WriteIntent::INSERT).ok());
    }
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(txn.get()).ok());
  }

  // 1. Spilled UNIQUE backfill must detect duplicate at row #115 (`23505`).
  {
    auto txn = mgr.Begin();
    CreateIndexRequest ireq{.schema_name = "public",
                            .index_name = "idx_big_u_k",
                            .table_name = "big_u",
                            .is_unique = true,
                            .if_not_exists = false,
                            .key_columns = {{1, false}}};
    auto res = cat->CreateIndexInTxn(ireq, txn.get());
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::UNIQUE_VIOLATION);
    EXPECT_FALSE(txn->HasMetaWrites());
    mgr.Abort(txn.get());
  }

  // 2. Cooperative cancellation on a >256-row table aborts with `57014`.
  CreateTableRequest cancel_req;
  cancel_req.table_name = "cancel_t";
  cancel_req.columns = {{0, "id", {TypeId::INT4}, false},
                        {1, "v", {TypeId::INT4}, true}};
  cancel_req.pk_column_names = {"id"};
  const uint32_t cancel_tid =
      test_helpers::TestCreateTable(cat.get(), &mgr, cancel_req)
          .value()
          ->table_id;
  {
    auto txn = mgr.Begin();
    for (int32_t i = 1; i <= 400; ++i) {
      const std::string pk = KeyCodec::EncodeTableLogicalKey(
          cancel_tid, std::vector<Value>{Value::MakeInt4(i)});
      const std::string row_val = RowCodec::EncodeLiveRow(
          1, std::vector<Value>{Value::MakeInt4(i), Value::MakeInt4(i)});
      ASSERT_TRUE(txn->BufferPut(pk, row_val, WriteIntent::INSERT).ok());
    }
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(txn.get()).ok());
  }

  {
    SessionActivity activity(/*pid=*/1001);
    activity.BeginStatementExecution(/*statement_timeout_ms=*/0);
    activity.RequestCancel();

    auto txn = mgr.Begin();
    CreateIndexRequest ireq{.schema_name = "public",
                            .index_name = "idx_cancel",
                            .table_name = "cancel_t",
                            .is_unique = false,
                            .if_not_exists = false,
                            .key_columns = {{1, false}}};
    auto res = cat->CreateIndexInTxn(ireq, txn.get(), &activity);
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::QUERY_CANCELED);
    EXPECT_FALSE(txn->HasMetaWrites());
    mgr.Abort(txn.get());
  }
}

TEST(CatalogTest, SequenceManager64ChunkRolloverSurvivesAbortAndRestart) {
  test::ScopedTempDir tmp("rocksql_catalog_chunk_rollover_test");
  uint32_t max_seen_tid = 0;

  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), /*sync_wal=*/false);
    auto cat = Catalog::Load(eng.get(), /*sync_wal=*/false).value();

    // Allocate 70 table IDs across alternating committed & aborted txns to
    // cross the 64-chunk boundary (`[1..64] -> [65..128]`).
    for (int i = 0; i < 70; ++i) {
      auto txn = mgr.Begin();
      CreateTableRequest req;
      req.table_name = "chunk_t_" + std::to_string(i);
      req.columns = {{0, "id", {TypeId::INT4}, false}};
      req.pk_column_names = {"id"};
      auto res = cat->CreateTableInTxn(req, txn.get());
      ASSERT_TRUE(res.ok()) << res.status().message();
      EXPECT_GT(res.value()->table_id, max_seen_tid);
      max_seen_tid = res.value()->table_id;

      if ((i % 2) == 0) {
        ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());
      } else {
        mgr.Abort(txn.get());
      }
    }
    EXPECT_EQ(max_seen_tid, 70u);
    EXPECT_EQ(
        std::stoull(eng->GetSys(Catalog::kNextTableIdKey).value().value()),
        129u);
  }

  // Reopen from disk: next allocated table_id MUST start strictly past the
  // persisted chunk HWM (`129`), never colliding with committed or aborted IDs.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), /*sync_wal=*/false);
    auto cat = Catalog::Load(eng.get(), /*sync_wal=*/false).value();

    CreateTableRequest req;
    req.table_name = "post_restart_t";
    req.columns = {{0, "id", {TypeId::INT4}, false}};
    req.pk_column_names = {"id"};
    auto res = test_helpers::TestCreateTable(cat.get(), &mgr, req);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(res.value()->table_id, 129u);
  }
}

TEST(CatalogTest, TableSchemaHistoryAndMissingDefaultProtoRoundTrip) {
  test::ScopedTempDir tmp("rocksql_catalog_schema_history_test");

  // Build an evolved table across 3 versions:
  //   v1: [col_id=0 id INT4, col_id=1 dropped_col TEXT]
  //   v2: [col_id=0 id INT4, col_id=1 dropped_col TEXT, col_id=2 score INT4]
  //   v3: [col_id=0 id INT4, col_id=2 score INT4 (missing=42),
  //        col_id=3 tags ARRAY<TEXT> (missing={'a','b'}),
  //        col_id=4 dropped_col INT8 (same name, fresh col_id=4, missing=NULL)]
  const LogicalType arr_text = LogicalType::Array(LogicalType{TypeId::TEXT});
  const Value default_arr =
      Value::MakeArray(arr_text, {Value::MakeText("a"), Value::MakeText("b")});

  const std::string row_v1 = RowCodec::EncodeLiveRow(
      1, std::vector<Value>{Value::MakeInt4(1), Value::MakeText("old_v1")});
  const std::string row_v2 = RowCodec::EncodeLiveRow(
      2, std::vector<Value>{Value::MakeInt4(2), Value::MakeText("old_v2"),
                            Value::MakeInt4(99)});
  const std::string row_v3 = RowCodec::EncodeLiveRow(
      3, std::vector<Value>{Value::MakeInt4(3), Value::MakeInt4(77),
                            Value::MakeArray(arr_text, {Value::MakeText("z")}),
                            Value::MakeInt8(555)});

  uint32_t tid = 0;
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), /*sync_wal=*/false);
    auto cat = Catalog::Load(eng.get(), /*sync_wal=*/false).value();

    CreateTableRequest req;
    req.table_name = "evolved_tbl";
    req.columns = {{0, "id", {TypeId::INT4}, false},
                   {1, "dropped_col", {TypeId::TEXT}, true}};
    req.pk_column_names = {"id"};
    auto tbl_v1 = test_helpers::TestCreateTable(cat.get(), &mgr, req).value();
    tid = tbl_v1->table_id;

    // Stage evolved v3 catalog metadata with `schema_history` +
    // `missing_default_value` (including composite ARRAY).
    TableCatalogEntry v3 = *tbl_v1;
    v3.schema_version = 3;
    v3.next_col_id = 5;
    v3.columns = {
        ColumnDef{0, "id", LogicalType{TypeId::INT4}, false},
        ColumnDef{2,
                  "score",
                  LogicalType{TypeId::INT4},
                  false,
                  "42",
                  IdentityKind::NONE,
                  0,
                  0,
                  {},
                  Value::MakeInt4(42)},
        ColumnDef{3,
                  "tags",
                  arr_text,
                  true,
                  std::nullopt,
                  IdentityKind::NONE,
                  0,
                  0,
                  {},
                  default_arr},
        ColumnDef{4,
                  "dropped_col",
                  LogicalType{TypeId::INT8},
                  true,
                  std::nullopt,
                  IdentityKind::NONE,
                  0,
                  0,
                  {},
                  Value::Null(LogicalType{TypeId::INT8})},
    };
    v3.pk_col_indices = {0};
    v3.schema_history = {
        SchemaVersionEntry{1, {0, 1}},
        SchemaVersionEntry{2, {0, 1, 2}},
    };

    auto txn = mgr.Begin();
    TableOverlayMutationFlags flags;
    flags.row_layout_rewritten = true;
    ASSERT_TRUE(
        cat->StageTableMutationInTxn(
               txn.get(), std::make_shared<const TableCatalogEntry>(v3), flags)
            .ok());
    ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());
  }

  // Reopen from disk and verify Protobuf round-trip of `schema_history`,
  // `missing_default_value`, `evolution_layouts`, and `DecodeFullTableRow`
  // across v1, v2, and v3 rows.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), /*sync_wal=*/false).value();
    auto tbl_res = cat->GetTableById(tid);
    ASSERT_TRUE(tbl_res.ok()) << tbl_res.status().message();
    const TableCatalogEntry& tbl = *tbl_res.value();

    ASSERT_EQ(tbl.schema_version, 3u);
    ASSERT_EQ(tbl.schema_history.size(), 2u);
    EXPECT_EQ(tbl.schema_history[0], (SchemaVersionEntry{1, {0, 1}}));
    EXPECT_EQ(tbl.schema_history[1], (SchemaVersionEntry{2, {0, 1, 2}}));
    ASSERT_TRUE(tbl.columns[1].missing_default_value.has_value());
    EXPECT_EQ(*tbl.columns[1].missing_default_value, Value::MakeInt4(42));
    ASSERT_TRUE(tbl.columns[2].missing_default_value.has_value());
    EXPECT_EQ(*tbl.columns[2].missing_default_value, default_arr);
    ASSERT_TRUE(tbl.columns[3].missing_default_value.has_value());
    EXPECT_TRUE(tbl.columns[3].missing_default_value->IsNull());

    auto dec_v1 = DecodeFullTableRow(tbl, row_v1);
    ASSERT_TRUE(dec_v1.ok()) << dec_v1.status().message();
    EXPECT_EQ(dec_v1.value()[0], Value::MakeInt4(1));
    EXPECT_EQ(dec_v1.value()[1], Value::MakeInt4(42));
    EXPECT_EQ(dec_v1.value()[2], default_arr);
    EXPECT_TRUE(dec_v1.value()[3].IsNull());

    auto dec_v2 = DecodeFullTableRow(tbl, row_v2);
    ASSERT_TRUE(dec_v2.ok()) << dec_v2.status().message();
    EXPECT_EQ(dec_v2.value()[0], Value::MakeInt4(2));
    EXPECT_EQ(dec_v2.value()[1], Value::MakeInt4(99));
    EXPECT_EQ(dec_v2.value()[2], default_arr);
    EXPECT_TRUE(dec_v2.value()[3].IsNull());

    auto dec_v3 = DecodeFullTableRow(tbl, row_v3);
    ASSERT_TRUE(dec_v3.ok()) << dec_v3.status().message();
    EXPECT_EQ(dec_v3.value()[0], Value::MakeInt4(3));
    EXPECT_EQ(dec_v3.value()[1], Value::MakeInt4(77));
    EXPECT_EQ(dec_v3.value()[2],
              Value::MakeArray(arr_text, {Value::MakeText("z")}));
    EXPECT_EQ(dec_v3.value()[3], Value::MakeInt8(555));
  }
}

TEST(CatalogTest, ColumnarOptionsAndReplicaProtobufRoundTripAndValidation) {
  TableCatalogEntry row_tbl;
  row_tbl.table_id = 42;
  row_tbl.storage_id = 42;
  row_tbl.schema_name = "public";
  row_tbl.table_name = "metrics";
  row_tbl.pk_constraint_name = "metrics_pkey";
  row_tbl.schema_version = 1;
  row_tbl.next_col_id = 2;
  row_tbl.columns = {
      ColumnDef{0, "id", LogicalType{TypeId::INT4}, false},
      ColumnDef{1, "val", LogicalType{TypeId::INT8}, true},
  };
  row_tbl.pk_col_indices = {0};

  // 1. Default table has no columnar options or replica (`std::nullopt`) and
  //    round-trips cleanly.
  EXPECT_FALSE(row_tbl.columnar_options.has_value());
  EXPECT_FALSE(row_tbl.columnar_replica.has_value());
  EXPECT_FALSE(row_tbl.HasReadyColumnarReplica());
  auto row_bytes = catalog_detail::SerializeTableProto(row_tbl);
  ASSERT_TRUE(row_bytes.ok()) << row_bytes.status().message();
  auto row_dec = catalog_detail::DeserializeTableProto(row_bytes.value(), 42);
  ASSERT_TRUE(row_dec.ok()) << row_dec.status().message();
  EXPECT_FALSE(row_dec.value().columnar_options.has_value());
  EXPECT_FALSE(row_dec.value().columnar_replica.has_value());
  EXPECT_FALSE(row_dec.value().HasReadyColumnarReplica());
  EXPECT_EQ(row_dec.value(), row_tbl);

  // 2. `ColumnarStorageOptions` (tag 33) and `ColumnarReplicaRuntime` (tag 21)
  //    persist across all lifecycle states and compression modes, and
  //    `HasReadyColumnarReplica()` returns true strictly for `READY`.
  struct Case {
    ColumnarStorageOptions opts;
    ColumnarReplicaRuntime runtime;
  };
  const std::vector<Case> cases = {
      Case{
          .opts =
              ColumnarStorageOptions{
                  .row_group_target_rows = 65536,
                  .compression = ColumnarCompression::ZSTD,
              },
          .runtime =
              ColumnarReplicaRuntime{
                  .replica_id = 7,
                  .state = ColumnarReplicaState::BACKFILLING,
              },
      },
      Case{
          .opts =
              ColumnarStorageOptions{
                  .row_group_target_rows = 16384,
                  .compression = ColumnarCompression::LZ4,
                  .order_by_col_ids = {0},
                  .order_by_desc = {false},
              },
          .runtime =
              ColumnarReplicaRuntime{
                  .replica_id = 19,
                  .state = ColumnarReplicaState::READY,
              },
      },
      Case{
          .opts =
              ColumnarStorageOptions{
                  .row_group_target_rows = 4096,
                  .compression = ColumnarCompression::NONE,
              },
          .runtime =
              ColumnarReplicaRuntime{
                  .replica_id = 99,
                  .state = ColumnarReplicaState::DROPPING,
              },
      },
  };

  for (const Case& tc : cases) {
    TableCatalogEntry col_tbl = row_tbl;
    col_tbl.columnar_mode = ColumnarStorageMode::REPLICA;
    col_tbl.columnar_options = tc.opts;
    col_tbl.columnar_replica = tc.runtime;
    EXPECT_FALSE(col_tbl == row_tbl);
    EXPECT_EQ(col_tbl.HasReadyColumnarReplica(),
              tc.runtime.state == ColumnarReplicaState::READY);

    auto col_bytes = catalog_detail::SerializeTableProto(col_tbl);
    ASSERT_TRUE(col_bytes.ok()) << col_bytes.status().message();
    auto col_dec = catalog_detail::DeserializeTableProto(col_bytes.value(), 42);
    ASSERT_TRUE(col_dec.ok()) << col_dec.status().message();
    ASSERT_TRUE(col_dec.value().columnar_options.has_value());
    ASSERT_TRUE(col_dec.value().columnar_replica.has_value());
    EXPECT_EQ(*col_dec.value().columnar_options, tc.opts);
    EXPECT_EQ(*col_dec.value().columnar_replica, tc.runtime);
    EXPECT_EQ(col_dec.value(), col_tbl);
  }

  // 3. Required table defaults (`storage_id`, `pk_constraint_name` when
  //    `!has_hidden_rowid`, and `toast_options`) are enforced strictly on both
  //    serialize and deserialize.
  {
    TableCatalogEntry missing_sid = row_tbl;
    missing_sid.storage_id = 0;
    EXPECT_FALSE(catalog_detail::SerializeTableProto(missing_sid).ok());

    TableCatalogEntry missing_pk = row_tbl;
    missing_pk.pk_constraint_name.clear();
    EXPECT_FALSE(catalog_detail::SerializeTableProto(missing_pk).ok());

    // Hand-craft minimal wire-valid TableCatalogEntryPb missing storage_id
    // (tag 19), pk_constraint_name (tag 8), or toast_options (tag 22).
    auto append_varint = [](std::string* out, uint64_t v) {
      while (v >= 0x80u) {
        out->push_back(static_cast<char>((v & 0x7Fu) | 0x80u));
        v >>= 7;
      }
      out->push_back(static_cast<char>(v));
    };
    auto append_tag = [&](std::string* out, uint32_t field_num,
                          uint32_t wire_type) {
      append_varint(out, (static_cast<uint64_t>(field_num) << 3) | wire_type);
    };
    auto append_varint_field = [&](std::string* out, uint32_t field_num,
                                   uint64_t v) {
      append_tag(out, field_num, 0u);
      append_varint(out, v);
    };
    auto append_bytes_field = [&](std::string* out, uint32_t field_num,
                                  std::string_view payload) {
      append_tag(out, field_num, 2u);
      append_varint(out, payload.size());
      out->append(payload);
    };
    auto make_wire_table = [&](bool has_sid, bool has_pk_name, bool has_toast,
                               bool hidden_rowid) {
      std::string out;
      append_varint_field(&out, 1u, 42u);       // table_id
      append_bytes_field(&out, 2u, "public");   // schema_name
      append_bytes_field(&out, 3u, "metrics");  // table_name
      append_varint_field(&out, 4u, 1u);        // schema_version
      if (has_pk_name) {
        append_bytes_field(&out, 8u, "metrics_pkey");  // pk_constraint_name
      }
      std::string type_pb;
      append_varint_field(
          &type_pb, 1u,
          static_cast<uint32_t>(hidden_rowid ? TypeId::INT8 : TypeId::INT4));
      std::string col_pb;
      append_varint_field(&col_pb, 1u, 0u);  // col_id
      append_bytes_field(&col_pb, 2u, hidden_rowid ? "_rowid" : "id");
      append_bytes_field(&col_pb, 3u, type_pb);
      append_varint_field(&col_pb, 4u, 0u);  // nullable = false
      append_bytes_field(&out, 9u, col_pb);  // columns
      append_varint_field(&out, 10u, 0u);    // pk_col_indices = [0]
      if (hidden_rowid) {
        append_varint_field(&out, 11u, 1u);  // has_hidden_rowid = true
      }
      if (has_sid) {
        append_varint_field(&out, 19u, 42u);  // storage_id
      }
      if (has_toast) {
        std::string toast_pb;
        append_varint_field(&toast_pb, 1u, 4096u);  // toast_threshold
        append_varint_field(&toast_pb, 2u, 1u);     // TOAST_COMPRESSION_LZ4
        append_bytes_field(&out, 22u, toast_pb);    // toast_options
      }
      return out;
    };

    const std::string valid_wire = make_wire_table(true, true, true, false);
    ASSERT_TRUE(catalog_detail::DeserializeTableProto(valid_wire, 42).ok());

    const std::string valid_hidden = make_wire_table(true, false, true, true);
    ASSERT_TRUE(catalog_detail::DeserializeTableProto(valid_hidden, 42).ok());

    auto no_sid = catalog_detail::DeserializeTableProto(
        make_wire_table(false, true, true, false), 42);
    EXPECT_FALSE(no_sid.ok());
    EXPECT_EQ(no_sid.status().sql_state(), SqlState::INTERNAL_ERROR);

    auto no_pk = catalog_detail::DeserializeTableProto(
        make_wire_table(true, false, true, false), 42);
    EXPECT_FALSE(no_pk.ok());
    EXPECT_EQ(no_pk.status().sql_state(), SqlState::INTERNAL_ERROR);

    auto no_toast = catalog_detail::DeserializeTableProto(
        make_wire_table(true, true, false, false), 42);
    EXPECT_FALSE(no_toast.ok());
    EXPECT_EQ(no_toast.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  // 4. Invalid `ColumnarStorageOptions` / `ColumnarReplicaRuntime` values
  //    (`replica_id == 0`, `row_group_target_rows == 0`, or unknown enum
  //    values) are rejected.
  {
    TableCatalogEntry bad_id = row_tbl;
    bad_id.columnar_mode = ColumnarStorageMode::REPLICA;
    bad_id.columnar_options = ColumnarStorageOptions{};
    bad_id.columnar_replica = ColumnarReplicaRuntime{
        .replica_id = 0,
        .state = ColumnarReplicaState::READY,
    };
    EXPECT_FALSE(catalog_detail::SerializeTableProto(bad_id).ok());

    TableCatalogEntry bad_rg = row_tbl;
    bad_rg.columnar_mode = ColumnarStorageMode::REPLICA;
    bad_rg.columnar_options = ColumnarStorageOptions{
        .row_group_target_rows = 0,
    };
    bad_rg.columnar_replica = ColumnarReplicaRuntime{
        .replica_id = 5,
        .state = ColumnarReplicaState::READY,
    };
    EXPECT_FALSE(catalog_detail::SerializeTableProto(bad_rg).ok());

    // Hand-craft tag 28 (`columnar_mode = REPLICA`), tag 33 (`columnar_options`
    // with `row_group_target_rows = 1024`), and tag 21 (`columnar_replica` with
    // `replica_id = 3` and invalid `state = 9`).
    std::string opts_msg;
    opts_msg.push_back(static_cast<char>((1u << 3) | 0u));
    opts_msg.push_back(static_cast<char>(0x80));
    opts_msg.push_back(static_cast<char>(0x08));

    std::string rep_msg;
    rep_msg.push_back(static_cast<char>((1u << 3) | 0u));
    rep_msg.push_back(static_cast<char>(3u));
    rep_msg.push_back(static_cast<char>((2u << 3) | 0u));
    rep_msg.push_back(static_cast<char>(9u));

    std::string corrupt_bytes = row_bytes.value();
    // tag 28 varint = 1 (COLUMNAR_MODE_REPLICA): (28 << 3) | 0 = 224 -> 0xE0 0x01
    corrupt_bytes.push_back(static_cast<char>(0xE0));
    corrupt_bytes.push_back(static_cast<char>(0x01));
    corrupt_bytes.push_back(static_cast<char>(1u));
    // tag 33 bytes: (33 << 3) | 2 = 266 -> 0x8A 0x02
    corrupt_bytes.push_back(static_cast<char>(0x8A));
    corrupt_bytes.push_back(static_cast<char>(0x02));
    corrupt_bytes.push_back(static_cast<char>(opts_msg.size()));
    corrupt_bytes.append(opts_msg);
    // tag 21 bytes: (21 << 3) | 2 = 170 -> 0xAA 0x01
    corrupt_bytes.push_back(static_cast<char>(0xAA));
    corrupt_bytes.push_back(static_cast<char>(0x01));
    corrupt_bytes.push_back(static_cast<char>(rep_msg.size()));
    corrupt_bytes.append(rep_msg);

    auto bad_dec = catalog_detail::DeserializeTableProto(corrupt_bytes, 42);
    EXPECT_FALSE(bad_dec.ok());
    EXPECT_EQ(bad_dec.status().sql_state(), SqlState::INTERNAL_ERROR);
  }
}

TEST(CatalogTest,
     StorageIdAndStorageHistoryMvccResolutionAndProtobufRoundTrip) {
  TableCatalogEntry tbl;
  tbl.table_id = 10;
  tbl.storage_id = 10;
  tbl.schema_name = "public";
  tbl.table_name = "t_gen";
  tbl.pk_constraint_name = "t_gen_pkey";
  tbl.schema_version = 1;
  tbl.next_col_id = 1;
  tbl.columns = {ColumnDef{0, "id", LogicalType{TypeId::INT4}, false}};
  tbl.pk_col_indices = {0};

  // Initial state (`storage_id == table_id`, empty `storage_history`): both
  // active and snapshot-versioned helpers resolve to `10`.
  EXPECT_EQ(tbl.effective_storage_id(), 10u);
  EXPECT_EQ(tbl.effective_storage_id_for_read_ts(0), 10u);
  EXPECT_EQ(tbl.effective_storage_id_for_read_ts(100), 10u);

  // Simulate two committed TRUNCATEs (at ts=50 and ts=80) plus one uncommitted
  // same-txn TRUNCATE (`pending_commit_ts_stamp = true`):
  //   - `read_ts < 50`  -> generation 10
  //   - `50 <= read_ts < 80` -> generation 21
  //   - `read_ts >= 80` -> active generation 33 (skipping pending entry 25)
  tbl.storage_id = 33;
  tbl.storage_history = {
      StorageGenerationEntry{10, 50, /*pending_commit_ts_stamp=*/false},
      StorageGenerationEntry{21, 80, /*pending_commit_ts_stamp=*/false},
      StorageGenerationEntry{25, 0, /*pending_commit_ts_stamp=*/true},
  };

  EXPECT_EQ(tbl.effective_storage_id(), 33u);
  EXPECT_EQ(tbl.effective_storage_id_for_read_ts(0), 10u);
  EXPECT_EQ(tbl.effective_storage_id_for_read_ts(49), 10u);
  EXPECT_EQ(tbl.effective_storage_id_for_read_ts(50), 21u);
  EXPECT_EQ(tbl.effective_storage_id_for_read_ts(79), 21u);
  EXPECT_EQ(tbl.effective_storage_id_for_read_ts(80), 33u);
  EXPECT_EQ(tbl.effective_storage_id_for_read_ts(500), 33u);

  // Round-trip through Protobuf tags 19 & 20 and verify `operator==`.
  auto enc = catalog_detail::SerializeTableProto(tbl);
  ASSERT_TRUE(enc.ok()) << enc.status().message();
  auto dec = catalog_detail::DeserializeTableProto(enc.value(), 10);
  ASSERT_TRUE(dec.ok()) << dec.status().message();
  EXPECT_EQ(dec.value(), tbl);
  EXPECT_EQ(dec.value().storage_id, 33u);
  ASSERT_EQ(dec.value().storage_history.size(), 3u);
  EXPECT_EQ(dec.value().storage_history[0].storage_id, 10u);
  EXPECT_EQ(dec.value().storage_history[0].replaced_commit_ts, 50u);
  EXPECT_FALSE(dec.value().storage_history[0].pending_commit_ts_stamp);
  EXPECT_TRUE(dec.value().storage_history[2].pending_commit_ts_stamp);

  // Mutating `storage_id` or `storage_history` must be detected by `operator==`.
  TableCatalogEntry diff = tbl;
  diff.storage_id = 34;
  EXPECT_FALSE(diff == tbl);
  diff.storage_id = 33;
  diff.storage_history[0].replaced_commit_ts = 51;
  EXPECT_FALSE(diff == tbl);
}

TEST(CatalogTest,
     CreateUniqueIndexStreamingSpilledMergeDedupSuccessAndCleanup) {
  test::ScopedTempDir tmp("rocksql_catalog_unique_merge_dedup_test");
  auto eng = RocksEngine::Open(tmp.string()).value();

  // Configure a tiny `spill_bytes` (512 B) so 200 non-NULL unique rows + 15
  // NULL rows spill multiple sorted runs into `SortedSpillFile` and K-way
  // merge via `SpillMergeCursor` without random per-row `pread()` probes.
  TxnBufferConfig buf_cfg;
  buf_cfg.spill_bytes = 512;
  buf_cfg.spill_dir = (tmp.path() / "spill").string();

  TxnManager mgr(eng.get(), /*sync_wal=*/false, GroupCommitConfig{}, buf_cfg);
  auto cat = Catalog::Load(eng.get(), /*sync_wal=*/false).value();

  CreateTableRequest treq;
  treq.table_name = "merge_u";
  treq.columns = {{0, "id", {TypeId::INT4}, false},
                  {1, "k", {TypeId::TEXT}, true}};
  treq.pk_column_names = {"id"};
  const uint32_t tid =
      test_helpers::TestCreateTable(cat.get(), &mgr, treq).value()->table_id;

  // Insert 200 distinct non-NULL keys in scrambled order + 15 NULL rows
  // (PostgreSQL treats multiple NULLs as distinct in UNIQUE indexes).
  {
    auto txn = mgr.Begin();
    for (int32_t i = 1; i <= 200; ++i) {
      const int32_t scrambled = ((i * 73) % 200) + 1;
      const std::string key_str =
          "uniq_" + std::to_string(scrambled) + "_padding_to_trigger_spills";
      const std::string pk = KeyCodec::EncodeTableLogicalKey(
          tid, std::vector<Value>{Value::MakeInt4(i)});
      const std::string row_val = RowCodec::EncodeLiveRow(
          1, std::vector<Value>{Value::MakeInt4(i), Value::MakeText(key_str)});
      ASSERT_TRUE(txn->BufferPut(pk, row_val, WriteIntent::INSERT).ok());
    }
    for (int32_t i = 201; i <= 215; ++i) {
      const std::string pk = KeyCodec::EncodeTableLogicalKey(
          tid, std::vector<Value>{Value::MakeInt4(i)});
      const std::string row_val = RowCodec::EncodeLiveRow(
          1, std::vector<Value>{Value::MakeInt4(i),
                                Value::Null(LogicalType{TypeId::TEXT})});
      ASSERT_TRUE(txn->BufferPut(pk, row_val, WriteIntent::INSERT).ok());
    }
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(txn.get()).ok());
  }

  // 1. Clean spilled UNIQUE backfill succeeds and indexes all 215 rows (200
  //    non-NULL + 15 NULL) with zero orphaned `.spill` files remaining.
  uint32_t idx_id = 0;
  {
    auto txn = mgr.Begin();
    CreateIndexRequest ireq{.schema_name = "public",
                            .index_name = "idx_merge_u_k",
                            .table_name = "merge_u",
                            .is_unique = true,
                            .if_not_exists = false,
                            .key_columns = {{1, false}}};
    auto res = cat->CreateIndexInTxn(ireq, txn.get());
    ASSERT_TRUE(res.ok()) << res.status().message();
    idx_id = res.value().index_id;
    ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());
  }

  // Verify every single one of the 215 index entries was persisted cleanly.
  {
    auto txn = mgr.Begin();
    const std::string pfx = KeyCodec::EncodeIndexPrefix(tid, idx_id);
    auto iter = txn->ScanPrefix(pfx);
    ASSERT_TRUE(iter != nullptr);
    size_t count = 0;
    for (; iter->Valid(); iter->Next()) {
      ++count;
    }
    EXPECT_TRUE(iter->status().ok());
    EXPECT_EQ(count, 215u);
    iter.reset();
    mgr.Abort(txn.get());
  }

  // Verify zero orphaned `.spill` files remain in `buf_cfg.spill_dir`.
  if (std::filesystem::exists(buf_cfg.spill_dir)) {
    size_t leftover_files = 0;
    for (const auto& entry :
         std::filesystem::directory_iterator(buf_cfg.spill_dir)) {
      if (entry.is_regular_file()) {
        ++leftover_files;
      }
    }
    EXPECT_EQ(leftover_files, 0u);
  }
}

TEST(CatalogTest, GraphIndexSpecDescriptorCodecAndExtraColHooks) {
  // 1. Access method descriptor & parser registration (`pg_am.oid = 603`).
  EXPECT_EQ(ParseIndexAccessMethod("graph"), IndexAccessMethod::GRAPH);
  EXPECT_EQ(ParseIndexAccessMethod("GRAPH"), IndexAccessMethod::GRAPH);

  const IndexAmDescriptor& desc =
      GetIndexAmDescriptor(IndexAccessMethod::GRAPH);
  EXPECT_EQ(desc.method, IndexAccessMethod::GRAPH);
  EXPECT_EQ(desc.sql_name, "graph");
  EXPECT_EQ(desc.pg_am_oid, kIndexAmOidGraph);
  EXPECT_EQ(desc.pg_am_oid, 603);
  EXPECT_EQ(desc.sidecar_kind, SidecarKind::GRAPH_INDEX);
  EXPECT_FALSE(desc.supports_unique);
  EXPECT_FALSE(desc.supports_ordering);
  EXPECT_TRUE(desc.supports_with_options);
  EXPECT_FALSE(desc.supports_opclass);
  EXPECT_EQ(desc.min_key_columns, 2u);
  EXPECT_EQ(desc.max_key_columns, 2u);

  // 2. Open-closed `IndexAmSpec` extra-column hooks (`DROP`/`RENAME COLUMN`).
  auto spec = std::make_shared<GraphIndexSpec>(
      GraphNodeKeyKind::UUID, /*directed=*/false,
      /*weight_col_id=*/3u, /*label_col_id=*/4u, "w", "lbl");
  EXPECT_TRUE(spec->ReferencesExtraColumnId(3u));
  EXPECT_TRUE(spec->ReferencesExtraColumnId(4u));
  EXPECT_FALSE(spec->ReferencesExtraColumnId(1u));

  auto renamed_w = spec->WithRenamedColumn(3u, "edge_weight");
  ASSERT_NE(renamed_w, nullptr);
  EXPECT_EQ(static_cast<const GraphIndexSpec&>(*renamed_w).weight_col_name,
            "edge_weight");
  EXPECT_EQ(static_cast<const GraphIndexSpec&>(*renamed_w).label_col_name,
            "lbl");
  EXPECT_EQ(spec->WithRenamedColumn(99u, "unused"), nullptr);

  // 3. `format_with_clause` & `format_reloptions` formatting.
  IndexCatalogEntry idx(10, 1, "public", "idx_edges_g", false,
                        {IndexColumnDef{0, false}, IndexColumnDef{1, false}},
                        /*created_ts=*/12, /*constraint=*/false,
                        IndexAccessMethod::GRAPH, /*artifact_id=*/888,
                        renamed_w);
  EXPECT_TRUE(idx.IsGraph());
  EXPECT_EQ(idx.SidecarKindOpt(), SidecarKind::GRAPH_INDEX);
  EXPECT_EQ(desc.format_with_clause(idx),
            "directed=false, weight_col='edge_weight', label_col='lbl'");
  EXPECT_EQ(desc.format_reloptions(idx),
            (std::vector<std::string>{
                "directed=false", "weight_col=edge_weight", "label_col=lbl"}));

  // 4. Protobuf TableCatalogEntry round-trip (with & without optional cols).
  TableCatalogEntry tbl;
  tbl.table_id = 1;
  tbl.storage_id = 1;
  tbl.schema_name = "public";
  tbl.table_name = "edges";
  tbl.pk_constraint_name = "edges_pkey";
  tbl.schema_version = 1;
  tbl.columns = {
      ColumnDef{1, "src", LogicalType{TypeId::UUID}, false},
      ColumnDef{2, "dst", LogicalType{TypeId::UUID}, false},
      ColumnDef{3, "edge_weight", LogicalType{TypeId::FLOAT8}, true},
      ColumnDef{4, "lbl", LogicalType{TypeId::TEXT}, true},
  };
  tbl.pk_col_indices = {0, 1};
  tbl.indexes.push_back(idx);

  auto simple_spec =
      std::make_shared<GraphIndexSpec>(GraphNodeKeyKind::INT64, true);
  IndexCatalogEntry idx_simple(
      11, 1, "public", "idx_edges_simple", false,
      {IndexColumnDef{0, false}, IndexColumnDef{1, false}}, 13, false,
      IndexAccessMethod::GRAPH, 889, simple_spec);
  tbl.indexes.push_back(idx_simple);

  auto raw_tbl = catalog_detail::SerializeTableProto(tbl);
  ASSERT_TRUE(raw_tbl.ok()) << raw_tbl.status().message();
  auto dec_tbl = catalog_detail::DeserializeTableProto(raw_tbl.value(), 1);
  ASSERT_TRUE(dec_tbl.ok()) << dec_tbl.status().message();
  ASSERT_EQ(dec_tbl.value().indexes.size(), 2u);
  EXPECT_EQ(dec_tbl.value().indexes[0], idx);
  EXPECT_EQ(dec_tbl.value().indexes[1], idx_simple);

  // 5. Protobuf DeferredDropEntry round-trip with `SidecarKind::GRAPH_INDEX`.
  DeferredDropEntry drop;
  drop.drop_id = 55;
  drop.drop_ts = 100;
  drop.retired_sidecars.push_back(
      RetiredSidecarArtifact{SidecarKind::GRAPH_INDEX, 999});
  auto raw_drop = catalog_detail::SerializeDeferredDropProto(drop);
  ASSERT_TRUE(raw_drop.ok()) << raw_drop.status().message();
  auto dec_drop =
      catalog_detail::DeserializeDeferredDropProto(raw_drop.value(), 55);
  ASSERT_TRUE(dec_drop.ok()) << dec_drop.status().message();
  ASSERT_EQ(dec_drop.value().retired_sidecars.size(), 1u);
  EXPECT_EQ(dec_drop.value().retired_sidecars[0],
            (RetiredSidecarArtifact{SidecarKind::GRAPH_INDEX, 999}));
}

TEST(CatalogTest, SpatialColumnStatsProtoRoundTripAndValidation) {
  TableCatalogEntry tbl;
  tbl.table_id = 42;
  tbl.storage_id = 42;
  tbl.schema_name = "public";
  tbl.table_name = "spatial_meta";
  tbl.pk_constraint_name = "spatial_meta_pkey";
  tbl.schema_version = 1;
  tbl.columns = {
      ColumnDef{1, "id", LogicalType{TypeId::INT4}, false},
      ColumnDef{2, "geom", LogicalType{TypeId::GEOMETRY}, true},
      ColumnDef{3, "note", LogicalType{TypeId::TEXT}, true},
  };
  tbl.pk_col_indices = {0};

  auto make_valid_stats = [&]() {
    SpatialColumnStats ss;
    ss.sampled_non_empty = 120;
    ss.sampled_empty = 5;
    ss.grid_extent = BBox2D{10.0, 20.0, 30.0, 40.0};
    ss.observed_extent = BBox2D{0.0, 0.0, 50.0, 60.0};
    ss.grid_nx = 2;
    ss.grid_ny = 3;
    ss.cell_counts = {10.0f, 20.0f, 30.0f, 15.0f, 25.0f, 20.0f};
    ss.avg_bbox_width = 1.5;
    ss.avg_bbox_height = 2.5;
    ss.uniform_srid = 4326;

    ColumnStats geom_cs;
    geom_cs.col_id = 2;
    geom_cs.null_frac = 0.1;
    geom_cs.ndv = 100;
    geom_cs.avg_width = 61;
    geom_cs.spatial_stats = ss;

    TableStats ts;
    ts.table_id = tbl.table_id;
    ts.row_count = 139;
    ts.column_stats.push_back(geom_cs);
    return ts;
  };

  // Valid round-trip (non-empty grid).
  const TableStats valid = make_valid_stats();
  auto raw_valid = catalog_detail::SerializeTableStatsProto(valid);
  ASSERT_TRUE(raw_valid.ok()) << raw_valid.status().message();
  auto dec_valid =
      catalog_detail::DeserializeTableStatsProto(raw_valid.value(), tbl);
  ASSERT_TRUE(dec_valid.ok()) << dec_valid.status().message();
  ASSERT_EQ(dec_valid.value().column_stats.size(), 1u);
  EXPECT_EQ(dec_valid.value().column_stats[0].spatial_stats,
            valid.column_stats[0].spatial_stats);
  EXPECT_EQ(dec_valid.value().column_stats[0], valid.column_stats[0]);

  // `ColumnStats::operator==` must include `spatial_stats`.
  ColumnStats mutated_cs = valid.column_stats[0];
  mutated_cs.spatial_stats->uniform_srid = 3857;
  EXPECT_NE(mutated_cs, valid.column_stats[0]);

  // Valid round-trip (all-EMPTY geometry column: `sampled_non_empty == 0`).
  {
    TableStats empty_ts = make_valid_stats();
    SpatialColumnStats empty_ss;
    empty_ss.sampled_non_empty = 0;
    empty_ss.sampled_empty = 7;
    empty_ss.uniform_srid = 4326;
    empty_ts.column_stats[0].spatial_stats = empty_ss;
    auto raw = catalog_detail::SerializeTableStatsProto(empty_ts);
    ASSERT_TRUE(raw.ok());
    auto dec = catalog_detail::DeserializeTableStatsProto(raw.value(), tbl);
    ASSERT_TRUE(dec.ok()) << dec.status().message();
    EXPECT_EQ(dec.value().column_stats[0].spatial_stats, empty_ss);
  }

  auto expect_rejected = [&](const TableStats& bad, const char* label) {
    auto raw = catalog_detail::SerializeTableStatsProto(bad);
    ASSERT_TRUE(raw.ok()) << label;
    auto dec = catalog_detail::DeserializeTableStatsProto(raw.value(), tbl);
    EXPECT_FALSE(dec.ok()) << label;
    EXPECT_EQ(dec.status().sql_state(), SqlState::INTERNAL_ERROR) << label;
  };

  // Non-geometry column with spatial_stats.
  {
    TableStats bad;
    bad.table_id = tbl.table_id;
    bad.row_count = 10;
    ColumnStats note_cs;
    note_cs.col_id = 3;
    note_cs.spatial_stats = valid.column_stats[0].spatial_stats;
    bad.column_stats.push_back(note_cs);
    expect_rejected(bad, "spatial_stats on TEXT column");
  }

  // Invalid SRID values.
  {
    TableStats bad = make_valid_stats();
    bad.column_stats[0].spatial_stats->uniform_srid = -2;
    expect_rejected(bad, "uniform_srid = -2");
  }
  {
    TableStats bad = make_valid_stats();
    bad.column_stats[0].spatial_stats->uniform_srid = kMaxGeometrySrid + 1;
    expect_rejected(bad, "uniform_srid out of range");
  }

  // Non-empty grid metadata when `sampled_non_empty == 0`.
  {
    TableStats bad = make_valid_stats();
    bad.column_stats[0].spatial_stats->sampled_non_empty = 0;
    expect_rejected(bad, "zero sampled_non_empty with grid");
  }
  {
    TableStats bad = make_valid_stats();
    auto& ss = *bad.column_stats[0].spatial_stats;
    ss.sampled_non_empty = 0;
    ss.grid_nx = 0;
    ss.grid_ny = 0;
    ss.cell_counts.clear();
    expect_rejected(bad, "zero sampled_non_empty with non-zero avg_bbox_width");
  }
  {
    TableStats bad = make_valid_stats();
    SpatialColumnStats ss;
    ss.sampled_non_empty = 0;
    ss.grid_extent = BBox2D{1.0, 2.0, 3.0, 4.0};
    bad.column_stats[0].spatial_stats = ss;
    expect_rejected(bad, "zero sampled_non_empty with stray grid_extent");
  }
  {
    TableStats bad = make_valid_stats();
    SpatialColumnStats ss;
    ss.sampled_non_empty = 0;
    ss.observed_extent =
        BBox2D{std::numeric_limits<double>::quiet_NaN(), 0.0, 1.0, 1.0};
    bad.column_stats[0].spatial_stats = ss;
    expect_rejected(bad, "zero sampled_non_empty with NaN observed_extent");
  }

  // NaN and inverted extents.
  {
    TableStats bad = make_valid_stats();
    bad.column_stats[0].spatial_stats->grid_extent.min_x =
        std::numeric_limits<double>::quiet_NaN();
    expect_rejected(bad, "NaN grid_extent");
  }
  {
    TableStats bad = make_valid_stats();
    bad.column_stats[0].spatial_stats->grid_extent.min_x = 100.0;
    expect_rejected(bad, "inverted grid_extent");
  }
  {
    TableStats bad = make_valid_stats();
    bad.column_stats[0].spatial_stats->observed_extent.min_y = 100.0;
    expect_rejected(bad, "inverted observed_extent");
  }

  // Out-of-range grid dimensions & mismatched cell_counts length.
  {
    TableStats bad = make_valid_stats();
    auto& ss = *bad.column_stats[0].spatial_stats;
    ss.grid_nx = kMaxSpatialGridDim + 1;
    ss.grid_ny = 1;
    ss.cell_counts.assign(ss.grid_nx, 1.0f);
    expect_rejected(bad, "grid_nx > kMaxSpatialGridDim");
  }
  {
    TableStats bad = make_valid_stats();
    auto& ss = *bad.column_stats[0].spatial_stats;
    ss.grid_nx = 1;
    ss.grid_ny = kMaxSpatialGridDim + 1;
    ss.cell_counts.assign(ss.grid_ny, 1.0f);
    expect_rejected(bad, "grid_ny > kMaxSpatialGridDim");
  }
  {
    TableStats bad = make_valid_stats();
    bad.column_stats[0].spatial_stats->cell_counts.pop_back();
    expect_rejected(bad, "cell_counts size mismatch");
  }
  {
    TableStats bad = make_valid_stats();
    bad.column_stats[0].spatial_stats->cell_counts.assign(
        kMaxSpatialGridDim * kMaxSpatialGridDim + 1u, 1.0f);
    expect_rejected(bad, "oversized cell_counts");
  }

  // Negative / non-finite cell counts and avg bbox dims.
  {
    TableStats bad = make_valid_stats();
    bad.column_stats[0].spatial_stats->cell_counts[0] = -0.5f;
    expect_rejected(bad, "negative cell_count");
  }
  {
    TableStats bad = make_valid_stats();
    bad.column_stats[0].spatial_stats->cell_counts[0] =
        std::numeric_limits<float>::quiet_NaN();
    expect_rejected(bad, "NaN cell_count");
  }
  {
    TableStats bad = make_valid_stats();
    bad.column_stats[0].spatial_stats->avg_bbox_width = -1.0;
    expect_rejected(bad, "negative avg_bbox_width");
  }
  {
    TableStats bad = make_valid_stats();
    bad.column_stats[0].spatial_stats->avg_bbox_height =
        std::numeric_limits<double>::infinity();
    expect_rejected(bad, "infinite avg_bbox_height");
  }
}

TEST(CatalogTest, SpatialStatsMaterialChangeDetection) {
  test::ScopedTempDir tmp("rocksql_catalog_spatial_mat_diff_test");
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), true).value();

    CreateTableRequest req;
    req.table_name = "geo_mat";
    req.columns = {
        {0, "id", {TypeId::INT4}, false},
        {1, "geom", {TypeId::GEOMETRY}, true},
    };
    req.pk_column_names = {"id"};
    auto tbl_res = test_helpers::TestCreateTable(cat.get(), eng.get(), req);
    ASSERT_TRUE(tbl_res.ok()) << tbl_res.status().message();
    const uint32_t tid = tbl_res.value()->table_id;
    const uint32_t geom_cid = tbl_res.value()->columns[1].col_id;

    auto make_stats = [&](const SpatialColumnStats& ss) {
      TableStats ts;
      ts.table_id = tid;
      ts.row_count = 100;
      ColumnStats cs;
      cs.col_id = geom_cid;
      cs.ndv = 100;
      cs.spatial_stats = ss;
      ts.column_stats.push_back(cs);
      return ts;
    };

    SpatialColumnStats base;
    base.sampled_non_empty = 100;
    base.sampled_empty = 0;
    base.grid_extent = BBox2D{0.0, 0.0, 10.0, 10.0};
    base.observed_extent = BBox2D{0.0, 0.0, 10.0, 10.0};
    base.grid_nx = 2;
    base.grid_ny = 2;
    base.cell_counts = {25.0f, 25.0f, 25.0f, 25.0f};
    base.uniform_srid = 4326;

    // 1. Presence toggle: nullopt -> populated bumps version.
    {
      TableStats no_spatial = make_stats(base);
      no_spatial.column_stats[0].spatial_stats.reset();
      ASSERT_TRUE(cat->UpdateTableStats(no_spatial, 0, false).ok());
    }
    uint64_t ver = cat->GetTableStatsVersion(tid);
    ASSERT_TRUE(cat->UpdateTableStats(make_stats(base), 0, false).ok());
    EXPECT_GT(cat->GetTableStatsVersion(tid), ver);
    ver = cat->GetTableStatsVersion(tid);

    // 2. Identical stats and minor noise (< 20% extent shift, L1 < 0.25) do NOT
    //    bump version.
    ASSERT_TRUE(cat->UpdateTableStats(make_stats(base), 0, false).ok());
    EXPECT_EQ(cat->GetTableStatsVersion(tid), ver);

    SpatialColumnStats noisy = base;
    noisy.grid_extent = BBox2D{0.5, 0.0, 10.5, 10.0};
    noisy.observed_extent = BBox2D{0.5, 0.0, 10.5, 10.0};
    noisy.cell_counts = {28.0f, 22.0f, 25.0f, 25.0f};  // L1 = 0.06
    ASSERT_TRUE(cat->UpdateTableStats(make_stats(noisy), 0, false).ok());
    EXPECT_EQ(cat->GetTableStatsVersion(tid), ver);

    // 3. SRID change bumps version.
    SpatialColumnStats srid_chg = base;
    srid_chg.uniform_srid = 3857;
    ASSERT_TRUE(cat->UpdateTableStats(make_stats(srid_chg), 0, false).ok());
    EXPECT_GT(cat->GetTableStatsVersion(tid), ver);

    // Reset baseline cleanly for independent checks.
    ASSERT_TRUE(cat->UpdateTableStats(make_stats(base), 0, true).ok());
    ver = cat->GetTableStatsVersion(tid);

    // 4. `sampled_empty == 0` toggle bumps version.
    SpatialColumnStats empty_chg = base;
    empty_chg.sampled_empty = 1;
    ASSERT_TRUE(cat->UpdateTableStats(make_stats(empty_chg), 0, false).ok());
    EXPECT_GT(cat->GetTableStatsVersion(tid), ver);

    // 5. Geographic validity toggle (`observed_extent` crossing +180) bumps
    //    version even when extent shift is < 20% of span.
    SpatialColumnStats geo_base = base;
    geo_base.grid_extent = BBox2D{170.0, 0.0, 179.0, 10.0};
    geo_base.observed_extent = BBox2D{170.0, 0.0, 179.0, 10.0};
    ASSERT_TRUE(cat->UpdateTableStats(make_stats(geo_base), 0, true).ok());
    ver = cat->GetTableStatsVersion(tid);
    SpatialColumnStats geo_oob = geo_base;
    geo_oob.observed_extent = BBox2D{170.0, 0.0, 180.5, 10.0};
    ASSERT_TRUE(cat->UpdateTableStats(make_stats(geo_oob), 0, false).ok());
    EXPECT_GT(cat->GetTableStatsVersion(tid), ver);

    // 6. `>= 20%` grid_extent shift bumps version.
    ASSERT_TRUE(cat->UpdateTableStats(make_stats(base), 0, true).ok());
    ver = cat->GetTableStatsVersion(tid);
    SpatialColumnStats shift_grid = base;
    shift_grid.grid_extent = BBox2D{2.5, 0.0, 12.5, 10.0};
    ASSERT_TRUE(cat->UpdateTableStats(make_stats(shift_grid), 0, false).ok());
    EXPECT_GT(cat->GetTableStatsVersion(tid), ver);

    // 7. Normalized L1 density shift >= 0.25 bumps version.
    ASSERT_TRUE(cat->UpdateTableStats(make_stats(base), 0, true).ok());
    ver = cat->GetTableStatsVersion(tid);
    SpatialColumnStats skew = base;
    skew.cell_counts = {40.0f, 10.0f, 25.0f, 25.0f};  // L1 = 0.30
    ASSERT_TRUE(cat->UpdateTableStats(make_stats(skew), 0, false).ok());
    EXPECT_GT(cat->GetTableStatsVersion(tid), ver);

    // 8. Grid dimension change bumps version.
    ASSERT_TRUE(cat->UpdateTableStats(make_stats(base), 0, true).ok());
    ver = cat->GetTableStatsVersion(tid);
    SpatialColumnStats dim_chg = base;
    dim_chg.grid_nx = 4;
    dim_chg.grid_ny = 1;
    ASSERT_TRUE(cat->UpdateTableStats(make_stats(dim_chg), 0, false).ok());
    EXPECT_GT(cat->GetTableStatsVersion(tid), ver);

    // 9. `sampled_non_empty == 0` toggle bumps version.
    ASSERT_TRUE(cat->UpdateTableStats(make_stats(base), 0, true).ok());
    ver = cat->GetTableStatsVersion(tid);
    SpatialColumnStats all_empty;
    all_empty.sampled_non_empty = 0;
    all_empty.sampled_empty = 100;
    all_empty.uniform_srid = 4326;
    ASSERT_TRUE(cat->UpdateTableStats(make_stats(all_empty), 0, false).ok());
    EXPECT_GT(cat->GetTableStatsVersion(tid), ver);
  }
}
