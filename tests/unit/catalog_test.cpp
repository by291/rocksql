// Unit tests for RockSQL Persistent Catalog & Sequence Allocator:
//   - Table creation, JSON persistence in cf_meta, and reload across restarts
//   - Hidden _rowid synthesis when pk_column_names is empty
//   - Explicit composite PRIMARY KEY validation & implicit NOT NULL enforcement
//   - Input validation errors (empty columns, duplicates, unknown PK columns)
//   - Chunked _rowid high-water mark persistence across restarts
//   - Atomic DropTable purging cf_data range + cf_meta catalog/sequence entries
//   - Concurrent table MDL locks + thread-safe AllocateRowId without deadlock

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "binder/binder.hpp"
#include "catalog/catalog.hpp"
#include "catalog/catalog_codec.hpp"
#include "catalog/catalog_store.hpp"
#include "catalog/deferred_drop_queue.hpp"
#include "catalog/index_am.hpp"
#include "catalog/table_row_codec.hpp"
#include "common/obs/session_activity.hpp"
#include "common/types/geometry_types.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "tests/common/catalog_test_helpers.hpp"
#include "txn/lock_manager.hpp"
#include "txn/mvcc_gc.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

namespace {

std::filesystem::path FreshTestDir(const char* name) {
  auto dir = std::filesystem::temp_directory_path() / name;
  std::filesystem::remove_all(dir);
  return dir;
}

}  // namespace

TEST(CatalogTest, CreatePersistReloadAndDropTable) {
  auto tmp = FreshTestDir("rocksql_catalog_test");
  uint32_t tid = 0;
  int64_t last_rowid = 0;

  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), true).value();

    CreateTableRequest req;
    req.table_name = "users";
    req.columns = {
        {0, "id", {TypeId::INT4}, false},
        {1, "name", {TypeId::TEXT}, true},
    };
    // No explicit PK -> must generate hidden _rowid (INT8 NOT NULL).
    auto entry = test_helpers::TestCreateTable(cat.get(), eng.get(), req);
    ASSERT_TRUE(entry.ok()) << entry.status().message();
    EXPECT_TRUE(entry.value()->has_hidden_rowid);
    ASSERT_EQ(entry.value()->columns.size(), 3u);
    EXPECT_EQ(entry.value()->columns.back().name, "_rowid");
    EXPECT_EQ(entry.value()->columns.back().type, LogicalType{TypeId::INT8});
    EXPECT_FALSE(entry.value()->columns.back().nullable);
    EXPECT_EQ(entry.value()->pk_col_indices, (std::vector<uint32_t>{2}));
    tid = entry.value()->table_id;
    EXPECT_GT(tid, 0u);

    // Duplicate table returns 42P07.
    auto dup = test_helpers::TestCreateTable(cat.get(), eng.get(), req);
    EXPECT_FALSE(dup.ok());
    EXPECT_EQ(dup.status().sql_state(), SqlState::DUPLICATE_TABLE);

    last_rowid = cat->AllocateRowId(tid).value();
    EXPECT_GT(cat->AllocateRowId(tid).value(), last_rowid);
    last_rowid = cat->AllocateRowId(tid).value();
  }

  // Reload from disk: table definition and _rowid counter strictly advance.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), true).value();
    auto tbl = cat->GetTable("public", "users");
    ASSERT_TRUE(tbl.ok()) << tbl.status().message();
    EXPECT_EQ(tbl.value()->table_id, tid);
    EXPECT_TRUE(tbl.value()->has_hidden_rowid);
    EXPECT_EQ(tbl.value()->columns.size(), 3u);
    EXPECT_GT(cat->AllocateRowId(tid).value(), last_rowid);

    auto by_id = cat->GetTableById(tid);
    ASSERT_TRUE(by_id.ok());
    EXPECT_EQ(by_id.value()->table_name, "users");

    ASSERT_TRUE(test_helpers::TestDropTable(cat.get(), eng.get(), "public",
                                            "users", false)
                    .ok());
    auto missing = cat->GetTable("public", "users");
    EXPECT_FALSE(missing.ok());
    EXPECT_EQ(missing.status().sql_state(), SqlState::UNDEFINED_TABLE);
  }

  std::filesystem::remove_all(tmp);
}

TEST(CatalogTest, ExplicitPrimaryKeyForcesNotNullAndPreservesKeyOrder) {
  auto tmp = FreshTestDir("rocksql_catalog_pk_test");
  uint32_t tid = 0;

  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), false).value();

    ASSERT_TRUE(
        test_helpers::TestCreateSchema(cat.get(), eng.get(), "analytics").ok());

    CreateTableRequest req;
    req.schema_name = "analytics";
    req.table_name = "events";
    req.columns = {
        {0, "tenant_id", {TypeId::INT4}, true},
        {1, "event_id", {TypeId::INT8}, true},
        {2, "payload", {TypeId::TEXT}, true},
    };
    req.pk_column_names = {"event_id", "tenant_id"};

    auto res = test_helpers::TestCreateTable(cat.get(), eng.get(), req);
    ASSERT_TRUE(res.ok()) << res.status().message();
    const auto& entry = *res.value();
    tid = entry.table_id;

    EXPECT_FALSE(entry.has_hidden_rowid);
    EXPECT_EQ(entry.schema_name, "analytics");
    EXPECT_EQ(entry.pk_col_indices, (std::vector<uint32_t>{1, 0}));
    EXPECT_FALSE(entry.columns[0].nullable);
    EXPECT_FALSE(entry.columns[1].nullable);
    EXPECT_TRUE(entry.columns[2].nullable);
  }

  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), false).value();

    auto res = cat->GetTable("analytics", "events");
    ASSERT_TRUE(res.ok());
    const auto& reloaded = *res.value();
    EXPECT_EQ(reloaded.table_id, tid);
    EXPECT_FALSE(reloaded.has_hidden_rowid);
    EXPECT_EQ(reloaded.pk_col_indices, (std::vector<uint32_t>{1, 0}));
    EXPECT_FALSE(reloaded.columns[0].nullable);
    EXPECT_FALSE(reloaded.columns[1].nullable);
    EXPECT_TRUE(reloaded.columns[2].nullable);
  }

  std::filesystem::remove_all(tmp);
}

TEST(CatalogTest, ValidationErrorsAndIfNotExistsIfExists) {
  auto tmp = FreshTestDir("rocksql_catalog_validation_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  auto cat = Catalog::Load(eng.get(), false).value();

  // Empty table name is rejected.
  {
    CreateTableRequest req;
    req.table_name = "";
    req.columns = {{0, "id", {TypeId::INT4}, false}};
    auto r = test_helpers::TestCreateTable(cat.get(), eng.get(), req);
    EXPECT_FALSE(r.ok());
    EXPECT_EQ(r.status().sql_state(), SqlState::SYNTAX_ERROR);
  }

  // Empty column list is rejected.
  {
    CreateTableRequest req;
    req.table_name = "empty_cols";
    auto r = test_helpers::TestCreateTable(cat.get(), eng.get(), req);
    EXPECT_FALSE(r.ok());
    EXPECT_EQ(r.status().sql_state(), SqlState::SYNTAX_ERROR);
  }

  // Duplicate column names are rejected.
  {
    CreateTableRequest req;
    req.table_name = "dup_cols";
    req.columns = {
        {0, "x", {TypeId::INT4}, true},
        {1, "x", {TypeId::TEXT}, true},
    };
    auto r = test_helpers::TestCreateTable(cat.get(), eng.get(), req);
    EXPECT_FALSE(r.ok());
    EXPECT_EQ(r.status().sql_state(), SqlState::SYNTAX_ERROR);
  }

  // Reserved _rowid column name when hidden _rowid is synthesized is rejected.
  {
    CreateTableRequest req;
    req.table_name = "reserved_rowid";
    req.columns = {{0, "_rowid", {TypeId::INT8}, false}};
    auto r = test_helpers::TestCreateTable(cat.get(), eng.get(), req);
    EXPECT_FALSE(r.ok());
    EXPECT_EQ(r.status().sql_state(), SqlState::SYNTAX_ERROR);
  }

  // Invalid column type is rejected.
  {
    CreateTableRequest req;
    req.table_name = "bad_type";
    req.columns = {{0, "x", {TypeId::INVALID}, true}};
    auto r = test_helpers::TestCreateTable(cat.get(), eng.get(), req);
    EXPECT_FALSE(r.ok());
    EXPECT_EQ(r.status().sql_state(), SqlState::SYNTAX_ERROR);
  }

  // Unknown PK column returns 42703 UNDEFINED_COLUMN.
  {
    CreateTableRequest req;
    req.table_name = "bad_pk";
    req.columns = {{0, "id", {TypeId::INT4}, false}};
    req.pk_column_names = {"missing_col"};
    auto r = test_helpers::TestCreateTable(cat.get(), eng.get(), req);
    EXPECT_FALSE(r.ok());
    EXPECT_EQ(r.status().sql_state(), SqlState::UNDEFINED_COLUMN);
  }

  // Duplicate PK column name is rejected.
  {
    CreateTableRequest req;
    req.table_name = "dup_pk";
    req.columns = {{0, "id", {TypeId::INT4}, false}};
    req.pk_column_names = {"id", "id"};
    auto r = test_helpers::TestCreateTable(cat.get(), eng.get(), req);
    EXPECT_FALSE(r.ok());
    EXPECT_EQ(r.status().sql_state(), SqlState::SYNTAX_ERROR);
  }

  // Create valid table with empty schema_name -> normalized to "public".
  CreateTableRequest valid;
  valid.schema_name = "";
  valid.table_name = "items";
  valid.columns = {{0, "id", {TypeId::INT4}, false}};
  valid.pk_column_names = {"id"};
  auto created = test_helpers::TestCreateTable(cat.get(), eng.get(), valid);
  ASSERT_TRUE(created.ok()) << created.status().message();
  EXPECT_EQ(created.value()->schema_name, "public");
  EXPECT_TRUE(cat->GetTable("", "items").ok());
  EXPECT_TRUE(cat->GetTable("public", "items").ok());

  // CREATE TABLE IF NOT EXISTS returns existing entry cleanly without advancing ID.
  valid.if_not_exists = true;
  auto existing = test_helpers::TestCreateTable(cat.get(), eng.get(), valid);
  ASSERT_TRUE(existing.ok());
  EXPECT_EQ(existing.value()->table_id, created.value()->table_id);

  // DROP TABLE on missing table respects if_exists.
  auto drop_missing = test_helpers::TestDropTable(cat.get(), eng.get(),
                                                  "public", "nope", false);
  EXPECT_FALSE(drop_missing.ok());
  EXPECT_EQ(drop_missing.sql_state(), SqlState::UNDEFINED_TABLE);
  EXPECT_TRUE(
      test_helpers::TestDropTable(cat.get(), eng.get(), "public", "nope", true)
          .ok());

  // GetTableById / AllocateRowId on missing table return 42P01.
  EXPECT_EQ(cat->GetTableById(999999u).status().sql_state(),
            SqlState::UNDEFINED_TABLE);
  EXPECT_EQ(cat->AllocateRowId(999999u).status().sql_state(),
            SqlState::UNDEFINED_TABLE);

  std::filesystem::remove_all(tmp);
}

TEST(CatalogTest, RowIdSequenceAdvancesAcrossChunkBoundaryAndRestarts) {
  auto tmp = FreshTestDir("rocksql_catalog_seq_test");
  uint32_t tid = 0;
  int64_t last_id = 0;

  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), true).value();

    CreateTableRequest req;
    req.table_name = "log";
    req.columns = {{0, "msg", {TypeId::TEXT}, true}};
    tid = test_helpers::TestCreateTable(cat.get(), eng.get(), req)
              .value()
              ->table_id;

    // Cross the first lease batch boundary (`1024 -> 1025` triggers second
    // lease batch `[1025..2048]`).
    const int64_t batch_size = Catalog::kRowIdChunkSize;
    for (int64_t i = 1; i <= batch_size + 1; ++i) {
      auto id = cat->AllocateRowId(tid);
      ASSERT_TRUE(id.ok());
      EXPECT_EQ(id.value(), i);
      last_id = id.value();
    }
  }

  // Reload: must resume strictly past persisted high-water mark (`2 * batch`).
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), true).value();

    const int64_t expected_next = (2 * Catalog::kRowIdChunkSize) + 1;
    auto next_id = cat->AllocateRowId(tid);
    ASSERT_TRUE(next_id.ok());
    EXPECT_GT(next_id.value(), last_id);
    EXPECT_EQ(next_id.value(), expected_next);
    EXPECT_EQ(cat->AllocateRowId(tid).value(), expected_next + 1);
  }

  std::filesystem::remove_all(tmp);
}

TEST(CatalogTest, DropTableAtomicallyPurgesDataRangeAndMetaKeys) {
  auto tmp = FreshTestDir("rocksql_catalog_drop_test");
  uint32_t t1_id = 0;
  uint32_t t2_id = 0;

  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), false);
    auto cat = Catalog::Load(eng.get(), false).value();

    CreateTableRequest r1;
    r1.table_name = "t1";
    r1.columns = {{0, "v", {TypeId::INT4}, true}};
    t1_id =
        test_helpers::TestCreateTable(cat.get(), &mgr, r1).value()->table_id;

    CreateTableRequest r2;
    r2.table_name = "t2";
    r2.columns = {{0, "v", {TypeId::INT4}, true}};
    t2_id =
        test_helpers::TestCreateTable(cat.get(), &mgr, r2).value()->table_id;

    int64_t t1_rid1 = cat->AllocateRowId(t1_id).value();
    int64_t t1_rid2 = cat->AllocateRowId(t1_id).value();
    int64_t t2_rid1 = cat->AllocateRowId(t2_id).value();

    // Populate cf_data rows for both tables using UDT timestamps.
    StorageWriteBatch batch = eng->NewWriteBatch();
    const std::string row_val =
        RowCodec::EncodeLiveRow(1, std::vector<Value>{Value::MakeInt4(42)});
    batch.PutUdt(KeyCodec::EncodeTableLogicalKey(
                     t1_id, std::vector<Value>{Value::MakeInt8(t1_rid1)}),
                 /*ts=*/1, row_val);
    batch.PutUdt(KeyCodec::EncodeTableLogicalKey(
                     t1_id, std::vector<Value>{Value::MakeInt8(t1_rid2)}),
                 /*ts=*/2, row_val);
    batch.PutUdt(KeyCodec::EncodeTableLogicalKey(
                     t2_id, std::vector<Value>{Value::MakeInt8(t2_rid1)}),
                 /*ts=*/3, row_val);
    ASSERT_TRUE(eng->WriteBatch(&batch, false).ok());

    ASSERT_TRUE(
        test_helpers::TestDropTable(cat.get(), &mgr, "public", "t1", false)
            .ok());
    const uint64_t drop_ts = mgr.CurrentTimestamp();
    EXPECT_EQ(cat->PendingDeferredDropCount(), 1u);

    // t1 UDT cf_meta + cf_sys keys must be deleted; t2 keys must remain; and a
    // persistent gc_drop record must sit in cf_sys before reclamation.
    std::string raw_meta;
    EXPECT_FALSE(eng->GetAtTimestamp(KeyCodec::EncodeMetaTableKey(t1_id),
                                     std::numeric_limits<uint64_t>::max(),
                                     &raw_meta)
                     .value());
    EXPECT_FALSE(
        eng->GetSys("seq:rowid:" + std::to_string(t1_id)).value().has_value());
    EXPECT_TRUE(eng->GetAtTimestamp(KeyCodec::EncodeMetaTableKey(t2_id),
                                    std::numeric_limits<uint64_t>::max(),
                                    &raw_meta)
                    .value());
    EXPECT_TRUE(
        eng->GetSys("seq:rowid:" + std::to_string(t2_id)).value().has_value());
    EXPECT_TRUE(
        eng->GetSys("gc_drop:00000000000000000001").value().has_value());

    // t1 cf_data key range must be purged once ReclaimDeferredDrops(drop_ts) +
    // AdvanceFullHistoryTsLow(drop_ts + 1) + CompactData() runs; t2 remains.
    auto check_prefix_count = [&](uint32_t tid) {
      const std::string prefix = KeyCodec::EncodeTablePrefix(tid);
      const std::string upper = KeyCodec::PrefixUpperBound(prefix);
      auto it = eng->NewStorageIterator(
          prefix, std::numeric_limits<uint64_t>::max(), prefix, upper);
      int count = 0;
      for (it->Seek(prefix); it->Valid(); it->Next()) {
        ++count;
      }
      EXPECT_TRUE(it->status().ok());
      return count;
    };

    EXPECT_EQ(check_prefix_count(t1_id), 2);
    auto reclaimed = cat->ReclaimDeferredDrops(drop_ts);
    ASSERT_TRUE(reclaimed.ok()) << reclaimed.status().message();
    EXPECT_EQ(reclaimed.value().reclaimed_entries, 1u);
    EXPECT_EQ(reclaimed.value().ranges.size(), 2u);  // cf_data + cf_blob
    EXPECT_EQ(cat->PendingDeferredDropCount(), 0u);
    EXPECT_FALSE(
        eng->GetSys("gc_drop:00000000000000000001").value().has_value());
    ASSERT_TRUE(eng->AdvanceFullHistoryTsLow(drop_ts + 1).ok());
    ASSERT_TRUE(eng->CompactData().ok());

    EXPECT_EQ(check_prefix_count(t1_id), 0);
    EXPECT_EQ(check_prefix_count(t2_id), 1);
  }

  // Reopen and verify table IDs never regress or collide with dropped IDs.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), false).value();
    EXPECT_FALSE(cat->GetTable("public", "t1").ok());
    EXPECT_TRUE(cat->GetTable("public", "t2").ok());

    CreateTableRequest r3;
    r3.table_name = "t3";
    r3.columns = {{0, "v", {TypeId::INT4}, true}};
    uint32_t t3_id = test_helpers::TestCreateTable(cat.get(), eng.get(), r3)
                         .value()
                         ->table_id;
    EXPECT_GT(t3_id, t2_id);
    EXPECT_GT(t3_id, t1_id);
  }

  std::filesystem::remove_all(tmp);
}

TEST(CatalogTest, ConcurrentTableMdlAndRowIdAllocation) {
  auto tmp = FreshTestDir("rocksql_catalog_conc_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  auto cat = Catalog::Load(eng.get(), false).value();
  LockManager lm;
  const std::string mdl_key =
      LockManager::EncodeTableMdlKey("public", "concurrent_tbl");

  uint32_t tid = 0;
  {
    ASSERT_TRUE(lm.Acquire(/*txn_id=*/1, /*session_pid=*/1, /*table_id=*/0,
                           mdl_key, RowLockMode::EXCLUSIVE,
                           LockWaitPolicy::BLOCK, nullptr, 0,
                           LockResourceKind::RELATION)
                    .ok());
    CreateTableRequest req;
    req.table_name = "concurrent_tbl";
    req.columns = {{0, "x", {TypeId::INT4}, true}};
    tid = test_helpers::TestCreateTable(cat.get(), eng.get(), req)
              .value()
              ->table_id;
    lm.ReleaseAll(1);
  }
  ASSERT_GT(tid, 0u);

  constexpr int kThreads = 4;
  constexpr int kPerThread = 100;
  std::vector<std::vector<int64_t>> thread_ids(kThreads);
  std::vector<std::thread> workers;
  workers.reserve(kThreads);

  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t]() {
      const uint64_t owner_id = static_cast<uint64_t>(t + 10);
      ASSERT_TRUE(lm.Acquire(owner_id, static_cast<uint32_t>(t + 10), tid,
                             mdl_key, RowLockMode::SHARE, LockWaitPolicy::BLOCK,
                             nullptr, 0, LockResourceKind::RELATION)
                      .ok());
      auto tbl = cat->GetTable("public", "concurrent_tbl");
      ASSERT_TRUE(tbl.ok());
      EXPECT_EQ(tbl.value()->table_id, tid);
      for (int i = 0; i < kPerThread; ++i) {
        auto rid = cat->AllocateRowId(tbl.value()->table_id);
        ASSERT_TRUE(rid.ok());
        thread_ids[t].push_back(rid.value());
      }
      lm.ReleaseAll(owner_id);
    });
  }
  for (auto& w : workers) {
    w.join();
  }

  std::unordered_set<int64_t> unique_ids;
  for (const auto& vec : thread_ids) {
    for (int64_t id : vec) {
      EXPECT_TRUE(unique_ids.insert(id).second) << "Duplicate rowid: " << id;
    }
  }
  EXPECT_EQ(unique_ids.size(), static_cast<size_t>(kThreads * kPerThread));

  std::filesystem::remove_all(tmp);
}

TEST(CatalogTest, CorruptMetaReturnsInternalErrorWithoutThrowing) {
  auto tmp = FreshTestDir("rocksql_catalog_corrupt_test");

  // Truncated/corrupt Protobuf wire bytes must return INTERNAL_ERROR without
  // throwing.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    StorageWriteBatch batch = eng->NewWriteBatch();
    batch.PutUdt(KeyCodec::EncodeMetaTableKey(1), /*ts=*/1,
                 "\xff\xff\xff\x01\x02");
    ASSERT_TRUE(eng->WriteBatch(&batch, false).ok());

    auto cat = Catalog::Load(eng.get(), false);
    EXPECT_FALSE(cat.ok());
    EXPECT_EQ(cat.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  // Structurally valid Protobuf bytes with wrong table_id (mismatch against
  // key) must also return INTERNAL_ERROR.
  {
    TableCatalogEntry wrong_id;
    wrong_id.table_id = 99;
    wrong_id.storage_id = 99;
    wrong_id.schema_name = "public";
    wrong_id.table_name = "mismatch";
    wrong_id.pk_constraint_name = "mismatch_pkey";
    wrong_id.schema_version = 1;
    wrong_id.columns = {ColumnDef{0, "id", LogicalType{TypeId::INT4}, false}};
    wrong_id.pk_col_indices = {0};
    auto encoded = catalog_detail::SerializeTableProto(wrong_id).value();

    auto eng = RocksEngine::Open(tmp.string()).value();
    StorageWriteBatch batch = eng->NewWriteBatch();
    batch.PutUdt(KeyCodec::EncodeMetaTableKey(1), /*ts=*/1, encoded);
    ASSERT_TRUE(eng->WriteBatch(&batch, false).ok());

    auto cat = Catalog::Load(eng.get(), false);
    EXPECT_FALSE(cat.ok());
    EXPECT_EQ(cat.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  std::filesystem::remove_all(tmp);
}

namespace {

int CountDataKeysInPrefix(const RocksEngine* eng, std::string_view prefix) {
  const std::string upper = KeyCodec::PrefixUpperBound(prefix);
  auto it = eng->NewStorageIterator(
      prefix, std::numeric_limits<uint64_t>::max(), prefix, upper);
  int count = 0;
  for (it->Seek(prefix); it->Valid(); it->Next()) {
    ++count;
  }
  EXPECT_TRUE(it->status().ok());
  return count;
}

}  // namespace

TEST(CatalogTest, TransactionalOverlayVisibilityAbortAndAtomicCommit) {
  auto tmp = FreshTestDir("rocksql_catalog_txn_overlay_test");
  uint32_t aborted_tid = 0;
  uint32_t committed_tid = 0;
  uint32_t committed_iid = 0;

  // 1. Uncommitted DDL writes zero bytes to RocksDB and cleans up completely
  //    on AbortTxnOverlay while preserving in-process monotonic IDs.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), true);
    auto cat = Catalog::Load(eng.get(), true).value();

    auto txn = mgr.Begin();

    CreateTableRequest req;
    req.table_name = "ephemeral";
    req.columns = {{0, "id", {TypeId::INT4}, false},
                   {1, "val", {TypeId::TEXT}, true}};
    req.pk_column_names = {"id"};
    auto tbl = cat->CreateTableInTxn(req, txn.get());
    ASSERT_TRUE(tbl.ok()) << tbl.status().message();
    aborted_tid = tbl.value()->table_id;

    EXPECT_TRUE(txn->HasMetaWrites());
    {
      const CatalogView view = cat->View(txn.get());
      EXPECT_TRUE(view.GetTable("public", "ephemeral").ok());
      EXPECT_TRUE(view.GetTableById(aborted_tid).ok());
      ASSERT_EQ(view.ListTables().size(), 1u);
      EXPECT_EQ(view.GetTableStats(aborted_tid), nullptr);
    }

    // Zero cf_meta persistence before COMMIT.
    std::string raw_meta;
    EXPECT_FALSE(eng->GetAtTimestamp(KeyCodec::EncodeMetaTableKey(aborted_tid),
                                     std::numeric_limits<uint64_t>::max(),
                                     &raw_meta)
                     .value());

    // Duplicate table error (42P07) and IF NOT EXISTS inside txn RYOW view.
    EXPECT_EQ(cat->CreateTableInTxn(req, txn.get()).status().sql_state(),
              SqlState::DUPLICATE_TABLE);
    req.if_not_exists = true;
    EXPECT_EQ(cat->CreateTableInTxn(req, txn.get()).value()->table_id,
              aborted_tid);

    mgr.Abort(txn.get());
    EXPECT_FALSE(cat->GetTable("public", "ephemeral").ok());
    EXPECT_TRUE(cat->ListTables().empty());

    // Next transactional table must receive a strictly larger in-process ID.
    auto txn2 = mgr.Begin();
    req.if_not_exists = false;
    req.table_name = "accounts";
    auto tbl2 = cat->CreateTableInTxn(req, txn2.get());
    ASSERT_TRUE(tbl2.ok()) << tbl2.status().message();
    committed_tid = tbl2.value()->table_id;
    EXPECT_GT(committed_tid, aborted_tid);

    // Insert an uncommitted row, then create an index in the same txn ->
    // CreateIndexInTxn must backfill that uncommitted row atomically!
    const std::string pk = KeyCodec::EncodeTableLogicalKey(
        committed_tid, std::vector<Value>{Value::MakeInt4(7)});
    const std::string row_val = RowCodec::EncodeLiveRow(
        1, std::vector<Value>{Value::MakeInt4(7), Value::MakeText("alice")});
    ASSERT_TRUE(txn2->BufferPut(pk, row_val, WriteIntent::INSERT).ok());
    ASSERT_TRUE(txn2->CommitStatement().ok());

    CreateIndexRequest ireq;
    ireq.index_name = "idx_accounts_val";
    ireq.table_name = "accounts";
    ireq.is_unique = true;
    ireq.key_columns = {{1, false}};
    auto idx = cat->CreateIndexInTxn(ireq, txn2.get());
    ASSERT_TRUE(idx.ok()) << idx.status().message();
    committed_iid = idx.value().index_id;

    // Duplicate index (42710) and IF NOT EXISTS inside txn RYOW view.
    EXPECT_EQ(cat->CreateIndexInTxn(ireq, txn2.get()).status().sql_state(),
              SqlState::DUPLICATE_OBJECT);
    ireq.if_not_exists = true;
    EXPECT_EQ(cat->CreateIndexInTxn(ireq, txn2.get()).value().index_id,
              committed_iid);

    // RYOW view exposes the index immediately before COMMIT while cf_meta stays
    // untouched.
    {
      const CatalogView view = cat->View(txn2.get());
      EXPECT_EQ(view.GetIndex("public", "idx_accounts_val").value().index_id,
                committed_iid);
      EXPECT_EQ(view.GetTable("public", "accounts").value()->indexes.size(),
                1u);
    }
    EXPECT_FALSE(
        eng->GetAtTimestamp(KeyCodec::EncodeMetaTableKey(committed_tid),
                            std::numeric_limits<uint64_t>::max(), &raw_meta)
            .value());

    // Commit atomically via TxnManager::Commit(txn, cat).
    ASSERT_TRUE(mgr.Commit(txn2.get(), cat.get()).ok());
  }

  // 2. Reopen RocksDB: committed table, index, row, and index entry all
  //    survive, while aborted_tid has zero residue.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), true);
    auto cat = Catalog::Load(eng.get(), true).value();

    EXPECT_FALSE(cat->GetTableById(aborted_tid).ok());
    auto tbl = cat->GetTable("public", "accounts");
    ASSERT_TRUE(tbl.ok()) << tbl.status().message();
    EXPECT_EQ(tbl.value()->table_id, committed_tid);
    ASSERT_EQ(tbl.value()->indexes.size(), 1u);
    EXPECT_EQ(tbl.value()->indexes[0].index_id, committed_iid);
    EXPECT_EQ(CountDataKeysInPrefix(eng.get(),
                                    KeyCodec::EncodeTablePrefix(committed_tid)),
              1);
    EXPECT_EQ(
        CountDataKeysInPrefix(eng.get(), KeyCodec::EncodeIndexPrefix(
                                             committed_tid, committed_iid)),
        1);
  }

  std::filesystem::remove_all(tmp);
}

TEST(CatalogTest, SavepointsSameNameRecreateAndKeylessRowIdStaging) {
  auto tmp = FreshTestDir("rocksql_catalog_sp_rowid_test");
  uint32_t committed_keyless_tid = 0;
  uint32_t old_tbl_id = 0;
  uint32_t old_idx_id = 0;
  uint32_t new_tbl_id = 0;
  uint32_t new_idx_id = 0;

  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), true);
    auto cat = Catalog::Load(eng.get(), true).value();

    // Seed a pre-existing committed table + index for same-name drop+recreate.
    CreateTableRequest seed_req;
    seed_req.table_name = "recycle";
    seed_req.columns = {{0, "id", {TypeId::INT4}, false},
                        {1, "k", {TypeId::TEXT}, true}};
    seed_req.pk_column_names = {"id"};
    old_tbl_id = test_helpers::TestCreateTable(cat.get(), &mgr, seed_req)
                     .value()
                     ->table_id;

    {
      auto setup = mgr.Begin();
      ASSERT_TRUE(
          setup
              ->BufferPut(
                  KeyCodec::EncodeTableLogicalKey(
                      old_tbl_id, std::vector<Value>{Value::MakeInt4(1)}),
                  RowCodec::EncodeLiveRow(
                      1, std::vector<Value>{Value::MakeInt4(1),
                                            Value::MakeText("old")}),
                  WriteIntent::INSERT)
              .ok());
      ASSERT_TRUE(setup->CommitStatement().ok());
      ASSERT_TRUE(mgr.Commit(setup.get()).ok());
    }
    CreateIndexRequest seed_idx;
    seed_idx.index_name = "idx_recycle";
    seed_idx.table_name = "recycle";
    seed_idx.key_columns = {{1, false}};
    old_idx_id = test_helpers::TestCreateIndex(cat.get(), &mgr, seed_idx)
                     .value()
                     .index_id;

    auto txn = mgr.Begin();

    // Savepoint BEFORE first DDL.
    txn->Savepoint("sp0");

    CreateTableRequest keyless_req;
    keyless_req.table_name = "logs";
    keyless_req.columns = {{0, "msg", {TypeId::TEXT}, true}};
    {
      const CatalogView view = cat->View(txn.get());
      auto logs = cat->CreateTableInTxn(keyless_req, txn.get());
      ASSERT_TRUE(logs.ok());
      const uint32_t logs_tid = logs.value()->table_id;

      EXPECT_EQ(cat->AllocateRowId(logs_tid, txn.get()).value(), 1);
      EXPECT_EQ(cat->AllocateRowId(logs_tid, txn.get()).value(), 2);
      EXPECT_FALSE(eng->GetSys("seq:rowid:" + std::to_string(logs_tid))
                       .value()
                       .has_value());

      // Inner savepoint after creating `logs` and staging 2 `_rowid`s.
      txn->Savepoint("sp1");

      EXPECT_EQ(cat->AllocateRowId(logs_tid, txn.get()).value(), 3);
      CreateTableRequest temp_req;
      temp_req.table_name = "inner_tmp";
      temp_req.columns = {{0, "x", {TypeId::INT4}, true}};
      auto inner_tbl = cat->CreateTableInTxn(temp_req, txn.get());
      ASSERT_TRUE(inner_tbl.ok());
      const uint32_t inner_tid = inner_tbl.value()->table_id;

      // Roll back to sp1: `inner_tmp` disappears, `logs` remains, and `_rowid`
      // strictly continues at 4 (monotonic, never reusing 3).
      ASSERT_TRUE(txn->RollbackToSavepoint("sp1").ok());
      EXPECT_FALSE(view.GetTable("public", "inner_tmp").ok());
      EXPECT_TRUE(view.GetTable("public", "logs").ok());
      EXPECT_EQ(cat->AllocateRowId(logs_tid, txn.get()).value(), 4);

      // Same-name DROP + CREATE for both table and index.
      ASSERT_TRUE(
          cat->DropTableInTxn("public", "recycle", false, txn.get()).ok());
      EXPECT_EQ(view.GetTable("public", "recycle").status().sql_state(),
                SqlState::UNDEFINED_TABLE);
      EXPECT_EQ(view.GetIndex("public", "idx_recycle").status().sql_state(),
                SqlState::UNDEFINED_OBJECT);

      auto recreated = cat->CreateTableInTxn(seed_req, txn.get());
      ASSERT_TRUE(recreated.ok());
      new_tbl_id = recreated.value()->table_id;
      EXPECT_GT(new_tbl_id, inner_tid);

      auto recreated_idx = cat->CreateIndexInTxn(seed_idx, txn.get());
      ASSERT_TRUE(recreated_idx.ok()) << recreated_idx.status().message();
      new_idx_id = recreated_idx.value().index_id;
      EXPECT_GT(new_idx_id, old_idx_id);

      committed_keyless_tid = logs_tid;

      // Rollback to sp0 removes everything cleanly, then create one final
      // surviving keyless table + same-name recreate to commit.
      ASSERT_TRUE(txn->RollbackToSavepoint("sp0").ok());
      EXPECT_FALSE(view.GetTable("public", "logs").ok());
      EXPECT_EQ(view.GetTable("public", "recycle").value()->table_id,
                old_tbl_id);
      EXPECT_EQ(view.GetIndex("public", "idx_recycle").value().index_id,
                old_idx_id);

      ASSERT_TRUE(txn->ReleaseSavepoint("sp0").ok());

      // Re-create keyless table and re-do same-name table/index replacement.
      auto final_logs = cat->CreateTableInTxn(keyless_req, txn.get());
      ASSERT_TRUE(final_logs.ok());
      committed_keyless_tid = final_logs.value()->table_id;
      EXPECT_GT(committed_keyless_tid, new_tbl_id);
      EXPECT_EQ(cat->AllocateRowId(committed_keyless_tid, txn.get()).value(),
                1);
      EXPECT_EQ(cat->AllocateRowId(committed_keyless_tid, txn.get()).value(),
                2);
      EXPECT_FALSE(
          eng->GetSys("seq:rowid:" + std::to_string(committed_keyless_tid))
              .value()
              .has_value());

      ASSERT_TRUE(
          cat->DropTableInTxn("public", "recycle", false, txn.get()).ok());
      new_tbl_id = cat->CreateTableInTxn(seed_req, txn.get()).value()->table_id;
      new_idx_id = cat->CreateIndexInTxn(seed_idx, txn.get()).value().index_id;
    }

    ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());
    EXPECT_EQ(cat->PendingDeferredDropCount(), 1u);
    auto reclaimed = cat->ReclaimDeferredDrops(mgr.CurrentTimestamp());
    ASSERT_TRUE(reclaimed.ok()) << reclaimed.status().message();
    EXPECT_EQ(reclaimed.value().reclaimed_entries, 1u);
    EXPECT_EQ(reclaimed.value().ranges.size(), 3u);  // cf_data + cf_blob + idx
    EXPECT_EQ(cat->PendingDeferredDropCount(), 0u);
    ASSERT_TRUE(eng->CompactData().ok());

    // Old committed data/index ranges must be gone; staged _rowid HWM landed.
    EXPECT_EQ(CountDataKeysInPrefix(eng.get(),
                                    KeyCodec::EncodeTablePrefix(old_tbl_id)),
              0);
    EXPECT_EQ(CountDataKeysInPrefix(eng.get(), KeyCodec::EncodeIndexPrefix(
                                                   old_tbl_id, old_idx_id)),
              0);
    EXPECT_EQ(eng->GetSys("seq:rowid:" + std::to_string(committed_keyless_tid))
                  .value()
                  .value(),
              std::to_string(Catalog::kRowIdChunkSize));
  }

  // Reopen: _rowid must resume strictly past the persisted batch HWM, and
  // recreated objects survive.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), true).value();

    EXPECT_EQ(cat->AllocateRowId(committed_keyless_tid).value(),
              Catalog::kRowIdChunkSize + 1);
    EXPECT_EQ(cat->GetTable("public", "recycle").value()->table_id, new_tbl_id);
    EXPECT_EQ(cat->GetIndex("public", "idx_recycle").value().index_id,
              new_idx_id);
    EXPECT_FALSE(cat->GetTableById(old_tbl_id).ok());
  }

  std::filesystem::remove_all(tmp);
}

TEST(CatalogTest, CreateIndexInTxnRejectsConcurrentDmlUnderRepeatableRead) {
  auto tmp = FreshTestDir("rocksql_catalog_idx_conc_dml_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), false);
  auto cat = Catalog::Load(eng.get(), false).value();

  CreateTableRequest treq;
  treq.table_name = "items";
  treq.columns = {{0, "id", {TypeId::INT4}, false},
                  {1, "code", {TypeId::INT4}, true}};
  treq.pk_column_names = {"id"};
  const uint32_t tid =
      test_helpers::TestCreateTable(cat.get(), &mgr, treq).value()->table_id;

  // Initial committed row (id=1, code=10).
  {
    auto setup = mgr.Begin();
    ASSERT_TRUE(
        setup
            ->BufferPut(KeyCodec::EncodeTableLogicalKey(
                            tid, std::vector<Value>{Value::MakeInt4(1)}),
                        RowCodec::EncodeLiveRow(
                            1, std::vector<Value>{Value::MakeInt4(1),
                                                  Value::MakeInt4(10)}),
                        WriteIntent::INSERT)
            .ok());
    ASSERT_TRUE(setup->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(setup.get()).ok());
  }

  // Start REPEATABLE READ and SERIALIZABLE transactions BEFORE concurrent DML.
  auto rr_txn = mgr.Begin(IsolationLevel::REPEATABLE_READ);
  auto ser_txn = mgr.Begin(IsolationLevel::SERIALIZABLE);

  // Concurrent writer commits (id=2, code=10) at commit_ts > read_ts.
  {
    auto writer = mgr.Begin();
    ASSERT_TRUE(
        writer
            ->BufferPut(KeyCodec::EncodeTableLogicalKey(
                            tid, std::vector<Value>{Value::MakeInt4(2)}),
                        RowCodec::EncodeLiveRow(
                            1, std::vector<Value>{Value::MakeInt4(2),
                                                  Value::MakeInt4(10)}),
                        WriteIntent::INSERT)
            .ok());
    ASSERT_TRUE(writer->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(writer.get()).ok());
  }

  CreateIndexRequest ireq;
  ireq.index_name = "idx_items_code";
  ireq.table_name = "items";
  ireq.is_unique = true;
  ireq.key_columns = {{1, false}};

  // Both REPEATABLE READ and SERIALIZABLE MUST fail 40001.
  {
    auto rr_res = cat->CreateIndexInTxn(ireq, rr_txn.get());
    EXPECT_FALSE(rr_res.ok());
    EXPECT_EQ(rr_res.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    EXPECT_FALSE(rr_txn->HasMetaWrites());
    mgr.Abort(rr_txn.get());

    auto ser_res = cat->CreateIndexInTxn(ireq, ser_txn.get());
    EXPECT_FALSE(ser_res.ok());
    EXPECT_EQ(ser_res.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    EXPECT_FALSE(ser_txn->HasMetaWrites());
    mgr.Abort(ser_txn.get());
  }

  // READ COMMITTED refreshes snapshot via BeginStatement(), sees duplicate
  // code=10 on UNIQUE index (23505) without mutating metadata, and succeeds for
  // non-unique index.
  {
    auto rc_txn = mgr.Begin(IsolationLevel::READ_COMMITTED);
    mgr.BeginStatement(rc_txn.get());
    {
      const CatalogView view = cat->View(rc_txn.get());
      auto uniq_fail = cat->CreateIndexInTxn(ireq, rc_txn.get());
      EXPECT_FALSE(uniq_fail.ok());
      EXPECT_EQ(uniq_fail.status().sql_state(), SqlState::UNIQUE_VIOLATION);
      EXPECT_FALSE(view.GetIndex("public", "idx_items_code").ok());
    }

    ireq.is_unique = false;
    auto nonuniq_ok = cat->CreateIndexInTxn(ireq, rc_txn.get());
    ASSERT_TRUE(nonuniq_ok.ok()) << nonuniq_ok.status().message();
    const uint32_t iid = nonuniq_ok.value().index_id;
    ASSERT_TRUE(mgr.Commit(rc_txn.get(), cat.get()).ok());

    EXPECT_EQ(
        CountDataKeysInPrefix(eng.get(), KeyCodec::EncodeIndexPrefix(tid, iid)),
        2);
  }

  std::filesystem::remove_all(tmp);
}

TEST(CatalogTest, CommitFiltersStaleWritesForSameTxnDroppedObjects) {
  auto tmp = FreshTestDir("rocksql_catalog_drop_filter_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), false);
  auto cat = Catalog::Load(eng.get(), false).value();

  // Seed pre-existing committed table `t_drop` (with index) and `t_keep`
  // (with two indexes: `idx_drop` and `idx_keep`).
  CreateTableRequest r_drop;
  r_drop.table_name = "t_drop";
  r_drop.columns = {{0, "id", {TypeId::INT4}, false},
                    {1, "v", {TypeId::INT4}, true}};
  r_drop.pk_column_names = {"id"};
  const uint32_t drop_tid =
      test_helpers::TestCreateTable(cat.get(), &mgr, r_drop).value()->table_id;

  CreateTableRequest r_keep;
  r_keep.table_name = "t_keep";
  r_keep.columns = {{0, "id", {TypeId::INT4}, false},
                    {1, "v", {TypeId::INT4}, true}};
  r_keep.pk_column_names = {"id"};
  const uint32_t keep_tid =
      test_helpers::TestCreateTable(cat.get(), &mgr, r_keep).value()->table_id;

  CreateIndexRequest ir1{.schema_name = "public",
                         .index_name = "idx_t_drop",
                         .table_name = "t_drop",
                         .is_unique = false,
                         .if_not_exists = false,
                         .key_columns = {{1, false}}};
  const uint32_t drop_tbl_iid =
      test_helpers::TestCreateIndex(cat.get(), &mgr, ir1).value().index_id;

  CreateIndexRequest ir2{.schema_name = "public",
                         .index_name = "idx_drop",
                         .table_name = "t_keep",
                         .is_unique = false,
                         .if_not_exists = false,
                         .key_columns = {{1, false}}};
  const uint32_t drop_iid =
      test_helpers::TestCreateIndex(cat.get(), &mgr, ir2).value().index_id;

  CreateIndexRequest ir3{.schema_name = "public",
                         .index_name = "idx_keep",
                         .table_name = "t_keep",
                         .is_unique = false,
                         .if_not_exists = false,
                         .key_columns = {{1, false}}};
  const uint32_t keep_iid =
      test_helpers::TestCreateIndex(cat.get(), &mgr, ir3).value().index_id;

  // Buffer row & index writes for `t_drop`, for an ephemeral
  // created-then-dropped table `t_ephem`, and for `t_keep` (both `idx_drop`
  // and `idx_keep`), then drop `t_drop`, `t_ephem`, and `idx_drop` before
  // COMMIT.
  auto txn = mgr.Begin();

  // 1. Buffer write on `t_drop` + its index.
  ASSERT_TRUE(
      txn->BufferPut(KeyCodec::EncodeTableLogicalKey(
                         drop_tid, std::vector<Value>{Value::MakeInt4(10)}),
                     RowCodec::EncodeLiveRow(
                         1, std::vector<Value>{Value::MakeInt4(10),
                                               Value::MakeInt4(100)}),
                     WriteIntent::INSERT)
          .ok());
  ASSERT_TRUE(
      txn->BufferPut(KeyCodec::EncodeNonUniqueIndexKey(
                         drop_tid, drop_tbl_iid,
                         std::vector<Value>{Value::MakeInt4(100)},
                         std::vector<bool>{false},
                         std::vector<Value>{Value::MakeInt4(10)}),
                     KeyCodec::EncodeIndexValue(
                         false, std::vector<Value>{Value::MakeInt4(10)}),
                     WriteIntent::INSERT)
          .ok());

  // 2. Create `t_ephem`, buffer write, then drop `t_ephem`.
  CreateTableRequest r_ephem;
  r_ephem.table_name = "t_ephem";
  r_ephem.columns = {{0, "id", {TypeId::INT4}, false}};
  r_ephem.pk_column_names = {"id"};
  const uint32_t ephem_tid =
      cat->CreateTableInTxn(r_ephem, txn.get()).value()->table_id;
  ASSERT_TRUE(
      txn->BufferPut(
             KeyCodec::EncodeTableLogicalKey(
                 ephem_tid, std::vector<Value>{Value::MakeInt4(1)}),
             RowCodec::EncodeLiveRow(1, std::vector<Value>{Value::MakeInt4(1)}),
             WriteIntent::INSERT)
          .ok());

  // 3. Buffer row + BOTH index entries on `t_keep`.
  ASSERT_TRUE(
      txn->BufferPut(KeyCodec::EncodeTableLogicalKey(
                         keep_tid, std::vector<Value>{Value::MakeInt4(5)}),
                     RowCodec::EncodeLiveRow(
                         1, std::vector<Value>{Value::MakeInt4(5),
                                               Value::MakeInt4(50)}),
                     WriteIntent::INSERT)
          .ok());
  ASSERT_TRUE(txn->BufferPut(KeyCodec::EncodeNonUniqueIndexKey(
                                 keep_tid, drop_iid,
                                 std::vector<Value>{Value::MakeInt4(50)},
                                 std::vector<bool>{false},
                                 std::vector<Value>{Value::MakeInt4(5)}),
                             KeyCodec::EncodeIndexValue(
                                 false, std::vector<Value>{Value::MakeInt4(5)}),
                             WriteIntent::INSERT)
                  .ok());
  ASSERT_TRUE(txn->BufferPut(KeyCodec::EncodeNonUniqueIndexKey(
                                 keep_tid, keep_iid,
                                 std::vector<Value>{Value::MakeInt4(50)},
                                 std::vector<bool>{false},
                                 std::vector<Value>{Value::MakeInt4(5)}),
                             KeyCodec::EncodeIndexValue(
                                 false, std::vector<Value>{Value::MakeInt4(5)}),
                             WriteIntent::INSERT)
                  .ok());
  ASSERT_TRUE(txn->CommitStatement().ok());

  // Drop `t_drop`, `t_ephem`, and `idx_drop`, then commit.
  ASSERT_TRUE(cat->DropTableInTxn("public", "t_drop", false, txn.get()).ok());
  ASSERT_TRUE(cat->DropTableInTxn("public", "t_ephem", false, txn.get()).ok());
  ASSERT_TRUE(cat->DropIndexInTxn("public", "idx_drop", false, txn.get()).ok());

  ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());
  EXPECT_EQ(cat->PendingDeferredDropCount(), 1u);
  EXPECT_EQ(cat->ReclaimDeferredDrops(mgr.CurrentTimestamp())
                .value()
                .reclaimed_entries,
            1u);
  EXPECT_EQ(cat->PendingDeferredDropCount(), 0u);
  ASSERT_TRUE(eng->CompactData().ok());

  // Dropped table/index ranges must contain ZERO keys (never Put after
  // DeleteRange!), while surviving table & surviving index retain row 5.
  EXPECT_EQ(
      CountDataKeysInPrefix(eng.get(), KeyCodec::EncodeTablePrefix(drop_tid)),
      0);
  EXPECT_EQ(CountDataKeysInPrefix(
                eng.get(), KeyCodec::EncodeIndexPrefix(drop_tid, drop_tbl_iid)),
            0);
  EXPECT_EQ(
      CountDataKeysInPrefix(eng.get(), KeyCodec::EncodeTablePrefix(ephem_tid)),
      0);
  EXPECT_EQ(CountDataKeysInPrefix(
                eng.get(), KeyCodec::EncodeIndexPrefix(keep_tid, drop_iid)),
            0);
  EXPECT_EQ(
      CountDataKeysInPrefix(eng.get(), KeyCodec::EncodeTablePrefix(keep_tid)),
      1);
  EXPECT_EQ(CountDataKeysInPrefix(
                eng.get(), KeyCodec::EncodeIndexPrefix(keep_tid, keep_iid)),
            1);

  std::filesystem::remove_all(tmp);
}

TEST(CatalogTest,
     ConcurrentPerTxnOverlaysIsolateViewsAndPersistMonotonicIdsOutOfOrder) {
  auto tmp = FreshTestDir("rocksql_catalog_multi_overlay_test");
  uint32_t tid1 = 0;
  uint32_t tid2 = 0;
  uint32_t iid1 = 0;
  uint32_t iid2 = 0;

  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), true);
    auto cat = Catalog::Load(eng.get(), true).value();

    auto t1 = mgr.Begin();
    auto t2 = mgr.Begin();

    CreateTableRequest req1;
    req1.table_name = "t1";
    req1.columns = {{0, "id", {TypeId::INT4}, false},
                    {1, "v", {TypeId::INT4}, true}};
    req1.pk_column_names = {"id"};
    auto res1 = cat->CreateTableInTxn(req1, t1.get());
    ASSERT_TRUE(res1.ok()) << res1.status().message();
    tid1 = res1.value()->table_id;
    EXPECT_EQ(tid1, 1u);

    CreateTableRequest req2;
    req2.table_name = "t2";
    req2.columns = {{0, "id", {TypeId::INT4}, false},
                    {1, "v", {TypeId::INT4}, true}};
    req2.pk_column_names = {"id"};
    auto res2 = cat->CreateTableInTxn(req2, t2.get());
    ASSERT_TRUE(res2.ok()) << res2.status().message();
    tid2 = res2.value()->table_id;
    EXPECT_EQ(tid2, 2u);

    CreateIndexRequest ireq1{.schema_name = "public",
                             .index_name = "idx_t1_v",
                             .table_name = "t1",
                             .is_unique = false,
                             .if_not_exists = false,
                             .key_columns = {{1, false}}};
    auto idx1 = cat->CreateIndexInTxn(ireq1, t1.get());
    ASSERT_TRUE(idx1.ok()) << idx1.status().message();
    iid1 = idx1.value().index_id;
    EXPECT_EQ(iid1, 1u);

    CreateIndexRequest ireq2{.schema_name = "public",
                             .index_name = "idx_t2_v",
                             .table_name = "t2",
                             .is_unique = false,
                             .if_not_exists = false,
                             .key_columns = {{1, false}}};
    auto idx2 = cat->CreateIndexInTxn(ireq2, t2.get());
    ASSERT_TRUE(idx2.ok()) << idx2.status().message();
    iid2 = idx2.value().index_id;
    EXPECT_EQ(iid2, 2u);

    // Default committed viewer sees neither uncommitted table nor index.
    const CatalogView committed_view = cat->View();
    EXPECT_EQ(committed_view.txn(), nullptr);
    EXPECT_FALSE(committed_view.GetTable("public", "t1").ok());
    EXPECT_FALSE(committed_view.GetTable("public", "t2").ok());
    EXPECT_FALSE(committed_view.GetIndex("public", "idx_t1_v").ok());
    EXPECT_FALSE(committed_view.GetIndex("public", "idx_t2_v").ok());
    EXPECT_TRUE(committed_view.ListTables().empty());

    // Explicit `CatalogView(t1)` and `CatalogView(t2)` can coexist on the same
    // thread without TLS state or mutual interference.
    const CatalogView view1 = cat->View(t1.get());
    const CatalogView view2 = cat->View(t2.get());

    EXPECT_TRUE(view1.GetTable("public", "t1").ok());
    EXPECT_FALSE(view1.GetTable("public", "t2").ok());
    EXPECT_TRUE(view1.GetIndex("public", "idx_t1_v").ok());
    EXPECT_FALSE(view1.GetIndex("public", "idx_t2_v").ok());
    auto list1 = view1.ListTables();
    ASSERT_EQ(list1.size(), 1u);
    EXPECT_EQ(list1[0]->table_name, "t1");

    EXPECT_FALSE(view2.GetTable("public", "t1").ok());
    EXPECT_TRUE(view2.GetTable("public", "t2").ok());
    EXPECT_FALSE(view2.GetIndex("public", "idx_t1_v").ok());
    EXPECT_TRUE(view2.GetIndex("public", "idx_t2_v").ok());
    auto list2 = view2.ListTables();
    ASSERT_EQ(list2.size(), 1u);
    EXPECT_EQ(list2[0]->table_name, "t2");

    // Re-checking `view1` confirms zero cross-view contamination.
    EXPECT_TRUE(view1.GetTable("public", "t1").ok());
    EXPECT_FALSE(view1.GetTable("public", "t2").ok());

    // Commit T2 BEFORE T1 (out of ID allocation order).
    ASSERT_TRUE(mgr.Commit(t2.get(), cat.get()).ok());
    EXPECT_TRUE(cat->GetTable("public", "t2").ok());
    EXPECT_FALSE(cat->GetTable("public", "t1").ok());
    const uint64_t tid_hwm =
        std::stoull(eng->GetSys(Catalog::kNextTableIdKey).value().value());
    const uint64_t iid_hwm =
        std::stoull(eng->GetSys(Catalog::kNextIndexIdKey).value().value());
    EXPECT_GE(tid_hwm, 3u);
    EXPECT_GE(iid_hwm, 3u);

    // Commit T1 AFTER T2: persisted cf_sys HWM MUST NOT regress!
    ASSERT_TRUE(mgr.Commit(t1.get(), cat.get()).ok());
    EXPECT_TRUE(cat->GetTable("public", "t1").ok());
    EXPECT_EQ(
        std::stoull(eng->GetSys(Catalog::kNextTableIdKey).value().value()),
        tid_hwm);
    EXPECT_EQ(
        std::stoull(eng->GetSys(Catalog::kNextIndexIdKey).value().value()),
        iid_hwm);
  }

  // Reopen from disk and confirm next created table/index receive monotonic IDs
  // strictly above tid2 / iid2 (past the persisted 64-chunk HWM).
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), true);
    auto cat = Catalog::Load(eng.get(), true).value();

    EXPECT_EQ(cat->GetTable("public", "t1").value()->table_id, tid1);
    EXPECT_EQ(cat->GetTable("public", "t2").value()->table_id, tid2);

    CreateTableRequest req3;
    req3.table_name = "t3";
    req3.columns = {{0, "id", {TypeId::INT4}, false},
                    {1, "v", {TypeId::INT4}, true}};
    req3.pk_column_names = {"id"};
    auto t3 = test_helpers::TestCreateTable(cat.get(), &mgr, req3);
    ASSERT_TRUE(t3.ok()) << t3.status().message();
    EXPECT_GT(t3.value()->table_id, tid2);

    CreateIndexRequest ireq3{.schema_name = "public",
                             .index_name = "idx_t3_v",
                             .table_name = "t3",
                             .is_unique = false,
                             .if_not_exists = false,
                             .key_columns = {{1, false}}};
    auto idx3 = test_helpers::TestCreateIndex(cat.get(), &mgr, ireq3);
    ASSERT_TRUE(idx3.ok()) << idx3.status().message();
    EXPECT_GT(idx3.value().index_id, iid2);
  }

  std::filesystem::remove_all(tmp);
}

TEST(CatalogTest, IndexCreatedCommitTsProtoRoundTripAndOptimizerVisibility) {
  auto tmp = FreshTestDir("rocksql_catalog_created_commit_ts_test");
  uint64_t stamped_ts = 0;

  // 1. Default `created_commit_ts == 0` round-trips cleanly via Protobuf, along
  //    with recursive `ARRAY<STRUCT<...>>` column types and `default_seq_refs`.
  {
    auto inner_struct = LogicalType::Struct(
        {StructField{"k", LogicalType{TypeId::INT4}},
         StructField{"vals", LogicalType::Array(LogicalType::Numeric(10, 2))}},
        "pair_t", 101);
    TableCatalogEntry tbl;
    tbl.table_id = 7;
    tbl.storage_id = 7;
    tbl.schema_name = "public";
    tbl.table_name = "proto_t";
    tbl.pk_constraint_name = "proto_t_pkey";
    tbl.schema_version = 1;
    tbl.columns = {
        ColumnDef{0, "id", LogicalType{TypeId::INT4}, false},
        ColumnDef{1, "v", LogicalType{TypeId::INT4}, true},
        ColumnDef{2, "nested", LogicalType::Array(inner_struct), true},
    };
    tbl.columns[0].default_expr_sql = "nextval('public.proto_id_seq')";
    tbl.columns[0].default_seq_refs = {
        DefaultSequenceRef{42, "public", "proto_id_seq"}};
    tbl.pk_col_indices = {0};
    IndexCatalogEntry idx;
    idx.index_id = 4;
    idx.table_id = 7;
    idx.schema_name = "public";
    idx.index_name = "idx_proto";
    idx.is_unique = false;
    idx.key_columns = {IndexColumnDef{1, false}};
    idx.created_commit_ts = 0;
    tbl.indexes.push_back(idx);

    auto encoded = catalog_detail::SerializeTableProto(tbl);
    ASSERT_TRUE(encoded.ok()) << encoded.status().message();
    auto parsed = catalog_detail::DeserializeTableProto(encoded.value(), 7);
    ASSERT_TRUE(parsed.ok()) << parsed.status().message();
    ASSERT_EQ(parsed.value().indexes.size(), 1u);
    EXPECT_EQ(parsed.value().indexes[0].created_commit_ts, 0u);
    EXPECT_EQ(parsed.value().columns[2].type, LogicalType::Array(inner_struct));
    ASSERT_EQ(parsed.value().columns[0].default_seq_refs.size(), 1u);
    EXPECT_EQ(parsed.value().columns[0].default_seq_refs[0].seq_id, 42u);
    EXPECT_EQ(parsed.value().columns[0].default_seq_refs[0].seq_name,
              "proto_id_seq");
  }

  // 2. CreateIndex stamps created_commit_ts == commit_ts, persists across
  //    Catalog::Load(), and Optimizer::Optimize enforces snapshot_read_ts.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), true);
    auto cat = Catalog::Load(eng.get(), true).value();

    CreateTableRequest req;
    req.table_name = "items";
    req.columns = {{0, "id", {TypeId::INT4}, false},
                   {1, "v", {TypeId::INT4}, true}};
    req.pk_column_names = {"id"};
    const uint32_t tid =
        test_helpers::TestCreateTable(cat.get(), &mgr, req).value()->table_id;

    // Seed one committed row so ts advances before CREATE INDEX.
    {
      auto setup = mgr.Begin();
      ASSERT_TRUE(
          setup
              ->BufferPut(KeyCodec::EncodeTableLogicalKey(
                              tid, std::vector<Value>{Value::MakeInt4(1)}),
                          RowCodec::EncodeLiveRow(
                              1, std::vector<Value>{Value::MakeInt4(1),
                                                    Value::MakeInt4(42)}),
                          WriteIntent::INSERT)
              .ok());
      ASSERT_TRUE(setup->CommitStatement().ok());
      ASSERT_TRUE(mgr.Commit(setup.get()).ok());
    }
    const uint64_t older_read_ts = mgr.CurrentTimestamp();
    ASSERT_GE(older_read_ts, 2u);

    CreateIndexRequest ireq{.schema_name = "public",
                            .index_name = "idx_items_v",
                            .table_name = "items",
                            .is_unique = false,
                            .if_not_exists = false,
                            .key_columns = {{1, false}}};
    auto idx_res = test_helpers::TestCreateIndex(cat.get(), &mgr, ireq);
    ASSERT_TRUE(idx_res.ok()) << idx_res.status().message();
    stamped_ts = mgr.CurrentTimestamp();
    EXPECT_GT(stamped_ts, older_read_ts);
    EXPECT_EQ(cat->GetIndex("public", "idx_items_v").value().created_commit_ts,
              stamped_ts);
  }

  // Reload from disk and verify created_commit_ts survived JSON round-trip and
  // governs Optimizer::Optimize IndexScan vs SeqScan selection.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), true).value();
    EXPECT_EQ(cat->GetIndex("public", "idx_items_v").value().created_commit_ts,
              stamped_ts);

    auto plan_for_snapshot = [&](uint64_t snapshot_read_ts) -> std::string {
      auto parsed = Parser::Parse("SELECT id FROM items WHERE v = 42").value();
      auto bound = Binder::Bind(*parsed[0], cat->View()).value();
      auto logical = Planner::CreateLogicalPlan(*bound).value();
      OptimizerContext opt_ctx;
      opt_ctx.catalog = cat->View();
      opt_ctx.snapshot_read_ts = snapshot_read_ts;
      auto opt = Optimizer::Optimize(std::move(logical), opt_ctx);
      auto phys = Planner::CreatePhysicalPlan(*opt, opt_ctx).value();
      return Planner::FormatExplain(*phys);
    };

    const std::string older_plan = plan_for_snapshot(stamped_ts - 1);
    EXPECT_EQ(older_plan.find("IndexScan"), std::string::npos) << older_plan;
    EXPECT_NE(older_plan.find("SeqScan"), std::string::npos) << older_plan;

    const std::string visible_plan = plan_for_snapshot(stamped_ts);
    EXPECT_NE(visible_plan.find("IndexScan"), std::string::npos)
        << visible_plan;
    EXPECT_NE(visible_plan.find("idx_items_v"), std::string::npos)
        << visible_plan;
  }

  std::filesystem::remove_all(tmp);
}

TEST(CatalogTest, DeferredDropPersistsAcrossRestartAndReclaimsAtWatermark) {
  auto tmp = FreshTestDir("rocksql_catalog_deferred_drop_gc_test");
  uint32_t drop_tid = 0;
  uint32_t drop_iid = 0;
  uint64_t older_read_ts = 0;
  uint64_t drop_ts = 0;

  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), true);
    auto cat = Catalog::Load(eng.get(), true).value();

    CreateTableRequest req;
    req.table_name = "drop_me";
    req.columns = {{0, "id", {TypeId::INT4}, false},
                   {1, "v", {TypeId::INT4}, true}};
    req.pk_column_names = {"id"};
    drop_tid =
        test_helpers::TestCreateTable(cat.get(), &mgr, req).value()->table_id;

    {
      auto setup = mgr.Begin();
      ASSERT_TRUE(
          setup
              ->BufferPut(KeyCodec::EncodeTableLogicalKey(
                              drop_tid, std::vector<Value>{Value::MakeInt4(1)}),
                          RowCodec::EncodeLiveRow(
                              1, std::vector<Value>{Value::MakeInt4(1),
                                                    Value::MakeInt4(99)}),
                          WriteIntent::INSERT)
              .ok());
      ASSERT_TRUE(setup->CommitStatement().ok());
      ASSERT_TRUE(mgr.Commit(setup.get()).ok());
    }

    CreateIndexRequest ireq{.schema_name = "public",
                            .index_name = "idx_drop_me_v",
                            .table_name = "drop_me",
                            .is_unique = false,
                            .if_not_exists = false,
                            .key_columns = {{1, false}}};
    drop_iid =
        test_helpers::TestCreateIndex(cat.get(), &mgr, ireq).value().index_id;

    // Open an older active transaction BEFORE dropping `drop_me`.
    auto t_old = mgr.Begin();
    older_read_ts = t_old->read_ts();

    ASSERT_TRUE(
        test_helpers::TestDropTable(cat.get(), &mgr, "public", "drop_me", false)
            .ok());
    drop_ts = mgr.CurrentTimestamp();
    EXPECT_GT(drop_ts, older_read_ts);
    EXPECT_EQ(cat->PendingDeferredDropCount(), 1u);
    EXPECT_TRUE(
        eng->GetSys("gc_drop:00000000000000000001").value().has_value());

    // Watermark older than `drop_ts` MUST retain the deferred drop and data.
    EXPECT_FALSE(cat->HasReclaimableDeferredDrops(older_read_ts));
    auto early_reclaim = cat->ReclaimDeferredDrops(older_read_ts);
    ASSERT_TRUE(early_reclaim.ok()) << early_reclaim.status().message();
    EXPECT_EQ(early_reclaim.value().reclaimed_entries, 0u);
    EXPECT_TRUE(early_reclaim.value().ranges.empty());
    EXPECT_EQ(cat->PendingDeferredDropCount(), 1u);
    EXPECT_EQ(
        CountDataKeysInPrefix(eng.get(), KeyCodec::EncodeTablePrefix(drop_tid)),
        1);
    EXPECT_EQ(CountDataKeysInPrefix(
                  eng.get(), KeyCodec::EncodeIndexPrefix(drop_tid, drop_iid)),
              1);

    mgr.Abort(t_old.get());
  }

  // Reopen from disk (crash recovery): Catalog::Load recovers pending drop
  // queue, bumps ddl_delete_gen, and reclaims cleanly once safe_gc_ts >=
  // drop_ts.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), true);
    auto cat = Catalog::Load(eng.get(), true).value();

    EXPECT_EQ(cat->PendingDeferredDropCount(), 1u);
    EXPECT_GE(eng->ddl_delete_gen(), 1u);
    EXPECT_FALSE(cat->HasReclaimableDeferredDrops(older_read_ts));
    EXPECT_TRUE(cat->HasReclaimableDeferredDrops(mgr.CurrentTimestamp()));
    EXPECT_EQ(mgr.CurrentTimestamp(), drop_ts);

    auto reclaimed = cat->ReclaimDeferredDrops(mgr.CurrentTimestamp());
    ASSERT_TRUE(reclaimed.ok()) << reclaimed.status().message();
    EXPECT_EQ(reclaimed.value().reclaimed_entries, 1u);
    EXPECT_EQ(reclaimed.value().ranges.size(), 3u);  // cf_data + cf_blob + idx
    EXPECT_EQ(cat->PendingDeferredDropCount(), 0u);
    EXPECT_FALSE(
        eng->GetSys("gc_drop:00000000000000000001").value().has_value());

    ASSERT_TRUE(eng->CompactData().ok());
    EXPECT_EQ(
        CountDataKeysInPrefix(eng.get(), KeyCodec::EncodeTablePrefix(drop_tid)),
        0);
    EXPECT_EQ(CountDataKeysInPrefix(
                  eng.get(), KeyCodec::EncodeIndexPrefix(drop_tid, drop_iid)),
              0);
  }

  std::filesystem::remove_all(tmp);
}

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
  auto tmp = FreshTestDir("rocksql_catalog_optionb_udt_gc_test");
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

  std::filesystem::remove_all(tmp);
}

TEST(CatalogTest, CreateIndexInTxnBoundedSpillUniqueDetectionAndCancellation) {
  auto tmp = FreshTestDir("rocksql_catalog_spill_cancel_idx_test");
  auto eng = RocksEngine::Open(tmp.string()).value();

  // Force `TxnWriteBuffer` to spill `stmt_mem_` to `stmt_spill_` after 512 B
  // so `CreateIndexInTxn` UNIQUE duplicate detection exercises spilled SSTs.
  TxnBufferConfig buf_cfg;
  buf_cfg.spill_bytes = 512;
  buf_cfg.spill_dir = (tmp / "spill").string();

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

  std::filesystem::remove_all(tmp);
}

TEST(CatalogTest, SequenceManager64ChunkRolloverSurvivesAbortAndRestart) {
  auto tmp = FreshTestDir("rocksql_catalog_chunk_rollover_test");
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

  std::filesystem::remove_all(tmp);
}

TEST(CatalogTest, TableSchemaHistoryAndMissingDefaultProtoRoundTrip) {
  auto tmp = FreshTestDir("rocksql_catalog_schema_history_test");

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

  std::filesystem::remove_all(tmp);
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
  auto tmp = FreshTestDir("rocksql_catalog_unique_merge_dedup_test");
  auto eng = RocksEngine::Open(tmp.string()).value();

  // Configure a tiny `spill_bytes` (512 B) so 200 non-NULL unique rows + 15
  // NULL rows spill multiple sorted runs into `SortedSpillFile` and K-way
  // merge via `SpillMergeCursor` without random per-row `pread()` probes.
  TxnBufferConfig buf_cfg;
  buf_cfg.spill_bytes = 512;
  buf_cfg.spill_dir = (tmp / "spill").string();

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

  std::filesystem::remove_all(tmp);
}

namespace {

void ExpectDerivedIndexesMatchRebuild(const CatalogSnapshot& snap) {
  CatalogSnapshot rebuilt;
  rebuilt.tables_by_id = snap.tables_by_id;
  rebuilt.schemas_by_id = snap.schemas_by_id;
  rebuilt.views_by_id = snap.views_by_id;
  rebuilt.types_by_id = snap.types_by_id;
  rebuilt.sequences_by_id = snap.sequences_by_id;
  ASSERT_TRUE(rebuilt.RebuildDerivedIndexes().ok());

  EXPECT_EQ(snap.schema_id_by_name, rebuilt.schema_id_by_name);
  EXPECT_EQ(snap.table_id_by_name, rebuilt.table_id_by_name);
  EXPECT_EQ(snap.pk_table_id_by_name, rebuilt.pk_table_id_by_name);
  EXPECT_EQ(snap.view_id_by_name, rebuilt.view_id_by_name);
  EXPECT_EQ(snap.type_id_by_name, rebuilt.type_id_by_name);
  EXPECT_EQ(snap.seq_id_by_name, rebuilt.seq_id_by_name);

  ASSERT_EQ(snap.index_loc_by_name.size(), rebuilt.index_loc_by_name.size());
  for (const auto& [k, loc] : rebuilt.index_loc_by_name) {
    const auto it = snap.index_loc_by_name.find(k);
    ASSERT_NE(it, snap.index_loc_by_name.end()) << k.schema << "." << k.name;
    EXPECT_EQ(it->second.table_id, loc.table_id);
    EXPECT_EQ(it->second.index_id, loc.index_id);
  }

  ASSERT_EQ(snap.ext_stat_loc_by_name.size(),
            rebuilt.ext_stat_loc_by_name.size());
  for (const auto& [k, loc] : rebuilt.ext_stat_loc_by_name) {
    const auto it = snap.ext_stat_loc_by_name.find(k);
    ASSERT_NE(it, snap.ext_stat_loc_by_name.end()) << k.schema << "." << k.name;
    EXPECT_EQ(it->second.table_id, loc.table_id);
    EXPECT_EQ(it->second.stat_id, loc.stat_id);
  }

  ASSERT_EQ(snap.referencing_fks_by_target_id.size(),
            rebuilt.referencing_fks_by_target_id.size());
  for (const auto& [parent_tid, vec] : rebuilt.referencing_fks_by_target_id) {
    const auto it = snap.referencing_fks_by_target_id.find(parent_tid);
    ASSERT_NE(it, snap.referencing_fks_by_target_id.end());
    ASSERT_EQ(it->second.size(), vec.size());
    for (size_t i = 0; i < vec.size(); ++i) {
      EXPECT_EQ(it->second[i].child_table_id, vec[i].child_table_id);
      EXPECT_EQ(it->second[i].fk, vec[i].fk);
    }
  }
}

}  // namespace

TEST(CatalogTest, IncrementalDerivedIndexDeltaMatchesFullRebuildParity) {
  auto tmp = FreshTestDir("rocksql_catalog_incremental_delta_parity_test");
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), /*sync_wal=*/false);
    auto cat = Catalog::Load(eng.get(), /*sync_wal=*/false).value();
    cat->SetOldestActiveReadTsCallback([&mgr](uint64_t exclude_tid) {
      return mgr.OldestActiveReadTsExcluding(exclude_tid);
    });

    // 1. Create schema, parent + child tables (with PK, index, FK, extended
    //    stat), view, sequence, and composite type, asserting exact derived
    //    index parity against `RebuildDerivedIndexes()` after every commit.
    {
      auto txn = mgr.Begin();
      ASSERT_TRUE(cat->CreateSchemaInTxn("app", false, txn.get()).ok());
      ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());
      ExpectDerivedIndexesMatchRebuild(*cat->store()->CommittedSnapshot());
    }

    uint32_t parent_tid = 0;
    uint32_t child_tid = 0;
    {
      auto txn = mgr.Begin();
      CreateTableRequest preq;
      preq.schema_name = "app";
      preq.table_name = "parent_t";
      preq.columns = {{0, "id", {TypeId::INT4}, false}};
      preq.pk_column_names = {"id"};
      auto pres = cat->CreateTableInTxn(preq, txn.get());
      ASSERT_TRUE(pres.ok()) << pres.status().message();
      parent_tid = pres.value()->table_id;

      CreateTableRequest creq;
      creq.schema_name = "app";
      creq.table_name = "child_t";
      creq.columns = {{0, "id", {TypeId::INT4}, false},
                      {1, "pid", {TypeId::INT4}, true},
                      {2, "tag", {TypeId::INT4}, true}};
      creq.pk_column_names = {"id"};
      creq.foreign_keys.push_back(
          CreateTableForeignKeySpec{"fk_child_parent",
                                    {"pid"},
                                    "app",
                                    "parent_t",
                                    {"id"},
                                    ForeignKeyAction::NO_ACTION,
                                    ForeignKeyAction::NO_ACTION});
      auto cres = cat->CreateTableInTxn(creq, txn.get());
      ASSERT_TRUE(cres.ok()) << cres.status().message();
      child_tid = cres.value()->table_id;

      CreateIndexRequest ireq{.schema_name = "app",
                              .index_name = "idx_child_tag",
                              .table_name = "child_t",
                              .is_unique = false,
                              .if_not_exists = false,
                              .key_columns = {{2, false}}};
      ASSERT_TRUE(cat->CreateIndexInTxn(ireq, txn.get()).ok());

      CreateExtendedStatRequest esreq;
      esreq.schema_name = "app";
      esreq.stat_name = "st_child_pid_tag";
      esreq.table_id = child_tid;
      esreq.col_ids = {cres.value()->columns[1].col_id,
                       cres.value()->columns[2].col_id};
      esreq.kinds = kExtStatAll;
      ASSERT_TRUE(cat->CreateExtendedStatInTxn(esreq, txn.get()).ok());

      CreateViewRequest vreq;
      vreq.schema_name = "app";
      vreq.view_name = "child_v";
      vreq.query_sql = "SELECT id FROM app.child_t";
      vreq.columns = {{"id", {TypeId::INT4}}};
      vreq.dep_table_ids = {child_tid};
      ASSERT_TRUE(cat->CreateViewInTxn(vreq, txn.get()).ok());

      CreateSequenceRequest sreq;
      sreq.schema_name = "app";
      sreq.seq_name = "app_seq";
      ASSERT_TRUE(cat->CreateSequenceInTxn(sreq, txn.get()).ok());

      CreateCompositeTypeRequest treq;
      treq.schema_name = "app";
      treq.type_name = "pair_t";
      treq.fields = {{"a", {TypeId::INT4}}, {"b", {TypeId::TEXT}}};
      ASSERT_TRUE(cat->CreateCompositeTypeInTxn(treq, txn.get()).ok());

      ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());
      ExpectDerivedIndexesMatchRebuild(*cat->store()->CommittedSnapshot());
    }

    // 2. Rename view (`child_v -> child_v2`), drop view, rename schema
    //    (`app -> app2`, migrating tables, indexes, extended stats, sequences,
    //    and composite types in one multi-object delta), and drop every object,
    //    verifying exact parity against `RebuildDerivedIndexes()` at each step.
    {
      auto txn = mgr.Begin();
      ASSERT_TRUE(
          cat->RenameViewInTxn("app", "child_v", "child_v2", txn.get()).ok());
      ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());
      ExpectDerivedIndexesMatchRebuild(*cat->store()->CommittedSnapshot());
    }

    {
      auto txn = mgr.Begin();
      ASSERT_TRUE(cat->DropViewInTxn("app", "child_v2", false, txn.get()).ok());
      ASSERT_TRUE(cat->RenameSchemaInTxn("app", "app2", txn.get()).ok());
      ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());
      ExpectDerivedIndexesMatchRebuild(*cat->store()->CommittedSnapshot());
    }

    {
      auto txn = mgr.Begin();
      ASSERT_TRUE(cat->DropExtendedStatInTxn("app2", "st_child_pid_tag", false,
                                             txn.get())
                      .ok());
      ASSERT_TRUE(
          cat->DropIndexInTxn("app2", "idx_child_tag", false, txn.get()).ok());
      ASSERT_TRUE(
          cat->DropTableInTxn("app2", "child_t", false, txn.get()).ok());
      ASSERT_TRUE(
          cat->DropTableInTxn("app2", "parent_t", false, txn.get()).ok());
      ASSERT_TRUE(
          cat->DropSequenceInTxn("app2", "app_seq", false, txn.get()).ok());
      ASSERT_TRUE(
          cat->DropCompositeTypeInTxn("app2", "pair_t", false, false, txn.get())
              .ok());
      ASSERT_TRUE(cat->DropSchemaInTxn("app2", false, txn.get()).ok());
      ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());
      ExpectDerivedIndexesMatchRebuild(*cat->store()->CommittedSnapshot());
      EXPECT_FALSE(cat->GetTableById(parent_tid).ok());
      EXPECT_FALSE(cat->GetTableById(child_tid).ok());
    }

    // 3. Concurrent duplicate `CREATE TABLE`/`VIEW`/`INDEX`/`SCHEMA` under
    //    `REPEATABLE READ` (bypassing MDL) must be caught at commit time by
    //    `ApplyIncrementalMetaDelta` with exact SQLSTATE parity, and
    //    concurrent conflicting `REPEATABLE READ` mutations on the same table
    //    must raise `40001 SERIALIZATION_FAILURE`.
    {
      auto t1 = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      auto t2 = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      CreateTableRequest req;
      req.table_name = "dup_tbl";
      req.columns = {{0, "id", {TypeId::INT4}, false}};
      req.pk_column_names = {"id"};
      ASSERT_TRUE(cat->CreateTableInTxn(req, t1.get()).ok());
      ASSERT_TRUE(cat->CreateTableInTxn(req, t2.get()).ok());
      ASSERT_TRUE(mgr.Commit(t1.get(), cat.get()).ok());
      Status c2 = mgr.Commit(t2.get(), cat.get());
      EXPECT_FALSE(c2.ok());
      EXPECT_EQ(c2.sql_state(), SqlState::DUPLICATE_TABLE);
      mgr.Abort(t2.get());
    }

    {
      auto t1 = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      auto t2 = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      CreateViewRequest vreq;
      vreq.view_name = "dup_view";
      vreq.query_sql = "SELECT 1";
      vreq.columns = {{"c", {TypeId::INT4}}};
      ASSERT_TRUE(cat->CreateViewInTxn(vreq, t1.get()).ok());
      ASSERT_TRUE(cat->CreateViewInTxn(vreq, t2.get()).ok());
      ASSERT_TRUE(mgr.Commit(t1.get(), cat.get()).ok());
      Status c2 = mgr.Commit(t2.get(), cat.get());
      EXPECT_FALSE(c2.ok());
      EXPECT_EQ(c2.sql_state(), SqlState::DUPLICATE_TABLE);
      mgr.Abort(t2.get());
    }

    {
      auto t1 = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      auto t2 = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      ASSERT_TRUE(cat->CreateSchemaInTxn("dup_sch", false, t1.get()).ok());
      ASSERT_TRUE(cat->CreateSchemaInTxn("dup_sch", false, t2.get()).ok());
      ASSERT_TRUE(mgr.Commit(t1.get(), cat.get()).ok());
      Status c2 = mgr.Commit(t2.get(), cat.get());
      EXPECT_FALSE(c2.ok());
      EXPECT_EQ(c2.sql_state(), SqlState::DUPLICATE_SCHEMA);
      mgr.Abort(t2.get());
    }

    {
      CreateTableRequest req;
      req.table_name = "idx_race_tbl";
      req.columns = {{0, "id", {TypeId::INT4}, false},
                     {1, "v", {TypeId::INT4}, true}};
      req.pk_column_names = {"id"};
      auto tbl = test_helpers::TestCreateTable(cat.get(), &mgr, req).value();

      // Concurrent conflicting `REPEATABLE READ` DDL mutating the same table
      // must fail at commit time with `40001 SERIALIZATION_FAILURE`.
      auto t1 = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      auto t2 = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      CreateIndexRequest ireq1{.schema_name = "public",
                               .index_name = "idx_race_1",
                               .table_name = "idx_race_tbl",
                               .is_unique = false,
                               .if_not_exists = false,
                               .key_columns = {{1, false}}};
      CreateIndexRequest ireq2{.schema_name = "public",
                               .index_name = "idx_race_2",
                               .table_name = "idx_race_tbl",
                               .is_unique = false,
                               .if_not_exists = false,
                               .key_columns = {{1, false}}};
      ASSERT_TRUE(cat->CreateIndexInTxn(ireq1, t1.get()).ok());
      ASSERT_TRUE(cat->CreateIndexInTxn(ireq2, t2.get()).ok());
      ASSERT_TRUE(mgr.Commit(t1.get(), cat.get()).ok());
      Status c2 = mgr.Commit(t2.get(), cat.get());
      EXPECT_FALSE(c2.ok());
      EXPECT_EQ(c2.sql_state(), SqlState::SERIALIZATION_FAILURE);
      mgr.Abort(t2.get());

      // Concurrent duplicate index name across different tables under RR raises
      // `42710 DUPLICATE_OBJECT` via `ApplyIncrementalMetaDelta`.
      CreateTableRequest req_other;
      req_other.table_name = "idx_race_tbl2";
      req_other.columns = {{0, "id", {TypeId::INT4}, false},
                           {1, "v", {TypeId::INT4}, true}};
      req_other.pk_column_names = {"id"};
      ASSERT_TRUE(
          test_helpers::TestCreateTable(cat.get(), &mgr, req_other).ok());

      auto ti1 = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      auto ti2 = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      CreateIndexRequest idup1{.schema_name = "public",
                               .index_name = "shared_idx_name",
                               .table_name = "idx_race_tbl",
                               .is_unique = false,
                               .if_not_exists = false,
                               .key_columns = {{1, false}}};
      CreateIndexRequest idup2{.schema_name = "public",
                               .index_name = "shared_idx_name",
                               .table_name = "idx_race_tbl2",
                               .is_unique = false,
                               .if_not_exists = false,
                               .key_columns = {{1, false}}};
      ASSERT_TRUE(cat->CreateIndexInTxn(idup1, ti1.get()).ok());
      ASSERT_TRUE(cat->CreateIndexInTxn(idup2, ti2.get()).ok());
      ASSERT_TRUE(mgr.Commit(ti1.get(), cat.get()).ok());
      Status ci2 = mgr.Commit(ti2.get(), cat.get());
      EXPECT_FALSE(ci2.ok());
      EXPECT_EQ(ci2.sql_state(), SqlState::DUPLICATE_OBJECT);
      mgr.Abort(ti2.get());
      (void)tbl;
    }

    ExpectDerivedIndexesMatchRebuild(*cat->store()->CommittedSnapshot());
    cat->SetOldestActiveReadTsCallback(nullptr);
  }
  std::filesystem::remove_all(tmp);
}

TEST(CatalogTest, RyowCacheAbortEvictionHistoryRingGcAndTruncateSchemaHistory) {
  auto tmp = FreshTestDir("rocksql_catalog_mvcc_ring_hygiene_test");
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), /*sync_wal=*/false);
    auto cat = Catalog::Load(eng.get(), /*sync_wal=*/false).value();

    cat->SetOldestActiveReadTsCallback([&mgr](uint64_t exclude_tid) {
      return mgr.OldestActiveReadTsExcluding(exclude_tid);
    });
    mgr.SetPostAbortCallback(
        [&cat](uint64_t txn_id) { cat->OnTxnAborted(txn_id); });

    // 1. Aborted DDL transactions (both explicit `Abort()` and RAII
    //    `~Transaction()` auto-abort) evict `ryow_cache_` immediately with zero
    //    leaks.
    EXPECT_EQ(cat->RyowCacheSize(), 0u);
    for (int i = 0; i < 8; ++i) {
      auto txn = mgr.Begin();
      CreateTableRequest req;
      req.table_name = "aborted_t_" + std::to_string(i);
      req.columns = {{0, "id", {TypeId::INT4}, false}};
      req.pk_column_names = {"id"};
      ASSERT_TRUE(cat->CreateTableInTxn(req, txn.get()).ok());
      ASSERT_TRUE(cat->View(txn.get()).GetTable("public", req.table_name).ok());
      EXPECT_EQ(cat->RyowCacheSize(), 1u);
      if (i % 2 == 0) {
        mgr.Abort(txn.get());
      } else {
        txn.reset();  // RAII auto-abort path.
      }
      EXPECT_EQ(cat->RyowCacheSize(), 0u);
    }

    // 2. `committed_history_` retains historical snapshots strictly while an
    //    older `REPEATABLE READ` reader pins `read_ts`, serves the exact
    //    historical catalog to that reader, and reclaims down to `1` snapshot
    //    via `PruneSnapshotHistory()` once the reader finishes (even without a
    //    subsequent DDL commit!).
    EXPECT_EQ(cat->SnapshotHistorySize(), 1u);

    auto long_reader = mgr.Begin(IsolationLevel::REPEATABLE_READ);
    EXPECT_FALSE(cat->IsHistoricalSnapshot(long_reader.get()));

    uint32_t evo_tid = 0;
    for (int i = 0; i < 3; ++i) {
      CreateTableRequest req;
      req.table_name = "hist_t_" + std::to_string(i);
      req.columns = {{0, "id", {TypeId::INT4}, false}};
      req.pk_column_names = {"id"};
      auto tbl = test_helpers::TestCreateTable(cat.get(), &mgr, req).value();
      if (i == 0) {
        evo_tid = tbl->table_id;
      }
    }

    EXPECT_GT(cat->SnapshotHistorySize(), 1u);
    EXPECT_TRUE(cat->IsHistoricalSnapshot(long_reader.get()));
    EXPECT_FALSE(
        cat->View(long_reader.get()).GetTable("public", "hist_t_0").ok());
    EXPECT_TRUE(cat->GetTable("public", "hist_t_0").ok());

    // Releasing `long_reader` and invoking `PruneSnapshotHistory(safe_gc_ts)`
    // immediately collapses `committed_history_` back to 1 snapshot.
    mgr.Abort(long_reader.get());
    long_reader.reset();
    cat->PruneSnapshotHistory(mgr.OldestActiveReadTs());
    EXPECT_EQ(cat->SnapshotHistorySize(), 1u);

    // 3. `RefreshEvolutionLayouts()` builds exact physical-to-logical mappings
    //    across multiple historical versions, and `TruncateTableInTxn()` clears
    //    `schema_history` cleanly.
    {
      auto base_tbl = cat->GetTableById(evo_tid).value();
      TableCatalogEntry evolved = *base_tbl;
      evolved.schema_history.push_back(
          SchemaVersionEntry{1, {base_tbl->columns[0].col_id}});
      ColumnDef added_col;
      added_col.col_id = evolved.next_col_id++;
      added_col.name = "extra";
      added_col.type = LogicalType{TypeId::INT4};
      added_col.nullable = true;
      added_col.missing_default_value = Value::MakeInt4(7);
      evolved.columns.push_back(added_col);
      evolved.schema_version = 2;
      evolved.RefreshEvolutionLayouts();

      const auto* layout_v1 = evolved.FindEvolutionLayout(1);
      ASSERT_NE(layout_v1, nullptr);
      ASSERT_EQ(layout_v1->logical_to_physical.size(), 2u);
      EXPECT_EQ(layout_v1->logical_to_physical[0].physical_slot, 0u);
      EXPECT_EQ(layout_v1->logical_to_physical[1].physical_slot,
                EvolvedColumnBinding::kAbsentSlot);
      EXPECT_EQ(layout_v1->logical_to_physical[1].default_value.GetInt4(), 7);

      auto txn = mgr.Begin();
      TableOverlayMutationFlags flags;
      ASSERT_TRUE(cat->StageTableMutationInTxn(
                         txn.get(),
                         std::make_shared<const TableCatalogEntry>(evolved),
                         flags)
                      .ok());
      ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());
      EXPECT_EQ(cat->GetTableById(evo_tid).value()->schema_history.size(), 1u);

      auto trunc_txn = mgr.Begin();
      ASSERT_TRUE(cat->TruncateTableInTxn(evo_tid, trunc_txn.get()).ok());
      ASSERT_TRUE(mgr.Commit(trunc_txn.get(), cat.get()).ok());

      auto post_trunc = cat->GetTableById(evo_tid).value();
      EXPECT_TRUE(post_trunc->schema_history.empty());
      EXPECT_FALSE(post_trunc->columns[1].missing_default_value.has_value());
    }

    mgr.SetPostAbortCallback(nullptr);
    cat->SetOldestActiveReadTsCallback(nullptr);
  }
  std::filesystem::remove_all(tmp);
}

TEST(CatalogTest, RepeatableReadCrossObjectAndSchemaReferentialGuards) {
  auto tmp = FreshTestDir("rocksql_catalog_rr_referential_guards_test");
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), /*sync_wal=*/false);
    auto cat = Catalog::Load(eng.get(), /*sync_wal=*/false).value();
    cat->SetOldestActiveReadTsCallback([&mgr](uint64_t exclude_tid) {
      return mgr.OldestActiveReadTsExcluding(exclude_tid);
    });

    // Seed shared base table `public.base_t` for extended-stats tests.
    CreateTableRequest base_req;
    base_req.table_name = "base_t";
    base_req.columns = {{0, "id", {TypeId::INT4}, false},
                        {1, "a", {TypeId::INT4}, true},
                        {2, "b", {TypeId::INT4}, true}};
    base_req.pk_column_names = {"id"};
    auto base_tbl =
        test_helpers::TestCreateTable(cat.get(), &mgr, base_req).value();
    const uint32_t base_tid = base_tbl->table_id;
    const uint32_t col_a_id = base_tbl->columns[1].col_id;
    const uint32_t col_b_id = base_tbl->columns[2].col_id;

    // 1. Concurrent RR `DROP SCHEMA` vs `CREATE STATISTICS` in BOTH commit
    //    orders -> second committer raises `40001 SERIALIZATION_FAILURE` with
    //    zero orphaned extended stats.
    for (int order = 0; order < 2; ++order) {
      const std::string sch = "st_sch_" + std::to_string(order);
      const std::string stat_name = "st_obj_" + std::to_string(order);
      {
        auto t = mgr.Begin();
        ASSERT_TRUE(cat->CreateSchemaInTxn(sch, false, t.get()).ok());
        ASSERT_TRUE(mgr.Commit(t.get(), cat.get()).ok());
      }

      auto t_drop = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      auto t_stat = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      ASSERT_TRUE(cat->DropSchemaInTxn(sch, false, t_drop.get()).ok());
      CreateExtendedStatRequest esreq;
      esreq.schema_name = sch;
      esreq.stat_name = stat_name;
      esreq.table_id = base_tid;
      esreq.col_ids = {col_a_id, col_b_id};
      ASSERT_TRUE(cat->CreateExtendedStatInTxn(esreq, t_stat.get()).ok());

      if (order == 0) {
        ASSERT_TRUE(mgr.Commit(t_drop.get(), cat.get()).ok());
        Status st2 = mgr.Commit(t_stat.get(), cat.get());
        EXPECT_FALSE(st2.ok());
        EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
        mgr.Abort(t_stat.get());
        EXPECT_FALSE(cat->SchemaExists(sch));
        EXPECT_FALSE(cat->GetExtendedStat(sch, stat_name).ok());
      } else {
        ASSERT_TRUE(mgr.Commit(t_stat.get(), cat.get()).ok());
        Status st2 = mgr.Commit(t_drop.get(), cat.get());
        EXPECT_FALSE(st2.ok());
        EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
        mgr.Abort(t_drop.get());
        EXPECT_TRUE(cat->SchemaExists(sch));
        EXPECT_TRUE(cat->GetExtendedStat(sch, stat_name).ok());
      }
      ExpectDerivedIndexesMatchRebuild(*cat->store()->CommittedSnapshot());
    }

    // 2. Concurrent RR `ALTER SCHEMA RENAME` vs `CREATE TABLE` in BOTH commit
    //    orders -> second committer raises `40001 SERIALIZATION_FAILURE` with
    //    zero objects orphaned under the old schema name.
    for (int order = 0; order < 2; ++order) {
      const std::string old_s = "ren_old_" + std::to_string(order);
      const std::string new_s = "ren_new_" + std::to_string(order);
      const std::string tbl_name = "t_in_ren_" + std::to_string(order);
      {
        auto t = mgr.Begin();
        ASSERT_TRUE(cat->CreateSchemaInTxn(old_s, false, t.get()).ok());
        ASSERT_TRUE(mgr.Commit(t.get(), cat.get()).ok());
      }

      auto t_ren = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      auto t_ct = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      ASSERT_TRUE(cat->RenameSchemaInTxn(old_s, new_s, t_ren.get()).ok());
      CreateTableRequest req;
      req.schema_name = old_s;
      req.table_name = tbl_name;
      req.columns = {{0, "id", {TypeId::INT4}, false}};
      req.pk_column_names = {"id"};
      ASSERT_TRUE(cat->CreateTableInTxn(req, t_ct.get()).ok());

      if (order == 0) {
        ASSERT_TRUE(mgr.Commit(t_ren.get(), cat.get()).ok());
        Status st2 = mgr.Commit(t_ct.get(), cat.get());
        EXPECT_FALSE(st2.ok());
        EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
        mgr.Abort(t_ct.get());
        EXPECT_FALSE(cat->SchemaExists(old_s));
        EXPECT_TRUE(cat->SchemaExists(new_s));
        EXPECT_FALSE(cat->GetTable(old_s, tbl_name).ok());
      } else {
        ASSERT_TRUE(mgr.Commit(t_ct.get(), cat.get()).ok());
        Status st2 = mgr.Commit(t_ren.get(), cat.get());
        EXPECT_FALSE(st2.ok());
        EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
        mgr.Abort(t_ren.get());
        EXPECT_TRUE(cat->SchemaExists(old_s));
        EXPECT_FALSE(cat->SchemaExists(new_s));
        EXPECT_TRUE(cat->GetTable(old_s, tbl_name).ok());
      }
      ExpectDerivedIndexesMatchRebuild(*cat->store()->CommittedSnapshot());
    }

    // 3. Concurrent RR `DROP TABLE` vs `CREATE VIEW` in BOTH commit orders ->
    //    second committer raises `40001 SERIALIZATION_FAILURE` with zero
    //    dangling view dependencies.
    for (int order = 0; order < 2; ++order) {
      const std::string tname = "view_base_" + std::to_string(order);
      const std::string vname = "view_dep_" + std::to_string(order);
      CreateTableRequest req;
      req.table_name = tname;
      req.columns = {{0, "id", {TypeId::INT4}, false}};
      req.pk_column_names = {"id"};
      const uint32_t tid =
          test_helpers::TestCreateTable(cat.get(), &mgr, req).value()->table_id;

      auto t_drop = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      auto t_view = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      ASSERT_TRUE(
          cat->DropTableInTxn("public", tname, false, t_drop.get()).ok());
      CreateViewRequest vreq;
      vreq.view_name = vname;
      vreq.query_sql = "SELECT id FROM public." + tname;
      vreq.columns = {{"id", {TypeId::INT4}}};
      vreq.dep_table_ids = {tid};
      ASSERT_TRUE(cat->CreateViewInTxn(vreq, t_view.get()).ok());

      if (order == 0) {
        ASSERT_TRUE(mgr.Commit(t_drop.get(), cat.get()).ok());
        Status st2 = mgr.Commit(t_view.get(), cat.get());
        EXPECT_FALSE(st2.ok());
        EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
        mgr.Abort(t_view.get());
        EXPECT_FALSE(cat->GetTable("public", tname).ok());
        EXPECT_FALSE(cat->GetView("public", vname).ok());
      } else {
        ASSERT_TRUE(mgr.Commit(t_view.get(), cat.get()).ok());
        Status st2 = mgr.Commit(t_drop.get(), cat.get());
        EXPECT_FALSE(st2.ok());
        EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
        mgr.Abort(t_drop.get());
        EXPECT_TRUE(cat->GetTable("public", tname).ok());
        EXPECT_TRUE(cat->GetView("public", vname).ok());
      }
      ExpectDerivedIndexesMatchRebuild(*cat->store()->CommittedSnapshot());
    }

    // 4. Concurrent RR `CREATE TABLE child REFERENCES parent(id)` vs `DROP
    //    TABLE parent` in BOTH commit orders -> second committer raises `40001
    //    SERIALIZATION_FAILURE` with zero dangling FK references.
    for (int order = 0; order < 2; ++order) {
      const std::string pname = "fk_par_" + std::to_string(order);
      const std::string cname = "fk_chd_" + std::to_string(order);
      CreateTableRequest preq;
      preq.table_name = pname;
      preq.columns = {{0, "id", {TypeId::INT4}, false}};
      preq.pk_column_names = {"id"};
      ASSERT_TRUE(test_helpers::TestCreateTable(cat.get(), &mgr, preq).ok());

      auto t_drop = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      auto t_chd = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      ASSERT_TRUE(
          cat->DropTableInTxn("public", pname, false, t_drop.get()).ok());
      CreateTableRequest creq;
      creq.table_name = cname;
      creq.columns = {{0, "id", {TypeId::INT4}, false},
                      {1, "pid", {TypeId::INT4}, true}};
      creq.pk_column_names = {"id"};
      creq.foreign_keys.push_back(
          CreateTableForeignKeySpec{"fk_" + cname,
                                    {"pid"},
                                    "public",
                                    pname,
                                    {"id"},
                                    ForeignKeyAction::NO_ACTION,
                                    ForeignKeyAction::NO_ACTION});
      ASSERT_TRUE(cat->CreateTableInTxn(creq, t_chd.get()).ok());

      if (order == 0) {
        ASSERT_TRUE(mgr.Commit(t_drop.get(), cat.get()).ok());
        Status st2 = mgr.Commit(t_chd.get(), cat.get());
        EXPECT_FALSE(st2.ok());
        EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
        mgr.Abort(t_chd.get());
        EXPECT_FALSE(cat->GetTable("public", pname).ok());
        EXPECT_FALSE(cat->GetTable("public", cname).ok());
      } else {
        ASSERT_TRUE(mgr.Commit(t_chd.get(), cat.get()).ok());
        Status st2 = mgr.Commit(t_drop.get(), cat.get());
        EXPECT_FALSE(st2.ok());
        EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
        mgr.Abort(t_drop.get());
        EXPECT_TRUE(cat->GetTable("public", pname).ok());
        EXPECT_TRUE(cat->GetTable("public", cname).ok());
      }
      ExpectDerivedIndexesMatchRebuild(*cat->store()->CommittedSnapshot());
    }

    // 5. Upfront `CheckTableWriteCompatible` in `CreateExtendedStatInTxn` and
    //    `DropExtendedStatInTxn` rejects stale RR snapshots immediately (`40001`).
    {
      CreateTableRequest st_tbl_req;
      st_tbl_req.table_name = "st_compat_t";
      st_tbl_req.columns = {{0, "id", {TypeId::INT4}, false},
                            {1, "x", {TypeId::INT4}, true},
                            {2, "y", {TypeId::INT4}, true}};
      st_tbl_req.pk_column_names = {"id"};
      auto tbl =
          test_helpers::TestCreateTable(cat.get(), &mgr, st_tbl_req).value();
      {
        auto t = mgr.Begin();
        CreateExtendedStatRequest init_st;
        init_st.stat_name = "st_compat_existing";
        init_st.table_id = tbl->table_id;
        init_st.col_ids = {tbl->columns[1].col_id, tbl->columns[2].col_id};
        ASSERT_TRUE(cat->CreateExtendedStatInTxn(init_st, t.get()).ok());
        ASSERT_TRUE(mgr.Commit(t.get(), cat.get()).ok());
      }

      auto rr_stale = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      CreateIndexRequest ireq{.schema_name = "public",
                              .index_name = "idx_st_compat_x",
                              .table_name = "st_compat_t",
                              .is_unique = false,
                              .if_not_exists = false,
                              .key_columns = {{1, false}}};
      ASSERT_TRUE(test_helpers::TestCreateIndex(cat.get(), &mgr, ireq).ok());

      CreateExtendedStatRequest new_st;
      new_st.stat_name = "st_compat_new";
      new_st.table_id = tbl->table_id;
      new_st.col_ids = {tbl->columns[1].col_id, tbl->columns[2].col_id};
      auto c_res = cat->CreateExtendedStatInTxn(new_st, rr_stale.get());
      EXPECT_FALSE(c_res.ok());
      EXPECT_EQ(c_res.status().sql_state(), SqlState::SERIALIZATION_FAILURE);

      Status d_res = cat->DropExtendedStatInTxn("public", "st_compat_existing",
                                                false, rr_stale.get());
      EXPECT_FALSE(d_res.ok());
      EXPECT_EQ(d_res.sql_state(), SqlState::SERIALIZATION_FAILURE);
      mgr.Abort(rr_stale.get());
    }

    cat->SetOldestActiveReadTsCallback(nullptr);
  }
  std::filesystem::remove_all(tmp);
}

TEST(CatalogTest, HistoricalSnapshotIsolatesPostDdlTableStats) {
  auto tmp = FreshTestDir("rocksql_catalog_hist_stats_isolation_test");
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), false).value();
    TxnManager mgr(eng.get(), false);
    cat->SetOldestActiveReadTsCallback([&mgr](uint64_t exclude_txn_id) {
      return mgr.OldestActiveReadTsExcluding(exclude_txn_id);
    });

    auto create_simple = [&](const std::string& name) {
      CreateTableRequest req;
      req.table_name = name;
      req.columns = {{0, "id", {TypeId::INT4}, false},
                     {1, "v", {TypeId::INT4}, true}};
      req.pk_column_names = {"id"};
      return test_helpers::TestCreateTable(cat.get(), &mgr, req).value();
    };

    auto tbl_trunc = create_simple("hist_trunc");
    auto tbl_alter = create_simple("hist_alter");
    auto tbl_other = create_simple("hist_other");

    auto publish_rows = [&](uint32_t tid, uint64_t rows) {
      TableStats st;
      st.table_id = tid;
      st.row_count = rows;
      ASSERT_TRUE(cat->UpdateTableStats(st).ok());
    };
    publish_rows(tbl_trunc->table_id, 500);
    publish_rows(tbl_alter->table_id, 400);
    publish_rows(tbl_other->table_id, 300);

    // Open a historical `REPEATABLE READ` snapshot before any DDL.
    auto rr_txn = mgr.Begin(IsolationLevel::REPEATABLE_READ);
    ASSERT_NE(cat->GetTableStats(tbl_trunc->table_id, rr_txn.get()), nullptr);
    ASSERT_NE(cat->GetLiveTableStats(tbl_trunc->table_id, rr_txn.get()).base,
              nullptr);

    // 1. Commit `TRUNCATE` on `hist_trunc` and publish new post-`TRUNCATE`
    //    stats (`row_count = 1`).
    {
      auto ddl_txn = mgr.Begin(IsolationLevel::READ_COMMITTED);
      ASSERT_TRUE(
          cat->TruncateTableInTxn(tbl_trunc->table_id, ddl_txn.get()).ok());
      ASSERT_TRUE(mgr.Commit(ddl_txn.get(), cat.get()).ok());
    }
    publish_rows(tbl_trunc->table_id, 1);

    // Latest snapshot observes `row_count == 1`, while pre-DDL `rr_txn` sees
    // null/empty stats (never leaking post-`TRUNCATE` row count).
    ASSERT_NE(cat->GetTableStats(tbl_trunc->table_id), nullptr);
    EXPECT_EQ(cat->GetTableStats(tbl_trunc->table_id)->row_count, 1u);
    EXPECT_EQ(cat->GetTableStats(tbl_trunc->table_id, rr_txn.get()), nullptr);
    EXPECT_EQ(cat->GetLiveTableStats(tbl_trunc->table_id, rr_txn.get()).base,
              nullptr);

    // Unaffected table `hist_other` still serves stats to `rr_txn`.
    ASSERT_NE(cat->GetTableStats(tbl_other->table_id, rr_txn.get()), nullptr);
    EXPECT_EQ(cat->GetTableStats(tbl_other->table_id, rr_txn.get())->row_count,
              300u);
    ASSERT_NE(cat->GetLiveTableStats(tbl_other->table_id, rr_txn.get()).base,
              nullptr);

    // 2. Commit schema-changing `ALTER COLUMN TYPE` (INT4 -> TEXT) on
    //    `hist_alter` and publish fresh post-`ALTER` stats.
    {
      auto ddl_txn = mgr.Begin(IsolationLevel::READ_COMMITTED);
      auto cur =
          cat->GetTableById(tbl_alter->table_id, {ddl_txn.get()}).value();
      auto altered = std::make_shared<TableCatalogEntry>(*cur);
      altered->columns[1].type = LogicalType{TypeId::TEXT};
      altered->schema_version += 1;
      TableOverlayMutationFlags flags;
      flags.clear_stats = true;
      flags.row_layout_rewritten = true;
      ASSERT_TRUE(
          cat->StageTableMutationInTxn(ddl_txn.get(), altered, flags).ok());
      ASSERT_TRUE(mgr.Commit(ddl_txn.get(), cat.get()).ok());
    }
    publish_rows(tbl_alter->table_id, 400);

    ASSERT_NE(cat->GetTableStats(tbl_alter->table_id), nullptr);
    EXPECT_EQ(cat->GetTableStats(tbl_alter->table_id, rr_txn.get()), nullptr);
    EXPECT_EQ(cat->GetLiveTableStats(tbl_alter->table_id, rr_txn.get()).base,
              nullptr);

    // 3. A fresh post-DDL `REPEATABLE READ` transaction sees the updated stats.
    auto fresh_rr = mgr.Begin(IsolationLevel::REPEATABLE_READ);
    ASSERT_NE(cat->GetTableStats(tbl_trunc->table_id, fresh_rr.get()), nullptr);
    EXPECT_EQ(
        cat->GetTableStats(tbl_trunc->table_id, fresh_rr.get())->row_count, 1u);
    ASSERT_NE(cat->GetTableStats(tbl_alter->table_id, fresh_rr.get()), nullptr);
    EXPECT_EQ(
        cat->GetTableStats(tbl_alter->table_id, fresh_rr.get())->row_count,
        400u);

    mgr.Abort(fresh_rr.get());
    mgr.Abort(rr_txn.get());
    cat->SetOldestActiveReadTsCallback(nullptr);
  }
  std::filesystem::remove_all(tmp);
}

TEST(CatalogTest, AllocateSidecarArtifactIdPersistsAcrossRestart) {
  const auto tmp = FreshTestDir("catalog_alloc_sidecar_id");
  uint64_t r1 = 0;
  uint64_t r2 = 0;

  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get()).value();

    auto res1 = cat->AllocateSidecarArtifactId();
    ASSERT_TRUE(res1.ok()) << res1.status().message();
    r1 = res1.value();
    EXPECT_GE(r1, 1u);

    auto res2 = cat->AllocateSidecarArtifactId();
    ASSERT_TRUE(res2.ok()) << res2.status().message();
    r2 = res2.value();
    EXPECT_EQ(r2, r1 + 1);

    auto persisted = eng->GetSys(Catalog::kNextSidecarArtifactIdKey);
    ASSERT_TRUE(persisted.ok());
    ASSERT_TRUE(persisted.value().has_value());
    EXPECT_EQ(*persisted.value(), std::to_string(r2 + 1));
    EXPECT_STREQ(Catalog::kNextSidecarArtifactIdKey,
                 "seq:next_sidecar_artifact_id");
  }

  // Reopen fresh from disk: the next allocated ID must remain strictly greater
  // than all previously allocated IDs even though no table committed them.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get()).value();

    auto res3 = cat->AllocateSidecarArtifactId();
    ASSERT_TRUE(res3.ok()) << res3.status().message();
    EXPECT_GT(res3.value(), r2);
  }

  std::filesystem::remove_all(tmp);
}

TEST(CatalogTest, TableEpochPairReplicaOnlyIsolationAndMixedAlter) {
  const auto tmp = FreshTestDir("catalog_table_epoch_pair");
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get());
    auto cat = Catalog::Load(eng.get()).value();
    cat->SetOldestActiveReadTsCallback([&](uint64_t exclude_id) {
      return mgr.OldestActiveReadTsExcluding(exclude_id);
    });

    std::shared_ptr<const TableCatalogEntry> tbl;
    {
      auto create_txn = mgr.Begin(IsolationLevel::READ_COMMITTED);
      auto res = cat->CreateTableInTxn(
          CreateTableRequest{
              "public",
              "t_rep",
              {
                  ColumnDef{0, "id", LogicalType{TypeId::INT4}, false},
                  ColumnDef{1, "v", LogicalType{TypeId::INT4}, true},
              },
              {"id"},
          },
          create_txn.get());
      ASSERT_TRUE(res.ok()) << res.status().message();
      tbl = std::move(res).value();
      ASSERT_TRUE(mgr.Commit(create_txn.get(), cat.get()).ok());
    }
    ASSERT_NE(tbl, nullptr);
    const uint32_t tid = tbl->table_id;

    // Publish initial stats so we can verify `replica_only` keeps them visible
    // to pre-existing `REPEATABLE READ` snapshots.
    TableStats stats;
    stats.table_id = tid;
    stats.row_count = 500;
    stats.column_stats = {
        ColumnStats{.col_id = 0,
                    .null_frac = 0.0,
                    .ndv = 500,
                    .min_val = Value::MakeInt4(1),
                    .max_val = Value::MakeInt4(500)},
        ColumnStats{.col_id = 1,
                    .null_frac = 0.0,
                    .ndv = 500,
                    .min_val = Value::MakeInt4(1),
                    .max_val = Value::MakeInt4(500)},
    };
    ASSERT_TRUE(cat->UpdateTableStats(stats).ok());

    EXPECT_EQ(cat->GetTableSchemaEpoch(tid), 1u);
    EXPECT_EQ(cat->GetTableReplicaEpoch(tid), 1u);

    // Start a concurrent `REPEATABLE READ` OLTP writer before enabling the
    // columnar replica.
    auto rr_writer = mgr.Begin(IsolationLevel::REPEATABLE_READ);
    ASSERT_NE(rr_writer, nullptr);

    // 1. Pure `replica_only` mutation: bumps ONLY `replica_epoch` (`1 -> 2`)
    //    and leaves `schema_epoch` unchanged (`1`).
    const uint64_t rid1 = cat->AllocateSidecarArtifactId().value();
    {
      auto ddl_txn = mgr.Begin(IsolationLevel::READ_COMMITTED);
      auto cur = cat->GetTableById(tid, {ddl_txn.get()}).value();
      auto updated = std::make_shared<TableCatalogEntry>(*cur);
      updated->columnar_mode = ColumnarStorageMode::REPLICA;
      updated->columnar_options = ColumnarStorageOptions{
          .row_group_target_rows = 65536,
          .compression = ColumnarCompression::ZSTD,
      };
      updated->columnar_replica = ColumnarReplicaRuntime{
          .replica_id = rid1,
          .state = ColumnarReplicaState::READY,
      };
      TableOverlayMutationFlags flags;
      flags.replica_only = true;
      ASSERT_TRUE(
          cat->StageTableMutationInTxn(ddl_txn.get(), updated, flags).ok());
      ASSERT_TRUE(mgr.Commit(ddl_txn.get(), cat.get()).ok());
    }

    EXPECT_EQ(cat->GetTableSchemaEpoch(tid), 1u);
    EXPECT_EQ(cat->GetTableReplicaEpoch(tid), 2u);
    EXPECT_EQ(cat->GetTableSchemaEpoch(tid, rr_writer.get()), 1u);
    EXPECT_EQ(cat->GetTableReplicaEpoch(tid, rr_writer.get()), 1u);

    // Concurrent `REPEATABLE READ` writer remains write-compatible (no `40001`)
    // and continues observing table statistics!
    EXPECT_TRUE(cat->CheckTableWriteCompatible(tid, *rr_writer).ok());
    ASSERT_NE(cat->GetTableStats(tid, rr_writer.get()), nullptr);
    EXPECT_EQ(cat->GetTableStats(tid, rr_writer.get())->row_count, 500u);

    // 2. Multi-action transaction combining schema DDL + `replica_only` update
    //    MUST bump BOTH `schema_epoch` (`1 -> 2`) and `replica_epoch` (`2 -> 3`).
    const uint64_t rid2 = cat->AllocateSidecarArtifactId().value();
    {
      auto ddl_txn = mgr.Begin(IsolationLevel::READ_COMMITTED);
      auto cur = cat->GetTableById(tid, {ddl_txn.get()}).value();
      auto added_col = std::make_shared<TableCatalogEntry>(*cur);
      added_col->columns.push_back(
          ColumnDef{2, "extra", LogicalType{TypeId::INT4}, true});
      added_col->next_col_id = 3;
      TableOverlayMutationFlags schema_flags;
      ASSERT_TRUE(
          cat->StageTableMutationInTxn(ddl_txn.get(), added_col, schema_flags)
              .ok());

      auto cur2 = cat->GetTableById(tid, {ddl_txn.get()}).value();
      auto rep_upd = std::make_shared<TableCatalogEntry>(*cur2);
      rep_upd->columnar_mode = ColumnarStorageMode::REPLICA;
      rep_upd->columnar_options = ColumnarStorageOptions{
          .row_group_target_rows = 32768,
          .compression = ColumnarCompression::LZ4,
      };
      rep_upd->columnar_replica = ColumnarReplicaRuntime{
          .replica_id = rid2,
          .state = ColumnarReplicaState::READY,
      };
      TableOverlayMutationFlags rep_flags;
      rep_flags.replica_only = true;
      ASSERT_TRUE(
          cat->StageTableMutationInTxn(ddl_txn.get(), rep_upd, rep_flags).ok());
      ASSERT_TRUE(mgr.Commit(ddl_txn.get(), cat.get()).ok());
    }

    EXPECT_EQ(cat->GetTableSchemaEpoch(tid), 2u);
    EXPECT_EQ(cat->GetTableReplicaEpoch(tid), 3u);

    // Now the pre-schema-DDL `REPEATABLE READ` writer fails compatibility with
    // `40001 SERIALIZATION_FAILURE` and hides post-schema stats.
    Status compat = cat->CheckTableWriteCompatible(tid, *rr_writer);
    EXPECT_FALSE(compat.ok());
    EXPECT_EQ(compat.sql_state(), SqlState::SERIALIZATION_FAILURE);
    EXPECT_EQ(cat->GetTableStats(tid, rr_writer.get()), nullptr);

    mgr.Abort(rr_writer.get());

    // 3. Combining a `replica_only` `StageTableMutationInTxn` with a direct
    //    table-mutating DDL (`CreateIndexInTxn`) in the same transaction MUST
    //    still bump `schema_epoch` (`2 -> 3`) and `replica_epoch` (`3 -> 4`),
    //    and reject concurrent `REPEATABLE READ` writers with `40001`.
    auto rr_writer2 = mgr.Begin(IsolationLevel::REPEATABLE_READ);
    ASSERT_NE(rr_writer2, nullptr);

    const uint64_t rid3 = cat->AllocateSidecarArtifactId().value();
    {
      auto ddl_txn = mgr.Begin(IsolationLevel::READ_COMMITTED);
      auto cur = cat->GetTableById(tid, {ddl_txn.get()}).value();
      auto rep_upd = std::make_shared<TableCatalogEntry>(*cur);
      rep_upd->columnar_mode = ColumnarStorageMode::REPLICA;
      rep_upd->columnar_options = ColumnarStorageOptions{
          .row_group_target_rows = 16384,
          .compression = ColumnarCompression::NONE,
      };
      rep_upd->columnar_replica = ColumnarReplicaRuntime{
          .replica_id = rid3,
          .state = ColumnarReplicaState::READY,
      };
      TableOverlayMutationFlags rep_flags;
      rep_flags.replica_only = true;
      ASSERT_TRUE(
          cat->StageTableMutationInTxn(ddl_txn.get(), rep_upd, rep_flags).ok());

      CreateIndexRequest idx_req;
      idx_req.schema_name = "public";
      idx_req.index_name = "idx_t_rep_v";
      idx_req.table_name = "t_rep";
      idx_req.is_unique = false;
      idx_req.key_columns = {IndexColumnDef{1, false}};
      auto idx_res = cat->CreateIndexInTxn(idx_req, ddl_txn.get());
      ASSERT_TRUE(idx_res.ok()) << idx_res.status().message();
      ASSERT_TRUE(mgr.Commit(ddl_txn.get(), cat.get()).ok());
    }

    EXPECT_EQ(cat->GetTableSchemaEpoch(tid), 3u);
    EXPECT_EQ(cat->GetTableReplicaEpoch(tid), 4u);
    Status compat2 = cat->CheckTableWriteCompatible(tid, *rr_writer2);
    EXPECT_FALSE(compat2.ok());
    EXPECT_EQ(compat2.sql_state(), SqlState::SERIALIZATION_FAILURE);

    mgr.Abort(rr_writer2.get());
    cat->SetOldestActiveReadTsCallback(nullptr);
  }
  std::filesystem::remove_all(tmp);
}

TEST(CatalogTest, DeferredDropColumnarOnlyPersistenceAndPostCommitCallback) {
  const auto tmp = FreshTestDir("catalog_deferred_drop_columnar_only");
  uint64_t retired_rid = 0;
  uint64_t disable_commit_ts = 0;
  uint64_t dropped_drop_id = 0;

  // 1. Create a table with a READY columnar replica, then disable it via
  //    `StageTableMutationInTxn` (`replica_only = true`, empty KV ranges,
  //    non-empty `retired_sidecars`). Verify it persists to
  //    `cf_sys["gc_drop:<id>"]` without reclaiming before `disable_commit_ts`.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get());
    auto cat = Catalog::Load(eng.get()).value();

    std::shared_ptr<const TableCatalogEntry> tbl;
    {
      auto txn = mgr.Begin(IsolationLevel::READ_COMMITTED);
      auto res = cat->CreateTableInTxn(
          CreateTableRequest{
              "public",
              "t_col_drop",
              {ColumnDef{0, "id", LogicalType{TypeId::INT4}, false}},
              {"id"},
          },
          txn.get());
      ASSERT_TRUE(res.ok()) << res.status().message();
      tbl = std::move(res).value();
      ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());
    }

    retired_rid = cat->AllocateSidecarArtifactId().value();
    {
      auto txn = mgr.Begin(IsolationLevel::READ_COMMITTED);
      auto cur = cat->GetTableById(tbl->table_id, {txn.get()}).value();
      auto upd = std::make_shared<TableCatalogEntry>(*cur);
      upd->columnar_mode = ColumnarStorageMode::REPLICA;
      upd->columnar_options = ColumnarStorageOptions{};
      upd->columnar_replica = ColumnarReplicaRuntime{
          .replica_id = retired_rid,
          .state = ColumnarReplicaState::READY,
      };
      TableOverlayMutationFlags flags;
      flags.replica_only = true;
      ASSERT_TRUE(cat->StageTableMutationInTxn(txn.get(), upd, flags).ok());
      ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());
    }

    // Disable columnar replica -> columnar-only deferred drop (0 KV ranges).
    {
      auto txn = mgr.Begin(IsolationLevel::READ_COMMITTED);
      auto cur = cat->GetTableById(tbl->table_id, {txn.get()}).value();
      auto upd = std::make_shared<TableCatalogEntry>(*cur);
      upd->columnar_mode = ColumnarStorageMode::NONE;
      upd->columnar_options.reset();
      upd->columnar_replica.reset();
      TableOverlayMutationFlags flags;
      flags.replica_only = true;
      flags.retired_sidecars = {
          RetiredSidecarArtifact{SidecarKind::COLUMNAR_REPLICA, retired_rid}};
      ASSERT_TRUE(cat->StageTableMutationInTxn(txn.get(), upd, flags).ok());
      ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());
      disable_commit_ts = mgr.CurrentTimestamp();
    }

    EXPECT_EQ(cat->PendingDeferredDropCount(), 1u);
    EXPECT_FALSE(cat->HasReclaimableDeferredDrops(disable_commit_ts - 1));
    EXPECT_TRUE(cat->HasReclaimableDeferredDrops(disable_commit_ts));

    // Confirm persisted `gc_drop:*` record exists in `cf_sys` and capture its
    // `drop_id` for crash-order verification after restart.
    auto sys_it = eng->NewSysPrefixIterator(Catalog::kGcDropKeyPrefix);
    sys_it->Seek(Catalog::kGcDropKeyPrefix);
    ASSERT_TRUE(sys_it->Valid());
    auto decoded =
        catalog_detail::DeserializeDeferredDropProto(sys_it->Value());
    ASSERT_TRUE(decoded.ok()) << decoded.status().message();
    EXPECT_TRUE(decoded.value().data_delete_ranges.empty());
    EXPECT_EQ(decoded.value().retired_sidecars,
              (std::vector<RetiredSidecarArtifact>{RetiredSidecarArtifact{
                  SidecarKind::COLUMNAR_REPLICA, retired_rid}}));
    dropped_drop_id = decoded.value().drop_id;
  }

  // 2. Reopen across simulated restart:
  //    - Pending columnar-only drop survives restart.
  //    - `AllocateSidecarArtifactId()` stays strictly above `retired_rid`.
  //    - `ReclaimDeferredDrops` deletes `cf_sys["gc_drop:<id>"]` BEFORE
  //      invoking `columnar_drop_cb_`, and does NOT bump `ddl_delete_gen()`.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get()).value();

    EXPECT_EQ(cat->PendingDeferredDropCount(), 1u);
    EXPECT_EQ(eng->ddl_delete_gen(), 0u);

    const uint64_t next_rid = cat->AllocateSidecarArtifactId().value();
    EXPECT_GT(next_rid, retired_rid);

    std::vector<RetiredSidecarArtifact> callback_artifacts;
    bool sys_deleted_before_cb = false;
    cat->SetSidecarDropCallback([&](SidecarKind kind, uint64_t aid) {
      callback_artifacts.push_back(RetiredSidecarArtifact{kind, aid});
      auto check = eng->GetSys(Catalog::GcDropMetaKey(dropped_drop_id));
      ASSERT_TRUE(check.ok());
      sys_deleted_before_cb = !check.value().has_value();
    });

    // Watermark below `disable_commit_ts`: must not reclaim yet.
    auto early = cat->ReclaimDeferredDrops(disable_commit_ts - 1);
    ASSERT_TRUE(early.ok());
    EXPECT_EQ(early.value().reclaimed_entries, 0u);
    EXPECT_TRUE(callback_artifacts.empty());
    EXPECT_EQ(cat->PendingDeferredDropCount(), 1u);

    // Watermark at `disable_commit_ts`: reclaims atomically, invokes callback
    // strictly after `cf_sys` deletion, and leaves `ddl_delete_gen()` at 0.
    auto reclaimed = cat->ReclaimDeferredDrops(disable_commit_ts);
    ASSERT_TRUE(reclaimed.ok()) << reclaimed.status().message();
    EXPECT_EQ(reclaimed.value().reclaimed_entries, 1u);
    EXPECT_TRUE(reclaimed.value().ranges.empty());
    const std::vector<RetiredSidecarArtifact> expected_retired{
        RetiredSidecarArtifact{SidecarKind::COLUMNAR_REPLICA, retired_rid}};
    EXPECT_EQ(reclaimed.value().retired_sidecars, expected_retired);
    EXPECT_EQ(callback_artifacts, expected_retired);
    EXPECT_TRUE(sys_deleted_before_cb);
    EXPECT_EQ(eng->ddl_delete_gen(), 0u);
    EXPECT_EQ(cat->PendingDeferredDropCount(), 0u);
  }

  std::filesystem::remove_all(tmp);
}

TEST(CatalogTest, DeferredDropMultiKindSidecarProtoRoundTripAndReclaim) {
  // Verify Protobuf round-trip across all five `SidecarKind` values and
  // unified `SetSidecarDropCallback` dispatch.
  DeferredDropEntry entry;
  entry.drop_id = 7;
  entry.drop_ts = 100;
  entry.retired_sidecars = {
      RetiredSidecarArtifact{SidecarKind::COLUMNAR_REPLICA, 11},
      RetiredSidecarArtifact{SidecarKind::VECTOR_INDEX, 22},
      RetiredSidecarArtifact{SidecarKind::TEXT_INDEX, 33},
      RetiredSidecarArtifact{SidecarKind::GRAPH_INDEX, 44},
      RetiredSidecarArtifact{SidecarKind::SPATIAL_INDEX, 55},
  };

  auto raw = catalog_detail::SerializeDeferredDropProto(entry);
  ASSERT_TRUE(raw.ok()) << raw.status().message();
  auto decoded =
      catalog_detail::DeserializeDeferredDropProto(raw.value(), entry.drop_id);
  ASSERT_TRUE(decoded.ok()) << decoded.status().message();
  EXPECT_EQ(decoded.value().drop_id, 7u);
  EXPECT_EQ(decoded.value().drop_ts, 100u);
  EXPECT_EQ(decoded.value().retired_sidecars, entry.retired_sidecars);

  const auto tmp = FreshTestDir("catalog_deferred_drop_multikind");
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    DeferredDropQueue queue(eng.get());
    StorageWriteBatch batch = eng->NewWriteBatch();
    DeferredDropEntry staged;
    ASSERT_TRUE(queue
                    .StageDeferredDrop(/*drop_ts=*/50, /*ranges=*/{}, &batch,
                                       &staged, entry.retired_sidecars)
                    .ok());
    ASSERT_TRUE(eng->WriteBatch(&batch, /*sync_wal=*/false).ok());
    queue.OnCommitted(std::move(staged));

    EXPECT_EQ(queue.MaxRetiredArtifactId(), 55u);
    EXPECT_EQ(queue.MaxRetiredArtifactId(SidecarKind::COLUMNAR_REPLICA), 11u);
    EXPECT_EQ(queue.MaxRetiredArtifactId(SidecarKind::VECTOR_INDEX), 22u);
    EXPECT_EQ(queue.MaxRetiredArtifactId(SidecarKind::TEXT_INDEX), 33u);
    EXPECT_EQ(queue.MaxRetiredArtifactId(SidecarKind::GRAPH_INDEX), 44u);
    EXPECT_EQ(queue.MaxRetiredArtifactId(SidecarKind::SPATIAL_INDEX), 55u);

    std::vector<RetiredSidecarArtifact> dispatched;
    queue.SetSidecarDropCallback([&](SidecarKind kind, uint64_t aid) {
      dispatched.push_back(RetiredSidecarArtifact{kind, aid});
    });

    auto reclaimed = queue.Reclaim(50);
    ASSERT_TRUE(reclaimed.ok()) << reclaimed.status().message();
    EXPECT_EQ(reclaimed.value().reclaimed_entries, 1u);
    EXPECT_EQ(reclaimed.value().retired_sidecars, entry.retired_sidecars);
    EXPECT_EQ(dispatched, entry.retired_sidecars);
  }

  std::filesystem::remove_all(tmp);
}

TEST(CatalogTest, StripedSnapshotLockConcurrentReadersAndDdlWriters) {
  static_assert(alignof(CatalogStore::StripedSnapshotLock) == 128);
  static_assert(sizeof(CatalogStore::StripedSnapshotLock) ==
                CatalogStore::StripedSnapshotLock::kNumStripes * 128);

  const auto tmp = FreshTestDir("catalog_striped_snapshot_lock");
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), false);
    auto cat = Catalog::Load(eng.get(), false).value();
    cat->SetOldestActiveReadTsCallback([&](uint64_t exclude_id) {
      return mgr.OldestActiveReadTsExcluding(exclude_id);
    });

    CreateTableRequest seed_req;
    seed_req.table_name = "seed_tbl";
    seed_req.columns = {{0, "id", {TypeId::INT4}, false},
                        {1, "v", {TypeId::INT4}, true}};
    seed_req.pk_column_names = {"id"};
    auto seed_tbl = test_helpers::TestCreateTable(cat.get(), &mgr, seed_req);
    ASSERT_TRUE(seed_tbl.ok()) << seed_tbl.status().message();
    const uint32_t seed_tid = seed_tbl.value()->table_id;

    const uint64_t initial_ddl_epoch = cat->ddl_epoch(nullptr);
    const uint64_t initial_schema_epoch = cat->schema_ddl_epoch(nullptr);

    constexpr int kReaderThreads = 8;
    constexpr int kDdlCommits = 40;
    std::atomic<bool> writer_done{false};
    std::atomic<int> start_barrier{0};

    std::vector<std::thread> readers;
    readers.reserve(kReaderThreads);
    for (int t = 0; t < kReaderThreads; ++t) {
      readers.emplace_back([&, t]() {
        start_barrier.fetch_add(1, std::memory_order_acq_rel);
        while (start_barrier.load(std::memory_order_acquire) <
               kReaderThreads + 1) {
          std::this_thread::yield();
        }

        uint64_t prev_latest_ddl_epoch = initial_ddl_epoch;
        uint64_t prev_latest_schema_epoch = initial_schema_epoch;
        uint64_t iter = 0;

        // Run at least 64 iterations so every thread exercises >= 64 distinct
        // `txn_id` hints across all 64 stripes even if the writer finishes fast.
        while (!writer_done.load(std::memory_order_acquire) || iter < 64) {
          const IsolationLevel iso = (iter % 2 == 0)
                                         ? IsolationLevel::READ_COMMITTED
                                         : IsolationLevel::REPEATABLE_READ;
          auto txn = mgr.Begin(iso);
          ASSERT_NE(txn, nullptr);

          auto [vis, committed] =
              cat->store()->VisibleAndCommittedSnapshots(txn.get());
          ASSERT_NE(vis, nullptr);
          ASSERT_NE(committed, nullptr);
          EXPECT_GE(committed->ddl_epoch, vis->ddl_epoch);
          EXPECT_GE(committed->schema_ddl_epoch, vis->schema_ddl_epoch);
          EXPECT_TRUE(vis->tables_by_id.contains(seed_tid));
          EXPECT_TRUE(committed->tables_by_id.contains(seed_tid));

          auto latest_ryow = cat->store()->LatestSnapshotWithRyow(txn.get());
          ASSERT_NE(latest_ryow, nullptr);
          EXPECT_TRUE(latest_ryow->tables_by_id.contains(seed_tid));
          EXPECT_GE(latest_ryow->ddl_epoch, prev_latest_ddl_epoch);
          EXPECT_GE(latest_ryow->schema_ddl_epoch, prev_latest_schema_epoch);
          prev_latest_ddl_epoch = latest_ryow->ddl_epoch;
          prev_latest_schema_epoch = latest_ryow->schema_ddl_epoch;

          const uint64_t txn_ddl_ep = cat->store()->ddl_epoch(txn.get());
          const uint64_t txn_schema_ep =
              cat->store()->schema_ddl_epoch(txn.get());
          const uint64_t null_ddl_ep = cat->store()->ddl_epoch(nullptr);
          const uint64_t null_schema_ep =
              cat->store()->schema_ddl_epoch(nullptr);
          EXPECT_GE(null_ddl_ep, prev_latest_ddl_epoch);
          EXPECT_GE(null_schema_ep, prev_latest_schema_epoch);
          EXPECT_GE(null_ddl_ep, txn_ddl_ep);
          EXPECT_GE(null_schema_ep, txn_schema_ep);
          EXPECT_EQ(cat->store()->GetTableSchemaEpoch(seed_tid, txn.get()), 1u);
          EXPECT_EQ(cat->store()->GetTableReplicaEpoch(seed_tid, txn.get()),
                    1u);

          auto committed_only = cat->store()->CommittedSnapshot();
          ASSERT_NE(committed_only, nullptr);
          EXPECT_GE(committed_only->ddl_epoch, prev_latest_ddl_epoch);

          // Periodically exercise uncommitted RYOW overlay (`ryow_cache_mu_`)
          // alongside concurrent `StripedSnapshotLock` readers/writers.
          if ((iter % 16) == 0) {
            CreateTableRequest ryow_req;
            ryow_req.table_name =
                "ryow_tmp_" + std::to_string(t) + "_" + std::to_string(iter);
            ryow_req.columns = {{0, "id", {TypeId::INT4}, false}};
            ryow_req.pk_column_names = {"id"};
            auto ryow_tbl = cat->CreateTableInTxn(ryow_req, txn.get());
            ASSERT_TRUE(ryow_tbl.ok()) << ryow_tbl.status().message();
            auto ryow_snap = cat->store()->LatestSnapshotWithRyow(txn.get());
            ASSERT_NE(ryow_snap, nullptr);
            EXPECT_TRUE(
                ryow_snap->tables_by_id.contains(ryow_tbl.value()->table_id));
            EXPECT_FALSE(
                cat->store()->CommittedSnapshot()->tables_by_id.contains(
                    ryow_tbl.value()->table_id));
          }

          mgr.Abort(txn.get());
          ++iter;
        }
      });
    }

    std::thread writer([&]() {
      start_barrier.fetch_add(1, std::memory_order_acq_rel);
      while (start_barrier.load(std::memory_order_acquire) <
             kReaderThreads + 1) {
        std::this_thread::yield();
      }

      for (int i = 0; i < kDdlCommits; ++i) {
        auto wtxn = mgr.Begin(IsolationLevel::READ_COMMITTED);
        ASSERT_NE(wtxn, nullptr);
        if (i % 2 == 0) {
          auto sres = cat->CreateSchemaInTxn("conc_schema_" + std::to_string(i),
                                             false, wtxn.get());
          ASSERT_TRUE(sres.ok()) << sres.status().message();
        } else {
          CreateTableRequest treq;
          treq.table_name = "conc_tbl_" + std::to_string(i);
          treq.columns = {{0, "id", {TypeId::INT4}, false}};
          treq.pk_column_names = {"id"};
          auto tres = cat->CreateTableInTxn(treq, wtxn.get());
          ASSERT_TRUE(tres.ok()) << tres.status().message();
        }
        ASSERT_TRUE(mgr.Commit(wtxn.get(), cat.get()).ok());

        if (i % 5 == 0) {
          cat->PruneSnapshotHistory(mgr.OldestActiveReadTsExcluding(0));
        }
      }
      writer_done.store(true, std::memory_order_release);
    });

    writer.join();
    for (auto& r : readers) {
      r.join();
    }

    EXPECT_EQ(cat->ddl_epoch(nullptr), initial_ddl_epoch + kDdlCommits);
    EXPECT_EQ(cat->schema_ddl_epoch(nullptr),
              initial_schema_epoch + (kDdlCommits / 2));

    auto final_snap = cat->store()->LatestSnapshotWithRyow(nullptr);
    ASSERT_NE(final_snap, nullptr);
    EXPECT_EQ(final_snap->ddl_epoch, initial_ddl_epoch + kDdlCommits);
    EXPECT_EQ(final_snap->schema_ddl_epoch,
              initial_schema_epoch + (kDdlCommits / 2));
    for (int i = 0; i < kDdlCommits; ++i) {
      if (i % 2 == 0) {
        EXPECT_TRUE(final_snap->schema_id_by_name.contains("conc_schema_" +
                                                           std::to_string(i)));
      } else {
        EXPECT_TRUE(
            final_snap->table_id_by_name.contains(CatalogSchemaObjectView{
                "public", "conc_tbl_" + std::to_string(i)}));
      }
    }

    cat->PruneSnapshotHistory(mgr.CurrentTimestamp());
    EXPECT_EQ(cat->SnapshotHistorySize(), 1u);
    cat->SetOldestActiveReadTsCallback(nullptr);
  }
  std::filesystem::remove_all(tmp);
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
  auto tmp = FreshTestDir("rocksql_catalog_spatial_mat_diff_test");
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
  std::filesystem::remove_all(tmp);
}
