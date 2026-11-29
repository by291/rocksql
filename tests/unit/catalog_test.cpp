// Unit tests for RockSQL Persistent Catalog & Sequence Allocator:
//   - Table creation, JSON persistence in cf_meta, and reload across restarts
//   - Hidden _rowid synthesis when pk_column_names is empty
//   - Explicit composite PRIMARY KEY validation & implicit NOT NULL enforcement
//   - Input validation errors (empty columns, duplicates, unknown PK columns)
//   - Chunked _rowid high-water mark persistence across restarts (Review Focus #3)
//   - Atomic DropTable purging cf_data range + cf_meta catalog/sequence entries
//   - Concurrent table MDL locks + thread-safe AllocateRowId without deadlock

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include <rocksdb/write_batch.h>

#include "binder/binder.hpp"
#include "catalog/catalog.hpp"
#include "catalog/catalog_codec.hpp"
#include "optimizer/optimizer.hpp"
#include "parser/parser.hpp"
#include "planner/planner.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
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
    auto entry = cat->CreateTable(req);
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
    auto dup = cat->CreateTable(req);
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

    ASSERT_TRUE(cat->DropTable("public", "users", false).ok());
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

    CreateTableRequest req;
    req.schema_name = "analytics";
    req.table_name = "events";
    req.columns = {
        {0, "tenant_id", {TypeId::INT4}, true},
        {1, "event_id", {TypeId::INT8}, true},
        {2, "payload", {TypeId::TEXT}, true},
    };
    req.pk_column_names = {"event_id", "tenant_id"};

    auto res = cat->CreateTable(req);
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
    auto r = cat->CreateTable(req);
    EXPECT_FALSE(r.ok());
    EXPECT_EQ(r.status().sql_state(), SqlState::SYNTAX_ERROR);
  }

  // Empty column list is rejected.
  {
    CreateTableRequest req;
    req.table_name = "empty_cols";
    auto r = cat->CreateTable(req);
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
    auto r = cat->CreateTable(req);
    EXPECT_FALSE(r.ok());
    EXPECT_EQ(r.status().sql_state(), SqlState::SYNTAX_ERROR);
  }

  // Reserved _rowid column name when hidden _rowid is synthesized is rejected.
  {
    CreateTableRequest req;
    req.table_name = "reserved_rowid";
    req.columns = {{0, "_rowid", {TypeId::INT8}, false}};
    auto r = cat->CreateTable(req);
    EXPECT_FALSE(r.ok());
    EXPECT_EQ(r.status().sql_state(), SqlState::SYNTAX_ERROR);
  }

  // Invalid column type is rejected.
  {
    CreateTableRequest req;
    req.table_name = "bad_type";
    req.columns = {{0, "x", {TypeId::INVALID}, true}};
    auto r = cat->CreateTable(req);
    EXPECT_FALSE(r.ok());
    EXPECT_EQ(r.status().sql_state(), SqlState::SYNTAX_ERROR);
  }

  // Unknown PK column returns 42703 UNDEFINED_COLUMN.
  {
    CreateTableRequest req;
    req.table_name = "bad_pk";
    req.columns = {{0, "id", {TypeId::INT4}, false}};
    req.pk_column_names = {"missing_col"};
    auto r = cat->CreateTable(req);
    EXPECT_FALSE(r.ok());
    EXPECT_EQ(r.status().sql_state(), SqlState::UNDEFINED_COLUMN);
  }

  // Duplicate PK column name is rejected.
  {
    CreateTableRequest req;
    req.table_name = "dup_pk";
    req.columns = {{0, "id", {TypeId::INT4}, false}};
    req.pk_column_names = {"id", "id"};
    auto r = cat->CreateTable(req);
    EXPECT_FALSE(r.ok());
    EXPECT_EQ(r.status().sql_state(), SqlState::SYNTAX_ERROR);
  }

  // Create valid table with empty schema_name -> normalized to "public".
  CreateTableRequest valid;
  valid.schema_name = "";
  valid.table_name = "items";
  valid.columns = {{0, "id", {TypeId::INT4}, false}};
  valid.pk_column_names = {"id"};
  auto created = cat->CreateTable(valid);
  ASSERT_TRUE(created.ok()) << created.status().message();
  EXPECT_EQ(created.value()->schema_name, "public");
  EXPECT_TRUE(cat->GetTable("", "items").ok());
  EXPECT_TRUE(cat->GetTable("public", "items").ok());

  // CREATE TABLE IF NOT EXISTS returns existing entry cleanly without advancing ID.
  valid.if_not_exists = true;
  auto existing = cat->CreateTable(valid);
  ASSERT_TRUE(existing.ok());
  EXPECT_EQ(existing.value()->table_id, created.value()->table_id);

  // DROP TABLE on missing table respects if_exists.
  auto drop_missing = cat->DropTable("public", "nope", false);
  EXPECT_FALSE(drop_missing.ok());
  EXPECT_EQ(drop_missing.sql_state(), SqlState::UNDEFINED_TABLE);
  EXPECT_TRUE(cat->DropTable("public", "nope", true).ok());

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
    tid = cat->CreateTable(req).value()->table_id;

    // Cross the first chunk boundary (64 -> 65 triggers second chunk [65..128]).
    for (int i = 1; i <= 65; ++i) {
      auto id = cat->AllocateRowId(tid);
      ASSERT_TRUE(id.ok());
      EXPECT_EQ(id.value(), i);
      last_id = id.value();
    }
  }

  // Reload: must resume strictly past persisted high-water mark (128 -> 129).
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), true).value();

    auto next_id = cat->AllocateRowId(tid);
    ASSERT_TRUE(next_id.ok());
    EXPECT_GT(next_id.value(), last_id);
    EXPECT_EQ(next_id.value(), 129);
    EXPECT_EQ(cat->AllocateRowId(tid).value(), 130);
  }

  std::filesystem::remove_all(tmp);
}

TEST(CatalogTest, DropTableAtomicallyPurgesDataRangeAndMetaKeys) {
  auto tmp = FreshTestDir("rocksql_catalog_drop_test");
  uint32_t t1_id = 0;
  uint32_t t2_id = 0;

  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), false).value();

    CreateTableRequest r1;
    r1.table_name = "t1";
    r1.columns = {{0, "v", {TypeId::INT4}, true}};
    t1_id = cat->CreateTable(r1).value()->table_id;

    CreateTableRequest r2;
    r2.table_name = "t2";
    r2.columns = {{0, "v", {TypeId::INT4}, true}};
    t2_id = cat->CreateTable(r2).value()->table_id;

    int64_t t1_rid1 = cat->AllocateRowId(t1_id).value();
    int64_t t1_rid2 = cat->AllocateRowId(t1_id).value();
    int64_t t2_rid1 = cat->AllocateRowId(t2_id).value();

    // Populate cf_data rows for both tables.
    rocksdb::WriteBatch batch;
    const std::string row_val =
        RowCodec::EncodeLiveRow(1, std::vector<Value>{Value::MakeInt4(42)});
    batch.Put(eng->cf_data(),
              KeyCodec::EncodeMvccKey(
                  KeyCodec::EncodeTableLogicalKey(
                      t1_id, std::vector<Value>{Value::MakeInt8(t1_rid1)}),
                  1),
              row_val);
    batch.Put(eng->cf_data(),
              KeyCodec::EncodeMvccKey(
                  KeyCodec::EncodeTableLogicalKey(
                      t1_id, std::vector<Value>{Value::MakeInt8(t1_rid2)}),
                  2),
              row_val);
    batch.Put(eng->cf_data(),
              KeyCodec::EncodeMvccKey(
                  KeyCodec::EncodeTableLogicalKey(
                      t2_id, std::vector<Value>{Value::MakeInt8(t2_rid1)}),
                  3),
              row_val);
    ASSERT_TRUE(eng->WriteBatch(&batch, false).ok());

    ASSERT_TRUE(cat->DropTable("public", "t1", false).ok());
    EXPECT_EQ(cat->PendingDeferredDropCount(), 1u);

    // t1 cf_meta keys must be deleted; t2 cf_meta keys must remain; and a
    // persistent gc_drop record must sit in cf_meta before reclamation.
    EXPECT_FALSE(eng->GetMeta("table:" + std::to_string(t1_id)).value().has_value());
    EXPECT_FALSE(
        eng->GetMeta("seq:rowid:" + std::to_string(t1_id)).value().has_value());
    EXPECT_TRUE(eng->GetMeta("table:" + std::to_string(t2_id)).value().has_value());
    EXPECT_TRUE(
        eng->GetMeta("seq:rowid:" + std::to_string(t2_id)).value().has_value());
    EXPECT_TRUE(eng->GetMeta("gc_drop:00000000000000000001").value().has_value());

    // t1 cf_data key range must be purged once ReclaimDeferredDrops(0) +
    // CompactData() runs; t2 cf_data key range must remain intact.
    auto check_prefix_count = [&](uint32_t tid) {
      const std::string prefix = KeyCodec::EncodeTablePrefix(tid);
      const std::string upper = KeyCodec::PrefixUpperBound(prefix);
      rocksdb::ReadOptions ro;
      rocksdb::Slice upper_slice(upper);
      ro.iterate_upper_bound = &upper_slice;
      auto it = eng->NewDataIterator(ro);
      int count = 0;
      for (it->Seek(prefix); it->Valid(); it->Next()) {
        ++count;
      }
      EXPECT_TRUE(it->status().ok());
      return count;
    };

    EXPECT_EQ(check_prefix_count(t1_id), 2);
    auto reclaimed = cat->ReclaimDeferredDrops(0);
    ASSERT_TRUE(reclaimed.ok()) << reclaimed.status().message();
    EXPECT_EQ(reclaimed.value(), 1u);
    EXPECT_EQ(cat->PendingDeferredDropCount(), 0u);
    EXPECT_FALSE(eng->GetMeta("gc_drop:00000000000000000001").value().has_value());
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
    uint32_t t3_id = cat->CreateTable(r3).value()->table_id;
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
    tid = cat->CreateTable(req).value()->table_id;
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

  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    rocksdb::WriteBatch batch;
    batch.Put(eng->cf_meta(), "table:1", "{not valid json!!!");
    ASSERT_TRUE(eng->WriteBatch(&batch, false).ok());

    auto cat = Catalog::Load(eng.get(), false);
    EXPECT_FALSE(cat.ok());
    EXPECT_EQ(cat.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  // Valid JSON syntax but wrong schema/field types must also return INTERNAL_ERROR.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    rocksdb::WriteBatch batch;
    batch.Put(eng->cf_meta(), "table:1",
              R"({"table_id":"bad_type","schema_name":123})");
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
  rocksdb::ReadOptions ro;
  rocksdb::Slice upper_slice(upper);
  if (!upper.empty()) {
    ro.iterate_upper_bound = &upper_slice;
  }
  auto it = eng->NewDataIterator(ro);
  int count = 0;
  for (it->Seek(rocksdb::Slice(prefix.data(), prefix.size())); it->Valid();
       it->Next()) {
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
    auto tbl = cat->CreateTableInTxn(req, txn->txn_id(), txn->savepoint_depth());
    ASSERT_TRUE(tbl.ok()) << tbl.status().message();
    aborted_tid = tbl.value()->table_id;

    EXPECT_TRUE(cat->HasActiveTxnOverlay(txn->txn_id()));
    {
      ScopedCatalogTxnView view(txn->txn_id());
      EXPECT_TRUE(cat->GetTable("public", "ephemeral").ok());
      EXPECT_TRUE(cat->GetTableById(aborted_tid).ok());
      ASSERT_EQ(cat->ListTables().size(), 1u);
      EXPECT_FALSE(cat->GetTableStats(aborted_tid).has_value());
    }

    // Zero cf_meta persistence before COMMIT.
    EXPECT_FALSE(
        eng->GetMeta("table:" + std::to_string(aborted_tid)).value().has_value());
    EXPECT_FALSE(eng->GetMeta(Catalog::kNextTableIdKey).value().has_value());

    // Duplicate table error (42P07) and IF NOT EXISTS inside overlay.
    EXPECT_EQ(cat->CreateTableInTxn(req, txn->txn_id(), 0).status().sql_state(),
              SqlState::DUPLICATE_TABLE);
    req.if_not_exists = true;
    EXPECT_EQ(cat->CreateTableInTxn(req, txn->txn_id(), 0).value()->table_id,
              aborted_tid);

    cat->AbortTxnOverlay(txn->txn_id());
    mgr.Abort(txn.get());
    EXPECT_FALSE(cat->HasActiveTxnOverlay(txn->txn_id()));
    EXPECT_FALSE(cat->GetTable("public", "ephemeral").ok());
    EXPECT_TRUE(cat->ListTables().empty());

    // Next transactional table must receive a strictly larger in-process ID.
    auto txn2 = mgr.Begin();
    req.if_not_exists = false;
    req.table_name = "accounts";
    auto tbl2 = cat->CreateTableInTxn(req, txn2->txn_id(), 0);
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
    auto idx = cat->CreateIndexInTxn(ireq, txn2.get(), 0);
    ASSERT_TRUE(idx.ok()) << idx.status().message();
    committed_iid = idx.value().index_id;

    // Duplicate index (42710) and IF NOT EXISTS inside overlay.
    EXPECT_EQ(cat->CreateIndexInTxn(ireq, txn2.get(), 0).status().sql_state(),
              SqlState::DUPLICATE_OBJECT);
    ireq.if_not_exists = true;
    EXPECT_EQ(cat->CreateIndexInTxn(ireq, txn2.get(), 0).value().index_id,
              committed_iid);

    // Overlay exposes the index immediately before COMMIT while cf_meta stays
    // untouched.
    {
      ScopedCatalogTxnView view(txn2->txn_id());
      EXPECT_EQ(cat->GetIndex("public", "idx_accounts_val").value().index_id,
                committed_iid);
      EXPECT_EQ(cat->GetTable("public", "accounts").value()->indexes.size(),
                1u);
    }
    EXPECT_FALSE(eng->GetMeta("table:" + std::to_string(committed_tid))
                     .value()
                     .has_value());

    // Commit atomically via TxnManager::Commit(txn, cat).
    ASSERT_TRUE(mgr.Commit(txn2.get(), cat.get()).ok());
    EXPECT_FALSE(cat->HasActiveTxnOverlay(txn2->txn_id()));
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
    EXPECT_EQ(CountDataKeysInPrefix(eng.get(), KeyCodec::EncodeIndexPrefix(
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
    old_tbl_id = cat->CreateTable(seed_req).value()->table_id;

    {
      auto setup = mgr.Begin();
      ASSERT_TRUE(setup
                      ->BufferPut(KeyCodec::EncodeTableLogicalKey(
                                      old_tbl_id,
                                      std::vector<Value>{Value::MakeInt4(1)}),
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
    old_idx_id = cat->CreateIndex(seed_idx, &mgr).value().index_id;

    auto txn = mgr.Begin();

    // Savepoint BEFORE first DDL: `EnsureTxnOverlayLocked` must pre-pad an
    // empty frame at index 0.
    txn->Savepoint("sp0");
    cat->OnTxnSavepoint(txn->txn_id());

    CreateTableRequest keyless_req;
    keyless_req.table_name = "logs";
    keyless_req.columns = {{0, "msg", {TypeId::TEXT}, true}};
    {
      ScopedCatalogTxnView view(txn->txn_id());
      auto logs = cat->CreateTableInTxn(keyless_req, txn->txn_id(),
                                        txn->savepoint_depth());
      ASSERT_TRUE(logs.ok());
      const uint32_t logs_tid = logs.value()->table_id;

      EXPECT_EQ(cat->AllocateRowId(logs_tid).value(), 1);
      EXPECT_EQ(cat->AllocateRowId(logs_tid).value(), 2);
      EXPECT_FALSE(eng->GetMeta("seq:rowid:" + std::to_string(logs_tid))
                       .value()
                       .has_value());

      // Inner savepoint after creating `logs` and staging 2 `_rowid`s.
      const size_t sp1_idx = txn->savepoint_depth();
      txn->Savepoint("sp1");
      cat->OnTxnSavepoint(txn->txn_id());

      EXPECT_EQ(cat->AllocateRowId(logs_tid).value(), 3);
      CreateTableRequest temp_req;
      temp_req.table_name = "inner_tmp";
      temp_req.columns = {{0, "x", {TypeId::INT4}, true}};
      auto inner_tbl = cat->CreateTableInTxn(temp_req, txn->txn_id(),
                                             txn->savepoint_depth());
      ASSERT_TRUE(inner_tbl.ok());
      const uint32_t inner_tid = inner_tbl.value()->table_id;

      // Roll back to sp1: `inner_tmp` disappears, `logs` remains, and `_rowid`
      // strictly continues at 4 (monotonic, never reusing 3).
      ASSERT_TRUE(txn->RollbackToSavepoint("sp1").ok());
      cat->OnTxnRollbackToSavepoint(txn->txn_id(), sp1_idx);
      EXPECT_FALSE(cat->GetTable("public", "inner_tmp").ok());
      EXPECT_TRUE(cat->GetTable("public", "logs").ok());
      EXPECT_EQ(cat->AllocateRowId(logs_tid).value(), 4);

      // Same-name DROP + CREATE for both table and index.
      ASSERT_TRUE(
          cat->DropTableInTxn("public", "recycle", false, txn->txn_id(),
                              txn->savepoint_depth())
              .ok());
      EXPECT_EQ(cat->GetTable("public", "recycle").status().sql_state(),
                SqlState::UNDEFINED_TABLE);
      EXPECT_EQ(cat->GetIndex("public", "idx_recycle").status().sql_state(),
                SqlState::UNDEFINED_OBJECT);

      auto recreated = cat->CreateTableInTxn(seed_req, txn->txn_id(),
                                             txn->savepoint_depth());
      ASSERT_TRUE(recreated.ok());
      new_tbl_id = recreated.value()->table_id;
      EXPECT_GT(new_tbl_id, inner_tid);

      auto recreated_idx =
          cat->CreateIndexInTxn(seed_idx, txn.get(), txn->savepoint_depth());
      ASSERT_TRUE(recreated_idx.ok()) << recreated_idx.status().message();
      new_idx_id = recreated_idx.value().index_id;
      EXPECT_GT(new_idx_id, old_idx_id);

      committed_keyless_tid = logs_tid;

      // Rollback to sp0 removes everything cleanly, then create one final
      // surviving keyless table + same-name recreate to commit.
      ASSERT_TRUE(txn->RollbackToSavepoint("sp0").ok());
      cat->OnTxnRollbackToSavepoint(txn->txn_id(), 0);
      EXPECT_FALSE(cat->GetTable("public", "logs").ok());
      EXPECT_EQ(cat->GetTable("public", "recycle").value()->table_id,
                old_tbl_id);
      EXPECT_EQ(cat->GetIndex("public", "idx_recycle").value().index_id,
                old_idx_id);

      ASSERT_TRUE(txn->ReleaseSavepoint("sp0").ok());
      cat->OnTxnReleaseSavepoint(txn->txn_id(), 0);

      // Re-create keyless table and re-do same-name table/index replacement.
      auto final_logs = cat->CreateTableInTxn(keyless_req, txn->txn_id(),
                                              txn->savepoint_depth());
      ASSERT_TRUE(final_logs.ok());
      committed_keyless_tid = final_logs.value()->table_id;
      EXPECT_GT(committed_keyless_tid, new_tbl_id);
      EXPECT_EQ(cat->AllocateRowId(committed_keyless_tid).value(), 1);
      EXPECT_EQ(cat->AllocateRowId(committed_keyless_tid).value(), 2);
      EXPECT_FALSE(
          eng->GetMeta("seq:rowid:" + std::to_string(committed_keyless_tid))
              .value()
              .has_value());

      ASSERT_TRUE(
          cat->DropTableInTxn("public", "recycle", false, txn->txn_id(), 0)
              .ok());
      new_tbl_id = cat->CreateTableInTxn(seed_req, txn->txn_id(), 0)
                       .value()
                       ->table_id;
      new_idx_id = cat->CreateIndexInTxn(seed_idx, txn.get(), 0)
                       .value()
                       .index_id;
    }

    ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());
    EXPECT_EQ(cat->PendingDeferredDropCount(), 1u);
    auto reclaimed = cat->ReclaimDeferredDrops(mgr.CurrentTimestamp());
    ASSERT_TRUE(reclaimed.ok()) << reclaimed.status().message();
    EXPECT_EQ(reclaimed.value(), 1u);
    EXPECT_EQ(cat->PendingDeferredDropCount(), 0u);
    ASSERT_TRUE(eng->CompactData().ok());

    // Old committed data/index ranges must be gone; staged _rowid HWM landed.
    EXPECT_EQ(CountDataKeysInPrefix(eng.get(),
                                    KeyCodec::EncodeTablePrefix(old_tbl_id)),
              0);
    EXPECT_EQ(CountDataKeysInPrefix(
                  eng.get(), KeyCodec::EncodeIndexPrefix(old_tbl_id, old_idx_id)),
              0);
    EXPECT_EQ(eng->GetMeta("seq:rowid:" + std::to_string(committed_keyless_tid))
                  .value()
                  .value(),
              "64");
  }

  // Reopen: _rowid must resume strictly past 64, and recreated objects survive.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), true).value();

    EXPECT_EQ(cat->AllocateRowId(committed_keyless_tid).value(), 65);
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
  const uint32_t tid = cat->CreateTable(treq).value()->table_id;

  // Initial committed row (id=1, code=10).
  {
    auto setup = mgr.Begin();
    ASSERT_TRUE(setup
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
    ASSERT_TRUE(writer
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

  // Review Focus #1: Both REPEATABLE READ and SERIALIZABLE MUST fail 40001.
  {
    auto rr_res = cat->CreateIndexInTxn(ireq, rr_txn.get(), 0);
    EXPECT_FALSE(rr_res.ok());
    EXPECT_EQ(rr_res.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    EXPECT_FALSE(cat->HasActiveTxnOverlay(rr_txn->txn_id()));
    mgr.Abort(rr_txn.get());

    auto ser_res = cat->CreateIndexInTxn(ireq, ser_txn.get(), 0);
    EXPECT_FALSE(ser_res.ok());
    EXPECT_EQ(ser_res.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    EXPECT_FALSE(cat->HasActiveTxnOverlay(ser_txn->txn_id()));
    mgr.Abort(ser_txn.get());
  }

  // READ COMMITTED refreshes snapshot via BeginStatement(), sees duplicate
  // code=10 on UNIQUE index (23505) without mutating overlay, and succeeds for
  // non-unique index.
  {
    auto rc_txn = mgr.Begin(IsolationLevel::READ_COMMITTED);
    mgr.BeginStatement(rc_txn.get());
    {
      ScopedCatalogTxnView view(rc_txn->txn_id());
      auto uniq_fail = cat->CreateIndexInTxn(ireq, rc_txn.get(), 0);
      EXPECT_FALSE(uniq_fail.ok());
      EXPECT_EQ(uniq_fail.status().sql_state(), SqlState::UNIQUE_VIOLATION);
      EXPECT_FALSE(cat->GetIndex("public", "idx_items_code").ok());
    }

    ireq.is_unique = false;
    auto nonuniq_ok = cat->CreateIndexInTxn(ireq, rc_txn.get(), 0);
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
  const uint32_t drop_tid = cat->CreateTable(r_drop).value()->table_id;

  CreateTableRequest r_keep;
  r_keep.table_name = "t_keep";
  r_keep.columns = {{0, "id", {TypeId::INT4}, false},
                    {1, "v", {TypeId::INT4}, true}};
  r_keep.pk_column_names = {"id"};
  const uint32_t keep_tid = cat->CreateTable(r_keep).value()->table_id;

  CreateIndexRequest ir1{"public", "idx_t_drop", "t_drop", false, false, {{1, false}}};
  const uint32_t drop_tbl_iid = cat->CreateIndex(ir1, &mgr).value().index_id;

  CreateIndexRequest ir2{"public", "idx_drop", "t_keep", false, false, {{1, false}}};
  const uint32_t drop_iid = cat->CreateIndex(ir2, &mgr).value().index_id;

  CreateIndexRequest ir3{"public", "idx_keep", "t_keep", false, false, {{1, false}}};
  const uint32_t keep_iid = cat->CreateIndex(ir3, &mgr).value().index_id;

  // Review Focus #4: Buffer row & index writes for `t_drop`, for an ephemeral
  // created-then-dropped table `t_ephem`, and for `t_keep` (both `idx_drop`
  // and `idx_keep`), then drop `t_drop`, `t_ephem`, and `idx_drop` before
  // COMMIT.
  auto txn = mgr.Begin();

  // 1. Buffer write on `t_drop` + its index.
  ASSERT_TRUE(txn
                  ->BufferPut(KeyCodec::EncodeTableLogicalKey(
                                  drop_tid, std::vector<Value>{Value::MakeInt4(10)}),
                              RowCodec::EncodeLiveRow(
                                  1, std::vector<Value>{Value::MakeInt4(10),
                                                        Value::MakeInt4(100)}),
                              WriteIntent::INSERT)
                  .ok());
  ASSERT_TRUE(
      txn
          ->BufferPut(
              KeyCodec::EncodeNonUniqueIndexKey(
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
      cat->CreateTableInTxn(r_ephem, txn->txn_id(), 0).value()->table_id;
  ASSERT_TRUE(
      txn
          ->BufferPut(KeyCodec::EncodeTableLogicalKey(
                          ephem_tid, std::vector<Value>{Value::MakeInt4(1)}),
                      RowCodec::EncodeLiveRow(
                          1, std::vector<Value>{Value::MakeInt4(1)}),
                      WriteIntent::INSERT)
          .ok());

  // 3. Buffer row + BOTH index entries on `t_keep`.
  ASSERT_TRUE(
      txn
          ->BufferPut(KeyCodec::EncodeTableLogicalKey(
                          keep_tid, std::vector<Value>{Value::MakeInt4(5)}),
                      RowCodec::EncodeLiveRow(
                          1, std::vector<Value>{Value::MakeInt4(5),
                                                Value::MakeInt4(50)}),
                      WriteIntent::INSERT)
          .ok());
  ASSERT_TRUE(
      txn
          ->BufferPut(
              KeyCodec::EncodeNonUniqueIndexKey(
                  keep_tid, drop_iid, std::vector<Value>{Value::MakeInt4(50)},
                  std::vector<bool>{false},
                  std::vector<Value>{Value::MakeInt4(5)}),
              KeyCodec::EncodeIndexValue(
                  false, std::vector<Value>{Value::MakeInt4(5)}),
              WriteIntent::INSERT)
          .ok());
  ASSERT_TRUE(
      txn
          ->BufferPut(
              KeyCodec::EncodeNonUniqueIndexKey(
                  keep_tid, keep_iid, std::vector<Value>{Value::MakeInt4(50)},
                  std::vector<bool>{false},
                  std::vector<Value>{Value::MakeInt4(5)}),
              KeyCodec::EncodeIndexValue(
                  false, std::vector<Value>{Value::MakeInt4(5)}),
              WriteIntent::INSERT)
          .ok());
  ASSERT_TRUE(txn->CommitStatement().ok());

  // Drop `t_drop`, `t_ephem`, and `idx_drop`, then commit.
  ASSERT_TRUE(cat->DropTableInTxn("public", "t_drop", false, txn->txn_id(), 0)
                  .ok());
  ASSERT_TRUE(cat->DropTableInTxn("public", "t_ephem", false, txn->txn_id(), 0)
                  .ok());
  ASSERT_TRUE(
      cat->DropIndexInTxn("public", "idx_drop", false, txn->txn_id(), 0).ok());

  ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());
  EXPECT_EQ(cat->PendingDeferredDropCount(), 1u);
  EXPECT_EQ(cat->ReclaimDeferredDrops(mgr.CurrentTimestamp()).value(), 1u);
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
    auto res1 = cat->CreateTableInTxn(req1, t1->txn_id(), 0);
    ASSERT_TRUE(res1.ok()) << res1.status().message();
    tid1 = res1.value()->table_id;
    EXPECT_EQ(tid1, 1u);

    CreateTableRequest req2;
    req2.table_name = "t2";
    req2.columns = {{0, "id", {TypeId::INT4}, false},
                    {1, "v", {TypeId::INT4}, true}};
    req2.pk_column_names = {"id"};
    auto res2 = cat->CreateTableInTxn(req2, t2->txn_id(), 0);
    ASSERT_TRUE(res2.ok()) << res2.status().message();
    tid2 = res2.value()->table_id;
    EXPECT_EQ(tid2, 2u);

    CreateIndexRequest ireq1{
        "public", "idx_t1_v", "t1", false, false, {{1, false}}};
    auto idx1 = cat->CreateIndexInTxn(ireq1, t1.get(), 0);
    ASSERT_TRUE(idx1.ok()) << idx1.status().message();
    iid1 = idx1.value().index_id;
    EXPECT_EQ(iid1, 1u);

    CreateIndexRequest ireq2{
        "public", "idx_t2_v", "t2", false, false, {{1, false}}};
    auto idx2 = cat->CreateIndexInTxn(ireq2, t2.get(), 0);
    ASSERT_TRUE(idx2.ok()) << idx2.status().message();
    iid2 = idx2.value().index_id;
    EXPECT_EQ(iid2, 2u);

    // Viewer 0 sees neither uncommitted table nor uncommitted index.
    EXPECT_EQ(ScopedCatalogTxnView::CurrentTxnId(), 0u);
    EXPECT_FALSE(cat->GetTable("public", "t1").ok());
    EXPECT_FALSE(cat->GetTable("public", "t2").ok());
    EXPECT_FALSE(cat->GetIndex("public", "idx_t1_v").ok());
    EXPECT_FALSE(cat->GetIndex("public", "idx_t2_v").ok());
    EXPECT_TRUE(cat->ListTables().empty());

    // ScopedCatalogTxnView(T1) sees ONLY t1/idx_t1_v and NOT t2/idx_t2_v.
    {
      ScopedCatalogTxnView view1(t1->txn_id());
      EXPECT_TRUE(cat->GetTable("public", "t1").ok());
      EXPECT_FALSE(cat->GetTable("public", "t2").ok());
      EXPECT_TRUE(cat->GetIndex("public", "idx_t1_v").ok());
      EXPECT_FALSE(cat->GetIndex("public", "idx_t2_v").ok());
      auto list1 = cat->ListTables();
      ASSERT_EQ(list1.size(), 1u);
      EXPECT_EQ(list1[0]->table_name, "t1");

      // Nested ScopedCatalogTxnView(T2) sees ONLY t2/idx_t2_v and restores T1.
      {
        ScopedCatalogTxnView view2(t2->txn_id());
        EXPECT_FALSE(cat->GetTable("public", "t1").ok());
        EXPECT_TRUE(cat->GetTable("public", "t2").ok());
        EXPECT_FALSE(cat->GetIndex("public", "idx_t1_v").ok());
        EXPECT_TRUE(cat->GetIndex("public", "idx_t2_v").ok());
        auto list2 = cat->ListTables();
        ASSERT_EQ(list2.size(), 1u);
        EXPECT_EQ(list2[0]->table_name, "t2");
      }

      EXPECT_TRUE(cat->GetTable("public", "t1").ok());
      EXPECT_FALSE(cat->GetTable("public", "t2").ok());
    }
    EXPECT_EQ(ScopedCatalogTxnView::CurrentTxnId(), 0u);

    // Commit T2 BEFORE T1 (out of ID allocation order).
    ASSERT_TRUE(mgr.Commit(t2.get(), cat.get()).ok());
    EXPECT_TRUE(cat->GetTable("public", "t2").ok());
    EXPECT_FALSE(cat->GetTable("public", "t1").ok());
    EXPECT_EQ(eng->GetMeta(Catalog::kNextTableIdKey).value(),
              std::optional<std::string>{"3"});
    EXPECT_EQ(eng->GetMeta(Catalog::kNextIndexIdKey).value(),
              std::optional<std::string>{"3"});

    // Commit T1 AFTER T2: persisted seq:next_table_id / seq:next_index_id MUST
    // NOT regress from "3" back to "2"!
    ASSERT_TRUE(mgr.Commit(t1.get(), cat.get()).ok());
    EXPECT_TRUE(cat->GetTable("public", "t1").ok());
    EXPECT_EQ(eng->GetMeta(Catalog::kNextTableIdKey).value(),
              std::optional<std::string>{"3"});
    EXPECT_EQ(eng->GetMeta(Catalog::kNextIndexIdKey).value(),
              std::optional<std::string>{"3"});
  }

  // Reopen from disk and confirm next created table/index receive ID 3.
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
    auto t3 = cat->CreateTable(req3);
    ASSERT_TRUE(t3.ok()) << t3.status().message();
    EXPECT_EQ(t3.value()->table_id, 3u);

    CreateIndexRequest ireq3{
        "public", "idx_t3_v", "t3", false, false, {{1, false}}};
    auto idx3 = cat->CreateIndex(ireq3, &mgr);
    ASSERT_TRUE(idx3.ok()) << idx3.status().message();
    EXPECT_EQ(idx3.value().index_id, 3u);
  }

  std::filesystem::remove_all(tmp);
}

TEST(CatalogTest, IndexCreatedCommitTsJsonRoundTripAndOptimizerVisibility) {
  auto tmp = FreshTestDir("rocksql_catalog_created_commit_ts_test");
  uint64_t stamped_ts = 0;

  // 1. Legacy JSON without "created_commit_ts" defaults cleanly to 0.
  {
    const std::string legacy_json =
        R"({"table_id":7,"schema_name":"public","table_name":"legacy_t",)"
        R"("schema_version":1,"has_hidden_rowid":false,"pk_col_indices":[0],)"
        R"("columns":[{"col_id":0,"name":"id","type":"INT4","nullable":false},)"
        R"({"col_id":1,"name":"v","type":"INT4","nullable":true}],)"
        R"("indexes":[{"index_id":4,"table_id":7,"schema_name":"public",)"
        R"("index_name":"idx_legacy","is_unique":false,)"
        R"("key_columns":[{"col_idx":1,"is_desc":false}]}]})";
    auto parsed = catalog_detail::DeserializeTableJson(legacy_json, 7);
    ASSERT_TRUE(parsed.ok()) << parsed.status().message();
    ASSERT_EQ(parsed.value().indexes.size(), 1u);
    EXPECT_EQ(parsed.value().indexes[0].created_commit_ts, 0u);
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
    const uint32_t tid = cat->CreateTable(req).value()->table_id;

    // Seed one committed row so ts advances to 1 before CREATE INDEX.
    {
      auto setup = mgr.Begin();
      ASSERT_TRUE(setup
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
    ASSERT_EQ(older_read_ts, 1u);

    CreateIndexRequest ireq{
        "public", "idx_items_v", "items", false, false, {{1, false}}};
    auto idx_res = cat->CreateIndex(ireq, &mgr);
    ASSERT_TRUE(idx_res.ok()) << idx_res.status().message();
    stamped_ts = mgr.CurrentTimestamp();
    EXPECT_EQ(idx_res.value().created_commit_ts, stamped_ts);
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
      auto parsed =
          Parser::Parse("SELECT id FROM items WHERE v = 42").value();
      auto bound = Binder::Bind(*parsed[0], *cat).value();
      auto logical = Planner::CreateLogicalPlan(*bound).value();
      auto opt =
          Optimizer::Optimize(std::move(logical), cat.get(), snapshot_read_ts);
      auto phys = Planner::CreatePhysicalPlan(*opt, cat.get()).value();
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
    drop_tid = cat->CreateTable(req).value()->table_id;

    {
      auto setup = mgr.Begin();
      ASSERT_TRUE(setup
                      ->BufferPut(KeyCodec::EncodeTableLogicalKey(
                                      drop_tid,
                                      std::vector<Value>{Value::MakeInt4(1)}),
                                  RowCodec::EncodeLiveRow(
                                      1, std::vector<Value>{Value::MakeInt4(1),
                                                            Value::MakeInt4(99)}),
                                  WriteIntent::INSERT)
                      .ok());
      ASSERT_TRUE(setup->CommitStatement().ok());
      ASSERT_TRUE(mgr.Commit(setup.get()).ok());
    }

    CreateIndexRequest ireq{
        "public", "idx_drop_me_v", "drop_me", false, false, {{1, false}}};
    drop_iid = cat->CreateIndex(ireq, &mgr).value().index_id;

    // Open an older active transaction BEFORE dropping `drop_me`.
    auto t_old = mgr.Begin();
    older_read_ts = t_old->read_ts();

    ASSERT_TRUE(cat->DropTable("public", "drop_me", false, &mgr).ok());
    drop_ts = mgr.CurrentTimestamp();
    EXPECT_GT(drop_ts, older_read_ts);
    EXPECT_EQ(cat->PendingDeferredDropCount(), 1u);
    EXPECT_TRUE(
        eng->GetMeta("gc_drop:00000000000000000001").value().has_value());

    // Watermark older than `drop_ts` MUST retain the deferred drop and data.
    EXPECT_FALSE(cat->HasReclaimableDeferredDrops(older_read_ts));
    auto early_reclaim = cat->ReclaimDeferredDrops(older_read_ts);
    ASSERT_TRUE(early_reclaim.ok()) << early_reclaim.status().message();
    EXPECT_EQ(early_reclaim.value(), 0u);
    EXPECT_EQ(cat->PendingDeferredDropCount(), 1u);
    EXPECT_EQ(CountDataKeysInPrefix(eng.get(),
                                    KeyCodec::EncodeTablePrefix(drop_tid)),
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
    EXPECT_GE(eng->gc_state()->ddl_delete_gen.load(std::memory_order_acquire),
              1u);
    EXPECT_FALSE(cat->HasReclaimableDeferredDrops(older_read_ts));
    EXPECT_TRUE(cat->HasReclaimableDeferredDrops(mgr.CurrentTimestamp()));
    EXPECT_EQ(mgr.CurrentTimestamp(), drop_ts);

    auto reclaimed = cat->ReclaimDeferredDrops(mgr.CurrentTimestamp());
    ASSERT_TRUE(reclaimed.ok()) << reclaimed.status().message();
    EXPECT_EQ(reclaimed.value(), 1u);
    EXPECT_EQ(cat->PendingDeferredDropCount(), 0u);
    EXPECT_FALSE(
        eng->GetMeta("gc_drop:00000000000000000001").value().has_value());

    ASSERT_TRUE(eng->CompactData().ok());
    EXPECT_EQ(CountDataKeysInPrefix(eng.get(),
                                    KeyCodec::EncodeTablePrefix(drop_tid)),
              0);
    EXPECT_EQ(CountDataKeysInPrefix(
                  eng.get(), KeyCodec::EncodeIndexPrefix(drop_tid, drop_iid)),
              0);
  }

  std::filesystem::remove_all(tmp);
}
