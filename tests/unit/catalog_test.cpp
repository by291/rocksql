// Unit tests for RockSQL Persistent Catalog & Sequence Allocator:
//   - Table creation, JSON persistence in cf_meta, and reload across restarts
//   - Hidden _rowid synthesis when pk_column_names is empty
//   - Explicit composite PRIMARY KEY validation & implicit NOT NULL enforcement
//   - Input validation errors (empty columns, duplicates, unknown PK columns)
//   - Chunked _rowid high-water mark persistence across restarts (Review Focus #3)
//   - Atomic DropTable purging cf_data range + cf_meta catalog/sequence entries
//   - Concurrent schema locks + thread-safe AllocateRowId without deadlock

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include <rocksdb/write_batch.h>

#include "catalog/catalog.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"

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

    // t1 cf_meta keys must be deleted; t2 cf_meta keys must remain.
    EXPECT_FALSE(eng->GetMeta("table:" + std::to_string(t1_id)).value().has_value());
    EXPECT_FALSE(
        eng->GetMeta("seq:rowid:" + std::to_string(t1_id)).value().has_value());
    EXPECT_TRUE(eng->GetMeta("table:" + std::to_string(t2_id)).value().has_value());
    EXPECT_TRUE(
        eng->GetMeta("seq:rowid:" + std::to_string(t2_id)).value().has_value());

    // t1 cf_data key range must be empty; t2 cf_data key range must remain intact.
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

TEST(CatalogTest, ConcurrentSchemaLockAndRowIdAllocation) {
  auto tmp = FreshTestDir("rocksql_catalog_conc_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  auto cat = Catalog::Load(eng.get(), false).value();

  uint32_t tid = 0;
  {
    auto excl = cat->AcquireSchemaExclusiveLock();
    CreateTableRequest req;
    req.table_name = "concurrent_tbl";
    req.columns = {{0, "x", {TypeId::INT4}, true}};
    tid = cat->CreateTable(req).value()->table_id;
  }
  ASSERT_GT(tid, 0u);

  constexpr int kThreads = 4;
  constexpr int kPerThread = 100;
  std::vector<std::vector<int64_t>> thread_ids(kThreads);
  std::vector<std::thread> workers;
  workers.reserve(kThreads);

  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t]() {
      auto shared = cat->AcquireSchemaSharedLock();
      auto tbl = cat->GetTable("public", "concurrent_tbl");
      ASSERT_TRUE(tbl.ok());
      EXPECT_EQ(tbl.value()->table_id, tid);
      for (int i = 0; i < kPerThread; ++i) {
        auto rid = cat->AllocateRowId(tbl.value()->table_id);
        ASSERT_TRUE(rid.ok());
        thread_ids[t].push_back(rid.value());
      }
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
