// Unit tests for RockSQL Persistent Catalog Index Metadata, Backfill & DROP:
//   - Secondary & unique index creation with atomic MVCC backfill
//   - PostgreSQL unique NULL semantics during backfill (multiple NULLs allowed,
//     duplicate non-NULL values rejected with SQLSTATE 23505 atomically)
//   - Composite ASC/DESC index key encoding & persistence across Catalog::Load
//   - Hidden _rowid tables (backfill succeeds, indexing _rowid directly fails)
//   - Validation errors (42P01, 42710, 42704, 42703, 42601) & IF [NOT] EXISTS
//   - DropIndex and DropTable purging cf_data index ranges & never reusing IDs
//   - Backward-compatible table JSON deserialization without "indexes"
//   - TxnManager::CommitExternalBatch failure/success timestamp atomicity

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/catalog_codec.hpp"
#include "catalog/index_am.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "tests/common/catalog_test_helpers.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

namespace {

std::filesystem::path FreshTestDir(const char* name) {
  auto dir = std::filesystem::temp_directory_path() / name;
  std::filesystem::remove_all(dir);
  return dir;
}

int CountCfDataPrefix(const RocksEngine* eng, std::string_view prefix) {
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

TEST(CatalogIndexTest,
     CreateIndexBackfillsPersistsEnforcesUniqueAndDropsCleanly) {
  auto tmp = FreshTestDir("rocksql_cat_idx_test");

  uint32_t table_id = 0, idx_id = 0;
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), true);
    auto cat = Catalog::Load(eng.get(), true).value();

    CreateTableRequest treq;
    treq.table_name = "users";
    treq.columns = {{0, "id", {TypeId::INT4}, false},
                    {1, "email", {TypeId::TEXT}, true}};
    treq.pk_column_names = {"id"};
    auto tbl = test_helpers::TestCreateTable(cat.get(), &mgr, treq).value();
    table_id = tbl->table_id;

    // Insert 3 rows: two NULL emails (allowed in UNIQUE index!) and one
    // non-NULL.
    auto txn = mgr.Begin();
    auto put_row = [&](int32_t id, Value email) {
      auto pk = KeyCodec::EncodeTableLogicalKey(
          table_id, std::vector<Value>{Value::MakeInt4(id)});
      auto val = RowCodec::EncodeLiveRow(
          1, std::vector<Value>{Value::MakeInt4(id), email});
      ASSERT_TRUE(txn->BufferPut(pk, val, WriteIntent::INSERT).ok());
    };
    put_row(1, Value::Null(TypeId::TEXT));
    put_row(2, Value::Null(TypeId::TEXT));
    put_row(3, Value::MakeText("alice@x.com"));
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(txn.get()).ok());

    CreateIndexRequest ireq;
    ireq.index_name = "idx_users_email";
    ireq.table_name = "users";
    ireq.is_unique = true;
    ireq.key_columns = {{1, false}};
    auto idx = test_helpers::TestCreateIndex(cat.get(), &mgr, ireq);
    ASSERT_TRUE(idx.ok()) << idx.status().message();
    idx_id = idx.value().index_id;

    // Verify backfilled index has 3 live entries visible to a new snapshot.
    auto reader = mgr.Begin();
    {
      auto it =
          reader->ScanPrefix(KeyCodec::EncodeIndexPrefix(table_id, idx_id));
      int count = 0;
      for (; it->Valid(); it->Next()) {
        ++count;
      }
      EXPECT_EQ(count, 3);
    }
    mgr.Abort(reader.get());
  }

  // Reload catalog from disk: index survives, and DropIndex removes metadata +
  // cf_data entries.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), true);
    auto cat = Catalog::Load(eng.get(), true).value();
    auto tbl = cat->GetTable("public", "users").value();
    ASSERT_EQ(tbl->indexes.size(), 1u);
    EXPECT_EQ(tbl->indexes[0].index_name, "idx_users_email");

    auto fetched = cat->GetIndex("public", "idx_users_email");
    ASSERT_TRUE(fetched.ok());
    EXPECT_EQ(fetched.value().index_id, idx_id);

    ASSERT_TRUE(test_helpers::TestDropIndex(cat.get(), &mgr, "public",
                                            "idx_users_email", false)
                    .ok());
    EXPECT_TRUE(cat->GetTable("public", "users").value()->indexes.empty());
    EXPECT_EQ(cat->GetIndex("public", "idx_users_email").status().sql_state(),
              SqlState::UNDEFINED_OBJECT);
    EXPECT_EQ(cat->PendingDeferredDropCount(), 1u);
    auto reclaimed = cat->ReclaimDeferredDrops(mgr.CurrentTimestamp());
    ASSERT_TRUE(reclaimed.ok()) << reclaimed.status().message();
    EXPECT_EQ(reclaimed.value().reclaimed_entries, 1u);
    EXPECT_EQ(reclaimed.value().ranges.size(), 1u);
    EXPECT_EQ(cat->PendingDeferredDropCount(), 0u);
    ASSERT_TRUE(eng->CompactKeyRanges(reclaimed.value().ranges).ok());

    auto reader = mgr.Begin();
    {
      auto it =
          reader->ScanPrefix(KeyCodec::EncodeIndexPrefix(table_id, idx_id));
      EXPECT_FALSE(it->Valid());
    }
    mgr.Abort(reader.get());
  }

  std::filesystem::remove_all(tmp);
}

TEST(CatalogIndexTest, UniqueBackfillRejectsDuplicateNonNullAtomically) {
  auto tmp = FreshTestDir("rocksql_cat_idx_uniq_fail_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), false);
  auto cat = Catalog::Load(eng.get(), false).value();

  CreateTableRequest treq;
  treq.table_name = "accounts";
  treq.columns = {{0, "id", {TypeId::INT4}, false},
                  {1, "code", {TypeId::TEXT}, true}};
  treq.pk_column_names = {"id"};
  auto tbl = test_helpers::TestCreateTable(cat.get(), &mgr, treq).value();
  const uint32_t table_id = tbl->table_id;

  {
    auto txn = mgr.Begin();
    for (int32_t id : {1, 2, 3}) {
      const std::string code = (id == 3) ? "dup" : (id == 1 ? "dup" : "ok");
      auto pk = KeyCodec::EncodeTableLogicalKey(
          table_id, std::vector<Value>{Value::MakeInt4(id)});
      auto val = RowCodec::EncodeLiveRow(
          1, std::vector<Value>{Value::MakeInt4(id), Value::MakeText(code)});
      ASSERT_TRUE(txn->BufferPut(pk, val, WriteIntent::INSERT).ok());
    }
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(txn.get()).ok());
  }

  const uint64_t ts_before = mgr.CurrentTimestamp();

  CreateIndexRequest uniq_req;
  uniq_req.index_name = "idx_code_uniq";
  uniq_req.table_name = "accounts";
  uniq_req.is_unique = true;
  uniq_req.key_columns = {{1, false}};

  auto fail_res = test_helpers::TestCreateIndex(cat.get(), &mgr, uniq_req);
  ASSERT_FALSE(fail_res.ok());
  EXPECT_EQ(fail_res.status().sql_state(), SqlState::UNIQUE_VIOLATION);

  // Atomicity checks: timestamp, table metadata, index lookup, and cf_data must
  // all remain completely untouched.
  EXPECT_EQ(mgr.CurrentTimestamp(), ts_before);
  EXPECT_TRUE(cat->GetTable("public", "accounts").value()->indexes.empty());
  EXPECT_EQ(cat->GetIndex("public", "idx_code_uniq").status().sql_state(),
            SqlState::UNDEFINED_OBJECT);
  EXPECT_EQ(
      CountCfDataPrefix(eng.get(), KeyCodec::EncodeIndexPrefix(table_id, 1)),
      0);

  // A subsequent non-unique index on the exact same column succeeds and receives
  // a monotonic `index_id` (aborted backfills never reuse IDs in-memory so
  // concurrent DDL cannot collide on `index_id`).
  uniq_req.is_unique = false;
  auto ok_res = test_helpers::TestCreateIndex(cat.get(), &mgr, uniq_req);
  ASSERT_TRUE(ok_res.ok()) << ok_res.status().message();
  const uint32_t committed_iid = ok_res.value().index_id;
  EXPECT_GE(committed_iid, 1u);
  EXPECT_GT(mgr.CurrentTimestamp(), ts_before);

  auto reader = mgr.Begin();
  {
    auto it = reader->ScanPrefix(
        KeyCodec::EncodeIndexPrefix(table_id, committed_iid));
    int count = 0;
    for (; it->Valid(); it->Next()) {
      ++count;
    }
    EXPECT_EQ(count, 3);
  }
  mgr.Abort(reader.get());

  std::filesystem::remove_all(tmp);
}

TEST(CatalogIndexTest, CompositeAscDescBackfillOrderAndHiddenRowIdHandling) {
  auto tmp = FreshTestDir("rocksql_cat_idx_comp_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), false);
  auto cat = Catalog::Load(eng.get(), false).value();

  // Table without explicit PK -> hidden _rowid at column index 2.
  CreateTableRequest treq;
  treq.table_name = "scores";
  treq.columns = {{0, "player", {TypeId::TEXT}, false},
                  {1, "score", {TypeId::INT4}, true}};
  auto tbl = test_helpers::TestCreateTable(cat.get(), &mgr, treq).value();
  const uint32_t tid = tbl->table_id;
  ASSERT_TRUE(tbl->has_hidden_rowid);
  ASSERT_EQ(tbl->columns.size(), 3u);

  // Insert rows and also delete one row to ensure backfill skips tombstones.
  {
    auto txn = mgr.Begin();
    auto insert_row = [&](const char* player, Value score) {
      int64_t rid = cat->AllocateRowId(tid).value();
      auto pk = KeyCodec::EncodeTableLogicalKey(
          tid, std::vector<Value>{Value::MakeInt8(rid)});
      auto val = RowCodec::EncodeLiveRow(
          1, std::vector<Value>{Value::MakeText(player), score,
                                Value::MakeInt8(rid)});
      EXPECT_TRUE(txn->BufferPut(pk, val, WriteIntent::INSERT).ok());
      return pk;
    };
    insert_row("bob", Value::MakeInt4(10));
    insert_row("alice", Value::MakeInt4(10));
    insert_row("zoe", Value::Null(TypeId::INT4));
    std::string doomed_pk = insert_row("ghost", Value::MakeInt4(999));
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(txn.get()).ok());

    auto del_txn = mgr.Begin();
    ASSERT_TRUE(del_txn->BufferDelete(doomed_pk).ok());
    ASSERT_TRUE(del_txn->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(del_txn.get()).ok());
  }

  // Indexing hidden _rowid directly must be disallowed.
  {
    CreateIndexRequest bad_rowid;
    bad_rowid.index_name = "idx_hidden";
    bad_rowid.table_name = "scores";
    bad_rowid.key_columns = {{2, false}};
    auto r = test_helpers::TestCreateIndex(cat.get(), &mgr, bad_rowid);
    EXPECT_FALSE(r.ok());
    EXPECT_EQ(r.status().sql_state(), SqlState::UNDEFINED_COLUMN);
  }

  // Composite index: (score DESC, player ASC).
  CreateIndexRequest ireq;
  ireq.index_name = "idx_score_player";
  ireq.table_name = "scores";
  ireq.key_columns = {{1, true}, {0, false}};
  auto idx = test_helpers::TestCreateIndex(cat.get(), &mgr, ireq);
  ASSERT_TRUE(idx.ok()) << idx.status().message();
  const uint32_t iid = idx.value().index_id;

  auto reader = mgr.Begin();
  std::vector<std::string> ordered_players;
  const std::vector<TypeId> idx_types{TypeId::INT4, TypeId::TEXT};
  const std::vector<bool> is_desc{true, false};
  const std::vector<TypeId> pk_types{TypeId::INT8};
  {
    auto it = reader->ScanPrefix(KeyCodec::EncodeIndexPrefix(tid, iid));
    for (; it->Valid(); it->Next()) {
      auto decoded = KeyCodec::DecodeIndexEntry(it->LogicalKey(), it->Value(),
                                                /*is_unique=*/false, idx_types,
                                                is_desc, pk_types);
      ASSERT_TRUE(decoded.ok()) << decoded.status().message();
      ordered_players.push_back(decoded.value().idx_vals[1].GetText());
    }
    ASSERT_TRUE(it->status().ok());
  }
  mgr.Abort(reader.get());

  // PostgreSQL DESC defaults to NULLS FIRST, so NULL ('zoe') precedes 10,
  // and ties on score=10 break ascending by player ('alice' before 'bob').
  // Deleted row 'ghost' must not be backfilled.
  EXPECT_EQ(ordered_players, (std::vector<std::string>{"zoe", "alice", "bob"}));

  std::filesystem::remove_all(tmp);
}

TEST(CatalogIndexTest, ValidationIfNotExistsIfExistsAndSchemaScopedNames) {
  auto tmp = FreshTestDir("rocksql_cat_idx_valid_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), false);
  auto cat = Catalog::Load(eng.get(), false).value();

  CreateTableRequest t1;
  t1.table_name = "t1";
  t1.columns = {{0, "a", {TypeId::INT4}, false},
                {1, "b", {TypeId::INT4}, true}};
  t1.pk_column_names = {"a"};
  ASSERT_TRUE(test_helpers::TestCreateTable(cat.get(), &mgr, t1).ok());

  CreateTableRequest t2;
  t2.table_name = "t2";
  t2.columns = {{0, "a", {TypeId::INT4}, false}};
  t2.pk_column_names = {"a"};
  ASSERT_TRUE(test_helpers::TestCreateTable(cat.get(), &mgr, t2).ok());

  ASSERT_TRUE(
      test_helpers::TestCreateSchema(cat.get(), &mgr, "analytics").ok());
  CreateTableRequest other_schema;
  other_schema.schema_name = "analytics";
  other_schema.table_name = "t1";
  other_schema.columns = {{0, "a", {TypeId::INT4}, false}};
  other_schema.pk_column_names = {"a"};
  ASSERT_TRUE(
      test_helpers::TestCreateTable(cat.get(), &mgr, other_schema).ok());

  // Null Transaction -> INTERNAL_ERROR.
  {
    CreateIndexRequest r;
    r.index_name = "idx_null";
    r.table_name = "t1";
    r.key_columns = {{1, false}};
    EXPECT_EQ(cat->CreateIndexInTxn(r, nullptr).status().sql_state(),
              SqlState::INTERNAL_ERROR);
  }

  // Empty index_name / table_name / key_columns -> 42601.
  {
    CreateIndexRequest r;
    r.table_name = "t1";
    r.key_columns = {{1, false}};
    EXPECT_EQ(
        test_helpers::TestCreateIndex(cat.get(), &mgr, r).status().sql_state(),
        SqlState::SYNTAX_ERROR);
  }
  {
    CreateIndexRequest r;
    r.index_name = "idx_empty_tbl";
    r.key_columns = {{1, false}};
    EXPECT_EQ(
        test_helpers::TestCreateIndex(cat.get(), &mgr, r).status().sql_state(),
        SqlState::SYNTAX_ERROR);
  }
  {
    CreateIndexRequest r;
    r.index_name = "idx_empty_cols";
    r.table_name = "t1";
    EXPECT_EQ(
        test_helpers::TestCreateIndex(cat.get(), &mgr, r).status().sql_state(),
        SqlState::SYNTAX_ERROR);
  }

  // Missing table -> 42P01.
  {
    CreateIndexRequest r;
    r.index_name = "idx_missing_tbl";
    r.table_name = "does_not_exist";
    r.key_columns = {{0, false}};
    EXPECT_EQ(
        test_helpers::TestCreateIndex(cat.get(), &mgr, r).status().sql_state(),
        SqlState::UNDEFINED_TABLE);
  }

  // Out-of-bounds col_idx -> 42703.
  {
    CreateIndexRequest r;
    r.index_name = "idx_oob";
    r.table_name = "t1";
    r.key_columns = {{9, false}};
    EXPECT_EQ(
        test_helpers::TestCreateIndex(cat.get(), &mgr, r).status().sql_state(),
        SqlState::UNDEFINED_COLUMN);
  }

  // Duplicate col_idx in key_columns -> 42601.
  {
    CreateIndexRequest r;
    r.index_name = "idx_dup_col";
    r.table_name = "t1";
    r.key_columns = {{1, false}, {1, true}};
    EXPECT_EQ(
        test_helpers::TestCreateIndex(cat.get(), &mgr, r).status().sql_state(),
        SqlState::SYNTAX_ERROR);
  }

  // Create valid index in public (with empty schema_name normalizing to public).
  CreateIndexRequest valid;
  valid.schema_name = "";
  valid.index_name = "idx_shared_name";
  valid.table_name = "t1";
  valid.key_columns = {{1, false}};
  auto created = test_helpers::TestCreateIndex(cat.get(), &mgr, valid);
  ASSERT_TRUE(created.ok()) << created.status().message();
  EXPECT_EQ(created.value().schema_name, "public");

  // Duplicate index name in same schema on a DIFFERENT table -> 42710.
  CreateIndexRequest conflict_other_tbl;
  conflict_other_tbl.schema_name = "public";
  conflict_other_tbl.index_name = "idx_shared_name";
  conflict_other_tbl.table_name = "t2";
  conflict_other_tbl.key_columns = {{0, false}};
  EXPECT_EQ(test_helpers::TestCreateIndex(cat.get(), &mgr, conflict_other_tbl)
                .status()
                .sql_state(),
            SqlState::DUPLICATE_OBJECT);

  // IF NOT EXISTS returns existing entry cleanly without mutating storage.
  const uint64_t ts_before = mgr.CurrentTimestamp();
  conflict_other_tbl.if_not_exists = true;
  auto existing =
      test_helpers::TestCreateIndex(cat.get(), &mgr, conflict_other_tbl);
  ASSERT_TRUE(existing.ok());
  EXPECT_EQ(existing.value(),
            cat->GetIndex("public", "idx_shared_name").value());
  EXPECT_EQ(existing.value().index_id, created.value().index_id);
  EXPECT_EQ(mgr.CurrentTimestamp(), ts_before);

  // Same index name in a DIFFERENT schema succeeds cleanly.
  CreateIndexRequest other_schema_idx;
  other_schema_idx.schema_name = "analytics";
  other_schema_idx.index_name = "idx_shared_name";
  other_schema_idx.table_name = "t1";
  other_schema_idx.key_columns = {{0, false}};
  auto other_idx =
      test_helpers::TestCreateIndex(cat.get(), &mgr, other_schema_idx);
  ASSERT_TRUE(other_idx.ok()) << other_idx.status().message();
  EXPECT_NE(other_idx.value().index_id, created.value().index_id);

  // DropIndex respects if_exists and 42704.
  EXPECT_EQ(test_helpers::TestDropIndex(cat.get(), &mgr, "public",
                                        "missing_idx", false)
                .sql_state(),
            SqlState::UNDEFINED_OBJECT);
  EXPECT_TRUE(test_helpers::TestDropIndex(cat.get(), &mgr, "public",
                                          "missing_idx", true)
                  .ok());

  std::filesystem::remove_all(tmp);
}

TEST(CatalogIndexTest, DropTablePurgesSecondaryIndexesAndNeverReusesIndexIds) {
  auto tmp = FreshTestDir("rocksql_cat_idx_droptbl_test");
  uint32_t t1_id = 0;
  uint32_t t2_id = 0;
  uint32_t t1_idx1 = 0;
  uint32_t t1_idx2 = 0;
  uint32_t t2_idx = 0;

  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), true);
    auto cat = Catalog::Load(eng.get(), true).value();

    CreateTableRequest r1;
    r1.table_name = "t1";
    r1.columns = {{0, "id", {TypeId::INT4}, false},
                  {1, "a", {TypeId::INT4}, true},
                  {2, "b", {TypeId::TEXT}, true}};
    r1.pk_column_names = {"id"};
    t1_id =
        test_helpers::TestCreateTable(cat.get(), &mgr, r1).value()->table_id;

    CreateTableRequest r2;
    r2.table_name = "t2";
    r2.columns = {{0, "id", {TypeId::INT4}, false},
                  {1, "a", {TypeId::INT4}, true}};
    r2.pk_column_names = {"id"};
    t2_id =
        test_helpers::TestCreateTable(cat.get(), &mgr, r2).value()->table_id;

    auto txn = mgr.Begin();
    ASSERT_TRUE(
        txn->BufferPut(KeyCodec::EncodeTableLogicalKey(
                           t1_id, std::vector<Value>{Value::MakeInt4(1)}),
                       RowCodec::EncodeLiveRow(
                           1, std::vector<Value>{Value::MakeInt4(1),
                                                 Value::MakeInt4(10),
                                                 Value::MakeText("x")}),
                       WriteIntent::INSERT)
            .ok());
    ASSERT_TRUE(
        txn->BufferPut(KeyCodec::EncodeTableLogicalKey(
                           t2_id, std::vector<Value>{Value::MakeInt4(1)}),
                       RowCodec::EncodeLiveRow(
                           1, std::vector<Value>{Value::MakeInt4(1),
                                                 Value::MakeInt4(20)}),
                       WriteIntent::INSERT)
            .ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(txn.get()).ok());

    t1_idx1 = test_helpers::TestCreateIndex(
                  cat.get(), &mgr,
                  CreateIndexRequest{.schema_name = "public",
                                     .index_name = "idx_t1_a",
                                     .table_name = "t1",
                                     .is_unique = false,
                                     .if_not_exists = false,
                                     .key_columns = {{1, false}}})
                  .value()
                  .index_id;
    t1_idx2 = test_helpers::TestCreateIndex(
                  cat.get(), &mgr,
                  CreateIndexRequest{.schema_name = "public",
                                     .index_name = "idx_t1_b",
                                     .table_name = "t1",
                                     .is_unique = true,
                                     .if_not_exists = false,
                                     .key_columns = {{2, false}}})
                  .value()
                  .index_id;
    t2_idx = test_helpers::TestCreateIndex(
                 cat.get(), &mgr,
                 CreateIndexRequest{.schema_name = "public",
                                    .index_name = "idx_t2_a",
                                    .table_name = "t2",
                                    .is_unique = false,
                                    .if_not_exists = false,
                                    .key_columns = {{1, false}}})
                 .value()
                 .index_id;

    ASSERT_EQ(CountCfDataPrefix(eng.get(),
                                KeyCodec::EncodeIndexPrefix(t1_id, t1_idx1)),
              1);
    ASSERT_EQ(CountCfDataPrefix(eng.get(),
                                KeyCodec::EncodeIndexPrefix(t1_id, t1_idx2)),
              1);
    ASSERT_EQ(CountCfDataPrefix(eng.get(),
                                KeyCodec::EncodeIndexPrefix(t2_id, t2_idx)),
              1);

    ASSERT_TRUE(
        test_helpers::TestDropTable(cat.get(), &mgr, "public", "t1", false)
            .ok());
    EXPECT_EQ(cat->PendingDeferredDropCount(), 1u);
    auto reclaimed = cat->ReclaimDeferredDrops(mgr.CurrentTimestamp());
    ASSERT_TRUE(reclaimed.ok()) << reclaimed.status().message();
    EXPECT_EQ(reclaimed.value().reclaimed_entries, 1u);
    // 1 table `cf_data` range + 2 secondary `cf_index` ranges + 1 `cf_blob`
    // TOAST range = 4 reclaimed ranges.
    EXPECT_EQ(reclaimed.value().ranges.size(), 4u);
    EXPECT_EQ(cat->PendingDeferredDropCount(), 0u);
    ASSERT_TRUE(eng->CompactKeyRanges(reclaimed.value().ranges).ok());

    // t1 table & secondary index key ranges must all be purged; t2 untouched.
    EXPECT_EQ(CountCfDataPrefix(eng.get(), KeyCodec::EncodeTablePrefix(t1_id)),
              0);
    EXPECT_EQ(CountCfDataPrefix(eng.get(),
                                KeyCodec::EncodeIndexPrefix(t1_id, t1_idx1)),
              0);
    EXPECT_EQ(CountCfDataPrefix(eng.get(),
                                KeyCodec::EncodeIndexPrefix(t1_id, t1_idx2)),
              0);
    EXPECT_EQ(CountCfDataPrefix(eng.get(), KeyCodec::EncodeTablePrefix(t2_id)),
              1);
    EXPECT_EQ(CountCfDataPrefix(eng.get(),
                                KeyCodec::EncodeIndexPrefix(t2_id, t2_idx)),
              1);

    // Index names of dropped table are unregistered from indexes_by_name_.
    EXPECT_EQ(cat->GetIndex("public", "idx_t1_a").status().sql_state(),
              SqlState::UNDEFINED_OBJECT);
    EXPECT_EQ(cat->GetIndex("public", "idx_t1_b").status().sql_state(),
              SqlState::UNDEFINED_OBJECT);
    EXPECT_TRUE(cat->GetIndex("public", "idx_t2_a").ok());
  }

  // Reload and verify dropped index IDs are never reused and dropped names can
  // be bound to new indexes.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), true);
    auto cat = Catalog::Load(eng.get(), true).value();

    auto reused_name = test_helpers::TestCreateIndex(
        cat.get(), &mgr,
        CreateIndexRequest{.schema_name = "public",
                           .index_name = "idx_t1_a",
                           .table_name = "t2",
                           .is_unique = false,
                           .if_not_exists = false,
                           .key_columns = {{0, false}}});
    ASSERT_TRUE(reused_name.ok()) << reused_name.status().message();
    EXPECT_GT(reused_name.value().index_id, t2_idx);
    EXPECT_GT(reused_name.value().index_id, t1_idx2);
  }

  std::filesystem::remove_all(tmp);
}

TEST(CatalogIndexTest, ProtobufTableWithoutIndexesAndCorruptPayloadRejected) {
  auto tmp = FreshTestDir("rocksql_cat_idx_proto_test");
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TableCatalogEntry tbl;
    tbl.table_id = 1;
    tbl.storage_id = 1;
    tbl.schema_name = "public";
    tbl.table_name = "no_idx";
    tbl.pk_constraint_name = "no_idx_pkey";
    tbl.schema_version = 1;
    tbl.columns = {
        ColumnDef{0, "id", LogicalType{TypeId::INT4}, false},
        ColumnDef{1, "v", LogicalType{TypeId::INT4}, true},
    };
    tbl.pk_col_indices = {0};
    auto encoded = catalog_detail::SerializeTableProto(tbl).value();

    StorageWriteBatch batch = eng->NewWriteBatch();
    batch.PutUdt(KeyCodec::EncodeMetaTableKey(1), /*ts=*/1, encoded);
    batch.PutSys("seq:next_table_id", "2");
    ASSERT_TRUE(eng->WriteBatch(&batch, false).ok());

    TxnManager mgr(eng.get(), false);
    auto cat = Catalog::Load(eng.get(), false);
    ASSERT_TRUE(cat.ok()) << cat.status().message();

    auto loaded = cat.value()->GetTable("public", "no_idx");
    ASSERT_TRUE(loaded.ok());
    EXPECT_TRUE(loaded.value()->indexes.empty());

    auto idx = test_helpers::TestCreateIndex(
        cat.value().get(), &mgr,
        CreateIndexRequest{.schema_name = "public",
                           .index_name = "idx_no_idx_v",
                           .table_name = "no_idx",
                           .is_unique = false,
                           .if_not_exists = false,
                           .key_columns = {{1, false}}});
    ASSERT_TRUE(idx.ok()) << idx.status().message();
    EXPECT_EQ(idx.value().index_id, 1u);
  }

  // Corrupt binary Protobuf table payload must fail with INTERNAL_ERROR.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    StorageWriteBatch batch = eng->NewWriteBatch();
    batch.PutUdt(KeyCodec::EncodeMetaTableKey(2), /*ts=*/1,
                 "\xff\xff\xff\x01corrupt_proto");
    ASSERT_TRUE(eng->WriteBatch(&batch, false).ok());

    auto cat = Catalog::Load(eng.get(), false);
    EXPECT_FALSE(cat.ok());
    EXPECT_EQ(cat.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  std::filesystem::remove_all(tmp);
}

TEST(CatalogIndexTest, SpatialIndexMetadataPersistenceDefAndDeferredDrop) {
  auto tmp = FreshTestDir("rocksql_cat_idx_spatial_test");
  uint32_t idx_def_id = 0;
  uint32_t idx_cust_id = 0;
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), true);
    auto cat = Catalog::Load(eng.get(), true).value();

    CreateTableRequest treq;
    treq.table_name = "places";
    treq.columns = {
        {0, "id", {TypeId::INT4}, false},
        {1, "geom", LogicalType::Geometry(), true},
    };
    treq.pk_column_names = {"id"};
    ASSERT_TRUE(test_helpers::TestCreateTable(cat.get(), &mgr, treq).ok());

    CreateIndexRequest r_def;
    r_def.index_name = "idx_places_geom";
    r_def.table_name = "places";
    r_def.key_columns = {{1, false}};
    r_def.access_method = IndexAccessMethod::GIST;
    r_def.sidecar_artifact_id = cat->AllocateSidecarArtifactId().value();
    r_def.am_spec = std::make_shared<SpatialIndexSpec>();
    auto res_def = test_helpers::TestCreateIndex(cat.get(), &mgr, r_def);
    ASSERT_TRUE(res_def.ok()) << res_def.status().message();
    idx_def_id = res_def.value().index_id;

    CreateIndexRequest r_cust;
    r_cust.index_name = "idx_places_geom_32";
    r_cust.table_name = "places";
    r_cust.key_columns = {{1, false}};
    r_cust.access_method = IndexAccessMethod::GIST;
    r_cust.sidecar_artifact_id = cat->AllocateSidecarArtifactId().value();
    r_cust.am_spec = std::make_shared<SpatialIndexSpec>(
        SpatialOpClassKind::GIST_GEOMETRY_OPS_2D, /*cap=*/32);
    auto res_cust = test_helpers::TestCreateIndex(cat.get(), &mgr, r_cust);
    ASSERT_TRUE(res_cust.ok()) << res_cust.status().message();
    idx_cust_id = res_cust.value().index_id;

    EXPECT_EQ(
        FormatPgIndexDef(cat->View(), PgIndexOid(idx_def_id), 0),
        std::optional<std::string>(
            "CREATE INDEX idx_places_geom ON public.places USING gist (geom)"));
    EXPECT_EQ(FormatPgIndexDef(cat->View(), PgIndexOid(idx_cust_id), 0),
              std::optional<std::string>(
                  "CREATE INDEX idx_places_geom_32 ON public.places USING gist "
                  "(geom) WITH (node_capacity=32)"));
  }

  // Reload catalog from disk and verify spatial specs and DeferredDropQueue.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), true);
    auto cat = Catalog::Load(eng.get(), true).value();

    std::vector<RetiredSidecarArtifact> dropped_sidecars;
    cat->SetSidecarDropCallback([&](SidecarKind kind, uint64_t aid) {
      dropped_sidecars.push_back(RetiredSidecarArtifact{kind, aid});
    });

    auto tbl = cat->GetTable("public", "places").value();
    ASSERT_EQ(tbl->indexes.size(), 2u);
    EXPECT_TRUE(tbl->indexes[0].IsGist());
    EXPECT_EQ(tbl->indexes[0].SidecarKindOpt(), SidecarKind::SPATIAL_INDEX);
    EXPECT_EQ(tbl->indexes[0].SpecAs<SpatialIndexSpec>()->node_capacity, 16u);
    EXPECT_TRUE(tbl->indexes[1].IsGist());
    EXPECT_EQ(tbl->indexes[1].SpecAs<SpatialIndexSpec>()->node_capacity, 32u);
    const uint64_t cust_aid = tbl->indexes[1].sidecar_artifact_id;

    ASSERT_TRUE(test_helpers::TestDropIndex(cat.get(), &mgr, "public",
                                            "idx_places_geom_32", false)
                    .ok());
    EXPECT_EQ(cat->PendingDeferredDropCount(), 1u);
    auto reclaimed = cat->ReclaimDeferredDrops(mgr.CurrentTimestamp());
    ASSERT_TRUE(reclaimed.ok()) << reclaimed.status().message();
    EXPECT_EQ(reclaimed.value().reclaimed_entries, 1u);
    EXPECT_EQ(dropped_sidecars.size(), 1u);
    EXPECT_EQ(dropped_sidecars[0],
              (RetiredSidecarArtifact{SidecarKind::SPATIAL_INDEX, cust_aid}));
  }

  std::filesystem::remove_all(tmp);
}
