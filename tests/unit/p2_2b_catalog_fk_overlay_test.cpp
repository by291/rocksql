// =============================================================================
// tests/unit/p2_2b_catalog_fk_overlay_test.cpp — P2.2b Catalog FK & Alter Overlay
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/catalog_codec.hpp"
#include "catalog/catalog_types.hpp"
#include "common/status.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

class P22bCatalogFkOverlayTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto now =
        std::chrono::steady_clock::now().time_since_epoch().count();
    dir_ = std::filesystem::temp_directory_path() /
           ("rocksql_p22b_cat_test_" + std::to_string(now));
    std::filesystem::remove_all(dir_);

    auto eng_res = RocksEngine::Open(dir_.string());
    ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
    engine_ = std::move(eng_res).value();

    auto cat_res = Catalog::Load(engine_.get(), /*sync_wal=*/false);
    ASSERT_TRUE(cat_res.ok()) << cat_res.status().message();
    catalog_ = std::move(cat_res).value();

    txn_mgr_ = std::make_unique<TxnManager>(engine_.get(), /*sync_wal=*/false);
  }

  void TearDown() override {
    txn_mgr_.reset();
    catalog_.reset();
    engine_.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  void ReopenCatalog() {
    catalog_.reset();
    auto cat_res = Catalog::Load(engine_.get(), /*sync_wal=*/false);
    ASSERT_TRUE(cat_res.ok()) << cat_res.status().message();
    catalog_ = std::move(cat_res).value();
  }

  std::filesystem::path dir_;
  std::unique_ptr<RocksEngine> engine_;
  std::unique_ptr<Catalog> catalog_;
  std::unique_ptr<TxnManager> txn_mgr_;
};

TEST_F(P22bCatalogFkOverlayTest, SqlStatesAndJsonCodecRoundTrip) {
  EXPECT_EQ(SqlStateCode(SqlState::DUPLICATE_COLUMN), "42701");
  EXPECT_EQ(SqlStateCode(SqlState::INVALID_FOREIGN_KEY), "42830");
  EXPECT_EQ(SqlStateCode(SqlState::INVALID_TABLE_DEFINITION), "42P16");
  EXPECT_EQ(SqlStateCode(SqlState::FOREIGN_KEY_VIOLATION), "23503");
  EXPECT_EQ(SqlStateCode(SqlState::STATEMENT_TOO_COMPLEX), "54001");

  // Round-trip TableCatalogEntry with all Phase 2.2b fields populated.
  TableCatalogEntry entry;
  entry.table_id = 7;
  entry.schema_name = "public";
  entry.table_name = "orders";
  entry.schema_version = 3;
  entry.next_col_id = 5;
  entry.next_fk_id = 4;
  entry.min_compatible_read_ts = 42;
  entry.pk_constraint_name = "orders_custom_pk";
  entry.has_hidden_rowid = false;
  entry.columns = {
      ColumnDef{0, "id", LogicalType{TypeId::INT8}, false},
      ColumnDef{2, "user_id", LogicalType{TypeId::INT4}, true},
      ColumnDef{4, "parent_id", LogicalType{TypeId::INT8}, true},
  };
  entry.pk_col_indices = {0};
  entry.foreign_keys = {
      ForeignKeyConstraintDef{
          1,
          "orders_user_id_fkey",
          {2},
          3,
          {0},
          ForeignKeyAction::CASCADE,
          ForeignKeyAction::SET_NULL,
      },
      ForeignKeyConstraintDef{
          3,
          "orders_parent_id_fkey",
          {4},
          7,
          {0},
          ForeignKeyAction::SET_DEFAULT,
          ForeignKeyAction::RESTRICT,
      },
  };

  EXPECT_EQ(entry.EffectivePkName(), "orders_custom_pk");
  ASSERT_TRUE(entry.FindColumnIndexById(0).has_value());
  EXPECT_EQ(*entry.FindColumnIndexById(0), 0u);
  ASSERT_TRUE(entry.FindColumnIndexById(4).has_value());
  EXPECT_EQ(*entry.FindColumnIndexById(4), 2u);
  EXPECT_FALSE(entry.FindColumnIndexById(99).has_value());

  auto json_res = catalog_detail::SerializeTableJson(entry);
  ASSERT_TRUE(json_res.ok()) << json_res.status().message();

  auto parsed_res =
      catalog_detail::DeserializeTableJson(json_res.value(), /*expected_table_id=*/7);
  ASSERT_TRUE(parsed_res.ok()) << parsed_res.status().message();
  EXPECT_EQ(parsed_res.value(), entry);

  // Backward compatibility: legacy Phase 2.2a JSON omitting new fields loads cleanly.
  const std::string legacy_json = R"({
    "table_id": 9,
    "schema_name": "public",
    "table_name": "legacy_t",
    "schema_version": 1,
    "has_hidden_rowid": false,
    "pk_col_indices": [0],
    "columns": [
      {"col_id": 0, "name": "id", "type": "INT4", "nullable": false},
      {"col_id": 1, "name": "val", "type": "TEXT", "nullable": true}
    ],
    "indexes": []
  })";
  auto legacy_res =
      catalog_detail::DeserializeTableJson(legacy_json, /*expected_table_id=*/9);
  ASSERT_TRUE(legacy_res.ok()) << legacy_res.status().message();
  EXPECT_EQ(legacy_res.value().next_col_id, 2u);
  EXPECT_EQ(legacy_res.value().next_fk_id, 1u);
  EXPECT_EQ(legacy_res.value().min_compatible_read_ts, 0u);
  EXPECT_TRUE(legacy_res.value().pk_constraint_name.empty());
  EXPECT_EQ(legacy_res.value().EffectivePkName(), "legacy_t_pkey");
  EXPECT_TRUE(legacy_res.value().foreign_keys.empty());

  // Malformed FK referencing a non-existent local col_id must be rejected.
  const std::string bad_fk_json = R"({
    "table_id": 10,
    "schema_name": "public",
    "table_name": "bad_fk_t",
    "schema_version": 1,
    "has_hidden_rowid": false,
    "pk_col_indices": [0],
    "columns": [
      {"col_id": 0, "name": "id", "type": "INT4", "nullable": false}
    ],
    "indexes": [],
    "foreign_keys": [
      {
        "fk_id": 1,
        "name": "bad_fk",
        "col_ids": [99],
        "ref_table_id": 1,
        "ref_col_ids": [0],
        "on_delete": "a",
        "on_update": "a"
      }
    ]
  })";
  auto bad_res =
      catalog_detail::DeserializeTableJson(bad_fk_json, /*expected_table_id=*/10);
  EXPECT_FALSE(bad_res.ok());
}

TEST_F(P22bCatalogFkOverlayTest,
       StageTableMutationRenameRewriteStampAndSavepointRollback) {
  CreateTableRequest parent_req;
  parent_req.table_name = "parents";
  parent_req.columns = {
      ColumnDef{0, "id", LogicalType{TypeId::INT4}, false},
      ColumnDef{1, "code", LogicalType{TypeId::TEXT}, true},
  };
  parent_req.pk_column_names = {"id"};
  auto parent_res = catalog_->CreateTable(parent_req);
  ASSERT_TRUE(parent_res.ok()) << parent_res.status().message();
  const auto parent_tbl = parent_res.value();

  // Add a unique index on parents(code).
  CreateIndexRequest uq_req{"public", "parents_code_key", "parents", true,
                            false, {IndexColumnDef{1, false}}};
  auto uq_res = catalog_->CreateIndex(uq_req, txn_mgr_.get());
  ASSERT_TRUE(uq_res.ok()) << uq_res.status().message();

  // Verify HasCoveringUniqueKey on PK and UNIQUE index (order-insensitive).
  const auto refreshed_parent = catalog_->GetTable("public", "parents").value();
  EXPECT_TRUE(Catalog::HasCoveringUniqueKey(*refreshed_parent, {0}));
  EXPECT_TRUE(Catalog::HasCoveringUniqueKey(*refreshed_parent, {1}));
  EXPECT_FALSE(Catalog::HasCoveringUniqueKey(*refreshed_parent, {0, 1}));

  // Stage a table rename + row_layout_rewritten + index replacement inside a
  // transaction with savepoints, verifying rollback and commit stamping.
  auto txn = txn_mgr_->Begin();
  const uint64_t tid = txn->txn_id();
  {
    ScopedCatalogTxnView view(tid);

    // Savepoint 0 before rename.
    txn->Savepoint("sp1");
    catalog_->OnTxnSavepoint(tid);

    auto new_iid_res = catalog_->AllocateIndexIdInTxn(tid, txn->savepoint_depth());
    ASSERT_TRUE(new_iid_res.ok()) << new_iid_res.status().message();

    TableCatalogEntry mutated = *refreshed_parent;
    mutated.pk_constraint_name = refreshed_parent->EffectivePkName();
    mutated.table_name = "parents_renamed";
    mutated.schema_version = 2;
    mutated.indexes[0].index_id = new_iid_res.value();
    mutated.indexes[0].created_commit_ts = 0;

    TableOverlayMutationFlags flags;
    flags.row_layout_rewritten = true;
    flags.clear_stats = true;
    flags.newly_created_index_ids = {new_iid_res.value()};
    flags.replaced_or_dropped_index_ids = {uq_res.value().index_id};

    ASSERT_TRUE(catalog_
                    ->StageTableMutationInTxn(
                        tid, txn->savepoint_depth(),
                        std::make_shared<const TableCatalogEntry>(mutated), flags)
                    .ok());

    // Inside txn view: old name is gone, new name is visible, PK name preserved.
    EXPECT_FALSE(catalog_->GetTable("public", "parents").ok());
    auto renamed_res = catalog_->GetTable("public", "parents_renamed");
    ASSERT_TRUE(renamed_res.ok());
    EXPECT_EQ(renamed_res.value()->EffectivePkName(), "parents_pkey");
    EXPECT_EQ(renamed_res.value()->min_compatible_read_ts, 0u);

    // Roll back savepoint: original table name & index ID must be restored.
    ASSERT_TRUE(txn->RollbackToSavepoint("sp1").ok());
    catalog_->OnTxnRollbackToSavepoint(tid, 0);
    EXPECT_TRUE(catalog_->GetTable("public", "parents").ok());
    EXPECT_FALSE(catalog_->GetTable("public", "parents_renamed").ok());
    EXPECT_EQ(catalog_->GetTable("public", "parents").value()->indexes[0].index_id,
              uq_res.value().index_id);

    // Re-apply mutation and commit!
    auto new_iid2_res =
        catalog_->AllocateIndexIdInTxn(tid, txn->savepoint_depth());
    ASSERT_TRUE(new_iid2_res.ok());
    mutated.indexes[0].index_id = new_iid2_res.value();
    flags.newly_created_index_ids = {new_iid2_res.value()};
    ASSERT_TRUE(catalog_
                    ->StageTableMutationInTxn(
                        tid, txn->savepoint_depth(),
                        std::make_shared<const TableCatalogEntry>(mutated), flags)
                    .ok());
  }

  ASSERT_TRUE(txn_mgr_->Commit(txn.get(), catalog_.get()).ok());
  const uint64_t commit_ts = txn_mgr_->CurrentTimestamp();
  EXPECT_GT(commit_ts, 0u);

  // Committed state reflects rename, preserved PK name, stamped
  // `min_compatible_read_ts == commit_ts`, and stamped `created_commit_ts`.
  EXPECT_FALSE(catalog_->GetTable("public", "parents").ok());
  auto after = catalog_->GetTable("public", "parents_renamed");
  ASSERT_TRUE(after.ok());
  EXPECT_EQ(after.value()->EffectivePkName(), "parents_pkey");
  EXPECT_EQ(after.value()->min_compatible_read_ts, commit_ts);
  ASSERT_EQ(after.value()->indexes.size(), 1u);
  EXPECT_EQ(after.value()->indexes[0].created_commit_ts, commit_ts);
  EXPECT_GT(catalog_->PendingDeferredDropCount(), 0u);

  // Survives RocksDB reload cleanly.
  ReopenCatalog();
  auto reloaded = catalog_->GetTable("public", "parents_renamed");
  ASSERT_TRUE(reloaded.ok());
  EXPECT_EQ(reloaded.value()->EffectivePkName(), "parents_pkey");
  EXPECT_EQ(reloaded.value()->min_compatible_read_ts, commit_ts);
}

TEST_F(P22bCatalogFkOverlayTest,
       ReferencingFksAndPostSnapshotCommittedWritesGuard) {
  CreateTableRequest parent_req;
  parent_req.table_name = "p";
  parent_req.columns = {ColumnDef{0, "id", LogicalType{TypeId::INT4}, false}};
  parent_req.pk_column_names = {"id"};
  auto p_tbl = catalog_->CreateTable(parent_req).value();

  CreateTableRequest child_req;
  child_req.table_name = "c";
  child_req.columns = {
      ColumnDef{0, "id", LogicalType{TypeId::INT4}, false},
      ColumnDef{1, "pid", LogicalType{TypeId::INT4}, true},
  };
  child_req.pk_column_names = {"id"};
  auto c_tbl = catalog_->CreateTable(child_req).value();

  // Stage an FK on child referencing parent and verify ListReferencingForeignKeys.
  auto txn = txn_mgr_->Begin();
  {
    ScopedCatalogTxnView view(txn->txn_id());
    TableCatalogEntry updated_c = *c_tbl;
    updated_c.foreign_keys.push_back(ForeignKeyConstraintDef{
        updated_c.next_fk_id++,
        "c_pid_fkey",
        {1},
        p_tbl->table_id,
        {0},
        ForeignKeyAction::CASCADE,
        ForeignKeyAction::NO_ACTION,
    });
    ASSERT_TRUE(
        catalog_
            ->StageTableMutationInTxn(
                txn->txn_id(), txn->savepoint_depth(),
                std::make_shared<const TableCatalogEntry>(updated_c), {})
            .ok());

    auto refs = catalog_->ListReferencingForeignKeys(p_tbl->table_id);
    ASSERT_EQ(refs.size(), 1u);
    EXPECT_EQ(refs[0].first->table_id, c_tbl->table_id);
    EXPECT_EQ(refs[0].second.name, "c_pid_fkey");
  }
  ASSERT_TRUE(txn_mgr_->Commit(txn.get(), catalog_.get()).ok());

  // Verify HasPostSnapshotCommittedWrites detects rows committed after `read_ts`.
  auto rr_txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
  auto post_check_before =
      catalog_->HasPostSnapshotCommittedWrites(p_tbl->table_id, *rr_txn);
  ASSERT_TRUE(post_check_before.ok());
  EXPECT_FALSE(post_check_before.value());

  // Commit a row in a concurrent transaction after `rr_txn` began.
  auto writer = txn_mgr_->Begin();
  const std::vector<Value> row_vals = {Value::MakeInt4(1)};
  const std::string pk_key =
      KeyCodec::EncodeTableLogicalKey(p_tbl->table_id, row_vals);
  ASSERT_TRUE(writer
                  ->BufferPut(pk_key, RowCodec::EncodeLiveRow(1, row_vals),
                              WriteIntent::INSERT)
                  .ok());
  ASSERT_TRUE(writer->CommitStatement().ok());
  ASSERT_TRUE(txn_mgr_->Commit(writer.get(), catalog_.get()).ok());

  auto post_check_after =
      catalog_->HasPostSnapshotCommittedWrites(p_tbl->table_id, *rr_txn);
  ASSERT_TRUE(post_check_after.ok());
  EXPECT_TRUE(post_check_after.value());
  txn_mgr_->Abort(rr_txn.get());
}

}  // namespace
}  // namespace rocksql
