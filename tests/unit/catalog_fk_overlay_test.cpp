// =============================================================================
// tests/unit/catalog_fk_overlay_test.cpp — Catalog FK & Alter Overlay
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
#include "common/base/status.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "tests/common/catalog_test_helpers.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

class CatalogFkOverlayTest : public ::testing::Test {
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

TEST_F(CatalogFkOverlayTest, SqlStatesAndJsonCodecRoundTrip) {
  EXPECT_EQ(SqlStateCode(SqlState::DUPLICATE_COLUMN), "42701");
  EXPECT_EQ(SqlStateCode(SqlState::INVALID_FOREIGN_KEY), "42830");
  EXPECT_EQ(SqlStateCode(SqlState::INVALID_TABLE_DEFINITION), "42P16");
  EXPECT_EQ(SqlStateCode(SqlState::FOREIGN_KEY_VIOLATION), "23503");
  EXPECT_EQ(SqlStateCode(SqlState::STATEMENT_TOO_COMPLEX), "54001");

  // Round-trip TableCatalogEntry with all fields populated.
  TableCatalogEntry entry;
  entry.table_id = 7;
  entry.storage_id = 7;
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

  auto proto_res = catalog_detail::SerializeTableProto(entry);
  ASSERT_TRUE(proto_res.ok()) << proto_res.status().message();

  auto parsed_res = catalog_detail::DeserializeTableProto(
      proto_res.value(), /*expected_table_id=*/7);
  ASSERT_TRUE(parsed_res.ok()) << parsed_res.status().message();
  EXPECT_EQ(parsed_res.value(), entry);

  // Defaulted optional Protobuf fields (`next_col_id`, `next_fk_id`,
  // `foreign_keys`) normalize cleanly on decode while `storage_id` and
  // `pk_constraint_name` are always explicit.
  TableCatalogEntry minimal;
  minimal.table_id = 9;
  minimal.storage_id = 9;
  minimal.schema_name = "public";
  minimal.table_name = "minimal_t";
  minimal.pk_constraint_name = "minimal_t_pkey";
  minimal.schema_version = 1;
  minimal.columns = {
      ColumnDef{0, "id", LogicalType{TypeId::INT4}, false},
      ColumnDef{1, "val", LogicalType{TypeId::TEXT}, true},
  };
  minimal.pk_col_indices = {0};
  auto min_proto = catalog_detail::SerializeTableProto(minimal);
  ASSERT_TRUE(min_proto.ok()) << min_proto.status().message();
  auto min_dec = catalog_detail::DeserializeTableProto(min_proto.value(),
                                                       /*expected_table_id=*/9);
  ASSERT_TRUE(min_dec.ok()) << min_dec.status().message();
  EXPECT_EQ(min_dec.value().next_col_id, 2u);
  EXPECT_EQ(min_dec.value().next_fk_id, 1u);
  EXPECT_EQ(min_dec.value().min_compatible_read_ts, 0u);
  EXPECT_EQ(min_dec.value().pk_constraint_name, "minimal_t_pkey");
  EXPECT_EQ(min_dec.value().EffectivePkName(), "minimal_t_pkey");
  EXPECT_TRUE(min_dec.value().foreign_keys.empty());

  // Malformed FK referencing a non-existent local col_id must be rejected at
  // serialization/validation time, and corrupt binary Protobuf payloads must
  // be rejected on decode.
  TableCatalogEntry bad_fk_entry = minimal;
  bad_fk_entry.table_id = 10;
  bad_fk_entry.storage_id = 10;
  bad_fk_entry.table_name = "bad_fk_t";
  bad_fk_entry.pk_constraint_name = "bad_fk_t_pkey";
  bad_fk_entry.foreign_keys = {
      ForeignKeyConstraintDef{1,
                              "bad_fk",
                              {99},
                              1,
                              {0},
                              ForeignKeyAction::NO_ACTION,
                              ForeignKeyAction::NO_ACTION},
  };
  auto bad_fk_proto = catalog_detail::SerializeTableProto(bad_fk_entry);
  if (bad_fk_proto.ok()) {
    auto bad_res = catalog_detail::DeserializeTableProto(
        bad_fk_proto.value(), /*expected_table_id=*/10);
    EXPECT_FALSE(bad_res.ok());
  }
  EXPECT_FALSE(
      catalog_detail::DeserializeTableProto("\xff\xff\xff\x01", 10).ok());
}

TEST_F(CatalogFkOverlayTest,
       StageTableMutationRenameRewriteStampAndSavepointRollback) {
  CreateTableRequest parent_req;
  parent_req.table_name = "parents";
  parent_req.columns = {
      ColumnDef{0, "id", LogicalType{TypeId::INT4}, false},
      ColumnDef{1, "code", LogicalType{TypeId::TEXT}, true},
  };
  parent_req.pk_column_names = {"id"};
  auto parent_res =
      test_helpers::TestCreateTable(catalog_.get(), txn_mgr_.get(), parent_req);
  ASSERT_TRUE(parent_res.ok()) << parent_res.status().message();
  const auto parent_tbl = parent_res.value();

  // Add a unique index on parents(code).
  CreateIndexRequest uq_req{.schema_name = "public",
                            .index_name = "parents_code_key",
                            .table_name = "parents",
                            .is_unique = true,
                            .if_not_exists = false,
                            .key_columns = {IndexColumnDef{1, false}}};
  auto uq_res =
      test_helpers::TestCreateIndex(catalog_.get(), txn_mgr_.get(), uq_req);
  ASSERT_TRUE(uq_res.ok()) << uq_res.status().message();

  // Verify HasCoveringUniqueKey on PK and UNIQUE index (order-insensitive).
  const auto refreshed_parent = catalog_->GetTable("public", "parents").value();
  EXPECT_TRUE(Catalog::HasCoveringUniqueKey(*refreshed_parent, {0}));
  EXPECT_TRUE(Catalog::HasCoveringUniqueKey(*refreshed_parent, {1}));
  EXPECT_FALSE(Catalog::HasCoveringUniqueKey(*refreshed_parent, {0, 1}));

  // Stage a table rename + row_layout_rewritten + index replacement inside a
  // transaction with savepoints, verifying rollback and commit stamping.
  auto txn = txn_mgr_->Begin();
  {
    const CatalogView view = catalog_->View(txn.get());

    // Savepoint 0 before rename.
    txn->Savepoint("sp1");

    auto new_iid_res = catalog_->AllocateIndexId();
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
                        txn.get(),
                        std::make_shared<const TableCatalogEntry>(mutated),
                        flags)
                    .ok());

    // Inside txn view: old name is gone, new name is visible, PK name preserved.
    EXPECT_FALSE(view.GetTable("public", "parents").ok());
    auto renamed_res = view.GetTable("public", "parents_renamed");
    ASSERT_TRUE(renamed_res.ok());
    EXPECT_EQ(renamed_res.value()->EffectivePkName(), "parents_pkey");
    EXPECT_EQ(renamed_res.value()->min_compatible_read_ts, 0u);

    // Roll back savepoint: original table name & index ID must be restored.
    ASSERT_TRUE(txn->RollbackToSavepoint("sp1").ok());
    EXPECT_TRUE(view.GetTable("public", "parents").ok());
    EXPECT_FALSE(view.GetTable("public", "parents_renamed").ok());
    EXPECT_EQ(view.GetTable("public", "parents").value()->indexes[0].index_id,
              uq_res.value().index_id);

    // Re-apply mutation and commit!
    auto new_iid2_res = catalog_->AllocateIndexId();
    ASSERT_TRUE(new_iid2_res.ok());
    mutated.indexes[0].index_id = new_iid2_res.value();
    flags.newly_created_index_ids = {new_iid2_res.value()};
    ASSERT_TRUE(catalog_
                    ->StageTableMutationInTxn(
                        txn.get(),
                        std::make_shared<const TableCatalogEntry>(mutated),
                        flags)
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

TEST_F(CatalogFkOverlayTest,
       ReferencingFksAndPostSnapshotCommittedWritesGuard) {
  CreateTableRequest parent_req;
  parent_req.table_name = "p";
  parent_req.columns = {ColumnDef{0, "id", LogicalType{TypeId::INT4}, false}};
  parent_req.pk_column_names = {"id"};
  auto p_tbl =
      test_helpers::TestCreateTable(catalog_.get(), txn_mgr_.get(), parent_req)
          .value();

  CreateTableRequest child_req;
  child_req.table_name = "c";
  child_req.columns = {
      ColumnDef{0, "id", LogicalType{TypeId::INT4}, false},
      ColumnDef{1, "pid", LogicalType{TypeId::INT4}, true},
  };
  child_req.pk_column_names = {"id"};
  auto c_tbl =
      test_helpers::TestCreateTable(catalog_.get(), txn_mgr_.get(), child_req)
          .value();

  // Stage an FK on child referencing parent and verify ListReferencingForeignKeys.
  auto txn = txn_mgr_->Begin();
  {
    const CatalogView view = catalog_->View(txn.get());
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
    ASSERT_TRUE(catalog_
                    ->StageTableMutationInTxn(
                        txn.get(),
                        std::make_shared<const TableCatalogEntry>(updated_c),
                        {})
                    .ok());

    auto refs = view.ListReferencingForeignKeys(p_tbl->table_id);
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
