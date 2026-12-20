// =============================================================================
// tests/unit/catalog_partition_epoch_test.cpp — 4-Epoch State & Derived Index
// =============================================================================
//
// Verifies:
//   1. `CatalogSnapshot` derives `partitions_by_parent_id`,
//      `partition_dirs_by_parent_id`, and child `self_partition_strategy` /
//      `self_partition_key_col_indices` (including shifted `col_id`s) across
//      incremental RYOW overlays, commits, and fresh `Catalog::Load()` reopen.
//   2. `topology_epoch` bumps independently on a partitioned parent without
//      touching `schema_epoch`, leaving concurrent `REPEATABLE READ`
//      `CheckTableWriteCompatible` passing with zero spurious `40001`.
//   3. `storage_gen_epoch` bumps independently on a `storage_id`-only swap,
//      leaving `schema_epoch` untouched for concurrent snapshot writers.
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
#include "catalog/catalog_store.hpp"
#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

std::string EncodeInt4Asc(int32_t v) {
  std::string out;
  KeyCodec::EncodeValueAsc(Value::MakeInt4(v), &out);
  return out;
}

PartitionBoundDatum MakeInt4Bound(int32_t v) {
  PartitionBoundDatum d;
  d.kind = PartitionBoundKind::VALUE;
  d.typed_value = Value::MakeInt4(v);
  d.encoded_asc_key = EncodeInt4Asc(v);
  return d;
}

class CatalogPartitionEpochTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto now =
        std::chrono::steady_clock::now().time_since_epoch().count();
    dir_ = std::filesystem::temp_directory_path() /
           ("rocksql_part_epoch_test_" + std::to_string(now));
    std::filesystem::remove_all(dir_);

    auto eng_res = RocksEngine::Open(dir_.string());
    ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
    engine_ = std::move(eng_res).value();

    auto cat_res = Catalog::Load(engine_.get(), /*sync_wal=*/false);
    ASSERT_TRUE(cat_res.ok()) << cat_res.status().message();
    catalog_ = std::move(cat_res).value();

    txn_mgr_ = std::make_unique<TxnManager>(engine_.get(), /*sync_wal=*/false);
    catalog_->SetOldestActiveReadTsCallback(
        [this](uint64_t /*fallback*/) {
          return txn_mgr_->OldestActiveReadTs();
        });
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
    catalog_->SetOldestActiveReadTsCallback(
        [this](uint64_t /*fallback*/) {
          return txn_mgr_->OldestActiveReadTs();
        });
  }

  Status PutTableMetaInTxn(Transaction* txn, const TableCatalogEntry& entry) {
    auto bytes = catalog_detail::SerializeTableProto(entry);
    if (!bytes.ok()) {
      return bytes.status();
    }
    return txn->ApplyMetaPut(KeyCodec::EncodeMetaTableKey(entry.table_id),
                             std::move(bytes).value());
  }

  std::filesystem::path dir_;
  std::unique_ptr<RocksEngine> engine_;
  std::unique_ptr<Catalog> catalog_;
  std::unique_ptr<TxnManager> txn_mgr_;
};

TEST_F(CatalogPartitionEpochTest,
       TopologyEpochBumpsWithoutAbortingRepeatableReadWriters) {
  // 1. Commit a partitioned parent table (`tid = 10`).
  TableCatalogEntry parent;
  parent.table_id = 10;
  parent.schema_name = "public";
  parent.table_name = "events";
  parent.schema_version = 1;
  parent.next_col_id = 2;
  parent.columns = {
      ColumnDef(0, "k", LogicalType{TypeId::INT4}, false),
      ColumnDef(1, "v", LogicalType{TypeId::TEXT}, true),
  };
  parent.pk_col_indices = {0};
  parent.is_partitioned = true;
  parent.partition_spec = PartitionSpec{PartitionStrategy::RANGE, {0}};

  {
    auto txn = txn_mgr_->Begin();
    ASSERT_TRUE(PutTableMetaInTxn(txn.get(), parent).ok());
    ASSERT_TRUE(txn_mgr_->Commit(txn.get(), catalog_.get()).ok());
  }

  const uint64_t initial_schema_ep = catalog_->GetTableSchemaEpoch(10);
  const uint64_t initial_topo_ep = catalog_->GetTableTopologyEpoch(10);
  EXPECT_EQ(initial_schema_ep, 1u);
  EXPECT_EQ(initial_topo_ep, 1u);

  // 2. Open a concurrent REPEATABLE READ transaction BEFORE child creation.
  auto rr_txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);

  // 3. Commit a child partition (`tid = 11`) with shifted `col_id`s (5, 6) to
  //    verify name-based `self_partition_key_col_indices` derivation, and bump
  //    ONLY `topology_epoch` on parent (`tid = 10`) without rewriting parent.
  TableCatalogEntry child;
  child.table_id = 11;
  child.schema_name = "public";
  child.table_name = "events_p1";
  child.schema_version = 1;
  child.next_col_id = 7;
  child.columns = {
      ColumnDef(5, "k", LogicalType{TypeId::INT4}, false),
      ColumnDef(6, "v", LogicalType{TypeId::TEXT}, true),
  };
  child.pk_col_indices = {0};
  child.parent_table_id = 10;
  PartitionBoundSpec bound;
  bound.range_lower = {MakeInt4Bound(0)};
  bound.range_upper = {MakeInt4Bound(100)};
  child.partition_bound = bound;

  {
    auto ddl_txn = txn_mgr_->Begin();
    ASSERT_TRUE(PutTableMetaInTxn(ddl_txn.get(), child).ok());
    ddl_txn->ddl_journal().RecordTableEpochMutation(
        10, /*schema_mutated=*/false, /*replica_mutated=*/false,
        /*topology_mutated=*/true, /*storage_gen_mutated=*/false);

    // RYOW snapshot inside uncommitted `ddl_txn` already reflects directory!
    auto ryow_dir = catalog_->GetPartitionDirectory(10, ddl_txn.get());
    ASSERT_NE(ryow_dir, nullptr);
    EXPECT_EQ(ryow_dir->PartitionCount(), 1u);

    ASSERT_TRUE(txn_mgr_->Commit(ddl_txn.get(), catalog_.get()).ok());
  }

  // Parent `topology_epoch` bumped, `schema_epoch` unchanged!
  EXPECT_EQ(catalog_->GetTableSchemaEpoch(10), initial_schema_ep);
  EXPECT_EQ(catalog_->GetTableTopologyEpoch(10), initial_topo_ep + 1u);

  // Concurrent REPEATABLE READ transaction passes `CheckTableWriteCompatible`!
  EXPECT_TRUE(catalog_->CheckTableWriteCompatible(10, *rr_txn).ok());

  // Committed derived directory & child self-bound descriptors populated.
  auto ids = catalog_->GetChildPartitionIds(10);
  ASSERT_EQ(ids.size(), 1u);
  EXPECT_EQ(ids[0], 11u);

  auto loaded_child = catalog_->GetTableById(11);
  ASSERT_TRUE(loaded_child.ok());
  EXPECT_EQ(loaded_child.value()->self_partition_strategy,
            PartitionStrategy::RANGE);
  ASSERT_EQ(loaded_child.value()->self_partition_key_col_indices.size(), 1u);
  EXPECT_EQ(loaded_child.value()->self_partition_key_col_indices[0], 0u);

  // Reopen from disk and confirm `RebuildDerivedIndexes()` restores identically.
  txn_mgr_->Abort(rr_txn.get());
  ReopenCatalog();

  auto reopened_dir = catalog_->GetPartitionDirectory(10);
  ASSERT_NE(reopened_dir, nullptr);
  const std::string k50 = EncodeInt4Asc(50);
  std::optional<std::string_view> row[1] = {k50};
  EXPECT_EQ(reopened_dir->RouteRow(row), 11u);

  auto reopened_child = catalog_->GetTableById(11);
  ASSERT_TRUE(reopened_child.ok());
  EXPECT_EQ(reopened_child.value()->self_partition_strategy,
            PartitionStrategy::RANGE);
}

TEST_F(CatalogPartitionEpochTest,
       StorageGenEpochBumpsIndependentlyOnStagingSwap) {
  TableCatalogEntry tbl;
  tbl.table_id = 20;
  tbl.schema_name = "public";
  tbl.table_name = "ao_logs";
  tbl.schema_version = 1;
  tbl.next_col_id = 1;
  tbl.columns = {ColumnDef(0, "msg", LogicalType{TypeId::TEXT}, true)};
  tbl.pk_col_indices = {0};
  tbl.columnar_mode = ColumnarStorageMode::APPEND_ONLY;
  tbl.storage_id = 20;

  {
    auto txn = txn_mgr_->Begin();
    ASSERT_TRUE(PutTableMetaInTxn(txn.get(), tbl).ok());
    ASSERT_TRUE(txn_mgr_->Commit(txn.get(), catalog_.get()).ok());
  }

  auto rr_txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
  const uint64_t schema_before = catalog_->GetTableSchemaEpoch(20);
  const uint64_t sgen_before = catalog_->GetTableStorageGenEpoch(20);

  // Swap strictly `storage_id` + `storage_history` with `storage_gen_mutated`.
  TableCatalogEntry swapped = tbl;
  swapped.storage_id = 200;
  swapped.storage_history.push_back(StorageGenerationEntry{20, 0, true});

  {
    auto flush_txn = txn_mgr_->Begin();
    ASSERT_TRUE(PutTableMetaInTxn(flush_txn.get(), swapped).ok());
    flush_txn->ddl_journal().RecordTableEpochMutation(
        20, /*schema_mutated=*/false, /*replica_mutated=*/false,
        /*topology_mutated=*/false, /*storage_gen_mutated=*/true);
    ASSERT_TRUE(txn_mgr_->Commit(flush_txn.get(), catalog_.get()).ok());
  }

  EXPECT_EQ(catalog_->GetTableSchemaEpoch(20), schema_before);
  EXPECT_EQ(catalog_->GetTableStorageGenEpoch(20), sgen_before + 1u);
  EXPECT_TRUE(catalog_->CheckTableWriteCompatible(20, *rr_txn).ok());

  txn_mgr_->Abort(rr_txn.get());
}

}  // namespace
}  // namespace rocksql
