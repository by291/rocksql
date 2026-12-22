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
  parent.storage_id = 10;
  parent.schema_name = "public";
  parent.table_name = "events";
  parent.pk_constraint_name = "events_pkey";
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
  child.storage_id = 11;
  child.schema_name = "public";
  child.table_name = "events_p1";
  child.pk_constraint_name = "events_p1_pkey";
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
  tbl.pk_constraint_name = "ao_logs_pkey";
  tbl.schema_version = 1;
  tbl.next_col_id = 1;
  tbl.columns = {ColumnDef(0, "msg", LogicalType{TypeId::TEXT}, true)};
  tbl.pk_col_indices = {0};
  tbl.columnar_mode = ColumnarStorageMode::APPEND_ONLY;
  tbl.columnar_options = ColumnarStorageOptions{};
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

TEST_F(CatalogPartitionEpochTest,
       AdoptedAutoPartitionsOverlayRepeatableReadAndPreserveHasMetaWrites) {
  // 1. Create partitioned parent via `CreateTableInTxn`.
  CreateTableRequest parent_req;
  parent_req.schema_name = "public";
  parent_req.table_name = "metrics";
  parent_req.columns = {ColumnDef(0, "k", LogicalType{TypeId::INT4}, false),
                        ColumnDef(1, "v", LogicalType{TypeId::TEXT}, true)};
  parent_req.pk_column_names = {"k"};
  parent_req.is_partitioned = true;
  parent_req.partition_spec = PartitionSpec{PartitionStrategy::RANGE, {0}};

  auto route_int4 = [](const PartitionDirectory& dir, int32_t v) -> uint32_t {
    const std::string enc = EncodeInt4Asc(v);
    const std::array<std::optional<std::string_view>, 1> keys = {
        std::optional<std::string_view>{enc}};
    return dir.RouteRow(keys);
  };

  uint32_t parent_tid = 0;
  {
    auto txn = txn_mgr_->Begin();
    auto res = catalog_->CreateTableInTxn(parent_req, txn.get());
    ASSERT_TRUE(res.ok()) << res.status().message();
    parent_tid = res.value()->table_id;
    ASSERT_TRUE(txn_mgr_->Commit(txn.get(), catalog_.get()).ok());
  }

  // 2. Open a REPEATABLE READ transaction BEFORE any child partitions exist.
  auto rr_txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
  auto dir_before = catalog_->GetPartitionDirectory(parent_tid, rr_txn.get());
  ASSERT_NE(dir_before, nullptr);
  EXPECT_EQ(route_int4(*dir_before, 50), 0u);
  EXPECT_FALSE(rr_txn->HasMetaWrites());

  auto create_auto_child = [&](std::string name, int32_t lo,
                               int32_t hi) -> uint32_t {
    CreateTableRequest req;
    req.schema_name = "public";
    req.table_name = std::move(name);
    req.columns = {ColumnDef(0, "k", LogicalType{TypeId::INT4}, false),
                   ColumnDef(1, "v", LogicalType{TypeId::TEXT}, true)};
    req.pk_column_names = {"k"};
    req.parent_table_id = parent_tid;
    req.preserve_column_ids = true;
    req.initial_next_col_id = 2;
    req.auto_created_partition = true;
    PartitionBoundSpec bound;
    bound.range_lower = {MakeInt4Bound(lo)};
    bound.range_upper = {MakeInt4Bound(hi)};
    req.partition_bound = bound;

    auto txn = txn_mgr_->Begin();
    auto res = catalog_->CreateTableInTxn(req, txn.get());
    EXPECT_TRUE(res.ok()) << res.status().message();
    EXPECT_TRUE(txn_mgr_->Commit(txn.get(), catalog_.get()).ok());
    return res.value()->table_id;
  };

  // 3. Create 1st auto-partition post-snapshot, verify `auto_created_partition`
  //    persists, and adopt it into `rr_txn` without touching `HasMetaWrites()`.
  const uint32_t c1_tid = create_auto_child("metrics__p_0", 0, 100);
  auto c1_latest = catalog_->GetTableById(c1_tid);
  ASSERT_TRUE(c1_latest.ok());
  EXPECT_TRUE(c1_latest.value()->auto_created_partition);

  // Before adoption, `rr_txn` does not see `c1_tid`.
  EXPECT_FALSE(
      catalog_->GetTableById(c1_tid, CatalogReadContext{rr_txn.get()}).ok());

  rr_txn->RecordAdoptedAutoPartition(c1_tid);
  EXPECT_FALSE(rr_txn->HasMetaWrites());
  EXPECT_TRUE(rr_txn->HasAdoptedAutoPartitions());
  EXPECT_EQ(rr_txn->AdoptedPartitionEpoch(), 1u);

  auto dir_after_1 = catalog_->GetPartitionDirectory(parent_tid, rr_txn.get());
  ASSERT_NE(dir_after_1, nullptr);
  EXPECT_EQ(route_int4(*dir_after_1, 50), c1_tid);
  EXPECT_TRUE(
      catalog_->GetTableById(c1_tid, CatalogReadContext{rr_txn.get()}).ok());

  // 4. Create & adopt a 2nd post-snapshot partition: `RyowCacheEntry` must
  //    invalidate on `adopted_partition_epoch` so BOTH partitions are visible.
  const uint32_t c2_tid = create_auto_child("metrics__p_100", 100, 200);
  rr_txn->RecordAdoptedAutoPartition(c2_tid);
  EXPECT_EQ(rr_txn->AdoptedPartitionEpoch(), 2u);
  EXPECT_FALSE(rr_txn->HasMetaWrites());

  auto dir_after_2 = catalog_->GetPartitionDirectory(parent_tid, rr_txn.get());
  ASSERT_NE(dir_after_2, nullptr);
  EXPECT_EQ(route_int4(*dir_after_2, 50), c1_tid);
  EXPECT_EQ(route_int4(*dir_after_2, 150), c2_tid);

  txn_mgr_->Abort(rr_txn.get());

  // 5. Verify `auto_created_partition` survives fresh `Catalog::Load()` reopen.
  ReopenCatalog();
  auto c1_reloaded = catalog_->GetTableById(c1_tid);
  ASSERT_TRUE(c1_reloaded.ok());
  EXPECT_TRUE(c1_reloaded.value()->auto_created_partition);
}

TEST_F(CatalogPartitionEpochTest,
       AdoptedAutoPartitionOverlayHandlesDropAndRecreateCollision) {
  auto route_int4 = [](const PartitionDirectory& dir, int32_t v) -> uint32_t {
    const std::string enc = EncodeInt4Asc(v);
    const std::array<std::optional<std::string_view>, 1> keys = {
        std::optional<std::string_view>{enc}};
    return dir.RouteRow(keys);
  };

  CreateTableRequest parent_req;
  parent_req.schema_name = "public";
  parent_req.table_name = "logs";
  parent_req.columns = {ColumnDef(0, "k", LogicalType{TypeId::INT4}, false)};
  parent_req.pk_column_names = {"k"};
  parent_req.is_partitioned = true;
  parent_req.partition_spec = PartitionSpec{PartitionStrategy::RANGE, {0}};

  uint32_t parent_tid = 0;
  {
    auto txn = txn_mgr_->Begin();
    parent_tid =
        catalog_->CreateTableInTxn(parent_req, txn.get()).value()->table_id;
    ASSERT_TRUE(txn_mgr_->Commit(txn.get(), catalog_.get()).ok());
  }

  auto make_child_req = [&](std::string name) {
    CreateTableRequest req;
    req.schema_name = "public";
    req.table_name = std::move(name);
    req.columns = {ColumnDef(0, "k", LogicalType{TypeId::INT4}, false)};
    req.pk_column_names = {"k"};
    req.parent_table_id = parent_tid;
    req.preserve_column_ids = true;
    req.initial_next_col_id = 1;
    req.auto_created_partition = true;
    PartitionBoundSpec bound;
    bound.range_lower = {MakeInt4Bound(0)};
    bound.range_upper = {MakeInt4Bound(100)};
    req.partition_bound = bound;
    return req;
  };

  // Create initial child `logs__p_0` (tid_old), then start `rr_txn`.
  uint32_t old_tid = 0;
  {
    auto txn = txn_mgr_->Begin();
    old_tid = catalog_->CreateTableInTxn(make_child_req("logs__p_0"), txn.get())
                  .value()
                  ->table_id;
    ASSERT_TRUE(txn_mgr_->Commit(txn.get(), catalog_.get()).ok());
  }

  auto rr_txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);

  // Drop `logs__p_0` and recreate it with the same name & range (`new_tid`).
  {
    auto txn = txn_mgr_->Begin();
    ASSERT_TRUE(
        catalog_->DropTableInTxn("public", "logs__p_0", false, txn.get()).ok());
    ASSERT_TRUE(txn_mgr_->Commit(txn.get(), catalog_.get()).ok());
  }

  uint32_t new_tid = 0;
  {
    auto txn = txn_mgr_->Begin();
    new_tid = catalog_->CreateTableInTxn(make_child_req("logs__p_0"), txn.get())
                  .value()
                  ->table_id;
    ASSERT_TRUE(txn_mgr_->Commit(txn.get(), catalog_.get()).ok());
  }
  ASSERT_NE(new_tid, old_tid);

  // Adopting `new_tid` onto `rr_txn` (whose `base` still holds `old_tid` under
  // the same name & range) must cleanly supersede `old_tid` without error.
  rr_txn->RecordAdoptedAutoPartition(new_tid);
  auto dir = catalog_->GetPartitionDirectory(parent_tid, rr_txn.get());
  ASSERT_NE(dir, nullptr);
  EXPECT_EQ(route_int4(*dir, 42), new_tid);
  auto resolved =
      catalog_->GetTable("public", "logs__p_0", CatalogReadContext{rr_txn.get()});
  ASSERT_TRUE(resolved.ok());
  EXPECT_EQ(resolved.value()->table_id, new_tid);

  txn_mgr_->Abort(rr_txn.get());
}

}  // namespace
}  // namespace rocksql
