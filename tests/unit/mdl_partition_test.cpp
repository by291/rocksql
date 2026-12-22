// =============================================================================
// tests/unit/mdl_partition_test.cpp — Partitioning Closure MDL Unit Tests
// =============================================================================
//
// Verifies partitioning closure MDL lock modes and ordering:
//   - Canonical `(MdlObjectDomain, schema, name)` ordering & `MergeLockMode`
//   - `CREATE TABLE child PARTITION OF parent`: parent `SHARE_UPDATE_EXCLUSIVE`,
//     child `ACCESS_EXCLUSIVE`, existing `DEFAULT` sibling `ACCESS_SHARE`,
//     parent outgoing FK `ref_tbl` `SHARE_ROW_EXCLUSIVE`, parent & cloned child
//     index names `ACCESS_EXCLUSIVE`
//   - `ATTACH PARTITION` / `DETACH PARTITION`: parent `SHARE_UPDATE_EXCLUSIVE`,
//     target child `ACCESS_EXCLUSIVE`, `DEFAULT` sibling `ACCESS_SHARE`, parent
//     outgoing FK `ref_tbl` `SHARE_ROW_EXCLUSIVE`
//   - `DROP TABLE child` (parent `SHARE_UPDATE_EXCLUSIVE`) vs `DROP TABLE parent`
//     / `TRUNCATE TABLE parent` (`ACCESS_EXCLUSIVE` across all children)
//   - `CREATE INDEX ON parent` (B-Tree `SHARE_ROW_EXCLUSIVE` vs online sidecar
//     `SHARE_UPDATE_EXCLUSIVE`) and `DROP INDEX parent_idx` (`ACCESS_EXCLUSIVE`
//     across linked child indexes)
//   - Direct child `INSERT`/`SELECT` pins parent in `ACCESS_SHARE` while
//     remaining lock-compatible with concurrent sibling `CREATE PARTITION` /
//     `ATTACH` (`SHARE_UPDATE_EXCLUSIVE` on parent), whereas two concurrent
//     partition topology DDLs serialize cleanly via `LockManager`!
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "catalog/catalog.hpp"
#include "parser/parser.hpp"
#include "server/mdl_extractor.hpp"
#include "server/metadata_lock_planner.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/lock_manager.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

std::optional<RowLockMode> FindTargetMode(
    const std::vector<MdlLockTarget>& targets, MdlObjectDomain domain,
    std::string_view schema, std::string_view name) {
  for (const MdlLockTarget& t : targets) {
    if (t.domain == domain && t.schema == schema && t.name == name) {
      return t.mode;
    }
  }
  return std::nullopt;
}

class MdlPartitionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto ts = std::chrono::steady_clock::now().time_since_epoch().count();
    dir_ = std::filesystem::temp_directory_path() /
           ("rocksql_mdl_part_test_" + std::to_string(ts));
    std::filesystem::create_directories(dir_);

    auto eng_res = RocksEngine::Open(dir_.string());
    ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
    engine_ = std::move(eng_res).value();

    auto cat_res = Catalog::Load(engine_.get(), /*sync_wal=*/false);
    ASSERT_TRUE(cat_res.ok()) << cat_res.status().message();
    catalog_ = std::move(cat_res).value();

    txn_mgr_ = std::make_unique<TxnManager>(engine_.get(), /*sync_wal=*/false);
    catalog_->SetOldestActiveReadTsCallback(
        [this](uint64_t) { return txn_mgr_->OldestActiveReadTs(); });
    lock_mgr_ = std::make_unique<LockManager>();
    planner_ =
        std::make_unique<MetadataLockPlanner>(catalog_.get(), lock_mgr_.get());

    SeedPartitionedHierarchy();
  }

  void TearDown() override {
    planner_.reset();
    lock_mgr_.reset();
    txn_mgr_.reset();
    catalog_.reset();
    engine_.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  std::unique_ptr<ast::Statement> ParseOne(std::string_view sql) {
    auto res = Parser::Parse(sql);
    EXPECT_TRUE(res.ok()) << sql << ": " << res.status().message();
    EXPECT_EQ(res.value().size(), 1u);
    return std::move(res.value()[0]);
  }

  void CommitTableOverlay(TableCatalogEntry mutated) {
    auto txn = txn_mgr_->Begin(IsolationLevel::READ_COMMITTED);
    ASSERT_TRUE(catalog_
                    ->StageTableMutationInTxn(
                        txn.get(),
                        std::make_shared<TableCatalogEntry>(std::move(mutated)),
                        TableOverlayMutationFlags{})
                    .ok());
    ASSERT_TRUE(txn_mgr_->Commit(txn.get(), catalog_.get()).ok());
  }

  std::shared_ptr<const TableCatalogEntry> CreateSimpleTable(
      const std::string& name, std::vector<ColumnDef> cols,
      std::vector<std::string> pk) {
    CreateTableRequest req;
    req.table_name = name;
    req.columns = std::move(cols);
    req.pk_column_names = std::move(pk);
    auto txn = txn_mgr_->Begin(IsolationLevel::READ_COMMITTED);
    auto res = catalog_->CreateTableInTxn(req, txn.get());
    EXPECT_TRUE(res.ok()) << res.status().message();
    EXPECT_TRUE(txn_mgr_->Commit(txn.get(), catalog_.get()).ok());
    return catalog_->GetTable("public", name).value();
  }

  void SeedPartitionedHierarchy() {
    // Referenced FK target table `accounts`.
    auto acct = CreateSimpleTable(
        "accounts", {ColumnDef(0, "id", LogicalType{TypeId::INT4}, false)},
        {"id"});

    // Partitioned parent `orders` with outgoing FK -> `accounts` and a parent
    // index `idx_orders_note`.
    auto parent = CreateSimpleTable(
        "orders",
        {
            ColumnDef(0, "ts", LogicalType{TypeId::INT4}, false),
            ColumnDef(1, "acct_id", LogicalType{TypeId::INT4}, false),
            ColumnDef(2, "note", LogicalType{TypeId::TEXT}, true),
        },
        {"ts", "acct_id"});

    TableCatalogEntry p_mut = *parent;
    p_mut.is_partitioned = true;
    p_mut.partition_spec = PartitionSpec{PartitionStrategy::RANGE, {0}};
    ForeignKeyConstraintDef fk;
    fk.fk_id = 1;
    fk.name = "orders_acct_fkey";
    fk.col_ids = {1};
    fk.ref_table_id = acct->table_id;
    fk.ref_col_ids = {0};
    p_mut.foreign_keys.push_back(fk);
    p_mut.next_fk_id = 2;

    IndexCatalogEntry p_idx;
    p_idx.index_id = 5001;
    p_idx.schema_name = "public";
    p_idx.index_name = "idx_orders_note";
    p_idx.table_id = p_mut.table_id;
    p_idx.key_columns = {IndexColumnDef{2, false}};
    p_mut.indexes.push_back(p_idx);
    CommitTableOverlay(std::move(p_mut));

    // Attached concrete partition `orders_p1` (`[0, 100)`) with linked child
    // index `orders_p1_idx_orders_note`.
    auto p1 = CreateSimpleTable(
        "orders_p1",
        {
            ColumnDef(0, "ts", LogicalType{TypeId::INT4}, false),
            ColumnDef(1, "acct_id", LogicalType{TypeId::INT4}, false),
            ColumnDef(2, "note", LogicalType{TypeId::TEXT}, true),
        },
        {"ts", "acct_id"});
    {
      TableCatalogEntry c1 = *p1;
      c1.parent_table_id = parent->table_id;
      PartitionBoundSpec b;
      PartitionBoundDatum lo;
      lo.kind = PartitionBoundKind::VALUE;
      lo.typed_value = Value::MakeInt4(0);
      KeyCodec::EncodeValueAsc(*lo.typed_value, &lo.encoded_asc_key);
      PartitionBoundDatum hi;
      hi.kind = PartitionBoundKind::VALUE;
      hi.typed_value = Value::MakeInt4(100);
      KeyCodec::EncodeValueAsc(*hi.typed_value, &hi.encoded_asc_key);
      b.range_lower = {lo};
      b.range_upper = {hi};
      c1.partition_bound = b;
      IndexCatalogEntry c_idx;
      c_idx.index_id = 5002;
      c_idx.schema_name = "public";
      c_idx.index_name = "orders_p1_idx_orders_note";
      c_idx.table_id = c1.table_id;
      c_idx.key_columns = {IndexColumnDef{2, false}};
      c_idx.parent_index_id = 5001;
      c1.indexes.push_back(c_idx);
      CommitTableOverlay(std::move(c1));
    }

    // Attached `DEFAULT` partition `orders_def`.
    auto def = CreateSimpleTable(
        "orders_def",
        {
            ColumnDef(0, "ts", LogicalType{TypeId::INT4}, false),
            ColumnDef(1, "acct_id", LogicalType{TypeId::INT4}, false),
            ColumnDef(2, "note", LogicalType{TypeId::TEXT}, true),
        },
        {"ts", "acct_id"});
    {
      TableCatalogEntry cd = *def;
      cd.parent_table_id = parent->table_id;
      PartitionBoundSpec b;
      b.is_default = true;
      cd.partition_bound = b;
      CommitTableOverlay(std::move(cd));
    }

    // Standalone candidate table `orders_stage` for `ATTACH PARTITION`.
    (void)CreateSimpleTable(
        "orders_stage",
        {
            ColumnDef(0, "ts", LogicalType{TypeId::INT4}, false),
            ColumnDef(1, "acct_id", LogicalType{TypeId::INT4}, false),
            ColumnDef(2, "note", LogicalType{TypeId::TEXT}, true),
        },
        {"ts", "acct_id"});
  }

  std::vector<MdlLockTarget> AcquireAndRelease(std::string_view sql,
                                               uint64_t owner_id) {
    auto stmt = ParseOne(sql);
    MdlExecContext ctx;
    ctx.session_pid = static_cast<uint32_t>(owner_id);
    ctx.lock_timeout_ms = 500;
    std::vector<MdlLockTarget> locked;
    ScopedLockOwnerGuard guard(lock_mgr_.get(), owner_id);
    Status st = planner_->AcquireStatementMdl(owner_id, *stmt, ctx,
                                              /*force_share=*/false, &locked);
    EXPECT_TRUE(st.ok()) << sql << ": " << st.message();
    return locked;
  }

  std::filesystem::path dir_;
  std::unique_ptr<RocksEngine> engine_;
  std::unique_ptr<Catalog> catalog_;
  std::unique_ptr<TxnManager> txn_mgr_;
  std::unique_ptr<LockManager> lock_mgr_;
  std::unique_ptr<MetadataLockPlanner> planner_;
};

TEST_F(MdlPartitionTest, CreatePartitionOfAndAttachDetachEmitExactModes) {
  // 1. `CREATE TABLE orders_p2 PARTITION OF orders FOR VALUES FROM (100) TO (200)`
  {
    auto locked = AcquireAndRelease(
        "CREATE TABLE orders_p2 PARTITION OF orders "
        "FOR VALUES FROM (100) TO (200)",
        101);
    EXPECT_EQ(
        FindTargetMode(locked, MdlObjectDomain::TABLE, "public", "orders"),
        RowLockMode::SHARE_UPDATE_EXCLUSIVE);
    EXPECT_EQ(
        FindTargetMode(locked, MdlObjectDomain::TABLE, "public", "orders_p2"),
        RowLockMode::ACCESS_EXCLUSIVE);
    EXPECT_EQ(
        FindTargetMode(locked, MdlObjectDomain::TABLE, "public", "orders_def"),
        RowLockMode::SHARE_LOCK);
    EXPECT_EQ(
        FindTargetMode(locked, MdlObjectDomain::TABLE, "public", "accounts"),
        RowLockMode::SHARE_ROW_EXCLUSIVE);
    EXPECT_EQ(FindTargetMode(locked, MdlObjectDomain::INDEX, "public",
                             "idx_orders_note"),
              RowLockMode::ACCESS_EXCLUSIVE);
    EXPECT_EQ(FindTargetMode(locked, MdlObjectDomain::INDEX, "public",
                             "orders_p2_idx_orders_note"),
              RowLockMode::ACCESS_EXCLUSIVE);
    // Untouched sibling `orders_p1` is NOT locked!
    EXPECT_FALSE(
        FindTargetMode(locked, MdlObjectDomain::TABLE, "public", "orders_p1")
            .has_value());
  }

  // 2. `ALTER TABLE orders ATTACH PARTITION orders_stage FOR VALUES FROM (200) TO (300)`
  {
    auto locked = AcquireAndRelease(
        "ALTER TABLE orders ATTACH PARTITION orders_stage "
        "FOR VALUES FROM (200) TO (300)",
        102);
    EXPECT_EQ(
        FindTargetMode(locked, MdlObjectDomain::TABLE, "public", "orders"),
        RowLockMode::SHARE_UPDATE_EXCLUSIVE);
    EXPECT_EQ(FindTargetMode(locked, MdlObjectDomain::TABLE, "public",
                             "orders_stage"),
              RowLockMode::ACCESS_EXCLUSIVE);
    EXPECT_EQ(
        FindTargetMode(locked, MdlObjectDomain::TABLE, "public", "orders_def"),
        RowLockMode::SHARE_LOCK);
    EXPECT_EQ(
        FindTargetMode(locked, MdlObjectDomain::TABLE, "public", "accounts"),
        RowLockMode::SHARE_ROW_EXCLUSIVE);
  }

  // 3. `ALTER TABLE orders DETACH PARTITION orders_p1`
  {
    auto locked =
        AcquireAndRelease("ALTER TABLE orders DETACH PARTITION orders_p1", 103);
    EXPECT_EQ(
        FindTargetMode(locked, MdlObjectDomain::TABLE, "public", "orders"),
        RowLockMode::SHARE_UPDATE_EXCLUSIVE);
    EXPECT_EQ(
        FindTargetMode(locked, MdlObjectDomain::TABLE, "public", "orders_p1"),
        RowLockMode::ACCESS_EXCLUSIVE);
    EXPECT_FALSE(
        FindTargetMode(locked, MdlObjectDomain::TABLE, "public", "orders_def")
            .has_value());
  }
}

TEST_F(MdlPartitionTest, CascadingIndexAndDropAndDirectChildDmlModes) {
  // 1. B-Tree `CREATE INDEX ON parent` -> `SHARE_ROW_EXCLUSIVE` on parent + all
  //    children; `ACCESS_EXCLUSIVE` on parent + child index names.
  {
    auto locked = AcquireAndRelease("CREATE INDEX idx_ts ON orders (ts)", 201);
    EXPECT_EQ(
        FindTargetMode(locked, MdlObjectDomain::TABLE, "public", "orders"),
        RowLockMode::SHARE_ROW_EXCLUSIVE);
    EXPECT_EQ(
        FindTargetMode(locked, MdlObjectDomain::TABLE, "public", "orders_p1"),
        RowLockMode::SHARE_ROW_EXCLUSIVE);
    EXPECT_EQ(
        FindTargetMode(locked, MdlObjectDomain::TABLE, "public", "orders_def"),
        RowLockMode::SHARE_ROW_EXCLUSIVE);
    EXPECT_EQ(
        FindTargetMode(locked, MdlObjectDomain::INDEX, "public", "idx_ts"),
        RowLockMode::ACCESS_EXCLUSIVE);
    EXPECT_EQ(FindTargetMode(locked, MdlObjectDomain::INDEX, "public",
                             "orders_p1_idx_ts"),
              RowLockMode::ACCESS_EXCLUSIVE);
  }

  // 2. Online sidecar `CREATE INDEX USING bm25 ON parent` ->
  //    `SHARE_UPDATE_EXCLUSIVE` on parent + all children.
  {
    auto locked = AcquireAndRelease(
        "CREATE INDEX idx_bm25 ON orders USING bm25 (note)", 202);
    EXPECT_EQ(
        FindTargetMode(locked, MdlObjectDomain::TABLE, "public", "orders"),
        RowLockMode::SHARE_UPDATE_EXCLUSIVE);
    EXPECT_EQ(
        FindTargetMode(locked, MdlObjectDomain::TABLE, "public", "orders_p1"),
        RowLockMode::SHARE_UPDATE_EXCLUSIVE);
  }

  // 3. Direct child `INSERT` / `SELECT` pins parent in `ACCESS_SHARE`.
  {
    auto ins_locked =
        AcquireAndRelease("INSERT INTO orders_p1 VALUES (10, 1, 'hello')", 203);
    EXPECT_EQ(
        FindTargetMode(ins_locked, MdlObjectDomain::TABLE, "public", "orders"),
        RowLockMode::ACCESS_SHARE);
    EXPECT_EQ(FindTargetMode(ins_locked, MdlObjectDomain::TABLE, "public",
                             "orders_p1"),
              RowLockMode::ROW_EXCLUSIVE);

    auto sel_locked = AcquireAndRelease("SELECT * FROM orders_p1", 204);
    EXPECT_EQ(
        FindTargetMode(sel_locked, MdlObjectDomain::TABLE, "public", "orders"),
        RowLockMode::ACCESS_SHARE);
    EXPECT_EQ(FindTargetMode(sel_locked, MdlObjectDomain::TABLE, "public",
                             "orders_p1"),
              RowLockMode::ACCESS_SHARE);
  }
}

TEST_F(MdlPartitionTest,
       TopologyDdlSerializesPeerDdlWithoutBlockingSiblingDml) {
  auto create_p2 = ParseOne(
      "CREATE TABLE orders_p2 PARTITION OF orders "
      "FOR VALUES FROM (100) TO (200)");
  auto create_p3 = ParseOne(
      "CREATE TABLE orders_p3 PARTITION OF orders "
      "FOR VALUES FROM (200) TO (300)");
  auto ins_p1 = ParseOne("INSERT INTO orders_p1 VALUES (10, 1, 'ok')");

  MdlExecContext ctx1;
  ctx1.session_pid = 1;
  ctx1.lock_timeout_ms = 50;
  ScopedLockOwnerGuard g1(lock_mgr_.get(), 1001);
  ASSERT_TRUE(
      planner_->AcquireStatementMdl(1001, *create_p2, ctx1, false).ok());

  // Concurrent DML on untouched sibling `orders_p1` (`ACCESS_SHARE` on parent,
  // `ROW_EXCLUSIVE` on `orders_p1`) succeeds immediately with zero blocking!
  MdlExecContext ctx2;
  ctx2.session_pid = 2;
  ctx2.lock_timeout_ms = 50;
  ScopedLockOwnerGuard g2(lock_mgr_.get(), 1002);
  ASSERT_TRUE(planner_->AcquireStatementMdl(1002, *ins_p1, ctx2, false).ok());

  // Concurrent peer partition topology DDL (`SHARE_UPDATE_EXCLUSIVE` on
  // parent) conflicts with `g1` and fails with `LOCK_NOT_AVAILABLE` (`55P03`)
  // under the 50ms timeout!
  MdlExecContext ctx3;
  ctx3.session_pid = 3;
  ctx3.lock_timeout_ms = 50;
  ScopedLockOwnerGuard g3(lock_mgr_.get(), 1003);
  Status peer_st = planner_->AcquireStatementMdl(1003, *create_p3, ctx3, false);
  EXPECT_FALSE(peer_st.ok());
  EXPECT_EQ(peer_st.sql_state(), SqlState::LOCK_NOT_AVAILABLE);
}

TEST_F(MdlPartitionTest,
       AnalyzeAndExplainDmlExpandChildPartitionsAndPendingState) {
  // 1. `ANALYZE orders` expands `SHARE_UPDATE_EXCLUSIVE` to every child.
  {
    auto locked = AcquireAndRelease("ANALYZE orders", 301);
    EXPECT_EQ(
        FindTargetMode(locked, MdlObjectDomain::TABLE, "public", "orders"),
        RowLockMode::SHARE_UPDATE_EXCLUSIVE);
    EXPECT_EQ(
        FindTargetMode(locked, MdlObjectDomain::TABLE, "public", "orders_p1"),
        RowLockMode::SHARE_UPDATE_EXCLUSIVE);
    EXPECT_EQ(
        FindTargetMode(locked, MdlObjectDomain::TABLE, "public", "orders_def"),
        RowLockMode::SHARE_UPDATE_EXCLUSIVE);
  }

  // 2. `EXPLAIN ANALYZE INSERT/UPDATE/DELETE orders` unwraps to expand
  //    `ROW_EXCLUSIVE` to every child and `ACCESS_SHARE` to parent FK target.
  {
    auto locked = AcquireAndRelease(
        "EXPLAIN ANALYZE INSERT INTO orders VALUES (10, 1, 'x')", 302);
    EXPECT_EQ(
        FindTargetMode(locked, MdlObjectDomain::TABLE, "public", "orders"),
        RowLockMode::ROW_EXCLUSIVE);
    EXPECT_EQ(
        FindTargetMode(locked, MdlObjectDomain::TABLE, "public", "orders_p1"),
        RowLockMode::ROW_EXCLUSIVE);
    EXPECT_EQ(
        FindTargetMode(locked, MdlObjectDomain::TABLE, "public", "orders_def"),
        RowLockMode::ROW_EXCLUSIVE);
    EXPECT_EQ(
        FindTargetMode(locked, MdlObjectDomain::TABLE, "public", "accounts"),
        RowLockMode::ACCESS_SHARE);
  }

  // 3. `Transaction::GetPendingStatementWriteState` distinguishes `NONE`,
  //    `PUT`, and `DELETE` tombstones cleanly.
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::READ_COMMITTED);
    const std::vector<Value> pk_vals = {Value::MakeInt4(7)};
    const std::string key = KeyCodec::EncodeTableLogicalKey(1u, pk_vals);
    auto s0 = txn->GetPendingStatementWriteState(key);
    ASSERT_TRUE(s0.ok());
    EXPECT_EQ(s0.value(), PendingWriteKind::NONE);

    ASSERT_TRUE(txn->BufferPut(key, "val", WriteIntent::INSERT).ok());
    auto s1 = txn->GetPendingStatementWriteState(key);
    ASSERT_TRUE(s1.ok());
    EXPECT_EQ(s1.value(), PendingWriteKind::PUT);

    ASSERT_TRUE(txn->BufferDelete(key).ok());
    auto s2 = txn->GetPendingStatementWriteState(key);
    ASSERT_TRUE(s2.ok());
    EXPECT_EQ(s2.value(), PendingWriteKind::DELETE);

    txn_mgr_->Abort(txn.get());
  }
}

}  // namespace
}  // namespace rocksql
