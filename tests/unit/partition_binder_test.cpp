// =============================================================================
// tests/unit/partition_binder_test.cpp — Declarative Partitioning Binder Tests
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "parser/parser.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

class PartitionBinderTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto ts = std::chrono::steady_clock::now().time_since_epoch().count();
    dir_ = std::filesystem::temp_directory_path() /
           ("rocksql_part_binder_" + std::to_string(ts));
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
  }

  void TearDown() override {
    txn_mgr_.reset();
    catalog_.reset();
    engine_.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  Result<std::unique_ptr<ast::Statement>> ParseOne(std::string_view sql) {
    auto res = Parser::Parse(sql);
    if (!res.ok()) {
      return res.status();
    }
    if (res.value().size() != 1u || res.value()[0] == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR, "expected 1 statement");
    }
    return std::move(res.value()[0]);
  }

  Result<std::unique_ptr<BoundStatement>> BindSql(std::string_view sql) {
    auto stmt_res = ParseOne(sql);
    if (!stmt_res.ok()) {
      return stmt_res.status();
    }
    return Binder::Bind(*stmt_res.value(), catalog_->View());
  }

  // Helper to commit a mutated `TableCatalogEntry` into `catalog_` so binder
  // tests can exercise real persisted partitioned parents, children, and linked
  // indexes before Task 6's `CreateTableInTxn` / `DdlPartitionExecutor` lands.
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

  std::shared_ptr<const TableCatalogEntry> CreatePersistedTable(
      const CreateTableRequest& req) {
    auto txn = txn_mgr_->Begin(IsolationLevel::READ_COMMITTED);
    auto create_res = catalog_->CreateTableInTxn(req, txn.get());
    EXPECT_TRUE(create_res.ok()) << create_res.status().message();
    EXPECT_TRUE(txn_mgr_->Commit(txn.get(), catalog_.get()).ok());
    return catalog_->GetTable(req.schema_name, req.table_name).value();
  }

  std::shared_ptr<const TableCatalogEntry> CreateTableFromSql(
      std::string_view sql) {
    auto res = BindSql(sql);
    EXPECT_TRUE(res.ok()) << sql << " -> " << res.status().message();
    const auto& ct = static_cast<const BoundCreateTable&>(*res.value());
    return CreatePersistedTable(ct.request);
  }

  std::shared_ptr<const TableCatalogEntry> CreatePersistedRangeParent(
      const std::string& name, bool with_identity = false,
      bool with_replica = false) {
    CreateTableRequest req;
    req.table_name = name;
    ColumnDef id_col(0, "id", LogicalType{TypeId::INT4}, /*nullable=*/false);
    req.columns = {
        id_col,
        ColumnDef(1, "ts", LogicalType{TypeId::INT4}, /*nullable=*/false),
        ColumnDef(2, "val", LogicalType{TypeId::TEXT}, /*nullable=*/true),
    };
    req.pk_column_names = {"ts", "id"};
    auto created = CreatePersistedTable(req);
    EXPECT_NE(created, nullptr);

    TableCatalogEntry parent = *created;
    if (with_identity) {
      parent.columns[0].identity = IdentityKind::ALWAYS;
      parent.columns[0].identity_seq_id = 777;
    }
    parent.is_partitioned = true;
    parent.partition_spec = PartitionSpec{PartitionStrategy::RANGE, {1}};
    parent.check_constraints.push_back(
        CheckConstraintDef{"chk_pos", "ts >= 0", /*is_inherited=*/false});
    if (with_replica) {
      parent.columnar_mode = ColumnarStorageMode::REPLICA;
      ColumnarStorageOptions opts;
      opts.compression = ColumnarCompression::LZ4;
      opts.row_group_target_rows = 32768;
      parent.columnar_options = opts;
    }
    CommitTableOverlay(std::move(parent));
    return catalog_->GetTable("public", name).value();
  }

  std::filesystem::path dir_;
  std::unique_ptr<RocksEngine> engine_;
  std::unique_ptr<TxnManager> txn_mgr_;
  std::unique_ptr<Catalog> catalog_;
};

TEST_F(PartitionBinderTest, ValidatesStorageModesConflictsAndStage1AGates) {
  // Valid Stage 1A modes (`none`, `replica`).
  {
    auto res = BindSql(
        "CREATE TABLE t_rep (a INT) WITH (columnar_mode = 'replica', "
        "columnar_compression = 'lz4')");
    ASSERT_TRUE(res.ok()) << res.status().message();
    const auto& ct = static_cast<const BoundCreateTable&>(*res.value());
    EXPECT_EQ(ct.request.columnar_mode, ColumnarStorageMode::REPLICA);
    ASSERT_TRUE(ct.request.columnar_options.has_value());
    EXPECT_EQ(ct.request.columnar_options->compression,
              ColumnarCompression::LZ4);
    EXPECT_FALSE(ct.request.columnar_replica.has_value());
  }

  // Removed legacy SQL `columnar_replica` option is rejected with `22023` in
  // `CREATE TABLE`, `ALTER TABLE ... SET`, and `ALTER TABLE ... RESET`.
  {
    auto res =
        BindSql("CREATE TABLE t_legacy (a INT) WITH (columnar_replica = on)");
    EXPECT_EQ(res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
    EXPECT_NE(res.status().message().find("unrecognized parameter"),
              std::string::npos)
        << res.status().message();
  }
  {
    auto set_ast =
        Parser::Parse("ALTER TABLE t_rep SET (columnar_replica = on)");
    ASSERT_TRUE(set_ast.ok()) << set_ast.status().message();
    const auto& set_stmt =
        static_cast<const ast::AlterTableStmt&>(*set_ast.value()[0]);
    auto set_res = Binder::BindTableStorageOptions(
        set_stmt.actions[0].storage_options, /*is_reset=*/false);
    EXPECT_EQ(set_res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
    EXPECT_NE(set_res.status().message().find("unrecognized parameter"),
              std::string::npos)
        << set_res.status().message();

    auto reset_ast =
        Parser::Parse("ALTER TABLE t_rep RESET (columnar_replica)");
    ASSERT_TRUE(reset_ast.ok()) << reset_ast.status().message();
    const auto& reset_stmt =
        static_cast<const ast::AlterTableStmt&>(*reset_ast.value()[0]);
    auto reset_res = Binder::BindTableStorageOptions(
        reset_stmt.actions[0].storage_options, /*is_reset=*/true);
    EXPECT_EQ(reset_res.status().sql_state(),
              SqlState::INVALID_PARAMETER_VALUE);
    EXPECT_NE(reset_res.status().message().find("unrecognized parameter"),
              std::string::npos)
        << reset_res.status().message();
  }

  // Removed `columnar_replica` combined with `columnar_mode` or `USING pax` ->
  // 22023.
  EXPECT_EQ(BindSql("CREATE TABLE t_bad (a INT) "
                    "WITH (columnar_replica = on, columnar_mode = 'none')")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  EXPECT_EQ(BindSql("CREATE TABLE t_bad2 (a INT) USING pax "
                    "WITH (columnar_replica = on)")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // Unknown access method -> 42704.
  EXPECT_EQ(BindSql("CREATE TABLE t_bad3 (a INT) USING bogus_am")
                .status()
                .sql_state(),
            SqlState::UNDEFINED_OBJECT);

  // Stage 2A `columnar_order_by`, Stage 2B `TIERED`, and Stage 2C `USING pax`
  // (`APPEND_ONLY`) are live. Standalone non-partitioned `TIERED` rejects with
  // `22023`.
  {
    auto res = BindSql(
        "CREATE TABLE t_2a (ts INT) "
        "WITH (columnar_mode = 'replica', columnar_order_by = 'ts')");
    ASSERT_TRUE(res.ok()) << res.status().message();
    const auto& ct = static_cast<const BoundCreateTable&>(*res.value());
    ASSERT_TRUE(ct.request.columnar_options.has_value());
    EXPECT_EQ(ct.request.columnar_options->order_by_col_ids,
              (std::vector<uint32_t>{ct.request.columns[0].col_id}));
    EXPECT_EQ(ct.request.columnar_options->order_by_desc,
              (std::vector<bool>{false}));
  }
  EXPECT_EQ(BindSql("CREATE TABLE t_2b (ts INT) "
                    "WITH (columnar_mode = 'tiered')")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  {
    auto res = BindSql("CREATE TABLE t_2c (ts INT) USING pax");
    ASSERT_TRUE(res.ok()) << res.status().message();
    const auto& ct = static_cast<const BoundCreateTable&>(*res.value());
    EXPECT_EQ(ct.request.columnar_mode, ColumnarStorageMode::APPEND_ONLY);
  }
}

TEST_F(PartitionBinderTest, ValidatesColumnarOrderBySpecAndErrorMatrix) {
  // Valid multi-column spec with unquoted, quoted mixed-case, ASC, DESC.
  {
    auto res = BindSql(
        "CREATE TABLE t_ob (id INT, \"DeviceId\" TEXT, ts BIGINT, val DOUBLE "
        "PRECISION) WITH (columnar_mode = 'replica', "
        "columnar_order_by = '\"DeviceId\" ASC, TS desc, id')");
    ASSERT_TRUE(res.ok()) << res.status().message();
    const auto& ct = static_cast<const BoundCreateTable&>(*res.value());
    ASSERT_TRUE(ct.request.columnar_options.has_value());
    const auto& opts = *ct.request.columnar_options;
    ASSERT_EQ(opts.order_by_col_ids.size(), 3u);
    EXPECT_EQ(opts.order_by_col_ids[0], ct.request.columns[1].col_id);
    EXPECT_EQ(opts.order_by_col_ids[1], ct.request.columns[2].col_id);
    EXPECT_EQ(opts.order_by_col_ids[2], ct.request.columns[0].col_id);
    EXPECT_EQ(opts.order_by_desc, (std::vector<bool>{false, true, false}));
  }

  // `columnar_order_by` without columnar mode -> 22023.
  EXPECT_EQ(BindSql("CREATE TABLE t_none (a INT) "
                    "WITH (columnar_order_by = 'a')")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // Unknown column -> 42703 (`UNDEFINED_COLUMN`).
  EXPECT_EQ(
      BindSql("CREATE TABLE t_unk (a INT) "
              "WITH (columnar_mode = 'replica', columnar_order_by = 'nope')")
          .status()
          .sql_state(),
      SqlState::UNDEFINED_COLUMN);

  // Duplicate column -> 22023.
  EXPECT_EQ(BindSql("CREATE TABLE t_dup (a INT, b INT) "
                    "WITH (columnar_mode = 'replica', "
                    "columnar_order_by = 'a, A DESC')")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // Empty / whitespace / trailing comma / NULLS FIRST -> 22023.
  EXPECT_EQ(BindSql("CREATE TABLE t_e1 (a INT) "
                    "WITH (columnar_mode = 'replica', columnar_order_by = '')")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(
      BindSql("CREATE TABLE t_e2 (a INT) "
              "WITH (columnar_mode = 'replica', columnar_order_by = '   ')")
          .status()
          .sql_state(),
      SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(
      BindSql("CREATE TABLE t_e3 (a INT) "
              "WITH (columnar_mode = 'replica', columnar_order_by = 'a, ')")
          .status()
          .sql_state(),
      SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(BindSql("CREATE TABLE t_e4 (a INT) "
                    "WITH (columnar_mode = 'replica', "
                    "columnar_order_by = 'a DESC NULLS FIRST')")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // Non-orderable types (`JSONB`, `GEOMETRY`, `VECTOR`, `INT[]`) -> 22023.
  EXPECT_EQ(BindSql("CREATE TABLE t_j (j JSONB) "
                    "WITH (columnar_mode = 'replica', columnar_order_by = 'j')")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(BindSql("CREATE TABLE t_g (g GEOMETRY) "
                    "WITH (columnar_mode = 'replica', columnar_order_by = 'g')")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(BindSql("CREATE TABLE t_v (v VECTOR(4)) "
                    "WITH (columnar_mode = 'replica', columnar_order_by = 'v')")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(BindSql("CREATE TABLE t_a (a INT[]) "
                    "WITH (columnar_mode = 'replica', columnar_order_by = 'a')")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // > 32 columns in `columnar_order_by` -> 22023.
  {
    std::string cols_sql;
    std::string ob_sql;
    for (int i = 0; i < 33; ++i) {
      if (i > 0) {
        cols_sql += ", ";
        ob_sql += ", ";
      }
      cols_sql += "c" + std::to_string(i) + " INT";
      ob_sql += "c" + std::to_string(i);
    }
    EXPECT_EQ(
        BindSql("CREATE TABLE t_33 (" + cols_sql +
                ") WITH (columnar_mode = 'replica', columnar_order_by = '" +
                ob_sql + "')")
            .status()
            .sql_state(),
        SqlState::INVALID_PARAMETER_VALUE);
  }
}

TEST_F(PartitionBinderTest, ValidatesPartitionByKeyRulesAndConstraints) {
  // Valid RANGE parent with PK containing partition key.
  {
    auto res = BindSql(
        "CREATE TABLE ev (ts INT, id INT, PRIMARY KEY (ts, id), "
        "UNIQUE (ts, id)) PARTITION BY RANGE (ts)");
    ASSERT_TRUE(res.ok()) << res.status().message();
    const auto& ct = static_cast<const BoundCreateTable&>(*res.value());
    EXPECT_TRUE(ct.request.is_partitioned);
    ASSERT_TRUE(ct.request.partition_spec.has_value());
    EXPECT_EQ(ct.request.partition_spec->strategy, PartitionStrategy::RANGE);
    ASSERT_EQ(ct.request.partition_spec->key_col_ids.size(), 1u);
    EXPECT_EQ(ct.request.partition_spec->key_col_ids[0], 0u);
  }

  // PK missing partition key -> 0A000.
  EXPECT_EQ(BindSql("CREATE TABLE ev_bad_pk (ts INT, id INT PRIMARY KEY) "
                    "PARTITION BY RANGE (ts)")
                .status()
                .sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);

  // UNIQUE missing partition key -> 0A000.
  EXPECT_EQ(BindSql("CREATE TABLE ev_bad_uq (ts INT, id INT UNIQUE) "
                    "PARTITION BY RANGE (ts)")
                .status()
                .sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);

  // LIST with 2 key columns -> 0A000.
  EXPECT_EQ(BindSql("CREATE TABLE ev_bad_list (a INT, b INT) "
                    "PARTITION BY LIST (a, b)")
                .status()
                .sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);

  // Ineligible partition key type (`JSONB`) -> 42804.
  EXPECT_EQ(BindSql("CREATE TABLE ev_bad_type (j JSONB) PARTITION BY HASH (j)")
                .status()
                .sql_state(),
            SqlState::DATATYPE_MISMATCH);

  // Incoming FK referencing partitioned parent -> 0A000.
  auto parent = CreatePersistedRangeParent("p_parent");
  ASSERT_NE(parent, nullptr);
  EXPECT_EQ(BindSql("CREATE TABLE child_ref (ts INT, id INT, "
                    "FOREIGN KEY (ts, id) REFERENCES p_parent (ts, id))")
                .status()
                .sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);
}

TEST_F(PartitionBinderTest,
       BindsPartitionOfInheritingSchemaClearingIdentityAndCheckingBounds) {
  auto parent = CreatePersistedRangeParent("events", /*with_identity=*/true,
                                           /*with_replica=*/true);
  ASSERT_NE(parent, nullptr);

  // Valid child partition: inherits columns/col_ids/PK/CHECK/replica template,
  // clears IDENTITY on child, applies `WITH OPTIONS NOT NULL`.
  {
    auto res = BindSql(
        "CREATE TABLE events_p1 PARTITION OF events "
        "(val WITH OPTIONS NOT NULL) "
        "FOR VALUES FROM (0) TO (100)");
    ASSERT_TRUE(res.ok()) << res.status().message();
    const auto& ct = static_cast<const BoundCreateTable&>(*res.value());
    EXPECT_FALSE(ct.request.is_partitioned);
    EXPECT_EQ(ct.request.parent_table_id, parent->table_id);
    EXPECT_TRUE(ct.request.preserve_column_ids);
    ASSERT_EQ(ct.request.columns.size(), 3u);
    EXPECT_EQ(ct.request.columns[0].identity, IdentityKind::NONE);
    EXPECT_EQ(ct.request.columns[0].identity_seq_id, 0u);
    EXPECT_FALSE(ct.request.columns[2].nullable);
    EXPECT_EQ(ct.request.columnar_mode, ColumnarStorageMode::REPLICA);
    ASSERT_TRUE(ct.request.columnar_options.has_value());
    EXPECT_EQ(ct.request.columnar_options->compression,
              ColumnarCompression::LZ4);
    EXPECT_FALSE(ct.request.columnar_replica.has_value());
    ASSERT_EQ(ct.request.check_constraints.size(), 1u);
    EXPECT_TRUE(ct.request.check_constraints[0].is_inherited);
    ASSERT_TRUE(ct.request.partition_bound.has_value());
    EXPECT_FALSE(ct.request.partition_bound->is_default);
  }

  // Child overrides columnar_mode to 'none' within {NONE, REPLICA} family.
  {
    auto res = BindSql(
        "CREATE TABLE events_p2 PARTITION OF events "
        "FOR VALUES FROM (100) TO (200) WITH (columnar_mode = 'none')");
    ASSERT_TRUE(res.ok()) << res.status().message();
    const auto& ct = static_cast<const BoundCreateTable&>(*res.value());
    EXPECT_EQ(ct.request.columnar_mode, ColumnarStorageMode::NONE);
    EXPECT_FALSE(ct.request.columnar_options.has_value());
    EXPECT_FALSE(ct.request.columnar_replica.has_value());
  }

  // Inverted RANGE bound `[100, 50)` rejected (`42P17`).
  EXPECT_EQ(BindSql("CREATE TABLE events_inv PARTITION OF events "
                    "FOR VALUES FROM (100) TO (50)")
                .status()
                .sql_state(),
            SqlState::INVALID_OBJECT_DEFINITION);

  // NULL in RANGE bound rejected (`42P17`).
  EXPECT_EQ(BindSql("CREATE TABLE events_null PARTITION OF events "
                    "FOR VALUES FROM (NULL) TO (50)")
                .status()
                .sql_state(),
            SqlState::INVALID_OBJECT_DEFINITION);

  // Cross-schema partition rejected (`0A000`).
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::READ_COMMITTED);
    ASSERT_TRUE(
        catalog_->CreateSchemaInTxn("other_sch", false, txn.get()).ok());
    ASSERT_TRUE(txn_mgr_->Commit(txn.get(), catalog_.get()).ok());
  }
  EXPECT_EQ(BindSql("CREATE TABLE other_sch.events_x PARTITION OF events "
                    "FOR VALUES FROM (0) TO (10)")
                .status()
                .sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);

  // Unknown column in child WITH OPTIONS rejected by binder (`42P16`).
  EXPECT_EQ(BindSql("CREATE TABLE events_newcol PARTITION OF events "
                    "(extra WITH OPTIONS NOT NULL) FOR VALUES FROM (0) TO (10)")
                .status()
                .sql_state(),
            SqlState::INVALID_TABLE_DEFINITION);
}

TEST_F(PartitionBinderTest,
       EnforcesAttachParityAlterGuardsIndexGuardsAndStage1AParentGate) {
  auto parent = CreatePersistedRangeParent("metrics");
  ASSERT_NE(parent, nullptr);

  // Create a standalone table with shifted `col_id`s (10, 20, 30) matching
  // parent's ordinal `(name, type)` and PK exactly -> `ValidateAttachPartition`
  // MUST succeed!
  CreateTableRequest standalone_req;
  standalone_req.table_name = "metrics_stage";
  standalone_req.columns = {
      ColumnDef(0, "id", LogicalType{TypeId::INT4}, /*nullable=*/false),
      ColumnDef(1, "ts", LogicalType{TypeId::INT4}, /*nullable=*/false),
      ColumnDef(2, "val", LogicalType{TypeId::TEXT}, /*nullable=*/true),
  };
  standalone_req.pk_column_names = {"ts", "id"};
  auto created_stage = CreatePersistedTable(standalone_req);
  ASSERT_NE(created_stage, nullptr);
  TableCatalogEntry shifted = *created_stage;
  shifted.columns[0].col_id = 10;
  shifted.columns[1].col_id = 20;
  shifted.columns[2].col_id = 30;
  shifted.next_col_id = 31;
  CommitTableOverlay(shifted);
  auto child_entry = catalog_->GetTable("public", "metrics_stage").value();

  auto attach_stmt_res = ParseOne(
      "ALTER TABLE metrics ATTACH PARTITION metrics_stage "
      "FOR VALUES FROM (0) TO (100)");
  ASSERT_TRUE(attach_stmt_res.ok());
  const auto& attach_stmt =
      static_cast<const ast::AlterTableStmt&>(*attach_stmt_res.value());
  ASSERT_EQ(attach_stmt.actions.size(), 1u);
  ASSERT_TRUE(attach_stmt.actions[0].partition_bound.has_value());

  auto attach_bound = Binder::ValidateAttachPartition(
      *parent, *child_entry, *attach_stmt.actions[0].partition_bound,
      catalog_->View());
  ASSERT_TRUE(attach_bound.ok()) << attach_bound.status().message();

  // Stage 1B enables all partitioned parent access paths: `SELECT`, `INSERT`,
  // `UPDATE`, `DELETE`, and `ANALYZE`.
  EXPECT_TRUE(BindSql("SELECT * FROM metrics").ok());
  EXPECT_TRUE(BindSql("INSERT INTO metrics VALUES (1, 10, 'a')").ok());
  EXPECT_TRUE(BindSql("UPDATE metrics SET val = 'b'").ok());
  EXPECT_TRUE(BindSql("DELETE FROM metrics").ok());
  EXPECT_TRUE(BindSql("ANALYZE metrics").ok());

  // `CREATE UNIQUE INDEX ON parent` missing partition key -> 0A000; including
  // partition key -> OK!
  EXPECT_EQ(BindSql("CREATE UNIQUE INDEX uq_bad ON metrics (id)")
                .status()
                .sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_TRUE(BindSql("CREATE UNIQUE INDEX uq_ok ON metrics (ts, id)").ok());

  // Linked child index (`parent_index_id != 0`) cannot be dropped directly ->
  // 2BP01.
  TableCatalogEntry attached = *child_entry;
  attached.parent_table_id = parent->table_id;
  attached.partition_bound = attach_bound.value();
  IndexCatalogEntry linked_idx;
  linked_idx.index_id = 9001;
  linked_idx.schema_name = "public";
  linked_idx.index_name = "metrics_stage_val_idx";
  linked_idx.table_id = attached.table_id;
  linked_idx.key_columns = {IndexColumnDef{2, false}};
  linked_idx.parent_index_id = 500;
  attached.indexes.push_back(linked_idx);
  CommitTableOverlay(std::move(attached));

  EXPECT_EQ(BindSql("DROP INDEX metrics_stage_val_idx").status().sql_state(),
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST);

  // Child structural ALTER guard (`ADD COLUMN` -> 42809) & parent `ADD PK`
  // guard (`0A000`).
  auto child_now = catalog_->GetTable("public", "metrics_stage").value();
  auto alter_child = ParseOne("ALTER TABLE metrics_stage ADD COLUMN z INT");
  ASSERT_TRUE(alter_child.ok());
  const auto& ac =
      static_cast<const ast::AlterTableStmt&>(*alter_child.value());
  EXPECT_EQ(Binder::ValidateAlterPartitionedTableAction(
                *child_now, ac.actions[0], catalog_->View())
                .sql_state(),
            SqlState::WRONG_OBJECT_TYPE);

  auto alter_parent = ParseOne("ALTER TABLE metrics ADD PRIMARY KEY (ts, id)");
  ASSERT_TRUE(alter_parent.ok());
  const auto& ap =
      static_cast<const ast::AlterTableStmt&>(*alter_parent.value());
  EXPECT_EQ(Binder::ValidateAlterPartitionedTableAction(*parent, ap.actions[0],
                                                        catalog_->View())
                .sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);
}

TEST_F(PartitionBinderTest, ValidatesStage1CPartitionLifecyclePolicyOptions) {
  // 1. Valid temporal policy (`TIMESTAMPTZ` + `partition_interval` +
  //    `retention` + `partition_precreate`).
  {
    auto res = BindSql(
        "CREATE TABLE ts_ev (ts TIMESTAMPTZ NOT NULL, v TEXT) "
        "PARTITION BY RANGE (ts) "
        "WITH (partition_interval = '1 day', retention = '30 days', "
        "partition_precreate = 4)");
    ASSERT_TRUE(res.ok()) << res.status().message();
    const auto& ct = static_cast<const BoundCreateTable&>(*res.value());
    ASSERT_TRUE(ct.request.partition_policy.has_value());
    EXPECT_TRUE(ct.request.partition_policy->partition_interval.is_set);
    EXPECT_TRUE(
        ct.request.partition_policy->partition_interval.is_time_interval);
    EXPECT_EQ(
        ct.request.partition_policy->partition_interval.time_interval.days, 1);
    EXPECT_TRUE(ct.request.partition_policy->retention.is_set);
    EXPECT_EQ(ct.request.partition_policy->retention.time_interval.days, 30);
    EXPECT_EQ(ct.request.partition_policy->auto_create_lookahead, 4u);
  }

  // 2. Valid integer `partition_interval` in BOTH string and integer literal
  //    forms (`INT4` & `INT8`).
  {
    auto res_str = BindSql(
        "CREATE TABLE i4_ev (id INT NOT NULL) PARTITION BY RANGE (id) "
        "WITH (partition_interval = '1000')");
    ASSERT_TRUE(res_str.ok()) << res_str.status().message();
    const auto& ct = static_cast<const BoundCreateTable&>(*res_str.value());
    ASSERT_TRUE(ct.request.partition_policy.has_value());
    EXPECT_FALSE(
        ct.request.partition_policy->partition_interval.is_time_interval);
    EXPECT_EQ(ct.request.partition_policy->partition_interval.int64_step, 1000);

    auto res_int = BindSql(
        "CREATE TABLE i8_ev (id BIGINT NOT NULL) PARTITION BY RANGE (id) "
        "WITH (partition_interval = 50000)");
    ASSERT_TRUE(res_int.ok()) << res_int.status().message();
    const auto& ct8 = static_cast<const BoundCreateTable&>(*res_int.value());
    EXPECT_EQ(ct8.request.partition_policy->partition_interval.int64_step,
              50000);
  }

  // 3. `retention` alone (without `partition_interval`) is valid for manually
  //    partitioned temporal RANGE tables.
  {
    auto res = BindSql(
        "CREATE TABLE manual_ts (d DATE NOT NULL) PARTITION BY RANGE (d) "
        "WITH (retention = '90 days')");
    ASSERT_TRUE(res.ok()) << res.status().message();
    const auto& ct = static_cast<const BoundCreateTable&>(*res.value());
    ASSERT_TRUE(ct.request.partition_policy.has_value());
    EXPECT_FALSE(ct.request.partition_policy->partition_interval.is_set);
    EXPECT_TRUE(ct.request.partition_policy->retention.is_set);
  }

  // 4. Reject invalid targets & option combinations (`22023`).
  EXPECT_EQ(BindSql("CREATE TABLE non_part (ts TIMESTAMPTZ) "
                    "WITH (partition_interval = '1 day')")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(BindSql("CREATE TABLE list_part (k INT) PARTITION BY LIST (k) "
                    "WITH (partition_interval = '10')")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(BindSql("CREATE TABLE hash_part (k INT) PARTITION BY HASH (k) "
                    "WITH (partition_interval = '10')")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(BindSql("CREATE TABLE multi_range (a INT, b INT) "
                    "PARTITION BY RANGE (a, b) "
                    "WITH (partition_interval = '10')")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(BindSql("CREATE TABLE txt_range (s TEXT) PARTITION BY RANGE (s) "
                    "WITH (partition_interval = '1 day')")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(BindSql("CREATE TABLE int_ret (k INT) PARTITION BY RANGE (k) "
                    "WITH (retention = '7 days')")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(BindSql("CREATE TABLE int_pre (k INT) PARTITION BY RANGE (k) "
                    "WITH (partition_precreate = 2)")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(BindSql("CREATE TABLE bad_pre (ts TIMESTAMPTZ) "
                    "PARTITION BY RANGE (ts) WITH (partition_precreate = 33)")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(BindSql("CREATE TABLE bad_mix (ts TIMESTAMPTZ) "
                    "PARTITION BY RANGE (ts) "
                    "WITH (partition_interval = '1 month 2 days')")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(BindSql("CREATE TABLE bad_date_subday (d DATE) "
                    "PARTITION BY RANGE (d) "
                    "WITH (partition_interval = '12 hours')")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // 5. Mutual exclusion: `CREATE TABLE ... PARTITION OF parent DEFAULT` fails
  //    with `22023` when parent has `partition_interval` enabled.
  auto auto_parent_bound = BindSql(
      "CREATE TABLE auto_ev (ts INT NOT NULL, id INT NOT NULL, "
      "PRIMARY KEY (ts, id)) PARTITION BY RANGE (ts) "
      "WITH (partition_interval = '100')");
  ASSERT_TRUE(auto_parent_bound.ok()) << auto_parent_bound.status().message();
  auto auto_parent = CreatePersistedTable(
      static_cast<const BoundCreateTable&>(*auto_parent_bound.value()).request);
  ASSERT_NE(auto_parent, nullptr);

  EXPECT_EQ(BindSql("CREATE TABLE auto_ev_def PARTITION OF auto_ev DEFAULT")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
}

TEST_F(PartitionBinderTest, ValidatesTieredStorageModeOptionsAndErrorMatrix) {
  // 1. Valid `TIERED` partitioned parent with `hot_replica`, `order_by`,
  //    `columnar_tier_after`, and `retention >= columnar_tier_after`.
  auto valid_res = BindSql(
      "CREATE TABLE tiered_metrics ("
      "  device_id INT NOT NULL,"
      "  ts TIMESTAMPTZ NOT NULL,"
      "  val DOUBLE PRECISION,"
      "  PRIMARY KEY (ts, device_id)"
      ") PARTITION BY RANGE (ts) WITH ("
      "  columnar_mode = 'tiered',"
      "  columnar_hot_replica = on,"
      "  columnar_order_by = 'device_id, ts DESC',"
      "  columnar_compression = 'lz4',"
      "  columnar_tier_after = '7 days',"
      "  retention = '30 days'"
      ")");
  ASSERT_TRUE(valid_res.ok()) << valid_res.status().message();
  const auto& parent_ct =
      static_cast<const BoundCreateTable&>(*valid_res.value());
  EXPECT_EQ(parent_ct.request.columnar_mode, ColumnarStorageMode::TIERED);
  ASSERT_TRUE(parent_ct.request.columnar_options.has_value());
  EXPECT_TRUE(parent_ct.request.columnar_options->hot_replica);
  EXPECT_EQ(parent_ct.request.columnar_options->compression,
            ColumnarCompression::LZ4);
  EXPECT_FALSE(parent_ct.request.columnar_replica.has_value());
  ASSERT_TRUE(parent_ct.request.partition_policy.has_value());
  EXPECT_TRUE(parent_ct.request.partition_policy->tier_after.is_set);
  EXPECT_TRUE(parent_ct.request.partition_policy->retention.is_set);

  auto parent = CreatePersistedTable(parent_ct.request);
  ASSERT_NE(parent, nullptr);

  // 2. Child inherits `TIERED`, starts `HOT`, allocates dedicated
  //    `pax_ledger_artifact_id` strictly distinct from `replica_id`.
  auto child_bind = BindSql(
      "CREATE TABLE tiered_metrics_p1 PARTITION OF tiered_metrics "
      "FOR VALUES FROM ('2026-01-01 00:00:00+00') "
      "TO ('2026-02-01 00:00:00+00')");
  ASSERT_TRUE(child_bind.ok()) << child_bind.status().message();
  auto child = CreatePersistedTable(
      static_cast<const BoundCreateTable&>(*child_bind.value()).request);
  ASSERT_NE(child, nullptr);
  EXPECT_EQ(child->columnar_mode, ColumnarStorageMode::TIERED);
  EXPECT_EQ(child->storage_tier, PartitionStorageTier::HOT);
  EXPECT_NE(child->pax_ledger_artifact_id, 0u);
  ASSERT_TRUE(child->columnar_replica.has_value());
  EXPECT_NE(child->columnar_replica->replica_id, 0u);
  EXPECT_NE(child->pax_ledger_artifact_id, child->columnar_replica->replica_id);

  // 3. Invalid parameter combinations (`22023`).
  EXPECT_EQ(BindSql("CREATE TABLE t_conflict (ts TIMESTAMPTZ, id INT, "
                    "PRIMARY KEY (ts, id)) PARTITION BY RANGE (ts) "
                    "WITH (columnar_mode = 'tiered', columnar_replica = on)")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(BindSql("CREATE TABLE t_hot_only (ts TIMESTAMPTZ, id INT) "
                    "PARTITION BY RANGE (ts) WITH (columnar_hot_replica = on)")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(BindSql("CREATE TABLE t_tier_in_create (ts TIMESTAMPTZ, id INT) "
                    "PARTITION BY RANGE (ts) "
                    "WITH (columnar_mode = 'tiered', columnar_tier = 'cold')")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(BindSql("CREATE TABLE t_ta_non_tiered (ts TIMESTAMPTZ) "
                    "PARTITION BY RANGE (ts) "
                    "WITH (columnar_tier_after = '7 days')")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(BindSql("CREATE TABLE t_ta_int (k INT) PARTITION BY RANGE (k) "
                    "WITH (columnar_mode = 'tiered', "
                    "columnar_tier_after = '7 days')")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(BindSql("CREATE TABLE t_ret_lt_ta (ts TIMESTAMPTZ) "
                    "PARTITION BY RANGE (ts) "
                    "WITH (columnar_mode = 'tiered', "
                    "columnar_tier_after = '14 days', retention = '7 days')")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // 4. Non-PK `UNIQUE` and `CREATE INDEX` rejected on `TIERED` (`0A000`).
  EXPECT_EQ(BindSql("CREATE TABLE t_uq (ts TIMESTAMPTZ, id INT, "
                    "UNIQUE (ts, id)) PARTITION BY RANGE (ts) "
                    "WITH (columnar_mode = 'tiered')")
                .status()
                .sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(BindSql("CREATE INDEX idx_parent ON tiered_metrics (val)")
                .status()
                .sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(BindSql("CREATE INDEX idx_child ON tiered_metrics_p1 (val)")
                .status()
                .sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);

  // 5. `ValidateAlterPartitionedTableAction` guards (`columnar_tier` target,
  //    combined options, and `ADD UNIQUE`).
  {
    ast::AlterTableAction set_tier;
    set_tier.kind = ast::AlterTableActionKind::SET_RELOPTIONS;
    ast::TableStorageOption opt;
    opt.key = "columnar_tier";
    opt.value_kind = ast::TableStorageOption::ValueKind::STRING;
    opt.str_val = "cold";
    set_tier.storage_options.push_back(opt);

    // Parent cannot set `columnar_tier` (`22023`).
    EXPECT_EQ(Binder::ValidateAlterPartitionedTableAction(*parent, set_tier,
                                                          catalog_->View())
                  .sql_state(),
              SqlState::INVALID_PARAMETER_VALUE);
    // Child with single `columnar_tier` option passes binder validation.
    EXPECT_TRUE(Binder::ValidateAlterPartitionedTableAction(*child, set_tier,
                                                            catalog_->View())
                    .ok());

    // Combined with another option -> `0A000`.
    ast::TableStorageOption opt2;
    opt2.key = "columnar_compression";
    opt2.value_kind = ast::TableStorageOption::ValueKind::STRING;
    opt2.str_val = "zstd";
    set_tier.storage_options.push_back(opt2);
    EXPECT_EQ(Binder::ValidateAlterPartitionedTableAction(*child, set_tier,
                                                          catalog_->View())
                  .sql_state(),
              SqlState::FEATURE_NOT_SUPPORTED);

    // `ADD UNIQUE` on `TIERED` parent or child -> `0A000`.
    ast::AlterTableAction add_uq;
    add_uq.kind = ast::AlterTableActionKind::ADD_UNIQUE;
    add_uq.unique_spec.columns = {"ts", "device_id"};
    EXPECT_EQ(Binder::ValidateAlterPartitionedTableAction(*parent, add_uq,
                                                          catalog_->View())
                  .sql_state(),
              SqlState::FEATURE_NOT_SUPPORTED);
    EXPECT_EQ(Binder::ValidateAlterPartitionedTableAction(*child, add_uq,
                                                          catalog_->View())
                  .sql_state(),
              SqlState::FEATURE_NOT_SUPPORTED);
  }

  // 6. `ValidateAttachPartition` (rejects indexed child `0A000`) and
  //    `ValidateDetachPartition` (rejects `COLD` child `0A000`).
  {
    CreateTableRequest stage_req;
    stage_req.table_name = "tiered_attach_stage";
    stage_req.columns = {
        ColumnDef(0, "device_id", LogicalType{TypeId::INT4},
                  /*nullable=*/false),
        ColumnDef(1, "ts", LogicalType{TypeId::TIMESTAMPTZ},
                  /*nullable=*/false),
        ColumnDef(2, "val", LogicalType{TypeId::FLOAT8}, /*nullable=*/true),
    };
    stage_req.pk_column_names = {"ts", "device_id"};
    auto stage = CreatePersistedTable(stage_req);
    ASSERT_NE(stage, nullptr);

    auto attach_ast = Parser::Parse(
        "ALTER TABLE tiered_metrics ATTACH PARTITION tiered_attach_stage "
        "FOR VALUES FROM ('2026-03-01 00:00:00+00') "
        "TO ('2026-04-01 00:00:00+00')");
    ASSERT_TRUE(attach_ast.ok()) << attach_ast.status().message();
    const auto& alter_stmt =
        static_cast<const ast::AlterTableStmt&>(*attach_ast.value()[0]);
    ASSERT_TRUE(alter_stmt.actions[0].partition_bound.has_value());

    // Clean standalone child passes `ValidateAttachPartition`.
    EXPECT_TRUE(Binder::ValidateAttachPartition(
                    *parent, *stage, *alter_stmt.actions[0].partition_bound,
                    catalog_->View())
                    .ok());

    // Child with any secondary index -> `0A000`.
    TableCatalogEntry indexed_stage = *stage;
    indexed_stage.indexes.emplace_back(
        /*iid=*/99, indexed_stage.table_id, indexed_stage.schema_name,
        "idx_stage_val", /*unique=*/false,
        std::vector<IndexColumnDef>{{2u, false}}, /*created_ts=*/1);
    EXPECT_EQ(Binder::ValidateAttachPartition(
                  *parent, indexed_stage,
                  *alter_stmt.actions[0].partition_bound, catalog_->View())
                  .status()
                  .sql_state(),
              SqlState::FEATURE_NOT_SUPPORTED);

    // `ValidateDetachPartition` accepts `HOT` child and rejects `COLD` child.
    EXPECT_TRUE(Binder::ValidateDetachPartition(*parent, *child).ok());
    TableCatalogEntry cold_child = *child;
    cold_child.storage_tier = PartitionStorageTier::COLD;
    EXPECT_EQ(Binder::ValidateDetachPartition(*parent, cold_child).sql_state(),
              SqlState::FEATURE_NOT_SUPPORTED);
  }
}

TEST_F(PartitionBinderTest, AppendOnlyValidationMatrixAndAttachDetach) {
  // 1. Standalone & partitioned `USING pax` / `columnar_mode = 'append_only'`.
  auto ao_tbl = CreateTableFromSql(
      "CREATE TABLE ao_logs (ts TIMESTAMPTZ NOT NULL, dev INT, msg TEXT) "
      "USING pax WITH (columnar_order_by = 'dev, ts DESC', "
      "columnar_compression = 'lz4')");
  EXPECT_TRUE(ao_tbl->IsAppendOnly());
  EXPECT_TRUE(ao_tbl->has_hidden_rowid);
  EXPECT_NE(ao_tbl->pax_ledger_artifact_id, 0u);
  ASSERT_TRUE(ao_tbl->columnar_options.has_value());
  EXPECT_FALSE(ao_tbl->columnar_replica.has_value());
  EXPECT_EQ(ao_tbl->columnar_options->compression, ColumnarCompression::LZ4);
  EXPECT_EQ(ao_tbl->columnar_options->order_by_col_ids.size(), 2u);

  auto ao_parent = CreateTableFromSql(
      "CREATE TABLE ao_part (ts TIMESTAMPTZ NOT NULL, val INT) "
      "PARTITION BY RANGE (ts) USING pax "
      "WITH (partition_interval = '1 day', retention = '30 days')");
  EXPECT_EQ(ao_parent->columnar_mode, ColumnarStorageMode::APPEND_ONLY);
  EXPECT_TRUE(ao_parent->IsPartitionedParent());
  EXPECT_EQ(ao_parent->pax_ledger_artifact_id, 0u);

  // 2. Option conflicts (`22023`).
  EXPECT_EQ(BindSql("CREATE TABLE bad_am (a INT) USING heap "
                    "WITH (columnar_mode = 'append_only')")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(BindSql("CREATE TABLE bad_ta (ts TIMESTAMPTZ) "
                    "PARTITION BY RANGE (ts) USING pax "
                    "WITH (columnar_tier_after = '7 days')")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(BindSql("CREATE TABLE bad_hr (a INT) USING pax "
                    "WITH (columnar_hot_replica = on)")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(BindSql("CREATE TABLE bad_cr (a INT) USING pax "
                    "WITH (columnar_replica = on)")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // 3. Disallowed constraints, indexes, DML mutations, and row locking (`0A000`).
  auto heap_ref =
      CreateTableFromSql("CREATE TABLE heap_ref (id INT PRIMARY KEY)");
  (void)heap_ref;
  const char* rejected_0a000[] = {
      "CREATE TABLE bad_pk (id INT PRIMARY KEY) USING pax",
      "CREATE TABLE bad_uq (id INT UNIQUE) USING pax",
      "CREATE TABLE bad_fk_out (id INT REFERENCES heap_ref(id)) USING pax",
      "CREATE TABLE bad_fk_in (id INT REFERENCES ao_logs(dev))",
      "CREATE INDEX idx_ao ON ao_logs (dev)",
      "UPDATE ao_logs SET dev = 1",
      "DELETE FROM ao_logs WHERE dev = 1",
      ("INSERT INTO ao_logs (ts, dev, msg) VALUES "
       "('2026-01-01 00:00:00+00', 1, 'a') ON CONFLICT DO NOTHING"),
      "SELECT * FROM ao_logs FOR UPDATE",
      "SELECT * FROM ao_logs FOR SHARE",
  };
  for (const char* sql : rejected_0a000) {
    auto res = BindSql(sql);
    EXPECT_FALSE(res.ok()) << sql;
    EXPECT_EQ(res.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED)
        << sql << " -> " << res.status().message();
  }

  // 4. `ValidateAttachPartition` & `ValidateDetachPartition` on `APPEND_ONLY`.
  auto ao_child = CreateTableFromSql(
      "CREATE TABLE ao_child (ts TIMESTAMPTZ NOT NULL, val INT) USING pax");
  auto heap_child = CreateTableFromSql(
      "CREATE TABLE heap_child (ts TIMESTAMPTZ NOT NULL, val INT)");
  {
    auto p = Parser::Parse(
        "ALTER TABLE ao_part ATTACH PARTITION ao_child "
        "FOR VALUES FROM ('2026-06-01 00:00:00+00') TO ('2026-06-02 "
        "00:00:00+00')");
    ASSERT_TRUE(p.ok()) << p.status().message();
    const auto& alt = static_cast<const ast::AlterTableStmt&>(*p.value()[0]);
    EXPECT_TRUE(Binder::ValidateAttachPartition(*ao_parent, *ao_child,
                                                *alt.actions[0].partition_bound,
                                                catalog_->View())
                    .ok());
    EXPECT_EQ(Binder::ValidateAttachPartition(*ao_parent, *heap_child,
                                              *alt.actions[0].partition_bound,
                                              catalog_->View())
                  .status()
                  .sql_state(),
              SqlState::FEATURE_NOT_SUPPORTED);
  }
  {
    auto ao_part_child = CreateTableFromSql(
        "CREATE TABLE ao_part_p1 PARTITION OF ao_part "
        "FOR VALUES FROM ('2026-06-01 00:00:00+00') TO ('2026-06-02 "
        "00:00:00+00')");
    EXPECT_TRUE(ao_part_child->IsAppendOnly());
    EXPECT_TRUE(
        Binder::ValidateDetachPartition(*ao_parent, *ao_part_child).ok());
  }
}

}  // namespace
}  // namespace rocksql
