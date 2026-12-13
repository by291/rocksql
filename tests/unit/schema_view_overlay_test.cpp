// =============================================================================
// tests/unit/schema_view_overlay_test.cpp — Schema & View Overlay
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
#include "catalog/pg_catalog_virtual.hpp"
#include "common/base/status.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

class SchemaViewOverlayTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto now =
        std::chrono::steady_clock::now().time_since_epoch().count();
    dir_ = std::filesystem::temp_directory_path() /
           ("rocksql_p22c_cat_test_" + std::to_string(now));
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

TEST_F(SchemaViewOverlayTest, SqlStatesAndProtoCodecRoundTrip) {
  EXPECT_EQ(SqlStateCode(SqlState::INVALID_SCHEMA_NAME), "3F000");
  EXPECT_EQ(SqlStateCode(SqlState::DUPLICATE_SCHEMA), "42P06");
  EXPECT_EQ(SqlStateCode(SqlState::WRONG_OBJECT_TYPE), "42809");
  EXPECT_EQ(SqlStateCode(SqlState::RESERVED_NAME), "42939");

  SchemaCatalogEntry sch{3, "analytics"};
  auto sch_proto = catalog_detail::SerializeSchemaProto(sch);
  ASSERT_TRUE(sch_proto.ok()) << sch_proto.status().message();
  auto sch_dec = catalog_detail::DeserializeSchemaProto(sch_proto.value(), 3);
  ASSERT_TRUE(sch_dec.ok()) << sch_dec.status().message();
  EXPECT_EQ(sch_dec.value(), sch);

  // Mismatched expected schema_id must fail cleanly.
  EXPECT_FALSE(
      catalog_detail::DeserializeSchemaProto(sch_proto.value(), 4).ok());

  ViewCatalogEntry view;
  view.view_id = 5;
  view.schema_name = "analytics";
  view.view_name = "v_orders";
  view.query_sql = "SELECT id, amount FROM analytics.orders";
  view.columns = {
      ViewColumnDef{"id", LogicalType{TypeId::INT4}},
      ViewColumnDef{"amount", LogicalType{TypeId::NUMERIC, 10, 2}},
  };
  view.created_search_path = {"analytics", "public"};
  view.dep_table_ids = {1, 2};
  view.dep_view_ids = {3};
  view.dep_table_cols = {{1, 0}, {1, 2}};

  auto view_proto = catalog_detail::SerializeViewProto(view);
  ASSERT_TRUE(view_proto.ok()) << view_proto.status().message();
  auto view_dec = catalog_detail::DeserializeViewProto(view_proto.value(), 5);
  ASSERT_TRUE(view_dec.ok()) << view_dec.status().message();
  EXPECT_EQ(view_dec.value(), view);

  EXPECT_FALSE(catalog_detail::DeserializeViewProto(view_proto.value(), 6).ok());
}

TEST_F(SchemaViewOverlayTest, SchemaLifecycleDropPublicAndReopen) {
  // Built-in `public` schema is seeded with fixed `schema_id = 1` (OID 2200).
  EXPECT_TRUE(catalog_->SchemaExists("public"));
  EXPECT_TRUE(catalog_->SchemaExists("pg_catalog"));
  EXPECT_EQ(catalog_->GetSchemaOid("pg_catalog"), kPgCatalogNsOid);
  EXPECT_EQ(catalog_->GetSchemaOid("public"), kPublicNsOid);

  // Reserved `pg_*` schema creation is rejected with `42939`.
  auto txn = txn_mgr_->Begin();
  {
    const CatalogView view = catalog_->View(txn.get());
    auto bad_pg = catalog_->CreateSchemaInTxn("pg_temp", false, txn.get());
    ASSERT_FALSE(bad_pg.ok());
    EXPECT_EQ(bad_pg.status().sql_state(), SqlState::RESERVED_NAME);

    auto app_res = catalog_->CreateSchemaInTxn("app", false, txn.get());
    ASSERT_TRUE(app_res.ok()) << app_res.status().message();
    EXPECT_EQ(app_res.value().schema_id, 2u);
    EXPECT_EQ(view.GetSchemaOid("app"), PgSchemaOid(2u));

    // Duplicate fails with `42P06`, `IF NOT EXISTS` succeeds idempotently.
    EXPECT_EQ(
        catalog_->CreateSchemaInTxn("app", false, txn.get())
            .status()
            .sql_state(),
        SqlState::DUPLICATE_SCHEMA);
    EXPECT_TRUE(catalog_->CreateSchemaInTxn("app", true, txn.get()).ok());

    // Savepoint rollback unwinds uncommitted schema creation.
    txn->Savepoint("sp1");
    ASSERT_TRUE(
        catalog_->CreateSchemaInTxn("ephemeral", false, txn.get()).ok());
    EXPECT_TRUE(view.SchemaExists("ephemeral"));

    auto sp_st = txn->RollbackToSavepoint("sp1");
    ASSERT_TRUE(sp_st.ok());
    EXPECT_FALSE(view.SchemaExists("ephemeral"));
    EXPECT_TRUE(view.SchemaExists("app"));

    // Explicit `DROP SCHEMA public` must persist across RocksDB reopen without
    // resurrecting `public`.
    ASSERT_TRUE(catalog_->DropSchemaInTxn("public", false, txn.get()).ok());
    EXPECT_FALSE(view.SchemaExists("public"));
  }
  ASSERT_TRUE(txn_mgr_->Commit(txn.get(), catalog_.get()).ok());

  EXPECT_FALSE(catalog_->SchemaExists("public"));
  EXPECT_TRUE(catalog_->SchemaExists("app"));

  ReopenCatalog();
  EXPECT_FALSE(catalog_->SchemaExists("public"));
  EXPECT_TRUE(catalog_->SchemaExists("app"));
  EXPECT_EQ(catalog_->GetSchemaOid("app"), PgSchemaOid(2u));
}

TEST_F(SchemaViewOverlayTest, RenameSchemaRewritesObjectsAndSerialDefault) {
  auto txn = txn_mgr_->Begin();
  uint32_t tid = 0;
  {
    ASSERT_TRUE(catalog_->CreateSchemaInTxn("s1", false, txn.get()).ok());

    CreateTableRequest treq;
    treq.schema_name = "s1";
    treq.table_name = "items";
    treq.columns = {
        ColumnDef{0, "id", LogicalType{TypeId::INT4}, false},
        ColumnDef{1, "name", LogicalType{TypeId::TEXT}, true},
    };
    treq.pk_column_names = {"id"};
    treq.unique_constraints = {CreateTableUniqueSpec{"items_name_key", {"name"}}};
    treq.auto_sequences = {
        CreateTableAutoSeqSpec{0, /*is_identity=*/false, CreateSequenceRequest{}}};

    auto tbl_res = catalog_->CreateTableInTxn(treq, txn.get());
    ASSERT_TRUE(tbl_res.ok()) << tbl_res.status().message();
    tid = tbl_res.value()->table_id;
    ASSERT_TRUE(tbl_res.value()->columns[0].default_expr_sql.has_value());
    EXPECT_EQ(*tbl_res.value()->columns[0].default_expr_sql,
              "nextval('s1.items_id_seq')");

    // Cannot drop non-empty schema under `RESTRICT`.
    EXPECT_EQ(catalog_->DropSchemaInTxn("s1", false, txn.get()).sql_state(),
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  }
  ASSERT_TRUE(txn_mgr_->Commit(txn.get(), catalog_.get()).ok());

  // Rename `s1` -> `s2` in a new transaction and verify all contained objects
  // and `SERIAL` default moved atomically.
  auto txn2 = txn_mgr_->Begin();
  {
    const CatalogView view = catalog_->View(txn2.get());
    ASSERT_TRUE(catalog_->RenameSchemaInTxn("s1", "s2", txn2.get()).ok());
    EXPECT_FALSE(view.SchemaExists("s1"));
    EXPECT_TRUE(view.SchemaExists("s2"));
    EXPECT_FALSE(view.GetTable("s1", "items").ok());
    auto moved_tbl = view.GetTable("s2", "items");
    ASSERT_TRUE(moved_tbl.ok()) << moved_tbl.status().message();
    EXPECT_EQ(moved_tbl.value()->table_id, tid);
    EXPECT_EQ(*moved_tbl.value()->columns[0].default_expr_sql,
              "nextval('s2.items_id_seq')");
    EXPECT_TRUE(view.GetIndex("s2", "items_name_key").ok());
    EXPECT_TRUE(view.GetSequence("s2", "items_id_seq").ok());
  }
  ASSERT_TRUE(txn_mgr_->Commit(txn2.get(), catalog_.get()).ok());

  ReopenCatalog();
  EXPECT_FALSE(catalog_->SchemaExists("s1"));
  EXPECT_TRUE(catalog_->SchemaExists("s2"));
  auto persisted_tbl = catalog_->GetTable("s2", "items");
  ASSERT_TRUE(persisted_tbl.ok());
  EXPECT_EQ(*persisted_tbl.value()->columns[0].default_expr_sql,
            "nextval('s2.items_id_seq')");
  EXPECT_TRUE(catalog_->GetIndex("s2", "items_name_key").ok());
  EXPECT_TRUE(catalog_->GetSequence("s2", "items_id_seq").ok());
}

TEST_F(SchemaViewOverlayTest, ViewLifecycleReplaceDependenciesAndNamespace) {
  auto txn = txn_mgr_->Begin();
  uint32_t base_tid = 0;
  uint32_t v1_id = 0;
  {
    const CatalogView view = catalog_->View(txn.get());
    CreateTableRequest treq;
    treq.schema_name = "public";
    treq.table_name = "t";
    treq.columns = {
        ColumnDef{0, "id", LogicalType{TypeId::INT4}, false},
        ColumnDef{1, "val", LogicalType{TypeId::TEXT}, true},
    };
    treq.pk_column_names = {"id"};
    auto tres = catalog_->CreateTableInTxn(treq, txn.get());
    ASSERT_TRUE(tres.ok());
    base_tid = tres.value()->table_id;

    // Cross-namespace collision: view cannot shadow table `t`.
    CreateViewRequest dup_req;
    dup_req.schema_name = "public";
    dup_req.view_name = "t";
    dup_req.query_sql = "SELECT id FROM public.t";
    dup_req.columns = {ViewColumnDef{"id", LogicalType{TypeId::INT4}}};
    EXPECT_EQ(catalog_->CreateViewInTxn(dup_req, txn.get())
                  .status()
                  .sql_state(),
              SqlState::DUPLICATE_TABLE);

    // `CREATE OR REPLACE VIEW t` against a base table returns `42809`.
    dup_req.or_replace = true;
    EXPECT_EQ(catalog_->CreateViewInTxn(dup_req, txn.get())
                  .status()
                  .sql_state(),
              SqlState::WRONG_OBJECT_TYPE);

    // Create view `v1` depending on `t(id)`.
    CreateViewRequest v1_req;
    v1_req.schema_name = "public";
    v1_req.view_name = "v1";
    v1_req.query_sql = "SELECT id FROM public.t";
    v1_req.columns = {ViewColumnDef{"id", LogicalType{TypeId::INT4}}};
    v1_req.created_search_path = {"$user", "public"};
    v1_req.dep_table_ids = {base_tid};
    v1_req.dep_table_cols = {{base_tid, 0}};
    auto v1_res = catalog_->CreateViewInTxn(v1_req, txn.get());
    ASSERT_TRUE(v1_res.ok()) << v1_res.status().message();
    v1_id = v1_res.value()->view_id;

    // Table cannot collide with existing view `v1`.
    CreateTableRequest dup_tbl = treq;
    dup_tbl.table_name = "v1";
    EXPECT_EQ(catalog_->CreateTableInTxn(dup_tbl, txn.get())
                  .status()
                  .sql_state(),
              SqlState::DUPLICATE_TABLE);

    // `CREATE OR REPLACE VIEW v1` appending trailing column keeps `v1_id`.
    CreateViewRequest v1_rep = v1_req;
    v1_rep.or_replace = true;
    v1_rep.query_sql = "SELECT id, val FROM public.t";
    v1_rep.columns.push_back(ViewColumnDef{"val", LogicalType{TypeId::TEXT}});
    v1_rep.dep_table_cols.emplace_back(base_tid, 1);
    auto rep_res = catalog_->CreateViewInTxn(v1_rep, txn.get());
    ASSERT_TRUE(rep_res.ok()) << rep_res.status().message();
    EXPECT_EQ(rep_res.value()->view_id, v1_id);
    EXPECT_EQ(rep_res.value()->columns.size(), 2u);

    // Dropping a column or changing column type/name fails with `42P16`.
    CreateViewRequest bad_drop = v1_req;
    bad_drop.or_replace = true;
    EXPECT_EQ(catalog_->CreateViewInTxn(bad_drop, txn.get())
                  .status()
                  .sql_state(),
              SqlState::INVALID_TABLE_DEFINITION);

    CreateViewRequest bad_type = v1_rep;
    bad_type.columns[0].type = LogicalType{TypeId::INT8};
    EXPECT_EQ(catalog_->CreateViewInTxn(bad_type, txn.get())
                  .status()
                  .sql_state(),
              SqlState::INVALID_TABLE_DEFINITION);

    // Create nested view `v2` depending on `v1`.
    CreateViewRequest v2_req;
    v2_req.schema_name = "public";
    v2_req.view_name = "v2";
    v2_req.query_sql = "SELECT id FROM public.v1";
    v2_req.columns = {ViewColumnDef{"id", LogicalType{TypeId::INT4}}};
    v2_req.created_search_path = {"$user", "public"};
    v2_req.dep_view_ids = {v1_id};
    auto v2_res = catalog_->CreateViewInTxn(v2_req, txn.get());
    ASSERT_TRUE(v2_res.ok()) << v2_res.status().message();
    const uint32_t v2_id = v2_res.value()->view_id;

    // Cyclic replacement `v1 -> v2` rejected with `42P16`.
    CreateViewRequest cyc_req = v1_rep;
    cyc_req.dep_view_ids = {v2_id};
    EXPECT_EQ(catalog_->CreateViewInTxn(cyc_req, txn.get())
                  .status()
                  .sql_state(),
              SqlState::INVALID_TABLE_DEFINITION);

    // Dependency checks block `DropTableInTxn(t)`, `DropViewInTxn(v1)`, and
    // `RenameViewInTxn(v1)`.
    EXPECT_EQ(
        catalog_->DropTableInTxn("public", "t", false, txn.get()).sql_state(),
        SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
    EXPECT_EQ(
        catalog_->DropViewInTxn("public", "v1", false, txn.get()).sql_state(),
        SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
    EXPECT_EQ(
        catalog_->RenameViewInTxn("public", "v1", "v1_new", txn.get())
            .sql_state(),
        SqlState::DEPENDENT_OBJECTS_STILL_EXIST);

    // `DROP VIEW t` returns `42809` even with `IF EXISTS`.
    EXPECT_EQ(
        catalog_->DropViewInTxn("public", "t", true, txn.get()).sql_state(),
        SqlState::WRONG_OBJECT_TYPE);

    // Renaming leaf view `v2` -> `v2_renamed` succeeds.
    ASSERT_TRUE(
        catalog_->RenameViewInTxn("public", "v2", "v2_renamed", txn.get())
            .ok());
    EXPECT_EQ(view.ListDependentViewsOfView(v1_id).size(), 1u);
    EXPECT_EQ(view.ListDependentViewsOfTable(base_tid).size(), 1u);
    EXPECT_EQ(view.ListDependentViewsOfTableColumn(base_tid, 1).size(), 1u);
  }
  ASSERT_TRUE(txn_mgr_->Commit(txn.get(), catalog_.get()).ok());

  ReopenCatalog();
  auto v1_loaded = catalog_->GetView("public", "v1");
  ASSERT_TRUE(v1_loaded.ok());
  EXPECT_EQ(v1_loaded.value()->view_id, v1_id);
  EXPECT_EQ(v1_loaded.value()->columns.size(), 2u);
  EXPECT_TRUE(catalog_->GetView("public", "v2_renamed").ok());
  EXPECT_FALSE(catalog_->GetView("public", "v2").ok());
}

TEST_F(SchemaViewOverlayTest, CatalogViewSearchPathResolutionAndShadowing) {
  auto txn = txn_mgr_->Begin();
  {
    ASSERT_TRUE(catalog_->CreateSchemaInTxn("s1", false, txn.get()).ok());
    ASSERT_TRUE(catalog_->CreateSchemaInTxn("s2", false, txn.get()).ok());

    CreateTableRequest r1;
    r1.schema_name = "s1";
    r1.table_name = "shared";
    r1.columns = {ColumnDef{0, "x", LogicalType{TypeId::INT4}, false}};
    r1.pk_column_names = {"x"};
    ASSERT_TRUE(catalog_->CreateTableInTxn(r1, txn.get()).ok());

    CreateTableRequest r2 = r1;
    r2.schema_name = "s2";
    ASSERT_TRUE(catalog_->CreateTableInTxn(r2, txn.get()).ok());

    CreateTableRequest shadow_pg = r1;
    shadow_pg.schema_name = "public";
    shadow_pg.table_name = "pg_tablespace";
    ASSERT_TRUE(catalog_->CreateTableInTxn(shadow_pg, txn.get()).ok());
  }
  ASSERT_TRUE(txn_mgr_->Commit(txn.get(), catalog_.get()).ok());

  // Default search path `{"$user", "public"}` skips nonexistent `"rocksql"`.
  EXPECT_EQ(catalog_->ResolveEffectiveSearchPath(false),
            (std::vector<std::string>{"public"}));
  EXPECT_EQ(catalog_->ResolveEffectiveSearchPath(true),
            (std::vector<std::string>{"pg_catalog", "public"}));

  // Implicit `pg_catalog` stays behind user schemas so `public.pg_tablespace`
  // shadows virtual `pg_catalog.pg_tablespace`.
  {
    auto rel = catalog_->ResolveRelation("", "pg_tablespace");
    ASSERT_TRUE(rel.ok());
    EXPECT_EQ(rel.value().kind, ResolvedRelationKind::TABLE);
    EXPECT_EQ(rel.value().schema_name, "public");
  }

  // Explicit `pg_catalog` earlier on `search_path` takes precedence over user
  // schemas.
  {
    const std::vector<std::string> sp = {"pg_catalog", "public"};
    const CatalogView view = catalog_->View(nullptr, sp);
    auto rel = view.ResolveRelation("", "pg_tablespace");
    ASSERT_TRUE(rel.ok());
    EXPECT_EQ(rel.value().kind, ResolvedRelationKind::VIRTUAL_PG_CATALOG);
    EXPECT_EQ(rel.value().schema_name, "pg_catalog");
    // Creation skips `pg_catalog` and picks `public`.
    auto create_sch = view.ResolveCreationSchema("");
    ASSERT_TRUE(create_sch.ok());
    EXPECT_EQ(create_sch.value(), "public");
  }

  // Multi-schema precedence `s2, s1` resolves `shared` to `s2.shared`.
  {
    const std::vector<std::string> sp = {"nonexistent", "s2", "s1"};
    const CatalogView view = catalog_->View(nullptr, sp);
    auto create_sch = view.ResolveCreationSchema("");
    ASSERT_TRUE(create_sch.ok());
    EXPECT_EQ(create_sch.value(), "s2");

    auto rel = view.ResolveRelation("", "shared");
    ASSERT_TRUE(rel.ok());
    EXPECT_EQ(rel.value().kind, ResolvedRelationKind::TABLE);
    EXPECT_EQ(rel.value().schema_name, "s2");

    // Explicit missing schema returns `3F000`.
    EXPECT_EQ(view.ResolveRelation("missing_sch", "shared")
                  .status()
                  .sql_state(),
              SqlState::INVALID_SCHEMA_NAME);
  }

  // Empty/non-existent search path rejects creation with `3F000`.
  {
    const std::vector<std::string> sp = {"missing_a", "missing_b"};
    const CatalogView view = catalog_->View(nullptr, sp);
    EXPECT_EQ(view.ResolveCreationSchema("").status().sql_state(),
              SqlState::INVALID_SCHEMA_NAME);
  }

  // Explicitly empty search path (`SET search_path = ''`) must NOT fall back
  // to the default `{"$user", "public"}` path.
  {
    const std::vector<std::string> empty_sp;
    const CatalogView view = catalog_->View(nullptr, empty_sp);
    EXPECT_TRUE(view.ResolveEffectiveSearchPath(false).empty());
    EXPECT_EQ(view.ResolveCreationSchema("").status().sql_state(),
              SqlState::INVALID_SCHEMA_NAME);
  }
}

}  // namespace
}  // namespace rocksql
