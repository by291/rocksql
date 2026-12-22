// =============================================================================
// tests/unit/mdl_extractor_test.cpp — AST-Level MDL Target Extractor Unit Tests
// =============================================================================

#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/index_am.hpp"
#include "common/base/sql_ident.hpp"
#include "parser/parser.hpp"
#include "server/mdl_extractor.hpp"
#include "storage/rocks_engine.hpp"
#include "tests/common/catalog_test_helpers.hpp"
#include "txn/txn_manager.hpp"

namespace {

using namespace rocksql;

std::filesystem::path FreshTestDir(const std::string& name) {
  auto dir = std::filesystem::temp_directory_path() / name;
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

std::unique_ptr<ast::Statement> ParseOne(std::string_view sql) {
  auto res = Parser::Parse(sql);
  EXPECT_TRUE(res.ok()) << sql << ": " << res.status().message();
  EXPECT_EQ(res.value().size(), 1u) << sql;
  return std::move(res.value()[0]);
}

CreateTableRequest MakeSimpleTableReq(std::string schema, std::string name) {
  CreateTableRequest req;
  req.schema_name = std::move(schema);
  req.table_name = std::move(name);
  req.columns = {ColumnDef{0, "id", LogicalType{TypeId::INT4}, false}};
  req.pk_column_names = {"id"};
  return req;
}

TEST(MdlExtractorTest, SelectJoinsSubqueriesAndUnionExtractShareTargets) {
  {
    auto stmt = ParseOne(
        "SELECT * FROM z_tbl z JOIN a_tbl a ON z.id = a.id "
        "LEFT JOIN custom.m_tbl m ON a.id = m.id");
    auto targets = ExtractMdlTargets(*stmt);
    std::vector<MdlLockTarget> expected = {
        {LockResourceKind::RELATION, "custom", "m_tbl", RowLockMode::SHARE},
        {LockResourceKind::RELATION, "public", "a_tbl", RowLockMode::SHARE},
        {LockResourceKind::RELATION, "public", "z_tbl", RowLockMode::SHARE},
    };
    EXPECT_EQ(targets, expected);
  }

  // Subqueries across SELECT target list, scalar, IN, EXISTS, FROM derived
  // table, and table-valued function arguments.
  {
    auto stmt = ParseOne(
        "SELECT (SELECT count(*) FROM t_sel), a.id "
        "FROM (SELECT id FROM t_from) a, "
        "generate_series(1, (SELECT max(id) FROM t_func)) g "
        "WHERE a.id IN (SELECT id FROM t_in) "
        "AND EXISTS (SELECT 1 FROM t_exists WHERE id = (SELECT min(id) FROM "
        "t_scalar))");
    auto targets = ExtractMdlTargets(*stmt);
    std::vector<MdlLockTarget> expected = {
        {LockResourceKind::RELATION, "public", "t_exists", RowLockMode::SHARE},
        {LockResourceKind::RELATION, "public", "t_from", RowLockMode::SHARE},
        {LockResourceKind::RELATION, "public", "t_func", RowLockMode::SHARE},
        {LockResourceKind::RELATION, "public", "t_in", RowLockMode::SHARE},
        {LockResourceKind::RELATION, "public", "t_scalar", RowLockMode::SHARE},
        {LockResourceKind::RELATION, "public", "t_sel", RowLockMode::SHARE},
    };
    EXPECT_EQ(targets, expected);
  }

  // UNION / UNION ALL branches.
  {
    auto stmt =
        ParseOne("SELECT id FROM t_right UNION ALL SELECT id FROM t_left");
    auto targets = ExtractMdlTargets(*stmt);
    std::vector<MdlLockTarget> expected = {
        {LockResourceKind::RELATION, "public", "t_left", RowLockMode::SHARE},
        {LockResourceKind::RELATION, "public", "t_right", RowLockMode::SHARE},
    };
    EXPECT_EQ(targets, expected);
  }

  // Standalone VALUES containing a scalar subquery.
  {
    auto stmt = ParseOne("VALUES ((SELECT id FROM t_val))");
    auto targets = ExtractMdlTargets(*stmt);
    std::vector<MdlLockTarget> expected = {
        {LockResourceKind::RELATION, "public", "t_val", RowLockMode::SHARE},
    };
    EXPECT_EQ(targets, expected);
  }
}

TEST(MdlExtractorTest, CteShadowingAndNestedCteScopes) {
  auto tmp = FreshTestDir("rocksql_mdl_cte_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  auto cat = Catalog::Load(eng.get(), false).value();
  ASSERT_TRUE(test_helpers::TestCreateTable(cat.get(), eng.get(),
                                            MakeSimpleTableReq("public", "t1"))
                  .ok());
  ASSERT_TRUE(test_helpers::TestCreateTable(cat.get(), eng.get(),
                                            MakeSimpleTableReq("public", "t2"))
                  .ok());

  // CTE named `t1` shadows real table `public.t1` -> zero MDL locks.
  {
    auto stmt = ParseOne("WITH t1 AS (SELECT 1 AS id) SELECT * FROM t1");
    EXPECT_TRUE(ExtractMdlTargets(*stmt, cat->View()).empty());
  }

  // CTE referencing base table `t1` -> extracts `public.t1` ONLY, not `cte`.
  {
    auto stmt = ParseOne(
        "WITH cte AS (SELECT id FROM t1), "
        "cte2 AS (SELECT id FROM cte JOIN t2 ON true) "
        "SELECT * FROM cte2");
    auto targets = ExtractMdlTargets(*stmt, cat->View());
    std::vector<MdlLockTarget> expected = {
        {LockResourceKind::RELATION, "public", "t1", RowLockMode::SHARE},
        {LockResourceKind::RELATION, "public", "t2", RowLockMode::SHARE},
    };
    EXPECT_EQ(targets, expected);
  }

  // Non-recursive CTE whose own body references real table `t1` BEFORE `t1`
  // enters CTE scope -> extracts `public.t1`.
  {
    auto stmt = ParseOne("WITH t1 AS (SELECT id FROM t1) SELECT * FROM t1");
    auto targets = ExtractMdlTargets(*stmt, cat->View());
    std::vector<MdlLockTarget> expected = {
        {LockResourceKind::RELATION, "public", "t1", RowLockMode::SHARE},
    };
    EXPECT_EQ(targets, expected);
  }

  // Explicit `public.t1` bypasses CTE shadowing.
  {
    auto stmt = ParseOne("WITH t1 AS (SELECT 1 AS id) SELECT * FROM public.t1");
    auto targets = ExtractMdlTargets(*stmt, cat->View());
    std::vector<MdlLockTarget> expected = {
        {LockResourceKind::RELATION, "public", "t1", RowLockMode::SHARE},
    };
    EXPECT_EQ(targets, expected);
  }

  // Nested CTEs inside derived subquery inherit outer CTE scope.
  {
    auto stmt = ParseOne(
        "WITH outer_c AS (SELECT id FROM t1) "
        "SELECT * FROM ("
        "  WITH inner_c AS (SELECT id FROM t2) "
        "  SELECT outer_c.id FROM outer_c JOIN inner_c ON true"
        ") sub");
    auto targets = ExtractMdlTargets(*stmt, cat->View());
    std::vector<MdlLockTarget> expected = {
        {LockResourceKind::RELATION, "public", "t1", RowLockMode::SHARE},
        {LockResourceKind::RELATION, "public", "t2", RowLockMode::SHARE},
    };
    EXPECT_EQ(targets, expected);
  }

  std::filesystem::remove_all(tmp);
}

TEST(MdlExtractorTest, DmlExplainAnalyzeDdlAndUtilityStatements) {
  auto tmp = FreshTestDir("rocksql_mdl_dml_ddl_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  auto cat = Catalog::Load(eng.get(), false).value();
  TxnManager txn_mgr(eng.get(), false);

  ASSERT_TRUE(test_helpers::TestCreateTable(
                  cat.get(), &txn_mgr, MakeSimpleTableReq("public", "b_tbl"))
                  .ok());
  ASSERT_TRUE(test_helpers::TestCreateTable(
                  cat.get(), &txn_mgr, MakeSimpleTableReq("public", "a_tbl"))
                  .ok());
  ASSERT_TRUE(test_helpers::TestCreateSchema(cat.get(), &txn_mgr, "s1").ok());
  ASSERT_TRUE(test_helpers::TestCreateTable(cat.get(), &txn_mgr,
                                            MakeSimpleTableReq("s1", "c_tbl"))
                  .ok());

  CreateIndexRequest idx_req;
  idx_req.schema_name = "public";
  idx_req.index_name = "idx_b";
  idx_req.table_name = "b_tbl";
  idx_req.key_columns = {IndexColumnDef{0, false}};
  ASSERT_TRUE(test_helpers::TestCreateIndex(cat.get(), &txn_mgr, idx_req).ok());

  // INSERT / UPDATE / DELETE including nested subqueries: target tables take
  // `ROW_EXCLUSIVE`, while read-only subquery/FROM/USING sources take
  // `ACCESS_SHARE` (`SHARE`).
  {
    auto ins = ParseOne("INSERT INTO t1 VALUES ((SELECT max(id) FROM t2))");
    std::vector<MdlLockTarget> exp_ins = {
        {LockResourceKind::RELATION, "public", "t1",
         RowLockMode::ROW_EXCLUSIVE},
        {LockResourceKind::RELATION, "public", "t2", RowLockMode::ACCESS_SHARE},
    };
    EXPECT_EQ(ExtractMdlTargets(*ins), exp_ins);

    auto upd = ParseOne(
        "UPDATE t1 SET id = (SELECT id FROM t2) "
        "WHERE id IN (SELECT id FROM t3)");
    std::vector<MdlLockTarget> exp_upd = {
        {LockResourceKind::RELATION, "public", "t1",
         RowLockMode::ROW_EXCLUSIVE},
        {LockResourceKind::RELATION, "public", "t2", RowLockMode::ACCESS_SHARE},
        {LockResourceKind::RELATION, "public", "t3", RowLockMode::ACCESS_SHARE},
    };
    EXPECT_EQ(ExtractMdlTargets(*upd), exp_upd);

    auto del = ParseOne(
        "DELETE FROM t1 WHERE EXISTS (SELECT 1 FROM t2 WHERE t2.id = t1.id)");
    std::vector<MdlLockTarget> exp_del = {
        {LockResourceKind::RELATION, "public", "t1",
         RowLockMode::ROW_EXCLUSIVE},
        {LockResourceKind::RELATION, "public", "t2", RowLockMode::ACCESS_SHARE},
    };
    EXPECT_EQ(ExtractMdlTargets(*del), exp_del);
  }

  // EXPLAIN & EXPLAIN ANALYZE forward inner targets.
  {
    auto exp1 = ParseOne("EXPLAIN SELECT * FROM t2 JOIN t1 ON true");
    auto exp2 = ParseOne("EXPLAIN ANALYZE DELETE FROM t1");
    std::vector<MdlLockTarget> e1 = {
        {LockResourceKind::RELATION, "public", "t1", RowLockMode::ACCESS_SHARE},
        {LockResourceKind::RELATION, "public", "t2", RowLockMode::ACCESS_SHARE},
    };
    std::vector<MdlLockTarget> e2 = {
        {LockResourceKind::RELATION, "public", "t1",
         RowLockMode::ROW_EXCLUSIVE},
    };
    EXPECT_EQ(ExtractMdlTargets(*exp1), e1);
    EXPECT_EQ(ExtractMdlTargets(*exp2), e2);
  }

  // Named `ANALYZE` emits upfront `SHARE_UPDATE_EXCLUSIVE`; bare `ANALYZE;`
  // emits empty upfront targets because `Session::ExecuteAnalyze` acquires
  // per-table dynamic MDL one table at a time.
  {
    auto named = ParseOne("ANALYZE s1.c_tbl");
    std::vector<MdlLockTarget> exp_named = {
        {LockResourceKind::RELATION, "s1", "c_tbl",
         RowLockMode::SHARE_UPDATE_EXCLUSIVE},
    };
    EXPECT_EQ(ExtractMdlTargets(*named, cat->View()), exp_named);

    auto bare = ParseOne("ANALYZE");
    EXPECT_TRUE(ExtractMdlTargets(*bare, CatalogView{}).empty());
    EXPECT_TRUE(ExtractMdlTargets(*bare, cat->View()).empty());
  }

  // CREATE/DROP TABLE|INDEX.
  {
    auto ct = ParseOne("CREATE TABLE custom.t_new (id INT PRIMARY KEY)");
    std::vector<MdlLockTarget> exp_ct = {
        {LockResourceKind::RELATION, "custom", "t_new",
         RowLockMode::ACCESS_EXCLUSIVE},
    };
    EXPECT_EQ(ExtractMdlTargets(*ct), exp_ct);

    auto dt = ParseOne("DROP TABLE t_old");
    std::vector<MdlLockTarget> exp_dt = {
        {LockResourceKind::RELATION, "public", "t_old",
         RowLockMode::ACCESS_EXCLUSIVE},
    };
    EXPECT_EQ(ExtractMdlTargets(*dt), exp_dt);

    // `CREATE INDEX` locks owning schema `ACCESS_SHARE`, owning table
    // `SHARE_ROW_EXCLUSIVE` (online with `SELECT`), and index name
    // `ACCESS_EXCLUSIVE`.
    auto ci = ParseOne("CREATE INDEX idx_b ON b_tbl (id)");
    std::vector<MdlLockTarget> exp_ci = {
        {LockResourceKind::OBJECT, "public", "", RowLockMode::ACCESS_SHARE,
         MdlObjectDomain::SCHEMA},
        {LockResourceKind::RELATION, "public", "b_tbl",
         RowLockMode::SHARE_ROW_EXCLUSIVE},
        {LockResourceKind::OBJECT, "public", "idx_b",
         RowLockMode::ACCESS_EXCLUSIVE},
    };
    EXPECT_EQ(ExtractMdlTargets(*ci, cat->View()), exp_ci);

    // DROP INDEX without catalog -> OBJECT only; with catalog -> RELATION
    // (`ACCESS_EXCLUSIVE`) + OBJECT (`ACCESS_EXCLUSIVE`).
    auto di = ParseOne("DROP INDEX idx_b");
    std::vector<MdlLockTarget> exp_di_no_cat = {
        {LockResourceKind::OBJECT, "public", "idx_b",
         RowLockMode::ACCESS_EXCLUSIVE},
    };
    std::vector<MdlLockTarget> exp_di_with_cat = {
        {LockResourceKind::RELATION, "public", "b_tbl",
         RowLockMode::ACCESS_EXCLUSIVE},
        {LockResourceKind::OBJECT, "public", "idx_b",
         RowLockMode::ACCESS_EXCLUSIVE},
    };
    EXPECT_EQ(ExtractMdlTargets(*di, CatalogView{}), exp_di_no_cat);
    EXPECT_EQ(ExtractMdlTargets(*di, cat->View()), exp_di_with_cat);

    auto di_missing = ParseOne("DROP INDEX IF EXISTS no_such_idx");
    std::vector<MdlLockTarget> exp_di_missing = {
        {LockResourceKind::OBJECT, "public", "no_such_idx",
         RowLockMode::EXCLUSIVE},
    };
    EXPECT_EQ(ExtractMdlTargets(*di_missing, cat->View()), exp_di_missing);
  }

  // Transaction control, GUC, and VACUUM emit zero MDL locks.
  const char* zero_lock_sqls[] = {
      "BEGIN",
      "COMMIT",
      "ROLLBACK",
      "SAVEPOINT sp1",
      "ROLLBACK TO sp1",
      "RELEASE sp1",
      "SET TRANSACTION ISOLATION LEVEL SERIALIZABLE",
      "SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY",
      "SET lock_timeout = '1s'",
      "SHOW lock_timeout",
      "VACUUM",
  };
  for (const char* sql : zero_lock_sqls) {
    auto stmt = ParseOne(sql);
    EXPECT_TRUE(ExtractMdlTargets(*stmt, cat->View()).empty()) << sql;
  }

  std::filesystem::remove_all(tmp);
}

TEST(MdlExtractorTest, PgCatalogBypassVsInformationSchemaAndShadowing) {
  auto tmp = FreshTestDir("rocksql_mdl_virtual_bypass_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  auto cat = Catalog::Load(eng.get(), false).value();

  // Unshadowed virtual pg_catalog tables and explicit pg_catalog.* are skipped.
  EXPECT_TRUE(
      ExtractMdlTargets(*ParseOne("SELECT * FROM pg_locks"), CatalogView{})
          .empty());
  EXPECT_TRUE(
      ExtractMdlTargets(*ParseOne("SELECT * FROM pg_locks"), cat->View())
          .empty());
  EXPECT_TRUE(ExtractMdlTargets(*ParseOne("SELECT * FROM pg_stat_activity"),
                                cat->View())
                  .empty());
  EXPECT_TRUE(
      ExtractMdlTargets(*ParseOne("SELECT * FROM pg_class"), cat->View())
          .empty());
  EXPECT_TRUE(ExtractMdlTargets(*ParseOne("SELECT * FROM pg_catalog.pg_class"),
                                cat->View())
                  .empty());
  EXPECT_TRUE(ExtractMdlTargets(*ParseOne("CREATE TABLE pg_catalog.x (id INT)"),
                                cat->View())
                  .empty());
  EXPECT_TRUE(
      ExtractMdlTargets(*ParseOne("DROP TABLE pg_catalog.x"), cat->View())
          .empty());
  EXPECT_TRUE(
      ExtractMdlTargets(*ParseOne("DROP INDEX pg_catalog.ix"), cat->View())
          .empty());

  // `information_schema` MUST NOT be skipped because `Binder` permits ordinary
  // persistent user tables in `information_schema`.
  {
    auto sel_info = ParseOne("SELECT * FROM information_schema.tables");
    std::vector<MdlLockTarget> exp_sel_info = {
        {LockResourceKind::RELATION, "information_schema", "tables",
         RowLockMode::SHARE},
    };
    EXPECT_EQ(ExtractMdlTargets(*sel_info, cat->View()), exp_sel_info);

    auto ddl_info =
        ParseOne("CREATE TABLE information_schema.custom_t (id INT)");
    std::vector<MdlLockTarget> exp_ddl_info = {
        {LockResourceKind::RELATION, "information_schema", "custom_t",
         RowLockMode::EXCLUSIVE},
    };
    EXPECT_EQ(ExtractMdlTargets(*ddl_info, cat->View()), exp_ddl_info);
  }

  // A user table in `"public"` named `pg_class` shadows unqualified `pg_class`
  // so MDL IS extracted, while `pg_catalog.pg_class` stays bypassed.
  ASSERT_TRUE(
      test_helpers::TestCreateTable(cat.get(), eng.get(),
                                    MakeSimpleTableReq("public", "pg_class"))
          .ok());
  {
    auto sel_shadow = ParseOne("SELECT * FROM pg_class");
    std::vector<MdlLockTarget> exp_shadow = {
        {LockResourceKind::RELATION, "public", "pg_class", RowLockMode::SHARE},
    };
    EXPECT_EQ(ExtractMdlTargets(*sel_shadow, cat->View()), exp_shadow);

    auto sel_explicit = ParseOne("SELECT * FROM pg_catalog.pg_class");
    EXPECT_TRUE(ExtractMdlTargets(*sel_explicit, cat->View()).empty());
  }

  std::filesystem::remove_all(tmp);
}

TEST(MdlExtractorTest, DeduplicationExclusiveMergeAndCanonicalSorting) {
  // Duplicate references across `t1`, `public.t1`, and subqueries collapse to a
  // single canonical target.
  {
    auto stmt = ParseOne(
        "SELECT * FROM public.t1 a JOIN t1 b ON a.id = b.id "
        "WHERE EXISTS (SELECT 1 FROM t1)");
    std::vector<MdlLockTarget> expected = {
        {LockResourceKind::RELATION, "public", "t1", RowLockMode::SHARE},
    };
    EXPECT_EQ(ExtractMdlTargets(*stmt), expected);
  }

  // CanonicalMerge: deduplicates `(kind, schema, name)`, merges modes with
  // `EXCLUSIVE > SHARE`, and sorts canonically by `(kind, schema, name)`.
  {
    std::vector<MdlLockTarget> targets = {
        {LockResourceKind::OBJECT, "public", "idx_a", RowLockMode::SHARE},
        {LockResourceKind::RELATION, "public", "t2", RowLockMode::SHARE},
        {LockResourceKind::RELATION, "alpha", "t9", RowLockMode::SHARE},
        {LockResourceKind::RELATION, "public", "t1", RowLockMode::SHARE},
        {LockResourceKind::RELATION, "public", "t1", RowLockMode::EXCLUSIVE},
        {LockResourceKind::RELATION, "public", "t2", RowLockMode::EXCLUSIVE},
        {LockResourceKind::RELATION, "public", "t2", RowLockMode::SHARE},
        {LockResourceKind::OBJECT, "public", "idx_a", RowLockMode::EXCLUSIVE},
    };
    CanonicalizeMdlTargets(&targets);

    std::vector<MdlLockTarget> expected = {
        {LockResourceKind::RELATION, "alpha", "t9", RowLockMode::SHARE},
        {LockResourceKind::RELATION, "public", "t1", RowLockMode::EXCLUSIVE},
        {LockResourceKind::RELATION, "public", "t2", RowLockMode::EXCLUSIVE},
        {LockResourceKind::OBJECT, "public", "idx_a", RowLockMode::EXCLUSIVE},
    };
    EXPECT_EQ(targets, expected);
  }
}

TEST(MdlExtractorTest, P22aSequenceAndOwnedMdlOrdering) {
  auto tmp = FreshTestDir("rocksql_mdl_p22a_seq_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  auto cat = Catalog::Load(eng.get(), false).value();

  CreateTableRequest treq;
  treq.table_name = "orders";
  treq.columns = {ColumnDef{0, "id", LogicalType{TypeId::INT4}, false,
                            std::nullopt, IdentityKind::ALWAYS, 0}};
  treq.pk_column_names = {"id"};
  treq.auto_sequences = {
      CreateTableAutoSeqSpec{0, /*is_identity=*/true, CreateSequenceRequest{}}};
  ASSERT_TRUE(test_helpers::TestCreateTable(cat.get(), eng.get(), treq).ok());

  // 1. `CREATE SEQUENCE ... OWNED BY orders.id` -> `TABLE` before `SEQUENCE`.
  auto cs = ParseOne("CREATE SEQUENCE s1 OWNED BY orders.id");
  auto cs_targets = ExtractMdlTargets(*cs, cat->View());
  ASSERT_EQ(cs_targets.size(), 2u);
  EXPECT_EQ(cs_targets[0].domain, MdlObjectDomain::TABLE);
  EXPECT_EQ(cs_targets[0].name, "orders");
  EXPECT_EQ(cs_targets[0].mode, RowLockMode::SHARE);
  EXPECT_EQ(cs_targets[1].domain, MdlObjectDomain::SEQUENCE);
  EXPECT_EQ(cs_targets[1].name, "s1");
  EXPECT_EQ(cs_targets[1].mode, RowLockMode::EXCLUSIVE);

  // 2. `DROP TABLE orders` with catalog -> `TABLE orders` BEFORE owned
  //    `SEQUENCE orders_id_seq` (both `EXCLUSIVE`).
  auto dt = ParseOne("DROP TABLE orders");
  auto dt_targets = ExtractMdlTargets(*dt, cat->View());
  ASSERT_EQ(dt_targets.size(), 2u);
  EXPECT_EQ(dt_targets[0].domain, MdlObjectDomain::TABLE);
  EXPECT_EQ(dt_targets[0].name, "orders");
  EXPECT_EQ(dt_targets[0].mode, RowLockMode::EXCLUSIVE);
  EXPECT_EQ(dt_targets[1].domain, MdlObjectDomain::SEQUENCE);
  EXPECT_EQ(dt_targets[1].name, "orders_id_seq");
  EXPECT_EQ(dt_targets[1].mode, RowLockMode::EXCLUSIVE);

  // 3. `SELECT nextval('orders_id_seq')` -> `SHARE` sequence MDL.
  auto nv = ParseOne("SELECT nextval('orders_id_seq')");
  auto nv_targets = ExtractMdlTargets(*nv, cat->View());
  ASSERT_EQ(nv_targets.size(), 1u);
  EXPECT_EQ(nv_targets[0].domain, MdlObjectDomain::SEQUENCE);
  EXPECT_EQ(nv_targets[0].name, "orders_id_seq");
  EXPECT_EQ(nv_targets[0].mode, RowLockMode::SHARE);

  std::filesystem::remove_all(tmp);
}

TEST(MdlExtractorTest, P22bAlterTruncateCtasAndForeignKeyParentExclusiveMdl) {
  // 1. CREATE TABLE ... REFERENCES parent locks child `ACCESS_EXCLUSIVE` and
  //    parent `SHARE_ROW_EXCLUSIVE` (compatible with concurrent parent SELECT)
  //    in canonical sorted order (`child` before `parent`).
  {
    auto stmt = ParseOne(
        "CREATE TABLE child (id INT PRIMARY KEY, pid INT REFERENCES "
        "parent(id))");
    auto targets = ExtractMdlTargets(*stmt);
    std::vector<MdlLockTarget> expected = {
        {LockResourceKind::RELATION, "public", "child",
         RowLockMode::ACCESS_EXCLUSIVE},
        {LockResourceKind::RELATION, "public", "parent",
         RowLockMode::SHARE_ROW_EXCLUSIVE},
    };
    EXPECT_EQ(targets, expected);
  }

  // 2. ALTER TABLE ... RENAME TO locks BOTH old and new table names
  //    `ACCESS_EXCLUSIVE`, and ALTER TABLE ADD FOREIGN KEY locks child
  //    `ACCESS_EXCLUSIVE` and parent `SHARE_ROW_EXCLUSIVE`.
  {
    auto r1 = ParseOne("ALTER TABLE zebra RENAME TO alpha");
    auto t1 = ExtractMdlTargets(*r1);
    std::vector<MdlLockTarget> e1 = {
        {LockResourceKind::RELATION, "public", "alpha",
         RowLockMode::ACCESS_EXCLUSIVE},
        {LockResourceKind::RELATION, "public", "zebra",
         RowLockMode::ACCESS_EXCLUSIVE},
    };
    EXPECT_EQ(t1, e1);

    auto r2 = ParseOne(
        "ALTER TABLE orders ADD CONSTRAINT fk1 FOREIGN KEY (uid) REFERENCES "
        "users(id)");
    auto t2 = ExtractMdlTargets(*r2);
    std::vector<MdlLockTarget> e2 = {
        {LockResourceKind::RELATION, "public", "orders",
         RowLockMode::ACCESS_EXCLUSIVE},
        {LockResourceKind::RELATION, "public", "users",
         RowLockMode::SHARE_ROW_EXCLUSIVE},
    };
    EXPECT_EQ(t2, e2);
  }

  // 3. CREATE TABLE AS locks target EXCLUSIVE and source tables SHARE.
  {
    auto stmt = ParseOne(
        "CREATE TABLE summary AS SELECT * FROM b JOIN a ON a.id = b.id");
    auto targets = ExtractMdlTargets(*stmt);
    std::vector<MdlLockTarget> expected = {
        {LockResourceKind::RELATION, "public", "a", RowLockMode::SHARE},
        {LockResourceKind::RELATION, "public", "b", RowLockMode::SHARE},
        {LockResourceKind::RELATION, "public", "summary",
         RowLockMode::EXCLUSIVE},
    };
    EXPECT_EQ(targets, expected);
  }

  // 4. Multi-table TRUNCATE & DROP TABLE lock all target tables EXCLUSIVE sorted.
  {
    auto tr = ParseOne("TRUNCATE b, a CASCADE");
    auto t_tr = ExtractMdlTargets(*tr);
    std::vector<MdlLockTarget> e_tr = {
        {LockResourceKind::RELATION, "public", "a", RowLockMode::EXCLUSIVE},
        {LockResourceKind::RELATION, "public", "b", RowLockMode::EXCLUSIVE},
    };
    EXPECT_EQ(t_tr, e_tr);

    auto dt = ParseOne("DROP TABLE z, m CASCADE");
    auto t_dt = ExtractMdlTargets(*dt);
    std::vector<MdlLockTarget> e_dt = {
        {LockResourceKind::RELATION, "public", "m", RowLockMode::EXCLUSIVE},
        {LockResourceKind::RELATION, "public", "z", RowLockMode::EXCLUSIVE},
    };
    EXPECT_EQ(t_dt, e_dt);
  }
}

TEST(MdlExtractorTest, SchemaAndViewMdlOrdering) {
  // 1. CREATE/DROP/ALTER SCHEMA emit SCHEMA domain EXCLUSIVE locks sorted.
  {
    auto cs = ParseOne("CREATE SCHEMA app");
    std::vector<MdlLockTarget> exp_cs = {
        {LockResourceKind::OBJECT, "app", "", RowLockMode::EXCLUSIVE,
         MdlObjectDomain::SCHEMA},
    };
    EXPECT_EQ(ExtractMdlTargets(*cs), exp_cs);

    auto ds = ParseOne("DROP SCHEMA z_sch, a_sch CASCADE");
    std::vector<MdlLockTarget> exp_ds = {
        {LockResourceKind::OBJECT, "a_sch", "", RowLockMode::EXCLUSIVE,
         MdlObjectDomain::SCHEMA},
        {LockResourceKind::OBJECT, "z_sch", "", RowLockMode::EXCLUSIVE,
         MdlObjectDomain::SCHEMA},
    };
    EXPECT_EQ(ExtractMdlTargets(*ds), exp_ds);

    auto as = ParseOne("ALTER SCHEMA old_s RENAME TO new_s");
    std::vector<MdlLockTarget> exp_as = {
        {LockResourceKind::OBJECT, "new_s", "", RowLockMode::EXCLUSIVE,
         MdlObjectDomain::SCHEMA},
        {LockResourceKind::OBJECT, "old_s", "", RowLockMode::EXCLUSIVE,
         MdlObjectDomain::SCHEMA},
    };
    EXPECT_EQ(ExtractMdlTargets(*as), exp_as);
  }

  // 2. CREATE VIEW locks SCHEMA SHARE strictly before TABLE (view EXCLUSIVE +
  //    source tables SHARE), sharing the TABLE domain to prevent races.
  {
    auto cv = ParseOne("CREATE VIEW app.v AS SELECT * FROM public.t1");
    std::vector<MdlLockTarget> exp_cv = {
        {LockResourceKind::OBJECT, "app", "", RowLockMode::SHARE,
         MdlObjectDomain::SCHEMA},
        {LockResourceKind::RELATION, "app", "v", RowLockMode::EXCLUSIVE,
         MdlObjectDomain::TABLE},
        {LockResourceKind::RELATION, "public", "t1", RowLockMode::SHARE,
         MdlObjectDomain::TABLE},
    };
    EXPECT_EQ(ExtractMdlTargets(*cv), exp_cv);
  }

  // 3. DROP VIEW and ALTER VIEW RENAME lock targets in TABLE domain.
  {
    auto dv = ParseOne("DROP VIEW app.v2, app.v1 CASCADE");
    std::vector<MdlLockTarget> exp_dv = {
        {LockResourceKind::RELATION, "app", "v1", RowLockMode::EXCLUSIVE,
         MdlObjectDomain::TABLE},
        {LockResourceKind::RELATION, "app", "v2", RowLockMode::EXCLUSIVE,
         MdlObjectDomain::TABLE},
    };
    EXPECT_EQ(ExtractMdlTargets(*dv), exp_dv);

    auto av = ParseOne("ALTER VIEW app.v_old RENAME TO v_new");
    std::vector<MdlLockTarget> exp_av = {
        {LockResourceKind::OBJECT, "app", "", RowLockMode::SHARE,
         MdlObjectDomain::SCHEMA},
        {LockResourceKind::RELATION, "app", "v_new", RowLockMode::EXCLUSIVE,
         MdlObjectDomain::TABLE},
        {LockResourceKind::RELATION, "app", "v_old", RowLockMode::EXCLUSIVE,
         MdlObjectDomain::TABLE},
    };
    EXPECT_EQ(ExtractMdlTargets(*av), exp_av);
  }

  // 4. Unqualified `ALTER TABLE t RENAME TO t2` and `ADD CONSTRAINT
  //    uq UNIQUE (id)` resolve `t` via explicit `CatalogView` search_path and
  //    lock `t2` / `uq` in `t`'s actual schema (`public`), NOT in the first
  //    creation schema `s1`.
  {
    auto tmp = FreshTestDir("rocksql_mdl_p22c_alter_schema_test");
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), false).value();

    ASSERT_TRUE(test_helpers::TestCreateTable(
                    cat.get(), eng.get(),
                    CreateTableRequest{
                        "public",
                        "t",
                        {ColumnDef{0, "id", LogicalType{TypeId::INT4}, false}},
                        {"id"}})
                    .ok());

    const std::vector<std::string> sp = {"s1", "public"};
    const CatalogView cat_view = cat->View(nullptr, sp);
    auto ren = ParseOne("ALTER TABLE t RENAME TO t2");
    std::vector<MdlLockTarget> exp_ren = {
        {LockResourceKind::RELATION, "public", "t", RowLockMode::EXCLUSIVE,
         MdlObjectDomain::TABLE},
        {LockResourceKind::RELATION, "public", "t2", RowLockMode::EXCLUSIVE,
         MdlObjectDomain::TABLE},
    };
    EXPECT_EQ(ExtractMdlTargets(*ren, cat_view), exp_ren);

    auto uq = ParseOne("ALTER TABLE t ADD CONSTRAINT uq_t_id UNIQUE (id)");
    std::vector<MdlLockTarget> exp_uq = {
        {LockResourceKind::RELATION, "public", "t", RowLockMode::EXCLUSIVE,
         MdlObjectDomain::TABLE},
        {LockResourceKind::OBJECT, "public", "uq_t_id", RowLockMode::EXCLUSIVE,
         MdlObjectDomain::INDEX},
    };
    EXPECT_EQ(ExtractMdlTargets(*uq, cat_view), exp_uq);

    cat.reset();
    eng.reset();
    std::filesystem::remove_all(tmp);
  }
}

TEST(MdlExtractorTest, StaticQualifiedNameUsesCanonicalSqlIdentParser) {
  // Verify MDL sequence extraction reuses `common/base/sql_ident.hpp`'s
  // `ParseQualifiedIdentifier` (preserving quoted case, embedded dots, and
  // escaped double-quotes while rejecting malformed literals cleanly).
  std::string schema;
  std::string name;
  ASSERT_TRUE(
      ParseQualifiedIdentifier("\"My\"\"Schema\".\"idx.1\"", &schema, &name));
  EXPECT_EQ(schema, "My\"Schema");
  EXPECT_EQ(name, "idx.1");
  EXPECT_FALSE(ParseQualifiedIdentifier("ok", nullptr, &name));
  EXPECT_FALSE(ParseQualifiedIdentifier("ok", &schema, nullptr));

  auto stmt =
      ParseOne("SELECT nextval('\"My\"\"Schema\".\"seq.1\"'::regclass)");
  auto targets = ExtractMdlTargets(*stmt);
  std::vector<MdlLockTarget> expected = {
      {LockResourceKind::OBJECT, "My\"Schema", "seq.1", RowLockMode::SHARE,
       MdlObjectDomain::SEQUENCE},
  };
  EXPECT_EQ(targets, expected);
}

TEST(MdlExtractorTest,
     ExtractsGraphIndexAccessShareLocksForTvfsScalarsAndLateral) {
  const auto tmp =
      std::filesystem::temp_directory_path() / "rocksql_mdl_graph_index_test";
  std::filesystem::remove_all(tmp);

  auto eng = RocksEngine::Open(tmp.string()).value();
  auto cat = Catalog::Load(eng.get(), /*sync_wal=*/false).value();

  ASSERT_TRUE(
      test_helpers::TestCreateSchema(cat.get(), eng.get(), "analytics").ok());

  CreateTableRequest edges_req;
  edges_req.schema_name = "public";
  edges_req.table_name = "edges";
  edges_req.columns = {
      ColumnDef{0, "id", LogicalType{TypeId::INT4}, false},
      ColumnDef{0, "src", LogicalType{TypeId::INT8}, true},
      ColumnDef{0, "dst", LogicalType{TypeId::INT8}, true},
  };
  edges_req.pk_column_names = {"id"};
  ASSERT_TRUE(
      test_helpers::TestCreateTable(cat.get(), eng.get(), edges_req).ok());

  CreateIndexRequest g1_req;
  g1_req.schema_name = "public";
  g1_req.index_name = "idx_edges_g";
  g1_req.table_name = "edges";
  g1_req.key_columns = {IndexColumnDef{1, false}, IndexColumnDef{2, false}};
  g1_req.access_method = IndexAccessMethod::GRAPH;
  g1_req.sidecar_artifact_id = cat->AllocateSidecarArtifactId().value();
  g1_req.am_spec = std::make_shared<GraphIndexSpec>(GraphNodeKeyKind::INT64,
                                                    /*directed=*/true);
  ASSERT_TRUE(test_helpers::TestCreateIndex(cat.get(), eng.get(), g1_req).ok());

  CreateTableRequest e2_req = edges_req;
  e2_req.schema_name = "analytics";
  e2_req.table_name = "e2";
  ASSERT_TRUE(test_helpers::TestCreateTable(cat.get(), eng.get(), e2_req).ok());

  CreateIndexRequest g2_req = g1_req;
  g2_req.schema_name = "analytics";
  g2_req.index_name = "idx_g2";
  g2_req.table_name = "e2";
  g2_req.sidecar_artifact_id = cat->AllocateSidecarArtifactId().value();
  ASSERT_TRUE(test_helpers::TestCreateIndex(cat.get(), eng.get(), g2_req).ok());

  const CatalogView cv = cat->View();

  // 1. Standalone graph TVF acquires ACCESS_SHARE on SCHEMA, TABLE, INDEX in
  //    canonical `SCHEMA < TABLE < INDEX` order.
  {
    auto stmt = ParseOne("SELECT * FROM graph_bfs('idx_edges_g', 1, 2)");
    std::vector<MdlLockTarget> expected = {
        {LockResourceKind::OBJECT, "public", "", RowLockMode::ACCESS_SHARE,
         MdlObjectDomain::SCHEMA},
        {LockResourceKind::RELATION, "public", "edges",
         RowLockMode::ACCESS_SHARE, MdlObjectDomain::TABLE},
        {LockResourceKind::OBJECT, "public", "idx_edges_g",
         RowLockMode::ACCESS_SHARE, MdlObjectDomain::INDEX},
    };
    EXPECT_EQ(ExtractMdlTargets(*stmt, cv), expected);
  }

  // 2. Scalar graph calls (`graph_degree` + schema-qualified `graph_reachable`).
  {
    auto stmt = ParseOne(
        "SELECT graph_degree('idx_edges_g', id), "
        "graph_reachable('analytics.idx_g2', 1, 2) FROM users");
    std::vector<MdlLockTarget> expected = {
        {LockResourceKind::OBJECT, "analytics", "", RowLockMode::ACCESS_SHARE,
         MdlObjectDomain::SCHEMA},
        {LockResourceKind::OBJECT, "public", "", RowLockMode::ACCESS_SHARE,
         MdlObjectDomain::SCHEMA},
        {LockResourceKind::RELATION, "analytics", "e2",
         RowLockMode::ACCESS_SHARE, MdlObjectDomain::TABLE},
        {LockResourceKind::RELATION, "public", "edges",
         RowLockMode::ACCESS_SHARE, MdlObjectDomain::TABLE},
        {LockResourceKind::RELATION, "public", "users",
         RowLockMode::ACCESS_SHARE, MdlObjectDomain::TABLE},
        {LockResourceKind::OBJECT, "analytics", "idx_g2",
         RowLockMode::ACCESS_SHARE, MdlObjectDomain::INDEX},
        {LockResourceKind::OBJECT, "public", "idx_edges_g",
         RowLockMode::ACCESS_SHARE, MdlObjectDomain::INDEX},
    };
    EXPECT_EQ(ExtractMdlTargets(*stmt, cv), expected);
  }

  // 3. LATERAL GraphRAG TVF extracts both outer table and graph edge table.
  {
    auto stmt = ParseOne(
        "SELECT * FROM seeds s, "
        "LATERAL graph_neighbors('idx_edges_g', s.id, 'both') AS g");
    std::vector<MdlLockTarget> expected = {
        {LockResourceKind::OBJECT, "public", "", RowLockMode::ACCESS_SHARE,
         MdlObjectDomain::SCHEMA},
        {LockResourceKind::RELATION, "public", "edges",
         RowLockMode::ACCESS_SHARE, MdlObjectDomain::TABLE},
        {LockResourceKind::RELATION, "public", "seeds",
         RowLockMode::ACCESS_SHARE, MdlObjectDomain::TABLE},
        {LockResourceKind::OBJECT, "public", "idx_edges_g",
         RowLockMode::ACCESS_SHARE, MdlObjectDomain::INDEX},
    };
    EXPECT_EQ(ExtractMdlTargets(*stmt, cv), expected);
  }

  // 4. Non-constant index expression emits no spurious index target.
  {
    auto stmt = ParseOne("SELECT graph_degree(col, 1) FROM t");
    std::vector<MdlLockTarget> expected = {
        {LockResourceKind::RELATION, "public", "t", RowLockMode::ACCESS_SHARE,
         MdlObjectDomain::TABLE},
    };
    EXPECT_EQ(ExtractMdlTargets(*stmt, cv), expected);
  }

  // 5. Unresolved schema-qualified graph index still acquires SCHEMA
  //    ACCESS_SHARE lock before INDEX ACCESS_SHARE to prevent DROP SCHEMA races.
  {
    auto stmt =
        ParseOne("SELECT * FROM graph_neighbors('analytics.missing_idx', 1)");
    std::vector<MdlLockTarget> expected = {
        {LockResourceKind::OBJECT, "analytics", "", RowLockMode::ACCESS_SHARE,
         MdlObjectDomain::SCHEMA},
        {LockResourceKind::OBJECT, "analytics", "missing_idx",
         RowLockMode::ACCESS_SHARE, MdlObjectDomain::INDEX},
    };
    EXPECT_EQ(ExtractMdlTargets(*stmt, cv), expected);
  }

  cat.reset();
  eng.reset();
  std::filesystem::remove_all(tmp);
}

}  // namespace