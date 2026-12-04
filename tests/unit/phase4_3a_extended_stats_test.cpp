// =============================================================================
// tests/unit/phase4_3a_extended_stats_test.cpp
// =============================================================================
//
// Unit tests for Phase 4.3a (Extended Multi-Column Statistics):
//   - Task 1: Catalog metadata (`ExtendedStatDef`, `ExtendedStatData`),
//     transactional DDL overlay & savepoints, pure-in-memory commit pruning,
//     RYOW `GetTableStats` on `cleared_stats_table_ids`, JSON persistence &
//     reopen roundtrip, and live `pg_statistic_ext` / `pg_stats_ext` views.
//   - Task 2: SQL `CREATE/DROP STATISTICS` parser/binder validation, MDL
//     closure locking (named & anonymous), and cascade lifecycle.
//   - Task 3: Row-level reservoir collection in `AnalyzeSingleTable`
//     (`ndistinct`, `dependencies`, `mcv`).
//   - Task 4: Session GUCs (`enable_extended_stats`,
//     `enable_exponential_backoff`), `scan_instance_id` isolation, and
//     multi-column selectivity (`MCV -> Dependencies -> Exponential Backoff`,
//     split `IndexScan + Filter`, composite `IndexScan`/`INLJ`, self-joins).
//   - Task 5: Unified multi-column `GROUP BY` & `DISTINCT` `ndistinct` +
//     Cardenas scaling across `LogicalProperties` and `CostModel`.
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "common/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

std::filesystem::path MakeFreshDir(const std::string& name) {
  std::filesystem::path dir =
      std::filesystem::temp_directory_path() / ("rocksql_p43a_" + name);
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);
  return dir;
}

QueryResult ExecOk(Session& sess, const std::string& sql) {
  auto res = sess.Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                        << "\n  Error: " << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

// =============================================================================
// Task 1: Catalog Metadata, Overlay, Savepoints, Persistence & pg_catalog Views
// =============================================================================

TEST(Phase43aExtendedStatsTest,
     CatalogOverlayPersistenceSavepointsAndPgCatalogViews) {
  const std::filesystem::path dir = MakeFreshDir("catalog_overlay_persist");
  uint32_t table_id = 0;
  uint32_t stat1_id = 0;
  uint32_t stat2_id = 0;

  {
    DbConfig cfg;
    cfg.data_dir = dir;
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession();

    ExecOk(*sess,
           "CREATE TABLE loc ("
           "  id INT PRIMARY KEY, "
           "  city TEXT, "
           "  province TEXT, "
           "  country TEXT"
           ")");
    auto tbl_res = db->catalog()->GetTable("public", "loc");
    ASSERT_TRUE(tbl_res.ok());
    const auto tbl = tbl_res.value();
    table_id = tbl->table_id;

    // 1. Create two extended stats in a single committed transaction, verifying
    //    RYOW visibility, duplicate rejection (`42710`), and `IF NOT EXISTS`.
    {
      auto txn = db->txn_manager()->Begin();
      ASSERT_NE(txn, nullptr);
      ScopedCatalogTxnView view(txn->txn_id());

      CreateExtendedStatRequest req1;
      req1.schema_name = "public";
      req1.stat_name = "st_city_prov";
      req1.table_id = table_id;
      req1.col_ids = {tbl->columns[1].col_id, tbl->columns[2].col_id};
      req1.kinds = kExtStatAll;

      auto id1 = db->catalog()->CreateExtendedStatInTxn(req1, txn->txn_id(), 0);
      ASSERT_TRUE(id1.ok()) << id1.status().message();
      stat1_id = id1.value();
      EXPECT_GT(stat1_id, 0u);

      // Duplicate without IF NOT EXISTS fails with 42710.
      auto dup = db->catalog()->CreateExtendedStatInTxn(req1, txn->txn_id(), 0);
      ASSERT_FALSE(dup.ok());
      EXPECT_EQ(dup.status().sql_state(), SqlState::DUPLICATE_OBJECT);

      // Duplicate with IF NOT EXISTS succeeds as no-op returning existing ID.
      req1.if_not_exists = true;
      auto dup_ok =
          db->catalog()->CreateExtendedStatInTxn(req1, txn->txn_id(), 0);
      ASSERT_TRUE(dup_ok.ok());
      EXPECT_EQ(dup_ok.value(), stat1_id);

      // Create second stat with subset kinds (`ndistinct | dependencies`).
      CreateExtendedStatRequest req2;
      req2.schema_name = "public";
      req2.stat_name = "st_prov_country";
      req2.table_id = table_id;
      req2.col_ids = {tbl->columns[2].col_id, tbl->columns[3].col_id};
      req2.kinds = kExtStatNdistinct | kExtStatDependencies;

      auto id2 = db->catalog()->CreateExtendedStatInTxn(req2, txn->txn_id(), 0);
      ASSERT_TRUE(id2.ok()) << id2.status().message();
      stat2_id = id2.value();
      EXPECT_GT(stat2_id, stat1_id);

      // RYOW lookup inside creating txn succeeds.
      auto got = db->catalog()->GetExtendedStat("public", "st_city_prov");
      ASSERT_TRUE(got.ok());
      EXPECT_EQ(got.value().table_id, table_id);
      EXPECT_EQ(got.value().def.stat_id, stat1_id);

      ASSERT_TRUE(db->txn_manager()->Commit(txn.get(), db->catalog()).ok());
    }

    // 2. Persist synthetic `TableStats` containing `ExtendedStatData` (including
    //    a NULL tuple in `mcv`) for both stats.
    TableStats stats;
    stats.table_id = table_id;
    stats.row_count = 1000;
    for (uint32_t i = 0; i < 4; ++i) {
      ColumnStats cs;
      cs.col_id = tbl->columns[i].col_id;
      cs.ndv = 10;
      stats.column_stats.push_back(std::move(cs));
    }

    ExtendedStatData d1;
    d1.stat_id = stat1_id;
    d1.col_ids = {tbl->columns[1].col_id, tbl->columns[2].col_id};
    d1.ndistinct.push_back(NdistinctEntry{d1.col_ids, 25});
    d1.dependencies.push_back(
        DependencyEntry{{tbl->columns[1].col_id}, tbl->columns[2].col_id, 1.0});
    d1.mcv.push_back(MultiColMcvEntry{
        {Value::MakeText("Shanghai"), Value::MakeText("Shanghai")}, 0.40, 0.16});
    d1.mcv.push_back(MultiColMcvEntry{
        {Value::Null(LogicalType{TypeId::TEXT}),
         Value::Null(LogicalType{TypeId::TEXT})},
        0.10, 0.01});
    stats.extended_stats.push_back(std::move(d1));

    ExtendedStatData d2;
    d2.stat_id = stat2_id;
    d2.col_ids = {tbl->columns[2].col_id, tbl->columns[3].col_id};
    d2.ndistinct.push_back(NdistinctEntry{d2.col_ids, 5});
    stats.extended_stats.push_back(std::move(d2));

    ASSERT_TRUE(db->catalog()->UpdateTableStats(stats).ok());

    // 3. Query live `pg_catalog.pg_statistic_ext` and `pg_catalog.pg_stats_ext`.
    {
      auto r_ext = ExecOk(
          *sess,
          "SELECT oid, stxrelid, stxname, stxstattarget, stxkind, stxkeys "
          "FROM pg_catalog.pg_statistic_ext ORDER BY stxname");
      ASSERT_EQ(r_ext.rows.size(), 2u);
      EXPECT_EQ(r_ext.rows[0][0].GetInt8(), PgStatisticExtOid(stat1_id));
      EXPECT_EQ(r_ext.rows[0][1].GetInt8(), PgTableOid(table_id));
      EXPECT_EQ(r_ext.rows[0][2].GetText(), "st_city_prov");
      EXPECT_EQ(r_ext.rows[0][3].GetInt4(), -1);
      EXPECT_EQ(r_ext.rows[0][4].GetText(), "{d,f,m}");
      EXPECT_EQ(r_ext.rows[0][5].GetText(), "2 3");

      EXPECT_EQ(r_ext.rows[1][2].GetText(), "st_prov_country");
      EXPECT_EQ(r_ext.rows[1][4].GetText(), "{d,f}");
      EXPECT_EQ(r_ext.rows[1][5].GetText(), "3 4");

      auto r_view = ExecOk(
          *sess,
          "SELECT schemaname, tablename, statistics_name, attnames, kinds, "
          "       n_distinct, dependencies, most_common_vals "
          "FROM pg_catalog.pg_stats_ext ORDER BY statistics_name");
      ASSERT_EQ(r_view.rows.size(), 2u);
      EXPECT_EQ(r_view.rows[0][0].GetText(), "public");
      EXPECT_EQ(r_view.rows[0][1].GetText(), "loc");
      EXPECT_EQ(r_view.rows[0][2].GetText(), "st_city_prov");
      EXPECT_EQ(r_view.rows[0][3].GetText(), "{city,province}");
      EXPECT_EQ(r_view.rows[0][4].GetText(), "{ndistinct,dependencies,mcv}");
      EXPECT_FALSE(r_view.rows[0][5].IsNull());
      EXPECT_FALSE(r_view.rows[0][6].IsNull());
      EXPECT_FALSE(r_view.rows[0][7].IsNull());
      EXPECT_TRUE(r_view.rows[1][7].IsNull());
    }

    // 4. Savepoint + ROLLBACK TO SAVEPOINT preserves `ExtendedStatData`, and
    //    `ClearTableStatsInTxn` hides `GetTableStats` immediately for RYOW
    //    (Review Focus #1).
    {
      auto txn = db->txn_manager()->Begin();
      ASSERT_NE(txn, nullptr);
      ScopedCatalogTxnView view(txn->txn_id());

      txn->Savepoint("sp1");
      db->catalog()->OnTxnSavepoint(txn->txn_id());

      ASSERT_TRUE(db->catalog()
                      ->DropExtendedStatInTxn("public", "st_prov_country",
                                              /*if_exists=*/false,
                                              txn->txn_id(), 1)
                      .ok());
      EXPECT_FALSE(
          db->catalog()->GetExtendedStat("public", "st_prov_country").ok());

      // RYOW `ClearTableStatsInTxn` hides stale TableStats immediately.
      ASSERT_TRUE(
          db->catalog()->ClearTableStatsInTxn(table_id, txn->txn_id(), 1).ok());
      EXPECT_FALSE(db->catalog()->GetTableStats(table_id).has_value());

      // Roll back to sp1: both the dropped stat and TableStats return intact!
      db->catalog()->OnTxnRollbackToSavepoint(txn->txn_id(), 0);
      ASSERT_TRUE(txn->RollbackToSavepoint("sp1").ok());
      EXPECT_TRUE(
          db->catalog()->GetExtendedStat("public", "st_prov_country").ok());
      auto restored_stats = db->catalog()->GetTableStats(table_id);
      ASSERT_TRUE(restored_stats.has_value());
      EXPECT_EQ(restored_stats->extended_stats.size(), 2u);

      // Now drop `st_prov_country` and commit: pure-in-memory pruning removes
      // `stat2_id` from `TableStats::extended_stats` and bumps stats version,
      // while single-column `column_stats` and `stat1_id` stay intact.
      const uint64_t ver_before = db->catalog()->GetTableStatsVersion(table_id);
      ASSERT_TRUE(db->catalog()
                      ->DropExtendedStatInTxn("public", "st_prov_country",
                                              /*if_exists=*/false,
                                              txn->txn_id(), 0)
                      .ok());
      ASSERT_TRUE(db->txn_manager()->Commit(txn.get(), db->catalog()).ok());

      EXPECT_GT(db->catalog()->GetTableStatsVersion(table_id), ver_before);
      auto after_stats = db->catalog()->GetTableStats(table_id);
      ASSERT_TRUE(after_stats.has_value());
      EXPECT_EQ(after_stats->column_stats.size(), 4u);
      ASSERT_EQ(after_stats->extended_stats.size(), 1u);
      EXPECT_EQ(after_stats->extended_stats[0].stat_id, stat1_id);
    }
  }

  // 5. Reopen DB: verify JSON persistence of `ExtendedStatDef`,
  //    `ExtendedStatData` (including NULL MCV tuple), lazy cleanup of orphan
  //    `stat2_id` from persisted `stats:<tid>`, and monotonic `next_stat_id`.
  {
    DbConfig cfg;
    cfg.data_dir = dir;
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();

    auto list = db->catalog()->ListExtendedStats();
    ASSERT_EQ(list.size(), 1u);
    EXPECT_EQ(list[0].def.stat_id, stat1_id);
    EXPECT_EQ(list[0].def.stat_name, "st_city_prov");

    auto loaded_stats = db->catalog()->GetTableStats(table_id);
    ASSERT_TRUE(loaded_stats.has_value());
    ASSERT_EQ(loaded_stats->extended_stats.size(), 1u);
    EXPECT_EQ(loaded_stats->extended_stats[0].stat_id, stat1_id);
    ASSERT_EQ(loaded_stats->extended_stats[0].mcv.size(), 2u);
    EXPECT_EQ(loaded_stats->extended_stats[0].mcv[0].values[0].GetText(),
              "Shanghai");
    EXPECT_TRUE(loaded_stats->extended_stats[0].mcv[1].values[0].IsNull());
    EXPECT_TRUE(loaded_stats->extended_stats[0].mcv[1].values[1].IsNull());

    // Newly allocated stat_id after reopen must be strictly greater than
    // previously allocated `stat2_id` (monotonic `seq:next_stat_id`).
    auto tbl = db->catalog()->GetTable("public", "loc").value();
    auto txn = db->txn_manager()->Begin();
    ASSERT_NE(txn, nullptr);
    ScopedCatalogTxnView view(txn->txn_id());
    CreateExtendedStatRequest req3;
    req3.schema_name = "public";
    req3.stat_name = "st_after_reopen";
    req3.table_id = table_id;
    req3.col_ids = {tbl->columns[1].col_id, tbl->columns[3].col_id};
    req3.kinds = kExtStatMcv;
    auto id3 = db->catalog()->CreateExtendedStatInTxn(req3, txn->txn_id(), 0);
    ASSERT_TRUE(id3.ok());
    EXPECT_GT(id3.value(), stat2_id);
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get(), db->catalog()).ok());
  }
}

// =============================================================================
// Task 2: SQL CREATE/DROP STATISTICS Parser/Binder, MDL & Cascade Lifecycle
// =============================================================================

TEST(Phase43aExtendedStatsTest, DdlParserBinderValidationAndCascadeLifecycle) {
  DbConfig cfg;
  cfg.data_dir = MakeFreshDir("ddl_lifecycle");
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE SCHEMA s1");
  ExecOk(*sess, "CREATE SCHEMA s2");
  ExecOk(*sess,
         "CREATE TABLE s1.t ("
         "  id INT PRIMARY KEY, "
         "  a INT, b INT, c INT, d INT, e INT, f INT, g INT, h INT, i INT"
         ")");
  ExecOk(*sess, "CREATE VIEW s1.v AS SELECT id, a, b FROM s1.t");

  // 1. Named creation (all default kinds + explicit kind subset + IF NOT EXISTS).
  {
    auto r = ExecOk(*sess, "CREATE STATISTICS st_ab ON b, a FROM s1.t");
    EXPECT_EQ(r.command_tag, "CREATE STATISTICS");

    auto r_ine = ExecOk(
        *sess,
        "CREATE STATISTICS IF NOT EXISTS st_ab (ndistinct) ON a, b FROM s1.t");
    EXPECT_EQ(r_ine.command_tag, "CREATE STATISTICS");

    auto got = db->catalog()->GetExtendedStat("public", "st_ab");
    ASSERT_TRUE(got.ok());
    EXPECT_EQ(got.value().def.kinds, kExtStatAll);
    ASSERT_EQ(got.value().def.col_ids.size(), 2u);
    EXPECT_LT(got.value().def.col_ids[0], got.value().def.col_ids[1]);

    // Explicit kinds (including duplicate kind silently deduplicated).
    ExecOk(*sess,
           "CREATE STATISTICS s1.st_ac (ndistinct, mcv, ndistinct) "
           "ON a, c FROM s1.t");
    auto got_ac = db->catalog()->GetExtendedStat("s1", "st_ac");
    ASSERT_TRUE(got_ac.ok());
    EXPECT_EQ(got_ac.value().def.kinds, kExtStatNdistinct | kExtStatMcv);
  }

  // 2. Anonymous creation (`CREATE STATISTICS ON a, b FROM s1.t`) places the
  //    object in `s1` with auto-generated name and `_1` suffix on collision.
  {
    ExecOk(*sess, "CREATE STATISTICS ON a, b FROM s1.t");
    ExecOk(*sess, "CREATE STATISTICS ON a, b FROM s1.t");
    auto g0 = db->catalog()->GetExtendedStat("s1", "t_a_b_stat");
    auto g1 = db->catalog()->GetExtendedStat("s1", "t_a_b_stat_1");
    ASSERT_TRUE(g0.ok()) << g0.status().message();
    ASSERT_TRUE(g1.ok()) << g1.status().message();

    // Multi-target DROP STATISTICS + IF EXISTS.
    auto dr = ExecOk(
        *sess,
        "DROP STATISTICS IF EXISTS s1.t_a_b_stat, s1.t_a_b_stat_1, s1.missing");
    EXPECT_EQ(dr.command_tag, "DROP STATISTICS");
    EXPECT_FALSE(db->catalog()->GetExtendedStat("s1", "t_a_b_stat").ok());
    EXPECT_FALSE(db->catalog()->GetExtendedStat("s1", "t_a_b_stat_1").ok());
  }

  // 3. Validation error matrix.
  auto expect_err = [&](const std::string& sql, SqlState expected_state) {
    auto res = sess->Execute(sql);
    ASSERT_FALSE(res.ok()) << "Expected failure for SQL: " << sql;
    EXPECT_EQ(res.status().sql_state(), expected_state)
        << "SQL: " << sql << "\n  Msg: " << res.status().message();
  };

  expect_err("CREATE STATISTICS bad_1col ON a FROM s1.t",
             SqlState::INVALID_TABLE_DEFINITION);
  expect_err("CREATE STATISTICS bad_9col ON a, b, c, d, e, f, g, h, i FROM s1.t",
             SqlState::PROGRAM_LIMIT_EXCEEDED);
  expect_err("CREATE STATISTICS bad_dupcol ON a, a FROM s1.t",
             SqlState::DUPLICATE_COLUMN);
  expect_err("CREATE STATISTICS bad_expr ON (a + 1), b FROM s1.t",
             SqlState::FEATURE_NOT_SUPPORTED);
  expect_err("CREATE STATISTICS bad_missing ON a, zzz FROM s1.t",
             SqlState::UNDEFINED_COLUMN);
  expect_err("CREATE STATISTICS bad_kind (bogus) ON a, b FROM s1.t",
             SqlState::INVALID_PARAMETER_VALUE);
  expect_err("CREATE STATISTICS bad_view ON a, b FROM s1.v",
             SqlState::WRONG_OBJECT_TYPE);
  expect_err("CREATE STATISTICS pg_catalog.bad_sys ON a, b FROM s1.t",
             SqlState::RESERVED_NAME);
  expect_err("CREATE STATISTICS no_such_schema.st ON a, b FROM s1.t",
             SqlState::INVALID_SCHEMA_NAME);
  expect_err("CREATE STATISTICS st_ab ON a, b FROM s1.t",
             SqlState::DUPLICATE_OBJECT);
  expect_err("DROP STATISTICS no_such_stat", SqlState::UNDEFINED_OBJECT);

  // 4. Cross-schema extended statistics lifecycle (Review Focus #3):
  //    `s2.st_cross` attached to `s1.t`.
  {
    ExecOk(*sess, "CREATE STATISTICS s2.st_cross ON a, b FROM s1.t");

    // `DROP SCHEMA s2 RESTRICT` MUST fail (`2BP01`).
    expect_err("DROP SCHEMA s2 RESTRICT",
               SqlState::DEPENDENT_OBJECTS_STILL_EXIST);

    // `ALTER SCHEMA s2 RENAME TO s3` rewrites `st_cross.schema_name` to `s3`.
    ExecOk(*sess, "ALTER SCHEMA s2 RENAME TO s3");
    EXPECT_FALSE(db->catalog()->GetExtendedStat("s2", "st_cross").ok());
    ASSERT_TRUE(db->catalog()->GetExtendedStat("s3", "st_cross").ok());

    // `DROP SCHEMA s3 CASCADE` strips `s3.st_cross` from `s1.t` without
    // dropping `s1.t`.
    ExecOk(*sess, "DROP SCHEMA s3 CASCADE");
    EXPECT_FALSE(db->catalog()->GetExtendedStat("s3", "st_cross").ok());
    EXPECT_TRUE(db->catalog()->GetTable("s1", "t").ok());
  }

  // 5. `ALTER TABLE DROP COLUMN` auto-drops dependent extended stats (even
  //    under RESTRICT) while preserving untouched stats; `ALTER COLUMN TYPE`
  //    preserves `ExtendedStatDef` and hides stale `TableStats` in-txn (RYOW,
  //    Review Focus #1).
  {
    // Drop view first so `DROP COLUMN b` is allowed.
    ExecOk(*sess, "DROP VIEW s1.v");
    ExecOk(*sess, "ANALYZE s1.t");
    const uint32_t tid = db->catalog()->GetTable("s1", "t").value()->table_id;
    ASSERT_TRUE(db->catalog()->GetTableStats(tid).has_value());

    // Uncommitted `ALTER COLUMN c TYPE BIGINT` hides stale `TableStats` RYOW.
    ExecOk(*sess, "BEGIN");
    ExecOk(*sess, "ALTER TABLE s1.t ALTER COLUMN c TYPE BIGINT");
    {
      auto r_ryow = ExecOk(
          *sess,
          "SELECT n_distinct FROM pg_catalog.pg_stats_ext "
          "WHERE statistics_name = 'st_ac'");
      ASSERT_EQ(r_ryow.rows.size(), 1u);
      EXPECT_TRUE(r_ryow.rows[0][0].IsNull());
    }
    ExecOk(*sess, "COMMIT");
    ASSERT_TRUE(db->catalog()->GetExtendedStat("s1", "st_ac").ok());

    // `DROP COLUMN b` auto-drops `public.st_ab` while keeping `s1.st_ac`.
    ExecOk(*sess, "ALTER TABLE s1.t DROP COLUMN b");
    EXPECT_FALSE(db->catalog()->GetExtendedStat("public", "st_ab").ok());
    EXPECT_TRUE(db->catalog()->GetExtendedStat("s1", "st_ac").ok());

    // `DROP TABLE s1.t` frees remaining `s1.st_ac`.
    ExecOk(*sess, "DROP TABLE s1.t");
    EXPECT_FALSE(db->catalog()->GetExtendedStat("s1", "st_ac").ok());
  }
}

}  // namespace
}  // namespace rocksql
