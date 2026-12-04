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

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <regex>
#include <string>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr.hpp"
#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "common/status.hpp"
#include "optimizer/cost_model.hpp"
#include "optimizer/logical_properties.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/selectivity_estimator.hpp"
#include "parser/parser.hpp"
#include "planner/logical_plan.hpp"
#include "planner/planner.hpp"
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

// =============================================================================
// Task 3: Row-Level Reservoir Collection in `AnalyzeSingleTable`
// =============================================================================

TEST(Phase43aExtendedStatsTest, AnalyzeCollectsNdistinctDependenciesAndMcv) {
  DbConfig cfg;
  cfg.data_dir = MakeFreshDir("analyze_collect");
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  // 1. Exact FD (`city -> prov`), partial FD (`p_city -> p_prov` at 80%),
  //    independent low-cardinality (`ind_a`, `ind_b`), independent unique
  //    columns (`u1`, `u2`), skewed MCV with NULL tuple, and oversized TEXT.
  ExecOk(*sess,
         "CREATE TABLE geo ("
         "  id INT PRIMARY KEY, "
         "  city TEXT, "
         "  prov TEXT, "
         "  p_city INT, "
         "  p_prov INT, "
         "  ind_a INT, "
         "  ind_b INT, "
         "  u1 INT, "
         "  u2 INT, "
         "  big_txt TEXT"
         ")");

  // Insert 500 rows cleanly in batches.
  {
    std::string sql = "INSERT INTO geo VALUES ";
    for (int i = 0; i < 500; ++i) {
      if (i > 0) sql += ",";
      // Skewed `(city, prov)` with exact FD `city -> prov`:
      //   40% ('Shanghai', 'Shanghai'), 30% ('Beijing', 'Beijing'),
      //   10% (NULL, NULL), 20% spread over 10 cities ('c0'..'c9' -> 'p0'..'p4').
      std::string city_sql;
      std::string prov_sql;
      if (i < 200) {
        city_sql = "'Shanghai'";
        prov_sql = "'Shanghai'";
      } else if (i < 350) {
        city_sql = "'Beijing'";
        prov_sql = "'Beijing'";
      } else if (i < 400) {
        city_sql = "NULL";
        prov_sql = "NULL";
      } else {
        const int c = (i - 400) % 10;
        city_sql = "'c" + std::to_string(c) + "'";
        prov_sql = "'p" + std::to_string(c / 2) + "'";
      }

      // Partial FD: `p_city` in 0..9 (50 rows each).
      //   8 of 10 cities (80% of rows) map uniquely to `p_prov = p_city / 2`;
      //   2 of 10 cities (`p_city` 8, 9 — 20% of rows) split across 2 provinces.
      const int pc = i % 10;
      const int pp = (pc < 8) ? (pc / 2) : ((i / 10) % 2);

      // Independent low-cardinality (`ind_a` in 0..4, `ind_b` in 0..1 — exact
      // Cartesian grid: every `ind_a` has 50/50 `ind_b`, every `ind_b` has
      // all 5 `ind_a`).
      const int ia = i % 5;
      const int ib = (i / 5) % 2;

      // Independent unique columns (`u1 = i`, `u2 = (i * 7) % 500`).
      const int u1 = i;
      const int u2 = (i * 7) % 500;

      // Oversized text (> 1024B) on 5 rows to test safe exclusion.
      std::string big_sql =
          (i < 5) ? ("'" + std::string(1200, 'x') + "'") : "'ok'";

      sql += "(" + std::to_string(i) + "," + city_sql + "," + prov_sql + "," +
             std::to_string(pc) + "," + std::to_string(pp) + "," +
             std::to_string(ia) + "," + std::to_string(ib) + "," +
             std::to_string(u1) + "," + std::to_string(u2) + "," + big_sql +
             ")";
    }
    ExecOk(*sess, sql);
  }

  ExecOk(*sess, "CREATE STATISTICS st_geo ON city, prov FROM geo");
  ExecOk(*sess, "CREATE STATISTICS st_partial (dependencies) ON p_city, p_prov FROM geo");
  ExecOk(*sess, "CREATE STATISTICS st_indep ON ind_a, ind_b FROM geo");
  ExecOk(*sess, "CREATE STATISTICS st_uniq (dependencies) ON u1, u2 FROM geo");
  ExecOk(*sess, "CREATE STATISTICS st_nd_only (ndistinct) ON ind_a, ind_b FROM geo");
  ExecOk(*sess, "CREATE STATISTICS st_big ON big_txt, ind_a FROM geo");

  ExecOk(*sess, "ANALYZE geo");

  auto tbl = db->catalog()->GetTable("public", "geo").value();
  auto stats_opt = db->catalog()->GetTableStats(tbl->table_id);
  ASSERT_TRUE(stats_opt.has_value());
  const TableStats& ts = *stats_opt;

  auto find_ext = [&](std::string_view name) -> const ExtendedStatData* {
    auto r = db->catalog()->GetExtendedStat("public", name);
    if (!r.ok()) return nullptr;
    for (const ExtendedStatData& d : ts.extended_stats) {
      if (d.stat_id == r.value().def.stat_id) {
        return &d;
      }
    }
    return nullptr;
  };

  // (a) `st_geo`: exact `ndistinct = 12` (Shanghai, Beijing, c0..c9 — NULLs
  //     excluded), exact FD `city => prov` with degree 1.0, and MCV capturing
  //     Shanghai (0.40), Beijing (0.30), and (NULL, NULL) (0.10).
  {
    const ExtendedStatData* d = find_ext("st_geo");
    ASSERT_NE(d, nullptr);
    ASSERT_EQ(d->ndistinct.size(), 1u);
    EXPECT_EQ(d->ndistinct[0].ndv, 12u);

    const uint32_t city_cid = tbl->columns[1].col_id;
    const uint32_t prov_cid = tbl->columns[2].col_id;
    bool found_city_to_prov = false;
    bool found_prov_to_city = false;
    for (const DependencyEntry& dep : d->dependencies) {
      if (dep.det_col_ids == std::vector<uint32_t>{city_cid} &&
          dep.dep_col_id == prov_cid) {
        found_city_to_prov = true;
        EXPECT_NEAR(dep.degree, 1.0, 1e-6);
      }
      if (dep.det_col_ids == std::vector<uint32_t>{prov_cid} &&
          dep.dep_col_id == city_cid) {
        found_prov_to_city = true;
      }
    }
    EXPECT_TRUE(found_city_to_prov);
    // Note: Shanghai & Beijing each map 1:1 back (`prov -> city` holds on 350/450
    // non-null rows, i.e., ~0.778), while p0..p4 have 2 cities each.
    EXPECT_TRUE(found_prov_to_city);

    ASSERT_GE(d->mcv.size(), 3u);
    EXPECT_EQ(d->mcv[0].values[0].GetText(), "Shanghai");
    EXPECT_EQ(d->mcv[0].values[1].GetText(), "Shanghai");
    EXPECT_NEAR(d->mcv[0].freq, 0.40, 1e-6);
    EXPECT_NEAR(d->mcv[0].base_freq, 0.40 * 0.40, 1e-6);

    EXPECT_EQ(d->mcv[1].values[0].GetText(), "Beijing");
    EXPECT_NEAR(d->mcv[1].freq, 0.30, 1e-6);

    bool found_null_tuple = false;
    for (const MultiColMcvEntry& m : d->mcv) {
      if (m.values[0].IsNull() && m.values[1].IsNull()) {
        found_null_tuple = true;
        EXPECT_NEAR(m.freq, 0.10, 1e-6);
        EXPECT_NEAR(m.base_freq, 0.10 * 0.10, 1e-6);
      }
    }
    EXPECT_TRUE(found_null_tuple);
  }

  // (b) `st_partial`: `p_city -> p_prov` degree == 0.80, no `ndistinct`/`mcv`.
  {
    const ExtendedStatData* d = find_ext("st_partial");
    ASSERT_NE(d, nullptr);
    EXPECT_TRUE(d->ndistinct.empty());
    EXPECT_TRUE(d->mcv.empty());
    ASSERT_EQ(d->dependencies.size(), 1u);
    EXPECT_EQ(d->dependencies[0].det_col_ids,
              std::vector<uint32_t>{tbl->columns[3].col_id});
    EXPECT_EQ(d->dependencies[0].dep_col_id, tbl->columns[4].col_id);
    EXPECT_NEAR(d->dependencies[0].degree, 0.80, 1e-6);
  }

  // (c) Independent low-cardinality (`ind_a`, `ind_b`) AND independent unique
  //     columns (`u1`, `u2`) MUST emit ZERO dependencies (Review Focus #5).
  {
    const ExtendedStatData* d_ind = find_ext("st_indep");
    ASSERT_NE(d_ind, nullptr);
    EXPECT_TRUE(d_ind->dependencies.empty());
    ASSERT_EQ(d_ind->ndistinct.size(), 1u);
    EXPECT_EQ(d_ind->ndistinct[0].ndv, 10u);

    const ExtendedStatData* d_uniq = find_ext("st_uniq");
    ASSERT_NE(d_uniq, nullptr);
    EXPECT_TRUE(d_uniq->dependencies.empty());

    const ExtendedStatData* d_nd = find_ext("st_nd_only");
    ASSERT_NE(d_nd, nullptr);
    ASSERT_EQ(d_nd->ndistinct.size(), 1u);
    EXPECT_EQ(d_nd->ndistinct[0].ndv, 10u);
    EXPECT_TRUE(d_nd->dependencies.empty());
    EXPECT_TRUE(d_nd->mcv.empty());
  }

  // (d) Oversized `TEXT` (> 1024B) safely excluded from `st_big` without crash.
  {
    const ExtendedStatData* d_big = find_ext("st_big");
    ASSERT_NE(d_big, nullptr);
    ASSERT_EQ(d_big->ndistinct.size(), 1u);
    EXPECT_EQ(d_big->ndistinct[0].ndv, 5u);
  }

  // 2. Sampled Haas-Stokes/Chao `ndistinct` estimator when `row_count >
  //    kAnalyzeSampleRows (30,000)`: 35,000 rows over 200 distinct `(a, b)`.
  {
    ExecOk(*sess, "CREATE TABLE big_nd (id INT PRIMARY KEY, a INT, b INT)");
    ExecOk(*sess,
           "INSERT INTO big_nd "
           "SELECT g, g % 200, (g % 200) / 4 "
           "FROM generate_series(1, 35000) AS g");
    ExecOk(*sess, "CREATE STATISTICS st_big_nd (ndistinct, dependencies) "
                  "ON a, b FROM big_nd");
    ExecOk(*sess, "ANALYZE big_nd");

    auto big_tbl = db->catalog()->GetTable("public", "big_nd").value();
    auto big_stats = db->catalog()->GetTableStats(big_tbl->table_id);
    ASSERT_TRUE(big_stats.has_value());
    EXPECT_EQ(big_stats->row_count, 35000u);
    ASSERT_EQ(big_stats->extended_stats.size(), 1u);
    ASSERT_EQ(big_stats->extended_stats[0].ndistinct.size(), 1u);
    EXPECT_GE(big_stats->extended_stats[0].ndistinct[0].ndv, 170u);
    EXPECT_LE(big_stats->extended_stats[0].ndistinct[0].ndv, 230u);
    ASSERT_GE(big_stats->extended_stats[0].dependencies.size(), 1u);
    EXPECT_NEAR(big_stats->extended_stats[0].dependencies[0].degree, 1.0, 1e-6);
  }
}

// =============================================================================
// Task 4: GUCs, `scan_instance_id` & Multi-Column Selectivity Engine
// =============================================================================

TEST(Phase43aExtendedStatsTest,
     MultiColSelectivityMcvDepsBackoffSplitIndexAndSelfJoin) {
  DbConfig cfg;
  cfg.data_dir = MakeFreshDir("multi_col_selectivity");
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  // 1. Session GUCs `enable_extended_stats` and `enable_exponential_backoff`.
  {
    auto show1 = ExecOk(*sess, "SHOW enable_extended_stats");
    ASSERT_EQ(show1.rows.size(), 1u);
    EXPECT_EQ(show1.rows[0][0].GetText(), "on");

    auto show2 = ExecOk(*sess, "SHOW enable_exponential_backoff");
    ASSERT_EQ(show2.rows.size(), 1u);
    EXPECT_EQ(show2.rows[0][0].GetText(), "on");

    ExecOk(*sess, "SET enable_extended_stats = off");
    ExecOk(*sess, "SET enable_exponential_backoff = off");
    EXPECT_EQ(ExecOk(*sess, "SHOW enable_extended_stats").rows[0][0].GetText(),
              "off");
    EXPECT_EQ(
        ExecOk(*sess, "SHOW enable_exponential_backoff").rows[0][0].GetText(),
        "off");

    ExecOk(*sess, "RESET enable_extended_stats");
    ExecOk(*sess, "RESET enable_exponential_backoff");
    EXPECT_EQ(ExecOk(*sess, "SHOW enable_extended_stats").rows[0][0].GetText(),
              "on");
    EXPECT_EQ(
        ExecOk(*sess, "SHOW enable_exponential_backoff").rows[0][0].GetText(),
        "on");
  }

  // 2. Build a table with:
  //    - Correlated MCV `(city, prov)` (`('Shanghai','Shanghai')` 40%,
  //      `('Beijing','Beijing')` 30%, `(NULL,NULL)` 10%, tail 20%)
  //    - Dependencies-only `(d1, d2, d3)` (`d1 -> d2 -> d3` exact chain)
  //    - Unannotated columns `(u1, u2, u3)` for exponential backoff
  ExecOk(*sess,
         "CREATE TABLE sel_t ("
         "  id INT PRIMARY KEY, "
         "  city TEXT, "
         "  prov TEXT, "
         "  score INT, "
         "  d1 INT, "
         "  d2 INT, "
         "  d3 INT, "
         "  u1 INT, "
         "  u2 INT, "
         "  u3 INT"
         ")");
  {
    std::string sql = "INSERT INTO sel_t VALUES ";
    for (int i = 0; i < 500; ++i) {
      if (i > 0) sql += ",";
      std::string city_s, prov_s;
      if (i < 200) {
        city_s = "'Shanghai'";
        prov_s = "'Shanghai'";
      } else if (i < 350) {
        city_s = "'Beijing'";
        prov_s = "'Beijing'";
      } else if (i < 400) {
        city_s = "NULL";
        prov_s = "NULL";
      } else {
        const int c = (i - 400) % 10;
        city_s = "'c" + std::to_string(c) + "'";
        prov_s = "'p" + std::to_string(c / 2) + "'";
      }
      const int score = (i < 200) ? 80 : 20;
      const int d1 = i % 20;
      const int d2 = d1 / 2;   // 10 values, d1 -> d2 (degree 1.0)
      const int d3 = d2 / 2;   // 5 values, d2 -> d3 (degree 1.0)
      const int u1 = i % 10;   // s = 0.1
      const int u2 = (i / 10) % 5;  // s = 0.2
      const int u3 = (i / 50) % 2;  // s = 0.5
      sql += "(" + std::to_string(i) + "," + city_s + "," + prov_s + "," +
             std::to_string(score) + "," + std::to_string(d1) + "," +
             std::to_string(d2) + "," + std::to_string(d3) + "," +
             std::to_string(u1) + "," + std::to_string(u2) + "," +
             std::to_string(u3) + ")";
    }
    ExecOk(*sess, sql);
  }

  ExecOk(*sess, "CREATE STATISTICS st_mcv (mcv) ON city, prov, score FROM sel_t");
  ExecOk(*sess, "CREATE STATISTICS st_dep (dependencies) ON d1, d2, d3 FROM sel_t");
  ExecOk(*sess, "ANALYZE sel_t");

  auto tbl = db->catalog()->GetTable("public", "sel_t").value();
  std::vector<uint32_t> all_cols;
  for (uint32_t i = 0; i < tbl->columns.size(); ++i) {
    all_cols.push_back(i);
  }
  auto srcs = optimizer_detail::BuildScanColumnSources(*tbl, all_cols,
                                                       db->catalog());
  for (auto& s : srcs) {
    s.scan_instance_id = 1;
  }

  auto make_eq = [&](uint32_t col_idx, Value val) {
    auto col_t = tbl->columns[col_idx].type;
    auto lhs = std::make_unique<BoundColumnRefExpr>(
        ColumnBinding{1, col_idx}, col_idx, col_t, tbl->columns[col_idx].name);
    auto rhs = std::make_unique<BoundConstantExpr>(std::move(val));
    return std::make_unique<BoundBinaryExpr>(
        BinaryOp::EQ, LogicalType{TypeId::BOOLEAN}, std::move(lhs),
        std::move(rhs));
  };

  auto make_cmp = [&](uint32_t col_idx, BinaryOp op, Value val) {
    auto col_t = tbl->columns[col_idx].type;
    auto lhs = std::make_unique<BoundColumnRefExpr>(
        ColumnBinding{1, col_idx}, col_idx, col_t, tbl->columns[col_idx].name);
    auto rhs = std::make_unique<BoundConstantExpr>(std::move(val));
    return std::make_unique<BoundBinaryExpr>(
        op, LogicalType{TypeId::BOOLEAN}, std::move(lhs), std::move(rhs));
  };

  auto make_is_null = [&](uint32_t col_idx) {
    auto col_t = tbl->columns[col_idx].type;
    auto arg = std::make_unique<BoundColumnRefExpr>(
        ColumnBinding{1, col_idx}, col_idx, col_t, tbl->columns[col_idx].name);
    return std::make_unique<BoundNullTestExpr>(NullTestOp::IS_NULL,
                                               std::move(arg));
  };

  const optimizer_detail::SelectivityConfig cfg_all{true, true};
  const optimizer_detail::SelectivityConfig cfg_no_ext{false, true};
  const optimizer_detail::SelectivityConfig cfg_indep{false, false};

  // (a) MCV correlated hit (`city='Shanghai' AND prov='Shanghai'`) == 0.40,
  //     impossible combo (`city='Shanghai' AND prov='Beijing'`) == 0.0,
  //     mixed equality + range (`city='Shanghai' AND score > 50`) == 0.40,
  //     and NULL tuple (`city IS NULL AND prov IS NULL`) == 0.10.
  {
    auto c_sh = make_eq(1, Value::MakeText("Shanghai"));
    auto p_sh = make_eq(2, Value::MakeText("Shanghai"));
    auto p_bj = make_eq(2, Value::MakeText("Beijing"));
    auto sc_gt = make_cmp(3, BinaryOp::GT, Value::MakeInt4(50));
    auto c_null = make_is_null(1);
    auto p_null = make_is_null(2);

    const double sel_sh =
        optimizer_detail::EstimateAndConjunctsSelectivityPhysical(
            {c_sh.get(), p_sh.get()}, srcs, cfg_all);
    EXPECT_NEAR(sel_sh, 0.40, 0.02);

    const double sel_sh_indep =
        optimizer_detail::EstimateAndConjunctsSelectivityPhysical(
            {c_sh.get(), p_sh.get()}, srcs, cfg_indep);
    EXPECT_NEAR(sel_sh_indep, 0.16, 0.02);

    const double sel_imp =
        optimizer_detail::EstimateAndConjunctsSelectivityPhysical(
            {c_sh.get(), p_bj.get()}, srcs, cfg_all);
    EXPECT_NEAR(sel_imp, 0.0, 0.01);

    const double sel_mix =
        optimizer_detail::EstimateAndConjunctsSelectivityPhysical(
            {c_sh.get(), sc_gt.get()}, srcs, cfg_all);
    EXPECT_NEAR(sel_mix, 0.40, 0.02);

    const double sel_null =
        optimizer_detail::EstimateAndConjunctsSelectivityPhysical(
            {c_null.get(), p_null.get()}, srcs, cfg_all);
    EXPECT_NEAR(sel_null, 0.10, 0.02);
  }

  // (b) Dependencies chain `d1 = 4 AND d2 = 2 AND d3 = 1`:
  //     `d1` has sel 0.05; `d1 -> d2` (1.0) and `d2 -> d3` (1.0) => 0.05 (not
  //     0.05 * 0.10 * 0.20 = 0.001).
  {
    auto e1 = make_eq(4, Value::MakeInt4(4));
    auto e2 = make_eq(5, Value::MakeInt4(2));
    auto e3 = make_eq(6, Value::MakeInt4(1));

    const double sel_dep =
        optimizer_detail::EstimateAndConjunctsSelectivityPhysical(
            {e1.get(), e2.get(), e3.get()}, srcs, cfg_all);
    EXPECT_NEAR(sel_dep, 0.05, 0.005);

    const double sel_indep =
        optimizer_detail::EstimateAndConjunctsSelectivityPhysical(
            {e1.get(), e2.get(), e3.get()}, srcs, cfg_indep);
    EXPECT_NEAR(sel_indep, 0.001, 0.0005);
  }

  // (c) Exponential backoff on unannotated `(u1, u2, u3)` (`0.1, 0.2, 0.5`):
  //     `0.1 * 0.2^(1/2) * 0.5^(1/4)` vs independent `0.1 * 0.2 * 0.5 = 0.01`.
  {
    auto e_u1 = make_eq(7, Value::MakeInt4(1));
    auto e_u2 = make_eq(8, Value::MakeInt4(1));
    auto e_u3 = make_eq(9, Value::MakeInt4(1));

    const double expected_bo =
        0.1 * std::pow(0.2, 0.5) * std::pow(0.5, 0.25);
    const double sel_bo =
        optimizer_detail::EstimateAndConjunctsSelectivityPhysical(
            {e_u1.get(), e_u2.get(), e_u3.get()}, srcs, cfg_no_ext);
    EXPECT_NEAR(sel_bo, expected_bo, 0.005);

    const double sel_ind =
        optimizer_detail::EstimateAndConjunctsSelectivityPhysical(
            {e_u1.get(), e_u2.get(), e_u3.get()}, srcs, cfg_indep);
    EXPECT_NEAR(sel_ind, 0.01, 0.002);
  }

  // (d) Split `IndexScan(city='Shanghai')` + residual `Filter(prov='Shanghai')`
  //     conditional parity (Review Focus #4): pinned `city='Shanghai'` on `srcs`
  //     must yield conditional `P(prov='Shanghai' | city='Shanghai') == 1.0`.
  {
    auto pinned_srcs = srcs;
    pinned_srcs[1].pinned_constant = Value::MakeText("Shanghai");
    auto p_sh = make_eq(2, Value::MakeText("Shanghai"));
    const double cond_mcv =
        optimizer_detail::EstimateAndConjunctsSelectivityPhysical(
            {p_sh.get()}, pinned_srcs, cfg_all);
    EXPECT_NEAR(cond_mcv, 1.0, 0.02);

    // Same for dependencies: pinned `d1 = 4` + residual `d2 = 2` => 1.0.
    auto dep_pinned = srcs;
    dep_pinned[4].pinned_constant = Value::MakeInt4(4);
    auto e2 = make_eq(5, Value::MakeInt4(2));
    const double cond_dep =
        optimizer_detail::EstimateAndConjunctsSelectivityPhysical(
            {e2.get()}, dep_pinned, cfg_all);
    EXPECT_NEAR(cond_dep, 1.0, 0.02);

    // Same for backoff: pinned `u1 = 1` (0.1) + residual `u2 = 1` (0.2) =>
    // `backoff(0.1, 0.2) / 0.1 == 0.2^(1/2)`.
    auto bo_pinned = srcs;
    bo_pinned[7].pinned_constant = Value::MakeInt4(1);
    auto e_u2 = make_eq(8, Value::MakeInt4(1));
    const double cond_bo =
        optimizer_detail::EstimateAndConjunctsSelectivityPhysical(
            {e_u2.get()}, bo_pinned, cfg_no_ext);
    EXPECT_NEAR(cond_bo, std::pow(0.2, 0.5), 0.01);
  }

  // (e) Composite `IndexScan` (`EstimateSingleRangeSelectivity`) consistency,
  //     including dynamic `INLJ` `eq_prefix_exprs` on `(d1, d2)`.
  {
    auto tbl_stats = db->catalog()->GetTableStats(tbl->table_id);
    ASSERT_TRUE(tbl_stats.has_value());

    IndexScanRange const_rng;
    const_rng.eq_prefix_exprs.push_back(
        std::make_unique<BoundConstantExpr>(Value::MakeText("Shanghai")));
    const_rng.eq_prefix_exprs.push_back(
        std::make_unique<BoundConstantExpr>(Value::MakeText("Shanghai")));
    const double idx_mcv_sel =
        optimizer_detail::EstimateSingleRangeSelectivity(
            *tbl, {1, 2}, const_rng, tbl_stats, 500.0, cfg_all);
    EXPECT_NEAR(idx_mcv_sel, 0.40, 0.02);

    // Dynamic `INLJ` probe (`d1 = outer.x AND d2 = outer.y`): uses `d1 -> d2`.
    IndexScanRange dyn_rng;
    dyn_rng.eq_prefix_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
        ColumnBinding{99, 0}, 0, LogicalType{TypeId::INT4}, "x"));
    dyn_rng.eq_prefix_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
        ColumnBinding{99, 1}, 1, LogicalType{TypeId::INT4}, "y"));
    const double idx_dyn_sel =
        optimizer_detail::EstimateSingleRangeSelectivity(
            *tbl, {4, 5}, dyn_rng, tbl_stats, 500.0, cfg_all);
    EXPECT_NEAR(idx_dyn_sel, 0.05, 0.005);
  }

  // (f) Self-join & outer-join nullable-side isolation (Review Focus #2):
  //     `t1.city = 'Shanghai' AND t2.city = 'Beijing'` across two distinct
  //     `scan_instance_id`s MUST NOT falsely contradict (`0.0`) or apply
  //     single-table MCV/backoff across `t1` and `t2`.
  {
    std::vector<ColumnStatSource> sj_srcs;
    sj_srcs.push_back(srcs[1]);  // slot 0: t1.city (scan_instance_id = 1)
    ColumnStatSource t2_city = srcs[1];
    t2_city.scan_instance_id = 2;  // slot 1: t2.city (scan_instance_id = 2)
    sj_srcs.push_back(t2_city);

    auto t1_eq = std::make_unique<BoundBinaryExpr>(
        BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
        std::make_unique<BoundColumnRefExpr>(ColumnBinding{1, 1}, 0,
                                             LogicalType{TypeId::TEXT}, "city"),
        std::make_unique<BoundConstantExpr>(Value::MakeText("Shanghai")));
    auto t2_eq = std::make_unique<BoundBinaryExpr>(
        BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
        std::make_unique<BoundColumnRefExpr>(ColumnBinding{2, 1}, 1,
                                             LogicalType{TypeId::TEXT}, "city"),
        std::make_unique<BoundConstantExpr>(Value::MakeText("Beijing")));

    const double sj_sel =
        optimizer_detail::EstimateAndConjunctsSelectivityPhysical(
            {t1_eq.get(), t2_eq.get()}, sj_srcs, cfg_all);
    EXPECT_NEAR(sj_sel, 0.40 * 0.30, 0.01);

    // `ClearPinnedConstantsPhysical` clears `scan_instance_id` to `0`.
    optimizer_detail::ClearPinnedConstantsPhysical(&sj_srcs);
    EXPECT_EQ(sj_srcs[0].scan_instance_id, 0u);
    EXPECT_EQ(sj_srcs[1].scan_instance_id, 0u);
  }
}

TEST(Phase43aExtendedStatsTest,
     MultiColGroupByAndDistinctNdistinctLogicalAndPhysical) {
  auto dir = MakeFreshDir("task5_groupby_distinct");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  // Create a 1,000-row table with:
  //   - `city` (20 values: 0..19) functionally determining `province` (10 values:
  //     city / 2), so exact joint `ndistinct(city, province) == 20`, while
  //     independent product `ndv(city) * ndv(province) == 200`.
  //   - `category` (5 values: 0..4), independent of `(city, province)`.
  //   - `score` (0..999), uniform for upstream filtering (`WHERE score < 10`).
  ExecOk(*sess,
         "CREATE TABLE geo ("
         "  id INT PRIMARY KEY,"
         "  city INT NOT NULL,"
         "  province INT NOT NULL,"
         "  category INT NOT NULL,"
         "  score INT NOT NULL"
         ")");
  ExecOk(*sess,
         "INSERT INTO geo "
         "SELECT g, (g % 20), ((g % 20) / 2), ((g / 20) % 5), (g - 1) "
         "FROM generate_series(1, 1000) AS g");

  // Also create an unanalyzed table to verify `DISTINCT` 0.7x fallback.
  ExecOk(*sess, "CREATE TABLE unan (a INT, b INT)");
  ExecOk(*sess,
         "INSERT INTO unan SELECT g % 10, g % 5 "
         "FROM generate_series(1, 100) AS g");

  ExecOk(*sess,
         "CREATE STATISTICS geo_cp_stat (ndistinct) ON city, province FROM geo");
  ExecOk(*sess, "ANALYZE geo");

  auto build_logical = [&](const std::string& sql) {
    auto parsed = Parser::Parse(sql);
    EXPECT_TRUE(parsed.ok()) << parsed.status().message();
    auto bound = Binder::Bind(*parsed.value()[0], *db->catalog());
    EXPECT_TRUE(bound.ok()) << bound.status().message();
    auto plan = Planner::CreateLogicalPlan(*bound.value());
    EXPECT_TRUE(plan.ok()) << plan.status().message();
    return std::move(plan.value());
  };

  auto extract_explain_rows = [&](const std::string& sql,
                                  const std::string& op_name) -> double {
    QueryResult qr = ExecOk(*sess, "EXPLAIN " + sql);
    std::regex re(op_name + R"([^\n]*rows=([0-9]+(?:\.[0-9]+)?))");
    for (const auto& row : qr.rows) {
      if (row.empty() || row[0].IsNull()) {
        continue;
      }
      const std::string line = row[0].GetText();
      std::smatch m;
      if (std::regex_search(line, m, re)) {
        return std::stod(m[1].str());
      }
    }
    ADD_FAILURE() << "Operator '" << op_name << "' not found in EXPLAIN for: "
                  << sql;
    return -1.0;
  };

  // 1. `GROUP BY city, province`: both LogicalPropertyDeriver AND Physical
  //    EXPLAIN (`HashAgg`) must report ~20 rows (not 200).
  {
    const std::string q =
        "SELECT city, province, COUNT(*) FROM geo GROUP BY city, province";
    auto lp = build_logical(q);
    LogicalPropertyDeriver d_on(db->catalog(),
                                std::numeric_limits<uint64_t>::max(), nullptr,
                                SelectivityConfig{true, true});
    EXPECT_NEAR(d_on.Derive(*lp).estimated_rows, 20.0, 2.0);

    const double phys_rows = extract_explain_rows(q, "HashAgg");
    EXPECT_NEAR(phys_rows, 20.0, 2.0);
  }

  // 2. `GROUP BY city, province, category`: greedy cover uses `ndistinct(city,
  //    province) = 20` * `ndv(category) = 5` == 100 (not 20 * 10 * 5 = 1000).
  {
    const std::string q =
        "SELECT city, province, category, COUNT(*) FROM geo "
        "GROUP BY city, province, category";
    auto lp = build_logical(q);
    LogicalPropertyDeriver d_on(db->catalog(),
                                std::numeric_limits<uint64_t>::max(), nullptr,
                                SelectivityConfig{true, true});
    EXPECT_NEAR(d_on.Derive(*lp).estimated_rows, 100.0, 5.0);

    const double phys_rows = extract_explain_rows(q, "HashAgg");
    EXPECT_NEAR(phys_rows, 100.0, 5.0);
  }

  // 3. Upstream filter `WHERE score < 10` (child_rows ~ 10): Cardenas / Yao
  //    occupancy scaling produces smooth `20 * (1 - (1 - 1/20)^10) ~= 8.03`
  //    strictly in `[1, min(child_rows, 20)]`.
  {
    const std::string q =
        "SELECT city, province, COUNT(*) FROM geo "
        "WHERE score < 10 GROUP BY city, province";
    auto lp = build_logical(q);
    LogicalPropertyDeriver d_on(db->catalog(),
                                std::numeric_limits<uint64_t>::max(), nullptr,
                                SelectivityConfig{true, true});
    const double log_rows = d_on.Derive(*lp).estimated_rows;
    const double expected =
        20.0 * (-std::expm1(10.0 * std::log1p(-1.0 / 20.0)));
    EXPECT_NEAR(log_rows, expected, 1.5);
    EXPECT_LT(log_rows, 10.0);

    const double phys_rows = extract_explain_rows(q, "HashAgg");
    EXPECT_NEAR(phys_rows, expected, 1.5);
  }

  // 4. `SELECT DISTINCT city, province FROM geo`: both LogicalDistinct AND
  //    PhysicalDistinctNode (`EXPLAIN`) use `ndistinct(city, province) = 20`
  //    instead of `1000 * 0.7 = 700`; unanalyzed table still falls back to
  //    `default_rows * 0.7 = 700`.
  {
    const std::string q = "SELECT DISTINCT city, province FROM geo";
    auto lp = build_logical(q);
    LogicalPropertyDeriver d_on(db->catalog(),
                                std::numeric_limits<uint64_t>::max(), nullptr,
                                SelectivityConfig{true, true});
    EXPECT_NEAR(d_on.Derive(*lp).estimated_rows, 20.0, 2.0);

    const double phys_rows = extract_explain_rows(q, "Distinct");
    EXPECT_NEAR(phys_rows, 20.0, 2.0);

    // Unanalyzed table: falls back to `kDefaultTableRows * 0.7 = 700`.
    const std::string q_unan = "SELECT DISTINCT a, b FROM unan";
    const double unan_rows = extract_explain_rows(q_unan, "Distinct");
    EXPECT_NEAR(unan_rows, 700.0, 1.0);
  }

  // 5. Self-join `GROUP BY g1.city, g2.province` MUST NOT collapse using
  //    single-table `ndistinct(city, province)` (Review Focus #2).
  {
    const std::string q =
        "SELECT g1.city, g2.province, COUNT(*) "
        "FROM geo g1 JOIN geo g2 ON g1.id = g2.id "
        "GROUP BY g1.city, g2.province";
    auto lp = build_logical(q);
    LogicalPropertyDeriver d_on(db->catalog(),
                                std::numeric_limits<uint64_t>::max(), nullptr,
                                SelectivityConfig{true, true});
    // Independent `ndv(g1.city) * ndv(g2.province) = 20 * 10 = 200` (not 20).
    EXPECT_GE(d_on.Derive(*lp).estimated_rows, 150.0);

    const double phys_rows = extract_explain_rows(q, "HashAgg");
    EXPECT_GE(phys_rows, 150.0);
  }

  // 6. `SET enable_extended_stats = off` reverts `GROUP BY` to 200 and
  //    `DISTINCT` to 700 cleanly.
  {
    ExecOk(*sess, "SET enable_extended_stats = off");
    const double gb_off = extract_explain_rows(
        "SELECT city, province, COUNT(*) FROM geo GROUP BY city, province",
        "HashAgg");
    EXPECT_NEAR(gb_off, 200.0, 5.0);

    const double dist_off = extract_explain_rows(
        "SELECT DISTINCT city, province FROM geo", "Distinct");
    EXPECT_NEAR(dist_off, 700.0, 5.0);
    ExecOk(*sess, "RESET enable_extended_stats");
  }
}

TEST(Phase43aExtendedStatsTest, ReviewHardeningRegressions) {
  auto dir = MakeFreshDir("review_hardening");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  // ---------------------------------------------------------------------------
  // Finding #1: Haas-Stokes / Chao `ndistinct` extrapolation when `N > 30,000`
  //             and `f1 > 0` (unique pairs + 25k-cardinality pairs).
  // ---------------------------------------------------------------------------
  {
    ExecOk(*sess,
           "CREATE TABLE hi_card ("
           "  id INT PRIMARY KEY,"
           "  u1 INT NOT NULL,"
           "  u2 INT NOT NULL,"
           "  m1 INT NOT NULL,"
           "  m2 INT NOT NULL"
           ")");
    ExecOk(*sess,
           "INSERT INTO hi_card "
           "SELECT g, g, g, g % 25000, g % 25000 "
           "FROM generate_series(1, 35000) AS g");
    ExecOk(*sess,
           "CREATE STATISTICS hi_u_stat (ndistinct) ON u1, u2 FROM hi_card");
    ExecOk(*sess,
           "CREATE STATISTICS hi_m_stat (ndistinct) ON m1, m2 FROM hi_card");
    ExecOk(*sess, "ANALYZE hi_card");

    const uint32_t tid =
        db->catalog()->GetTable("public", "hi_card").value()->table_id;
    auto st = db->catalog()->GetTableStats(tid);
    ASSERT_TRUE(st.has_value());
    ASSERT_EQ(st->extended_stats.size(), 2u);

    // Unique pairs (`u1 = u2 = g` over 35,000 rows, sample = 30,000, f1 = d):
    // Haas-Stokes MUST extrapolate all the way to 35,000 (not clamp at 30,000).
    const uint64_t u_ndv = st->extended_stats[0].ndistinct[0].ndv;
    EXPECT_EQ(u_ndv, 35000u);

    // 25,000 distinct pairs over 35,000 rows: sample sees d ~ 22,000 with
    // large f1; extrapolated ndv MUST exceed 23,500 (near true 25,000).
    const uint64_t m_ndv = st->extended_stats[1].ndistinct[0].ndv;
    EXPECT_GE(m_ndv, 23500u);
    EXPECT_LE(m_ndv, 28000u);
  }

  // ---------------------------------------------------------------------------
  // Finding #2: Split `IndexScan(a, b)` + `Filter(c)` MUST NOT dampen `c`
  //             against priors `(a, b)` already consumed by `MCV(a, b)` or
  //             `DEP(a -> b)`.
  // ---------------------------------------------------------------------------
  {
    ExecOk(*sess,
           "CREATE TABLE split_t ("
           "  id INT PRIMARY KEY,"
           "  a INT NOT NULL,"
           "  b INT NOT NULL,"
           "  c INT NOT NULL"
           ")");
    ExecOk(*sess,
           "INSERT INTO split_t "
           "SELECT g, g % 20, g % 20, g % 10 "
           "FROM generate_series(1, 1000) AS g");
    ExecOk(*sess,
           "CREATE STATISTICS split_ab_stat (mcv, dependencies) "
           "ON a, b FROM split_t");
    ExecOk(*sess, "ANALYZE split_t");

    auto tbl = db->catalog()->GetTable("public", "split_t").value();
    auto srcs = optimizer_detail::BuildScanColumnSources(
        *tbl, {0, 1, 2, 3}, db->catalog());
    for (auto& s : srcs) {
      s.scan_instance_id = 1;
    }

    auto make_eq = [&](uint32_t col_idx, int32_t v) {
      return std::make_unique<BoundBinaryExpr>(
          BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
          std::make_unique<BoundColumnRefExpr>(
              ColumnBinding{1, col_idx}, col_idx, LogicalType{TypeId::INT4},
              tbl->columns[col_idx].name),
          std::make_unique<BoundConstantExpr>(Value::MakeInt4(v)));
    };

    auto eq_a = make_eq(1, 1);
    auto eq_b = make_eq(2, 1);
    auto eq_c = make_eq(3, 1);
    const optimizer_detail::SelectivityConfig cfg_all{true, true};

    // SeqScan joint: `MCV(a=1, b=1) = 0.05` * unconsumed `c=1 (0.10)` = `0.005`.
    const double joint_sel =
        optimizer_detail::EstimateAndConjunctsSelectivityPhysical(
            {eq_a.get(), eq_b.get(), eq_c.get()}, srcs, cfg_all);
    EXPECT_NEAR(joint_sel, 0.005, 0.0005);

    // Split `IndexScan(a=1, b=1)` + residual `Filter(c=1)`: conditional sel
    // MUST equal `0.10` (so `0.05 * 0.10 == 0.005`), NOT dampened by backoff!
    auto pinned = srcs;
    pinned[1].pinned_constant = Value::MakeInt4(1);
    pinned[2].pinned_constant = Value::MakeInt4(1);
    const double cond_c =
        optimizer_detail::EstimateAndConjunctsSelectivityPhysical(
            {eq_c.get()}, pinned, cfg_all);
    EXPECT_NEAR(cond_c, 0.10, 0.005);
  }

  // ---------------------------------------------------------------------------
  // Finding #3: Join `ON` single-table multi-column predicates MUST use
  //             extended stats consistently across LogicalJoin & HashJoin.
  // ---------------------------------------------------------------------------
  {
    ExecOk(*sess,
           "CREATE TABLE j_left (id INT PRIMARY KEY, k INT NOT NULL)");
    ExecOk(*sess,
           "INSERT INTO j_left SELECT g, g % 10 FROM generate_series(1, 100) AS g");
    ExecOk(*sess,
           "CREATE TABLE j_right ("
           "  id INT PRIMARY KEY,"
           "  k INT NOT NULL,"
           "  city TEXT NOT NULL,"
           "  prov TEXT NOT NULL"
           ")");
    ExecOk(*sess,
           "INSERT INTO j_right "
           "SELECT g, g % 10, "
           "       CASE WHEN g <= 400 THEN 'Shanghai' "
           "            ELSE 'City_' || (g % 20)::TEXT END, "
           "       CASE WHEN g <= 400 THEN 'Shanghai' "
           "            ELSE 'Prov_' || (g % 20)::TEXT END "
           "FROM generate_series(1, 1000) AS g");
    ExecOk(*sess,
           "CREATE STATISTICS jr_cp_stat (mcv, dependencies, ndistinct) "
           "ON city, prov FROM j_right");
    ExecOk(*sess, "ANALYZE j_left");
    ExecOk(*sess, "ANALYZE j_right");

    // `LEFT JOIN` with correlated filter on nullable right side in `ON`:
    // 100 * 1000 * (1/10 equi) * 0.40 (MCV) = 4,000 rows (vs 1,600 independent).
    const std::string q =
        "SELECT l.id, r.id FROM j_left l LEFT JOIN j_right r "
        "ON l.k = r.k AND r.city = 'Shanghai' AND r.prov = 'Shanghai'";

    auto parsed = Parser::Parse(q);
    ASSERT_TRUE(parsed.ok());
    auto bound = Binder::Bind(*parsed.value()[0], *db->catalog());
    ASSERT_TRUE(bound.ok());
    auto lp = Planner::CreateLogicalPlan(*bound.value());
    ASSERT_TRUE(lp.ok());

    LogicalPropertyDeriver deriver(db->catalog(),
                                   std::numeric_limits<uint64_t>::max(),
                                   nullptr, SelectivityConfig{true, true});
    const double log_rows = deriver.Derive(*lp.value()).estimated_rows;
    EXPECT_NEAR(log_rows, 4000.0, 200.0);

    // Lower directly WITHOUT predicate pushdown so `r.city = 'Shanghai' AND
    // r.prov = 'Shanghai'` stays inside `PhysicalHashJoinNode::residual_condition`
    // on a `LEFT JOIN` (verifying pre-null-padding `cond_srcs` evaluation!).
    OptimizerContext hj_ctx;
    hj_ctx.catalog = db->catalog();
    auto raw_phys = Planner::CreatePhysicalPlan(*lp.value(), hj_ctx);
    ASSERT_TRUE(raw_phys.ok());
    EXPECT_NEAR(raw_phys.value()->estimated_rows, 4000.0, 200.0);

    // Physical `HashJoin` EXPLAIN must also agree (~4000, not ~1600).
    QueryResult qr = ExecOk(*sess, "EXPLAIN " + q);
    std::regex re(R"(HashJoin[^\n]*rows=([0-9]+(?:\.[0-9]+)?))");
    double hj_rows = -1.0;
    for (const auto& r : qr.rows) {
      std::smatch m;
      const std::string line = r[0].GetText();
      if (std::regex_search(line, m, re)) {
        hj_rows = std::stod(m[1].str());
        break;
      }
    }
    EXPECT_NEAR(hj_rows, 4000.0, 200.0);
  }

  // ---------------------------------------------------------------------------
  // Finding #4: Physical `RECURSIVE_UNION` clears `scan_instance_id` on work
  //             table, and `HASH_AGG` (`ROLLUP`) only propagates common keys.
  // ---------------------------------------------------------------------------
  {
    const std::string q_rollup =
        "SELECT city, prov, COUNT(*) FROM j_right "
        "GROUP BY ROLLUP(city, prov)";
    auto parsed = Parser::Parse(q_rollup);
    ASSERT_TRUE(parsed.ok());
    auto bound = Binder::Bind(*parsed.value()[0], *db->catalog());
    ASSERT_TRUE(bound.ok());
    auto lp = Planner::CreateLogicalPlan(*bound.value());
    ASSERT_TRUE(lp.ok());
    OptimizerContext ctx;
    ctx.catalog = db->catalog();
    auto phys = Planner::CreatePhysicalPlan(*lp.value(), ctx);
    ASSERT_TRUE(phys.ok());
    auto agg_srcs = CostModel::ResolvePhysicalColumnSources(*phys.value(), ctx);
    ASSERT_GE(agg_srcs.size(), 2u);
    // Neither `city` nor `prov` is present in the empty grouping set `()`, so
    // `ResolvePhysicalColumnSources` MUST NOT propagate base-table stats.
    EXPECT_FALSE(agg_srcs[0].col_stats.has_value());
    EXPECT_EQ(agg_srcs[0].scan_instance_id, 0u);
    EXPECT_FALSE(agg_srcs[1].col_stats.has_value());
    EXPECT_EQ(agg_srcs[1].scan_instance_id, 0u);

    // Recursive CTE work-table scan must clear `scan_instance_id` physically.
    const std::string q_rec =
        "WITH RECURSIVE r(city, prov, n) AS ("
        "  SELECT city, prov, 1 FROM j_right WHERE id = 1 "
        "  UNION ALL "
        "  SELECT r.city, r.prov, r.n + 1 FROM r "
        "  WHERE r.n < 2 AND r.city = 'Shanghai' AND r.prov = 'Shanghai'"
        ") SELECT * FROM r";
    auto p_rec = Parser::Parse(q_rec);
    ASSERT_TRUE(p_rec.ok());
    auto b_rec = Binder::Bind(*p_rec.value()[0], *db->catalog());
    ASSERT_TRUE(b_rec.ok());
    auto l_rec = Planner::CreateLogicalPlan(*b_rec.value());
    ASSERT_TRUE(l_rec.ok());

    // Compare logical vs physical row estimate on the recursive term's filter:
    // both must treat `r.city` and `r.prov` with `scan_instance_id == 0`
    // (independent `0.4 * 0.4`, NOT base-table MCV `0.4`).
    LogicalPropertyDeriver d_rec(db->catalog(),
                                 std::numeric_limits<uint64_t>::max(), nullptr,
                                 SelectivityConfig{true, true});
    const LogicalPlanNode* rec_node = l_rec.value().get();
    while (rec_node != nullptr &&
           rec_node->kind != LogicalPlanKind::RECURSIVE_UNION &&
           !rec_node->children.empty()) {
      rec_node = rec_node->children[0].get();
    }
    ASSERT_NE(rec_node, nullptr);
    ASSERT_EQ(rec_node->kind, LogicalPlanKind::RECURSIVE_UNION);
    (void)d_rec.Derive(*l_rec.value());
    const double log_rec_term_rows =
        d_rec.Derive(*rec_node->children[1]).estimated_rows;

    auto phys_rec = Planner::CreatePhysicalPlan(*l_rec.value(), ctx);
    ASSERT_TRUE(phys_rec.ok());
    const PhysicalPlanNode* p_ru = phys_rec.value().get();
    while (p_ru != nullptr && p_ru->kind != PhysicalPlanKind::RECURSIVE_UNION &&
           !p_ru->children.empty()) {
      p_ru = p_ru->children[0].get();
    }
    ASSERT_NE(p_ru, nullptr);
    ASSERT_EQ(p_ru->kind, PhysicalPlanKind::RECURSIVE_UNION);
    const double phys_rec_term_rows = p_ru->children[1]->estimated_rows;
    EXPECT_NEAR(phys_rec_term_rows, log_rec_term_rows, 0.05);
  }

  // ---------------------------------------------------------------------------
  // Finding #5: `BuildMultiColMcv` must divide frequencies by `sample_n`, NOT
  //             `eligible_rows` (oversized varlens > 1024B must not inflate).
  // ---------------------------------------------------------------------------
  {
    ExecOk(*sess,
           "CREATE TABLE wide_t ("
           "  id INT PRIMARY KEY,"
           "  big_txt TEXT NOT NULL,"
           "  tag INT NOT NULL"
           ")");
    ExecOk(*sess,
           "INSERT INTO wide_t "
           "SELECT g, "
           "       CASE WHEN g <= 20 THEN 'short' ELSE repeat('x', 2000) END, "
           "       CASE WHEN g <= 20 THEN 1 ELSE 2 END "
           "FROM generate_series(1, 100) AS g");
    ExecOk(*sess,
           "CREATE STATISTICS wide_stat (mcv) ON big_txt, tag FROM wide_t");
    ExecOk(*sess, "ANALYZE wide_t");

    const uint32_t tid =
        db->catalog()->GetTable("public", "wide_t").value()->table_id;
    auto st = db->catalog()->GetTableStats(tid);
    ASSERT_TRUE(st.has_value());
    ASSERT_EQ(st->extended_stats.size(), 1u);
    ASSERT_EQ(st->extended_stats[0].mcv.size(), 1u);
    // 20 / 100 = 0.20 (NOT 20 / 20 = 1.0!).
    EXPECT_NEAR(st->extended_stats[0].mcv[0].freq, 0.20, 0.01);
  }

  // ---------------------------------------------------------------------------
  // Finding #6: UTF-8 multi-byte boundary safety in anonymous stat synthesis.
  // ---------------------------------------------------------------------------
  {
    // 1-byte `'a'` + 10x 3-byte UTF-8 `'表'` (31B) + `'_'` (1B) + 10x 3-byte
    // `'列'` (30B): `max_stem = 58` lands at byte 26 of the 30B column name
    // (mid-codepoint!), verifying UTF-8 safe truncation and JSON persistence.
    ExecOk(*sess,
           "CREATE TABLE \"a表表表表表表表表表表\" ("
           "  \"列列列列列列列列列列\" INT,"
           "  \"值值值值值值值值值值\" INT"
           ")");
    ExecOk(*sess,
           "CREATE STATISTICS ON \"列列列列列列列列列列\", "
           "\"值值值值值值值值值值\" FROM \"a表表表表表表表表表表\"");
    auto qr = ExecOk(*sess,
                     "SELECT stxname FROM pg_catalog.pg_statistic_ext "
                     "WHERE stxname LIKE 'a%_stat'");
    EXPECT_EQ(qr.rows.size(), 1u);
  }
}

}  // namespace
}  // namespace rocksql
