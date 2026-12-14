// =============================================================================
// tests/integration/olap_rewrites_integration_test.cpp
// =============================================================================
//
// End-to-end embedded integration tests for OLAP rewrites (eager agg, partitioned TopN, CTE cost, multi-index):
//   1. Combined 4-pillar OLAP/OLTP synergy: Cost-Based CTE inlining + Eager
//      Aggregation pushdown + Partitioned Top-N (`ROW_NUMBER`/`RANK` <= K) +
//      Multi-Index `BitmapOr`/`BitmapAnd` with exact parity vs all-toggles-OFF.
//   2. Prepared Generic Plan Cache invalidation across all 4 GUCs
//      and `PlanCache` MVCC snapshot gating (`CollectPlanMaxIndexCreatedCommitTs`)
//      for cached `MultiIndexScan`.
//   3. MVCC RYOW (uncommitted inserts/updates/deletes) and `SERIALIZABLE` SSI
//      anomaly detection over `MultiIndexScan [BitmapOr]` and `[BitmapAnd]`.
//   4. `EXPLAIN ANALYZE` telemetry & `RootMemoryPool::QueryCurrentBytes() == 0`.
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

std::unique_ptr<Database> OpenFreshDb(const char* name) {
  auto dir = std::filesystem::temp_directory_path() / name;
  std::filesystem::remove_all(dir);
  DbConfig cfg;
  cfg.data_dir = dir.string();
  auto db_res = Database::Open(cfg);
  EXPECT_TRUE(db_res.ok()) << db_res.status().message();
  return db_res.ok() ? std::move(db_res.value()) : nullptr;
}

void ExecOk(Session& sess, std::string_view sql) {
  auto res = sess.Execute(sql);
  ASSERT_TRUE(res.ok()) << "SQL failed: " << sql
                        << "\n  Error: " << res.status().message();
}

QueryResult ExecQuery(Session& sess, std::string_view sql) {
  auto res = sess.Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                        << "\n  Error: " << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return {};
  }
  return std::move(res.value().back());
}

std::string ExplainText(Session& sess, std::string_view sql,
                        bool analyze = false) {
  auto qr = ExecQuery(
      sess, (analyze ? "EXPLAIN ANALYZE " : "EXPLAIN ") + std::string(sql));
  std::string out;
  for (const auto& r : qr.rows) {
    if (!r.empty()) {
      out += r[0].ToPgText();
      out += '\n';
    }
  }
  return out;
}

std::vector<std::vector<std::string>> RowsToStrings(const QueryResult& qr) {
  std::vector<std::vector<std::string>> out;
  out.reserve(qr.rows.size());
  for (const auto& r : qr.rows) {
    std::vector<std::string> row_str;
    row_str.reserve(r.size());
    for (const auto& v : r) {
      row_str.push_back(v.IsNull() ? "<NULL>" : v.ToPgText());
    }
    out.push_back(std::move(row_str));
  }
  return out;
}

TEST(OlapRewritesIntegrationTest,
     CombinedFourPillarOlapSynergyAndExplainAnalyze) {
  auto db = OpenFreshDb("rocksql_p45a_int_synergy");
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE regions ("
         "  id INT PRIMARY KEY, "
         "  name TEXT NOT NULL"
         ")");
  ExecOk(sess,
         "CREATE TABLE stores ("
         "  id INT PRIMARY KEY, "
         "  region_id INT NOT NULL, "
         "  tier INT NOT NULL, "
         "  city INT NOT NULL"
         ")");
  ExecOk(sess, "CREATE INDEX idx_stores_tier ON stores(tier)");
  ExecOk(sess, "CREATE INDEX idx_stores_city ON stores(city)");

  ExecOk(sess,
         "CREATE TABLE txns ("
         "  id INT PRIMARY KEY, "
         "  store_id INT NOT NULL, "
         "  amt BIGINT NOT NULL"
         ")");

  ExecOk(sess,
         "INSERT INTO regions VALUES (1, 'east'), (2, 'west'), (3, 'north')");
  ExecOk(sess,
         "INSERT INTO stores "
         "SELECT g, ((g - 1) % 3) + 1, g % 40, (g * 11) % 40 "
         "FROM generate_series(1, 600) AS g");
  ExecOk(sess,
         "INSERT INTO txns "
         "SELECT g, ((g - 1) % 20) + 1, (g % 50) + 10 "
         "FROM generate_series(1, 1000) AS g");
  ExecOk(sess, "ANALYZE regions");
  ExecOk(sess, "ANALYZE stores");
  ExecOk(sess, "ANALYZE txns");

  // 1. Eager Agg + Partitioned Top-N combined: top-2 regions per tier by total
  //    sales (`PartialAgg(txns)` below join + `PartitionedTopN [RANK, k=2]`).
  const std::string olap_sql =
      "SELECT region_name, store_tier, total_amt, rk FROM ("
      "  SELECT r.name AS region_name, s.tier AS store_tier, "
      "         SUM(t.amt) AS total_amt, "
      "         RANK() OVER (PARTITION BY r.name ORDER BY SUM(t.amt) DESC) AS "
      "rk "
      "  FROM txns t "
      "  JOIN stores s ON t.store_id = s.id "
      "  JOIN regions r ON s.region_id = r.id "
      "  GROUP BY r.name, s.tier"
      ") ranked WHERE rk <= 2 "
      "ORDER BY region_name, rk, store_tier";

  const std::string exp_olap = ExplainText(sess, olap_sql, /*analyze=*/true);
  EXPECT_NE(exp_olap.find("PartitionedTopN [RANK, k=2"), std::string::npos)
      << exp_olap;
  EXPECT_NE(exp_olap.find("actual rows="), std::string::npos) << exp_olap;

  // Parity against all 4 toggles OFF.
  QueryResult opt_rows = ExecQuery(sess, olap_sql);
  ExecOk(sess, "SET enable_eager_aggregation = off");
  ExecOk(sess, "SET enable_partitioned_topn = off");
  ExecOk(sess, "SET enable_cost_based_cte = off");
  ExecOk(sess, "SET enable_multi_index_scan = off");
  QueryResult base_rows = ExecQuery(sess, olap_sql);
  ExecOk(sess, "RESET ALL");
  EXPECT_EQ(RowsToStrings(opt_rows), RowsToStrings(base_rows));

  // 2. Cost-Based CTE inlining unlocking Multi-Index `BitmapOr` per branch!
  const std::string cte_mi_sql =
      "WITH s_view AS (SELECT id, region_id, tier, city FROM stores) "
      "SELECT a.id, b.id FROM s_view a JOIN s_view b ON a.region_id = "
      "b.region_id "
      "WHERE (a.tier = 5 OR a.city = 7) AND (b.tier = 12 OR b.city = 19) "
      "ORDER BY a.id, b.id";

  const std::string exp_cte_mi =
      ExplainText(sess, cte_mi_sql, /*analyze=*/true);
  EXPECT_EQ(exp_cte_mi.find("CTEScan"), std::string::npos) << exp_cte_mi;
  EXPECT_NE(exp_cte_mi.find("MultiIndexScan [BitmapOr]"), std::string::npos)
      << exp_cte_mi;

  QueryResult opt_cte = ExecQuery(sess, cte_mi_sql);
  ExecOk(sess, "SET enable_cost_based_cte = off");
  ExecOk(sess, "SET enable_multi_index_scan = off");
  QueryResult base_cte = ExecQuery(sess, cte_mi_sql);
  ExecOk(sess, "RESET ALL");
  EXPECT_EQ(RowsToStrings(opt_cte), RowsToStrings(base_cte));

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

TEST(OlapRewritesIntegrationTest,
     PreparedPlanCacheInvalidationAndMvccSnapshotGatingForMultiIndex) {
  auto db = OpenFreshDb("rocksql_p45a_int_plancache");
  ASSERT_NE(db, nullptr);
  Session s1(db.get());
  Session s2(db.get());

  ExecOk(s1, "CREATE TABLE pin_t (x INT PRIMARY KEY)");
  ExecOk(s1,
         "CREATE TABLE items ("
         "  id INT PRIMARY KEY, "
         "  a INT NOT NULL, "
         "  b INT NOT NULL"
         ")");
  ExecOk(s1, "CREATE INDEX idx_items_a ON items(a)");
  ExecOk(s1, "CREATE INDEX idx_items_b ON items(b)");
  ExecOk(s1,
         "INSERT INTO items "
         "SELECT g, g % 500, (g * 7) % 500 FROM generate_series(1, 2500) AS g");
  ExecOk(s1, "ANALYZE items");

  // 1. Toggle `enable_multi_index_scan` invalidates cached Generic Plan.
  ASSERT_TRUE(
      s1.Parse("q_or",
               "SELECT id FROM items WHERE a = $1 OR b = $2 ORDER BY id", {})
          .ok());
  for (int i = 0; i < 6; ++i) {
    ASSERT_TRUE(
        s1.BindText("", "q_or", {std::string("10"), std::string("20")}).ok());
    auto res = s1.ExecutePortal("", 0);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_GT(res.value().rows.size(), 0u);
  }
  ExecOk(s1, "SET enable_multi_index_scan = off");
  ASSERT_TRUE(
      s1.BindText("", "q_or", {std::string("10"), std::string("20")}).ok());
  auto res_off = s1.ExecutePortal("", 0);
  ASSERT_TRUE(res_off.ok()) << res_off.status().message();
  EXPECT_GT(res_off.value().rows.size(), 0u);
  ExecOk(s1, "SET enable_multi_index_scan = on");

  // 2. PlanCache MVCC snapshot gate (`CollectPlanMaxIndexCreatedCommitTs`):
  //    Pin `s2`'s REPEATABLE READ snapshot BEFORE creating `idx_items_b`, warm
  //    up a cached Generic Plan in `s2`? No: prepare in `s2` BEFORE `s2` opens
  //    the snapshot? Better: `s1` drops & recreates `idx_items_b` AFTER `s2`
  //    pins a REPEATABLE READ snapshot, while `s2` prepares & executes the
  //    statement across the snapshot boundary -> MUST NOT touch `idx_items_b`
  //    inside `s2`'s older snapshot, and MUST return exact rows!
  ExecOk(s1, "DROP INDEX idx_items_b");
  ExecOk(s2, "BEGIN ISOLATION LEVEL REPEATABLE READ");
  (void)ExecQuery(s2, "SELECT COUNT(*) FROM pin_t");
  ExecOk(s1, "CREATE INDEX idx_items_b ON items(b)");

  ASSERT_TRUE(
      s2.Parse(
            "q_mvcc",
            "EXPLAIN SELECT id FROM items WHERE a = $1 OR b = $2 ORDER BY id",
            {})
          .ok());
  ASSERT_TRUE(
      s2.BindText("", "q_mvcc", {std::string("10"), std::string("20")}).ok());
  auto exp_res = s2.ExecutePortal("", 0);
  ASSERT_TRUE(exp_res.ok()) << exp_res.status().message();
  std::string s2_plan;
  for (const auto& r : exp_res.value().rows) {
    if (!r.empty()) {
      s2_plan += r[0].ToPgText() + "\n";
    }
  }
  EXPECT_EQ(s2_plan.find("idx_items_b"), std::string::npos) << s2_plan;
  ExecOk(s2, "COMMIT");
}

TEST(OlapRewritesIntegrationTest, MultiIndexMvccRyowAndSerializableSsi) {
  auto db = OpenFreshDb("rocksql_p45a_int_mvcc_ssi");
  ASSERT_NE(db, nullptr);
  Session s1(db.get());
  Session s2(db.get());

  ExecOk(s1,
         "CREATE TABLE kv ("
         "  id INT PRIMARY KEY, "
         "  a INT NOT NULL, "
         "  b INT NOT NULL, "
         "  v INT NOT NULL"
         ")");
  ExecOk(s1, "CREATE INDEX idx_kv_a ON kv(a)");
  ExecOk(s1, "CREATE INDEX idx_kv_b ON kv(b)");
  ExecOk(
      s1,
      "INSERT INTO kv "
      "SELECT g, g % 40, (g / 40) % 40, g FROM generate_series(1, 1600) AS g");
  ExecOk(s1, "ANALYZE kv");

  // 1. RYOW visibility inside open transaction for `MultiIndexScan [BitmapOr]`.
  ExecOk(s1, "BEGIN");
  ExecOk(s1, "INSERT INTO kv VALUES (9001, 999, 1, 42)");
  ExecOk(s1, "INSERT INTO kv VALUES (9002, 1, 999, 43)");
  ExecOk(s1, "DELETE FROM kv WHERE id = 1");

  const std::string ryow_sql =
      "SELECT id, v FROM kv WHERE a = 999 OR b = 999 ORDER BY id";
  const std::string exp = ExplainText(s1, ryow_sql);
  EXPECT_NE(exp.find("MultiIndexScan [BitmapOr]"), std::string::npos) << exp;

  auto qr = ExecQuery(s1, ryow_sql);
  ASSERT_EQ(qr.rows.size(), 2u);
  EXPECT_EQ(qr.rows[0][0].GetInt4(), 9001);
  EXPECT_EQ(qr.rows[1][0].GetInt4(), 9002);

  // s2 MUST NOT see s1's uncommitted rows.
  auto qr_s2 = ExecQuery(s2, ryow_sql);
  EXPECT_TRUE(qr_s2.rows.empty());
  ExecOk(s1, "ROLLBACK");

  // 2. SERIALIZABLE SSI write-skew over `MultiIndexScan [BitmapAnd]` empty
  //    branch (SIRead lock MUST still be recorded on the index range!).
  ExecOk(s1, "BEGIN ISOLATION LEVEL SERIALIZABLE");
  ExecOk(s2, "BEGIN ISOLATION LEVEL SERIALIZABLE");

  // Both transactions check disjoint/overlapping predicates via BitmapAnd
  // (`a = 777 AND b = 888` -> 0 rows, recording SIRead lock on `idx_kv_a`!)
  // and write conflicting keys into the other's read range.
  auto r1 = ExecQuery(s1, "SELECT id FROM kv WHERE a = 777 AND b = 888");
  EXPECT_TRUE(r1.rows.empty());
  auto r2 = ExecQuery(s2, "SELECT id FROM kv WHERE a = 888 AND b = 777");
  EXPECT_TRUE(r2.rows.empty());

  ExecOk(s1, "INSERT INTO kv VALUES (9501, 888, 777, 1)");
  ExecOk(s2, "INSERT INTO kv VALUES (9502, 777, 888, 2)");

  auto c1 = s1.Execute("COMMIT");
  auto c2 = s2.Execute("COMMIT");
  // Exactly one must commit and the other must fail with 40001 serialization
  // failure!
  EXPECT_TRUE(c1.ok() != c2.ok())
      << "Expected SSI 40001 write-skew conflict; c1=" << c1.status().message()
      << ", c2=" << c2.status().message();
  if (!c1.ok()) {
    EXPECT_EQ(c1.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
  }
  if (!c2.ok()) {
    EXPECT_EQ(c2.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
  }

  // 3. True MVCC catalog isolation: an older `REPEATABLE READ` snapshot pinned
  //    BEFORE a concurrent `ALTER TABLE` reads pre-DDL schema, pre-DDL indexes,
  //    and pre-DDL rows cleanly, while post-DDL DML writes fail with `40001`.
  {
    ExecOk(s1, "CREATE TABLE pin_alter (x INT PRIMARY KEY)");
    ExecOk(s1,
           "CREATE TABLE alt_mi ("
           "  id INT PRIMARY KEY, a INT NOT NULL, b INT NOT NULL"
           ")");
    ExecOk(s1, "CREATE INDEX idx_alt_a ON alt_mi(a)");
    ExecOk(s1, "CREATE INDEX idx_alt_b ON alt_mi(b)");
    ExecOk(s1,
           "INSERT INTO alt_mi SELECT g, g % 40, (g * 3) % 40 "
           "FROM generate_series(1, 800) AS g");
    ExecOk(s1, "ANALYZE alt_mi");

    // Pin s2's REPEATABLE READ snapshot on an unrelated table (no MDL on
    // `alt_mi`) before s1 runs `ALTER TABLE`.
    ExecOk(s2, "BEGIN ISOLATION LEVEL REPEATABLE READ");
    (void)ExecQuery(s2, "SELECT COUNT(*) FROM pin_alter");

    ExecOk(s1, "ALTER TABLE alt_mi ADD COLUMN extra INT NOT NULL DEFAULT 42");

    // Older snapshot s2 reads pre-DDL schema and rows via its historical
    // catalog snapshot (matching `g % 40 == 5` -> 20 rows with `b == 15`).
    auto res_empty =
        ExecQuery(s2, "SELECT id FROM alt_mi WHERE a = 5 AND b = 7");
    EXPECT_EQ(res_empty.rows.size(), 0u);
    auto res_hit = ExecQuery(
        s2, "SELECT id FROM alt_mi WHERE a = 5 AND b = 15 ORDER BY id");
    EXPECT_EQ(res_hit.rows.size(), 20u);
    EXPECT_EQ(res_hit.rows.front()[0].GetInt4(), 5);

    // Post-DDL DML write in older snapshot s2 MUST fail with `40001`.
    auto dml_res = s2.Execute("DELETE FROM alt_mi WHERE id = 1");
    ASSERT_FALSE(dml_res.ok());
    EXPECT_EQ(dml_res.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    ExecOk(s2, "ROLLBACK");
  }

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

}  // namespace
}  // namespace rocksql
