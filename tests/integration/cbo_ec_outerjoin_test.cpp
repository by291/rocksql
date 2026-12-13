// =============================================================================
// Integration tests for RockSQL
//   Skewed MCV/Histogram CBO Plan Flips, Outer Join Simplification, and
//   Equivalence Classes (Transitive IndexScan, Chain Join Reorder, One-Way
//   Outer Propagation & Contradiction Folding)
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

std::filesystem::path FreshCboDir(const std::string& suffix) {
  auto dir =
      std::filesystem::temp_directory_path() / ("rocksql_p3_2a_cbo_" + suffix);
  std::filesystem::remove_all(dir);
  return dir;
}

QueryResult ExecOk(Session& sess, const std::string& sql) {
  auto res = sess.Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n"
                        << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

std::string ExplainText(Session& sess, const std::string& sql) {
  QueryResult qr = ExecOk(sess, "EXPLAIN " + sql);
  std::string out;
  for (const auto& row : qr.rows) {
    if (!row.empty() && !row[0].IsNull()) {
      out += row[0].GetText();
      out.push_back('\n');
    }
  }
  return out;
}

// =============================================================================
// 1. Skewed MCV & Histogram Plan Flips + Skewed eqjoinsel + Restart Durability
// =============================================================================

TEST(CboEcOuterJoinTest, SkewedMcvHistogramPlanFlipsAndRestartDurability) {
  const auto dir = FreshCboDir("skewed_mcv_hist");

  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  {
    auto db = Database::Open(cfg).value();
    auto sess = db->CreateSession();

    ExecOk(*sess,
           "CREATE TABLE orders ("
           "  id INT PRIMARY KEY,"
           "  status TEXT NOT NULL,"
           "  amount INT NOT NULL,"
           "  code TEXT NOT NULL"
           ")");
    ExecOk(*sess, "CREATE INDEX idx_orders_status ON orders (status)");
    ExecOk(*sess, "CREATE INDEX idx_orders_code ON orders (code)");

    // 1000 rows: 900 rows have `status = 'hot'` (90% MCV) and 100 rows have
    // distinct `status = 'cold_901'..'cold_1000'` (0.1% each).
    ExecOk(*sess,
           "INSERT INTO orders "
           "SELECT g, "
           "       CASE WHEN g <= 900 THEN 'hot' ELSE 'cold_' || g::text END, "
           "       CASE WHEN g <= 900 THEN 10 ELSE g END, "
           "       'k-' || (10000 + g)::text "
           "FROM generate_series(1, 1000) AS g");
    ExecOk(*sess, "ANALYZE orders");

    // Hot MCV (90% of table) MUST choose `SeqScan`; rare value (0.1%) MUST
    // choose `IndexScan on orders using idx_orders_status`!
    const std::string hot_plan = ExplainText(
        *sess, "SELECT id, amount FROM orders WHERE status = 'hot'");
    EXPECT_NE(hot_plan.find("SeqScan"), std::string::npos) << hot_plan;
    EXPECT_EQ(hot_plan.find("idx_orders_status"), std::string::npos)
        << hot_plan;

    const std::string cold_plan = ExplainText(
        *sess, "SELECT id, amount FROM orders WHERE status = 'cold_950'");
    EXPECT_NE(cold_plan.find("IndexScan"), std::string::npos) << cold_plan;
    EXPECT_NE(cold_plan.find("idx_orders_status"), std::string::npos)
        << cold_plan;

    // Skewed TEXT range on `code`: narrow range (`k-10001..k-10005`) ->
    // `IndexScan`, broad range (`k-10001..k-10950`) -> `SeqScan`.
    const std::string narrow_txt =
        ExplainText(*sess,
                    "SELECT id, amount FROM orders "
                    "WHERE code >= 'k-10001' AND code <= 'k-10005'");
    EXPECT_NE(narrow_txt.find("IndexScan"), std::string::npos) << narrow_txt;

    const std::string wide_txt =
        ExplainText(*sess,
                    "SELECT id, amount FROM orders "
                    "WHERE code >= 'k-10001' AND code <= 'k-10950'");
    EXPECT_NE(wide_txt.find("SeqScan"), std::string::npos) << wide_txt;

    // Verify exact result sets too.
    auto r_cold = ExecOk(
        *sess, "SELECT id, amount FROM orders WHERE status = 'cold_950'");
    ASSERT_EQ(r_cold.rows.size(), 1u);
    EXPECT_EQ(r_cold.rows[0][0].GetInt4(), 950);

    sess.reset();
  }

  // Reopen DB WITHOUT re-running `ANALYZE`: persisted MCV & histograms MUST
  // reproduce the exact same `SeqScan` vs `IndexScan` decisions!
  {
    auto db = Database::Open(cfg).value();
    auto sess = db->CreateSession();

    const std::string hot_after = ExplainText(
        *sess, "SELECT id, amount FROM orders WHERE status = 'hot'");
    EXPECT_NE(hot_after.find("SeqScan"), std::string::npos) << hot_after;

    const std::string cold_after = ExplainText(
        *sess, "SELECT id, amount FROM orders WHERE status = 'cold_950'");
    EXPECT_NE(cold_after.find("IndexScan"), std::string::npos) << cold_after;

    sess.reset();
  }

  std::filesystem::remove_all(dir);
}

// =============================================================================
// 2. Outer Join Simplification (Cascading, Views, & Negative 3VL Preservation)
// =============================================================================

TEST(CboEcOuterJoinTest, OuterJoinSimplificationCascadingAndNegative3vl) {
  const auto dir = FreshCboDir("outer_join_simplify");

  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE TABLE a (id INT PRIMARY KEY, av INT)");
  ExecOk(*sess,
         "CREATE TABLE b (id INT PRIMARY KEY, aid INT, bv INT, bs TEXT)");
  ExecOk(*sess, "CREATE TABLE c (id INT PRIMARY KEY, bid INT, cv INT)");

  ExecOk(*sess, "INSERT INTO a VALUES (1, 10), (2, 20), (3, 30)");
  ExecOk(*sess,
         "INSERT INTO b VALUES (10, 1, 100, 'ok'), (20, 2, 200, 'hi'), "
         "(40, 4, 400, 'only_b')");
  ExecOk(*sess, "INSERT INTO c VALUES (100, 10, 1000)");
  ExecOk(*sess, "ANALYZE a");
  ExecOk(*sess, "ANALYZE b");
  ExecOk(*sess, "ANALYZE c");

  // (a) `LEFT JOIN` with strict WHERE on right -> simplifies to `INNER`!
  {
    const std::string sql =
        "SELECT a.id, b.bv FROM a LEFT JOIN b ON a.id = b.aid WHERE b.bv > 50";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_NE(plan.find("[INNER]"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("[LEFT]"), std::string::npos) << plan;

    auto qr = ExecOk(*sess, sql + " ORDER BY a.id");
    ASSERT_EQ(qr.rows.size(), 2u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(qr.rows[1][0].GetInt4(), 2);
  }

  // (b) `RIGHT JOIN` with strict WHERE on left -> simplifies to `INNER`!
  {
    const std::string sql =
        "SELECT a.id, b.id FROM a RIGHT JOIN b ON a.id = b.aid "
        "WHERE a.av IS NOT NULL";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_NE(plan.find("[INNER]"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("[RIGHT]"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("[LEFT]"), std::string::npos) << plan;

    auto qr = ExecOk(*sess, sql + " ORDER BY a.id");
    ASSERT_EQ(qr.rows.size(), 2u);
  }

  // (c) `FULL OUTER JOIN` -> `LEFT`, `RIGHT`, and `INNER`!
  {
    // Strict on left only (`a.av > 0`) -> simplifies `FULL` to `LEFT`
    // (preserving unmatched left row `a.id = 3` with `b.id IS NULL`).
    const std::string sql_l =
        "SELECT a.id, b.id FROM a FULL OUTER JOIN b ON a.id = b.aid "
        "WHERE a.av > 0 ORDER BY a.id";
    const std::string plan_l = ExplainText(*sess, sql_l);
    EXPECT_EQ(plan_l.find("[FULL]"), std::string::npos) << plan_l;
    auto qr_l = ExecOk(*sess, sql_l);
    ASSERT_EQ(qr_l.rows.size(), 3u);
    EXPECT_EQ(qr_l.rows[2][0].GetInt4(), 3);
    EXPECT_TRUE(qr_l.rows[2][1].IsNull());

    // Strict on right only (`b.bv > 0`) -> simplifies `FULL` to `RIGHT`
    // (preserving unmatched right row `b.id = 40` with `a.id IS NULL`).
    const std::string sql_r =
        "SELECT a.id, b.id FROM a FULL OUTER JOIN b ON a.id = b.aid "
        "WHERE b.bv > 0 ORDER BY b.id";
    const std::string plan_r = ExplainText(*sess, sql_r);
    EXPECT_EQ(plan_r.find("[FULL]"), std::string::npos) << plan_r;
    auto qr_r = ExecOk(*sess, sql_r);
    ASSERT_EQ(qr_r.rows.size(), 3u);
    EXPECT_TRUE(qr_r.rows[2][0].IsNull());
    EXPECT_EQ(qr_r.rows[2][1].GetInt4(), 40);

    // Strict on both sides -> simplifies `FULL` all the way to `INNER`.
    const std::string sql_i =
        "SELECT a.id, b.id FROM a FULL OUTER JOIN b ON a.id = b.aid "
        "WHERE a.av > 0 AND b.bv > 0 ORDER BY a.id";
    const std::string plan_i = ExplainText(*sess, sql_i);
    EXPECT_NE(plan_i.find("[INNER]"), std::string::npos) << plan_i;
    EXPECT_EQ(plan_i.find("[FULL]"), std::string::npos) << plan_i;
    auto qr_i = ExecOk(*sess, sql_i);
    ASSERT_EQ(qr_i.rows.size(), 2u);
  }

  // (d) Stacked cascading simplification:
  //     `(a LEFT JOIN b ON a.id = b.aid) LEFT JOIN c ON b.id = c.bid WHERE c.cv = 1000`
  //     Both `LEFT JOIN`s MUST cascade to `INNER` because `c.cv = 1000` rejects
  //     NULLs on `c`, turning the outer join to `INNER`, whose `ON b.id = c.bid`
  //     rejects NULLs on `b`, turning the inner join to `INNER` too!
  {
    const std::string sql =
        "SELECT a.id, b.id, c.id "
        "FROM a LEFT JOIN b ON a.id = b.aid "
        "LEFT JOIN c ON b.id = c.bid "
        "WHERE c.cv = 1000";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_EQ(plan.find("[LEFT]"), std::string::npos) << plan;
    EXPECT_NE(plan.find("[INNER]"), std::string::npos) << plan;

    auto qr = ExecOk(*sess, sql);
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(qr.rows[0][1].GetInt4(), 10);
    EXPECT_EQ(qr.rows[0][2].GetInt4(), 100);
  }

  // (e) View / Projection pass-through simplification:
  {
    ExecOk(*sess,
           "CREATE VIEW v_ab AS "
           "SELECT a.id AS aid_out, b.bv AS bv_out "
           "FROM a LEFT JOIN b ON a.id = b.aid");
    const std::string sql =
        "SELECT aid_out, bv_out FROM v_ab WHERE bv_out = 200";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_EQ(plan.find("[LEFT]"), std::string::npos) << plan;
    EXPECT_NE(plan.find("[INNER]"), std::string::npos) << plan;

    auto qr = ExecOk(*sess, sql);
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 2);
  }

  // (f) Negative 3VL cases MUST preserve NULL-padded unmatched row `a.id = 3`!
  const std::vector<std::string> preserve_a3_queries = {
      "SELECT a.id FROM a LEFT JOIN b ON a.id = b.aid WHERE b.bv IS NULL",
      "SELECT a.id FROM a LEFT JOIN b ON a.id = b.aid WHERE b.bv IS DISTINCT "
      "FROM 100",
      "SELECT a.id FROM a LEFT JOIN b ON a.id = b.aid WHERE COALESCE(b.bv, 0) "
      "= 0",
      "SELECT a.id FROM a LEFT JOIN b ON a.id = b.aid WHERE b.bv = 100 OR a.id "
      "= 3",
      "SELECT a.id FROM a LEFT JOIN b ON a.id = b.aid WHERE NOT (5 BETWEEN "
      "b.bv AND 3)",
      "SELECT a.id FROM a LEFT JOIN b ON a.id = b.aid WHERE b.bv = "
      "ALL(ARRAY[]::INT[])",
      "SELECT a.id FROM a LEFT JOIN b ON a.id = b.aid WHERE CONCAT(b.bs, 'z') "
      "= 'z'",
  };
  for (const std::string& q : preserve_a3_queries) {
    auto qr = ExecOk(*sess, q);
    bool found_a3 = false;
    for (const auto& row : qr.rows) {
      if (!row[0].IsNull() && row[0].GetInt4() == 3) {
        found_a3 = true;
      }
    }
    EXPECT_TRUE(found_a3)
        << "Unmatched outer row a.id=3 was wrongly dropped by: " << q
        << "\nPlan:\n"
        << ExplainText(*sess, q);
  }

  sess.reset();
  db.reset();
  std::filesystem::remove_all(dir);
}

// =============================================================================
// 3. Equivalence Classes: Transitive IndexScan, Chain Join Reordering,
//    Multi-Member Same-Leaf Cycles, One-Way Outer Propagation & Contradictions
// =============================================================================

TEST(CboEcOuterJoinTest,
     EquivalenceClassesTransitiveIndexScanChainReorderCyclesAndContradictions) {
  const auto dir = FreshCboDir("equivalence_classes");

  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE t_a (id INT PRIMARY KEY, k INT NOT NULL, av INT)");
  ExecOk(*sess,
         "CREATE TABLE t_b (id INT PRIMARY KEY, k INT NOT NULL, bv INT)");
  ExecOk(*sess,
         "CREATE TABLE t_c (id INT PRIMARY KEY, k INT NOT NULL, cv INT)");
  ExecOk(*sess, "CREATE INDEX idx_ta_k ON t_a (k)");
  ExecOk(*sess, "CREATE INDEX idx_tb_k ON t_b (k)");
  ExecOk(*sess, "CREATE INDEX idx_tc_k ON t_c (k)");

  // `t_a` (200 rows), `t_b` (200 rows), `t_c` (200 rows).
  ExecOk(
      *sess,
      "INSERT INTO t_a SELECT g, g, g * 10 FROM generate_series(1, 200) AS g");
  ExecOk(
      *sess,
      "INSERT INTO t_b SELECT g, g, g * 20 FROM generate_series(1, 200) AS g");
  ExecOk(
      *sess,
      "INSERT INTO t_c SELECT g, g, g * 30 FROM generate_series(1, 200) AS g");
  ExecOk(*sess, "ANALYZE t_a");
  ExecOk(*sess, "ANALYZE t_b");
  ExecOk(*sess, "ANALYZE t_c");

  // (a) Transitive constant pushdown across 3-table join:
  //     `WHERE t_a.k = 42` derives `t_b.k = 42` AND `t_c.k = 42`, so ALL THREE
  //     tables use `IndexScan` (zero `SeqScan`s)!
  {
    const std::string sql =
        "SELECT t_a.av, t_b.bv, t_c.cv "
        "FROM t_a JOIN t_b ON t_a.k = t_b.k JOIN t_c ON t_b.k = t_c.k "
        "WHERE t_a.k = 42";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_EQ(plan.find("SeqScan"), std::string::npos) << plan;
    EXPECT_NE(plan.find("idx_ta_k"), std::string::npos) << plan;
    EXPECT_NE(plan.find("idx_tb_k"), std::string::npos) << plan;
    EXPECT_NE(plan.find("idx_tc_k"), std::string::npos) << plan;

    auto qr = ExecOk(*sess, sql);
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 420);
    EXPECT_EQ(qr.rows[0][1].GetInt4(), 840);
    EXPECT_EQ(qr.rows[0][2].GetInt4(), 1260);
  }

  // (b) Chain join `small1 - big - small2` DP reordering via EC-derived edge:
  //     `small1.k = big.k AND big.k = small2.k` has NO direct written edge
  //     between `small1` and `small2`, yet EC derives `small1.k = small2.k` so
  //     DP joins `small1` and `small2` FIRST before touching `big`!
  {
    ExecOk(*sess, "CREATE TABLE small1 (id INT PRIMARY KEY, k INT NOT NULL)");
    ExecOk(*sess, "CREATE TABLE small2 (id INT PRIMARY KEY, k INT NOT NULL)");
    ExecOk(*sess, "CREATE TABLE big_mid (id INT PRIMARY KEY, k INT NOT NULL)");

    ExecOk(*sess,
           "INSERT INTO small1 SELECT g, g FROM generate_series(1, 5) AS g");
    ExecOk(*sess,
           "INSERT INTO small2 SELECT g, g FROM generate_series(1, 5) AS g");
    ExecOk(*sess,
           "INSERT INTO big_mid SELECT g, (g % 5) + 1 "
           "FROM generate_series(1, 1000) AS g");
    ExecOk(*sess, "ANALYZE small1");
    ExecOk(*sess, "ANALYZE small2");
    ExecOk(*sess, "ANALYZE big_mid");

    const std::string sql =
        "SELECT COUNT(*) "
        "FROM small1 s1 JOIN big_mid bm ON s1.k = bm.k "
        "JOIN small2 s2 ON bm.k = s2.k";
    const std::string plan = ExplainText(*sess, sql);
    // The inner join MUST pair `small1` with `small2` (so both appear under
    // the deeper HashJoin, while `big_mid` appears at the top join).
    const size_t pos_bm = plan.find("big_mid");
    const size_t pos_s1 = plan.find("small1");
    const size_t pos_s2 = plan.find("small2");
    ASSERT_NE(pos_bm, std::string::npos) << plan;
    ASSERT_NE(pos_s1, std::string::npos) << plan;
    ASSERT_NE(pos_s2, std::string::npos) << plan;
    // Count leading spaces of the lines containing `big_mid`, `small1`, `small2`
    // to verify `small1` and `small2` sit deeper than `big_mid` (joined first).
    auto indent_of = [&](size_t pos) {
      const size_t line_start = plan.rfind('\n', pos);
      const size_t start =
          (line_start == std::string::npos) ? 0 : (line_start + 1);
      size_t spaces = 0;
      while (start + spaces < plan.size() && plan[start + spaces] == ' ') {
        ++spaces;
      }
      return spaces;
    };
    EXPECT_GT(indent_of(pos_s1), indent_of(pos_bm)) << plan;
    EXPECT_GT(indent_of(pos_s2), indent_of(pos_bm)) << plan;

    auto qr = ExecOk(*sess, sql);
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt8(), 1000);
  }

  // (c) Same-leaf multi-column EC cycle (`cyc_a.x = cyc_b.x AND cyc_a.y = cyc_b.x`):
  //     EC MUST enforce intra-leaf `cyc_a.x = cyc_a.y` so rows where
  //     `cyc_a.x != cyc_a.y` are NEVER falsely emitted!
  {
    ExecOk(*sess, "CREATE TABLE cyc_a (id INT PRIMARY KEY, x INT, y INT)");
    ExecOk(*sess, "CREATE TABLE cyc_b (id INT PRIMARY KEY, x INT)");
    ExecOk(*sess,
           "INSERT INTO cyc_a VALUES (1, 10, 10), (2, 10, 99), (3, 20, 20)");
    ExecOk(*sess, "INSERT INTO cyc_b VALUES (1, 10), (2, 20)");

    auto qr =
        ExecOk(*sess,
               "SELECT cyc_a.id FROM cyc_a JOIN cyc_b "
               "ON cyc_a.x = cyc_b.x AND cyc_a.y = cyc_b.x ORDER BY cyc_a.id");
    ASSERT_EQ(qr.rows.size(), 2u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(qr.rows[1][0].GetInt4(), 3);
  }

  // (d) One-way constant propagation into inner side of `LEFT JOIN`, plus
  //     `ON`-clause contradiction preserving unmatched left rows!
  {
    // `WHERE t_a.k = 42` on preserved left side propagates `t_b.k = 42` into
    // nullable right side -> BOTH sides use `IndexScan`!
    const std::string sql_prop =
        "SELECT t_a.id, t_b.bv FROM t_a LEFT JOIN t_b ON t_a.k = t_b.k "
        "WHERE t_a.k = 42";
    const std::string plan_prop = ExplainText(*sess, sql_prop);
    EXPECT_NE(plan_prop.find("idx_ta_k"), std::string::npos) << plan_prop;
    EXPECT_NE(plan_prop.find("idx_tb_k"), std::string::npos) << plan_prop;
    auto qr_prop = ExecOk(*sess, sql_prop);
    ASSERT_EQ(qr_prop.rows.size(), 1u);
    EXPECT_EQ(qr_prop.rows[0][1].GetInt4(), 840);

    // Contradiction strictly inside `LEFT JOIN ... ON` MUST NOT drop preserved
    // left rows: every row from `t_a WHERE t_a.id <= 3` returns with NULL `bv`.
    auto qr_on_contra = ExecOk(*sess,
                               "SELECT t_a.id, t_b.bv "
                               "FROM t_a LEFT JOIN t_b "
                               "ON t_a.k = t_b.k AND t_a.k = 1 AND t_b.k = 2 "
                               "WHERE t_a.id <= 3 ORDER BY t_a.id");
    ASSERT_EQ(qr_on_contra.rows.size(), 3u);
    EXPECT_TRUE(qr_on_contra.rows[0][1].IsNull());
    EXPECT_TRUE(qr_on_contra.rows[1][1].IsNull());
    EXPECT_TRUE(qr_on_contra.rows[2][1].IsNull());
  }

  // (e) `WHERE`-scope contradiction folds to empty `Values` (0 rows, and
  //     ungrouped `COUNT(*)` returns 0!).
  {
    const std::string sql_contra =
        "SELECT t_a.id FROM t_a JOIN t_b ON t_a.k = t_b.k "
        "WHERE t_a.k = 1 AND t_b.k = 2";
    const std::string plan_c = ExplainText(*sess, sql_contra);
    EXPECT_NE(plan_c.find("Values"), std::string::npos) << plan_c;
    EXPECT_EQ(plan_c.find("Scan"), std::string::npos) << plan_c;

    auto qr_empty = ExecOk(*sess, sql_contra);
    EXPECT_TRUE(qr_empty.rows.empty());

    auto qr_cnt = ExecOk(*sess,
                         "SELECT COUNT(*) FROM t_a JOIN t_b ON t_a.k = t_b.k "
                         "WHERE t_a.k = 1 AND t_b.k = 2");
    ASSERT_EQ(qr_cnt.rows.size(), 1u);
    EXPECT_EQ(qr_cnt.rows[0][0].GetInt8(), 0);
  }

  // (f) Single-table EC derivation (`WHERE a = b AND b = 42` -> derives `a = 42`
  //     and enables `IndexScan` on indexed column `a`!).
  {
    ExecOk(*sess, "CREATE TABLE t_single (id INT PRIMARY KEY, a INT, b INT)");
    ExecOk(*sess, "CREATE INDEX idx_tsingle_a ON t_single (a)");
    ExecOk(*sess,
           "INSERT INTO t_single "
           "SELECT g, g, g FROM generate_series(1, 200) AS g");
    ExecOk(*sess, "ANALYZE t_single");

    const std::string sql_single =
        "SELECT id FROM t_single WHERE a = b AND b = 42";
    const std::string plan_single = ExplainText(*sess, sql_single);
    EXPECT_NE(plan_single.find("IndexScan"), std::string::npos) << plan_single;
    EXPECT_NE(plan_single.find("idx_tsingle_a"), std::string::npos)
        << plan_single;
    auto qr_single = ExecOk(*sess, sql_single);
    ASSERT_EQ(qr_single.rows.size(), 1u);
    EXPECT_EQ(qr_single.rows[0][0].GetInt4(), 42);
  }

  sess.reset();
  db.reset();
  std::filesystem::remove_all(dir);
}

}  // namespace
}  // namespace rocksql
