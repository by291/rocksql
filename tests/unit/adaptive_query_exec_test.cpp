// =============================================================================
// tests/unit/adaptive_query_exec_test.cpp — Stage-Boundary AQE Tests
// =============================================================================
//
// Tests:
//   - Task 1: `enable_aqe` / `enable_psp_cache` GUCs, AQE-1 empty-build stage
//     short-circuit (including ungrouped `COUNT(*) -> 0`, probe dependency
//     skip, `SERIALIZABLE` SSI / `40001` snapshot-incompat / `1/0` fault
//     safety guards), and AQE-4 dynamic DOP sizing on materialized `CteScan`.
//   - Task 2: AQE-2 `INLJ -> HashJoin` fallback (`AdaptiveInljProbeOp`) and
//     AQE-3 `HashJoin` Build/Probe swap (`AdaptiveHashJoinSource`).
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

std::unique_ptr<Database> OpenFreshDb(std::string_view dir_name,
                                      uint32_t max_parallel_workers = 4) {
  auto tmp = std::filesystem::temp_directory_path() / std::string(dir_name);
  std::error_code ec;
  std::filesystem::remove_all(tmp, ec);
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.max_parallel_workers_per_gather = max_parallel_workers;
  auto res = Database::Open(cfg);
  EXPECT_TRUE(res.ok()) << res.status().message();
  return res.ok() ? std::move(res).value() : nullptr;
}

void ExecOk(Session& sess, std::string_view sql) {
  auto res = sess.Execute(sql);
  ASSERT_TRUE(res.ok()) << "SQL failed: " << sql << "\n"
                        << res.status().message();
}

QueryResult ExecQuery(Session& sess, std::string_view sql) {
  auto res = sess.Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n"
                        << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().front());
}

std::string ShowGuc(Session& sess, std::string_view name) {
  QueryResult qr = ExecQuery(sess, "SHOW " + std::string(name));
  if (qr.rows.empty() || qr.rows[0].empty()) {
    return {};
  }
  return qr.rows[0][0].ToPgText();
}

std::string ExplainText(Session& sess, std::string_view sql,
                        bool analyze = false) {
  std::string cmd = analyze ? "EXPLAIN ANALYZE " : "EXPLAIN ";
  cmd += sql;
  QueryResult qr = ExecQuery(sess, cmd);
  std::string out;
  for (const auto& row : qr.rows) {
    if (!row.empty()) {
      out += row[0].ToPgText();
      out += '\n';
    }
  }
  return out;
}

// =============================================================================
// Task 1: GUCs (`enable_aqe`, `enable_psp_cache`)
// =============================================================================

TEST(AdaptiveQueryExecTest, AqeAndPspGucsSetShowResetAndLocalTransactionRollback) {
  auto db = OpenFreshDb("rocksql_p45b_gucs");
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  for (const std::string guc : {"enable_aqe", "enable_psp_cache"}) {
    EXPECT_EQ(ShowGuc(sess, guc), "on") << guc;
    ExecOk(sess, "SET " + guc + " = off");
    EXPECT_EQ(ShowGuc(sess, guc), "off") << guc;
    ExecOk(sess, "RESET " + guc);
    EXPECT_EQ(ShowGuc(sess, guc), "on") << guc;

    ExecOk(sess, "BEGIN");
    ExecOk(sess, "SET LOCAL " + guc + " = off");
    EXPECT_EQ(ShowGuc(sess, guc), "off") << guc;
    ExecOk(sess, "COMMIT");
    EXPECT_EQ(ShowGuc(sess, guc), "on") << guc;

    ExecOk(sess, "BEGIN");
    ExecOk(sess, "SET " + guc + " = off");
    EXPECT_EQ(ShowGuc(sess, guc), "off") << guc;
    ExecOk(sess, "ROLLBACK");
    EXPECT_EQ(ShowGuc(sess, guc), "on") << guc;
  }
}

// =============================================================================
// Task 1: AQE-1 Empty-Build Stage Short-Circuit & Safety Gates
// =============================================================================

TEST(AdaptiveQueryExecTest, EmptyBuildShortCircuitSkipsProbeAndPreservesSafetyGates) {
  auto db = OpenFreshDb("rocksql_p45b_aqe1");
  ASSERT_NE(db, nullptr);
  Session s1(db.get());
  Session s2(db.get());

  ExecOk(s1, "CREATE TABLE pin_t (x INT PRIMARY KEY)");
  ExecOk(s1,
         "CREATE TABLE small_empty (id INT PRIMARY KEY, k INT NOT NULL, "
         "flag INT NOT NULL)");
  ExecOk(s1,
         "CREATE TABLE big_probe (id INT PRIMARY KEY, k INT NOT NULL, "
         "v INT NOT NULL)");
  ExecOk(s1,
         "INSERT INTO small_empty "
         "SELECT g, g, 1 FROM generate_series(1, 50) AS g");
  ExecOk(s1,
         "INSERT INTO big_probe "
         "SELECT g, g % 50, g FROM generate_series(1, 2000) AS g");
  ExecOk(s1, "ANALYZE small_empty");
  ExecOk(s1, "ANALYZE big_probe");

  // Disable Runtime Filter + INLJ + MergeJoin so HashJoin is guaranteed and
  // empty-build skipping comes strictly from AQE-1!
  ExecOk(s1, "SET enable_runtime_filter = off");
  ExecOk(s1, "SET enable_inlj = off");
  ExecOk(s1, "SET enable_mergejoin = off");

  // 1. INNER JOIN with runtime-empty build (`flag = 999`) skips `big_probe`
  //    scan (`actual rows=0`) and records `aqe=[empty-build-skip]`.
  {
    const std::string sql =
        "SELECT COUNT(*) FROM small_empty s JOIN big_probe b ON s.k = b.k "
        "WHERE s.flag = 999";
    const std::string plan_on = ExplainText(s1, sql, /*analyze=*/true);
    EXPECT_NE(plan_on.find("aqe=[empty-build-skip]"), std::string::npos)
        << plan_on;
    // Ungrouped COUNT(*) must still emit `(0)`!
    auto qr = ExecQuery(s1, sql);
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt8(), 0);

    // Turning `enable_aqe = off` disables short-circuiting.
    ExecOk(s1, "SET enable_aqe = off");
    const std::string plan_off = ExplainText(s1, sql, /*analyze=*/true);
    EXPECT_EQ(plan_off.find("empty-build-skip"), std::string::npos) << plan_off;
    auto qr_off = ExecQuery(s1, sql);
    ASSERT_EQ(qr_off.rows.size(), 1u);
    EXPECT_EQ(qr_off.rows[0][0].GetInt8(), 0);
    ExecOk(s1, "SET enable_aqe = on");
  }

  // 2. Probe dependency pipeline (`HashAgg(big_probe)`) is ALSO skipped!
  {
    const std::string sql =
        "SELECT b.k, b.s FROM small_empty s "
        "JOIN (SELECT k, SUM(v) AS s FROM big_probe GROUP BY k) b "
        "ON s.k = b.k WHERE s.flag = 999";
    const std::string plan = ExplainText(s1, sql, /*analyze=*/true);
    EXPECT_NE(plan.find("aqe=[empty-build-skip]"), std::string::npos) << plan;
    // `SeqScan on big_probe` inside the probe dependency pipeline must read 0 rows!
    EXPECT_NE(plan.find("SeqScan on big_probe"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("actual rows=2000"), std::string::npos) << plan;
  }

  // 3. Fault safety gate: probe filter with `1 / 0` MUST NOT be skipped!
  {
    const std::string fault_sql =
        "SELECT b.id FROM small_empty s JOIN big_probe b ON s.k = b.k "
        "WHERE s.flag = 999 AND (CASE WHEN b.id = 1 THEN 1 / 0 = 1 ELSE TRUE END)";
    auto res = s1.Execute(fault_sql);
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::DIVISION_BY_ZERO);
  }

  // 4. `SERIALIZABLE` safety gate: MUST NOT skip probe scans under SSI!
  {
    ExecOk(s1, "BEGIN ISOLATION LEVEL SERIALIZABLE");
    const std::string sql =
        "SELECT b.id FROM small_empty s JOIN big_probe b ON s.k = b.k "
        "WHERE s.flag = 999";
    const std::string plan = ExplainText(s1, sql, /*analyze=*/true);
    EXPECT_EQ(plan.find("empty-build-skip"), std::string::npos) << plan;
    ExecOk(s1, "COMMIT");
  }

  // 5. MVCC Snapshot Compatibility gate (C1): older REPEATABLE READ snapshot
  //    MUST NOT skip scanning `big_probe` after concurrent schema rewrite —
  //    must still raise `40001 SERIALIZATION_FAILURE`!
  {
    ExecOk(s2, "SET enable_runtime_filter = off");
    ExecOk(s2, "SET enable_inlj = off");
    ExecOk(s2, "SET enable_mergejoin = off");
    ExecOk(s2, "BEGIN ISOLATION LEVEL REPEATABLE READ");
    (void)ExecQuery(s2, "SELECT COUNT(*) FROM pin_t");

    ExecOk(s1, "ALTER TABLE big_probe ADD COLUMN extra INT NOT NULL DEFAULT 7");

    auto res = s2.Execute(
        "SELECT b.id FROM small_empty s JOIN big_probe b ON s.k = b.k "
        "WHERE s.flag = 999");
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    ExecOk(s2, "ROLLBACK");
  }

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

// =============================================================================
// Task 1: AQE-4 Dynamic DOP on Materialized `CteScan` Stages
// =============================================================================

TEST(AdaptiveQueryExecTest, DynamicDopDowngradesSmallMaterializedCteAndScalesLarge) {
  auto db = OpenFreshDb("rocksql_p45b_aqe4", /*max_parallel_workers=*/4);
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess, "CREATE TABLE cte_src (id INT PRIMARY KEY, v INT NOT NULL)");
  ExecOk(sess,
         "INSERT INTO cte_src SELECT g, g % 10 FROM generate_series(1, 5000) g");
  ExecOk(sess, "ANALYZE cte_src");
  ExecOk(sess, "SET max_parallel_workers_per_gather = 4");

  // 1. Small materialized CTE (10 rows < min_parallel_rows 4096):
  //    AQE-4 dynamically downgrades CteScan consumer DOP to 1 (`aqe=[dop-adjusted]`,
  //    no `workers=4` spawned!).
  {
    const std::string small_cte =
        "WITH c AS MATERIALIZED (SELECT id, v FROM cte_src WHERE id <= 10) "
        "SELECT SUM(v) FROM c";
    const std::string plan_on = ExplainText(sess, small_cte, /*analyze=*/true);
    EXPECT_NE(plan_on.find("CTEScan on c"), std::string::npos) << plan_on;
    EXPECT_NE(plan_on.find("aqe=[dop-adjusted]"), std::string::npos) << plan_on;
    EXPECT_EQ(plan_on.find("workers="), std::string::npos) << plan_on;

    auto qr_on = ExecQuery(sess, small_cte);

    // With `enable_aqe = off`, CteScan uses full `workers=4` and produces the
    // exact same result.
    ExecOk(sess, "SET enable_aqe = off");
    const std::string plan_off = ExplainText(sess, small_cte, /*analyze=*/true);
    EXPECT_EQ(plan_off.find("dop-adjusted"), std::string::npos) << plan_off;
    EXPECT_NE(plan_off.find("workers=4"), std::string::npos) << plan_off;
    auto qr_off = ExecQuery(sess, small_cte);
    ExecOk(sess, "SET enable_aqe = on");

    ASSERT_EQ(qr_on.rows.size(), 1u);
    ASSERT_EQ(qr_off.rows.size(), 1u);
    EXPECT_EQ(qr_on.rows[0][0].GetInt8(), qr_off.rows[0][0].GetInt8());
  }

  // 2. Large materialized CTE (5000 rows >= 4096): still runs in parallel
  //    (`workers=2`, dynamically sized from `5000 / 4096` -> 2 vs 4)!
  {
    const std::string large_cte =
        "WITH c AS MATERIALIZED (SELECT id, v FROM cte_src) "
        "SELECT SUM(v) FROM c";
    const std::string plan = ExplainText(sess, large_cte, /*analyze=*/true);
    EXPECT_NE(plan.find("CTEScan on c"), std::string::npos) << plan;
    EXPECT_NE(plan.find("workers=2"), std::string::npos) << plan;
    EXPECT_NE(plan.find("aqe=[dop-adjusted]"), std::string::npos) << plan;
    auto qr = ExecQuery(sess, large_cte);
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt8(), 22500);
  }

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

// =============================================================================
// Task 2: AQE-2 Adaptive `INLJ -> HashJoin` Fallback (`AdaptiveInljProbeOp`)
// =============================================================================

static std::vector<std::vector<std::string>> NormalizeRows(
    const QueryResult& qr) {
  std::vector<std::vector<std::string>> out;
  out.reserve(qr.rows.size());
  for (const auto& r : qr.rows) {
    std::vector<std::string> row;
    row.reserve(r.size());
    for (const auto& v : r) {
      row.push_back(v.IsNull() ? "<NULL>" : v.ToPgText());
    }
    out.push_back(std::move(row));
  }
  std::sort(out.begin(), out.end());
  return out;
}

TEST(AdaptiveQueryExecTest, AdaptiveInljSwitchesToHashJoinAcrossJoinTypesAndGucs) {
  auto db = OpenFreshDb("rocksql_p45b_aqe2");
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE aqe2_outer (id INT PRIMARY KEY, k INT NOT NULL, "
         "a INT NOT NULL)");
  ExecOk(sess,
         "CREATE TABLE aqe2_inner (k INT PRIMARY KEY, payload TEXT NOT NULL, "
         "extra INT NOT NULL)");

  // Seed 1 row in outer + 150 rows in inner and ANALYZE so optimizer sees
  // tiny outer (est=1) vs indexed inner (est=150) and selects INLJ.
  ExecOk(sess, "INSERT INTO aqe2_outer VALUES (1, 1, 10)");
  ExecOk(sess,
         "INSERT INTO aqe2_inner "
         "SELECT g, 'val_' || g::TEXT || '_' || repeat('x', 80), (g * 3) % 50 "
         "FROM generate_series(1, 150) AS g");
  ExecOk(sess, "ANALYZE aqe2_outer");
  ExecOk(sess, "ANALYZE aqe2_inner");

  // Grow outer table to 600 rows WITHOUT re-running ANALYZE (includes keys >
  // 150 that have no match in `aqe2_inner` to exercise LEFT/SEMI/ANTI!), and
  // reset online row delta so the optimizer sees stale `est=1` stats and picks
  // INLJ at compile time.
  ExecOk(sess,
         "INSERT INTO aqe2_outer "
         "SELECT g, (g % 200) + 1, g % 40 FROM generate_series(2, 600) AS g");
  db->catalog()->ResetTableMutations(
      db->catalog()->GetTable("public", "aqe2_outer").value()->table_id);
  ExecOk(sess, "SET enable_mergejoin = off");

  auto verify_switch_and_parity = [&](std::string_view label,
                                      std::string_view sql,
                                      bool expect_switch) {
    ExecOk(sess, "SET enable_aqe = on");
    const std::string plan_on = ExplainText(sess, sql, /*analyze=*/true);
    if (expect_switch) {
      EXPECT_NE(plan_on.find("IndexNestedLoopJoin"), std::string::npos)
          << label << ":\n" << plan_on;
      EXPECT_NE(plan_on.find("aqe=[inlj-to-hashjoin]"), std::string::npos)
          << label << ":\n" << plan_on;
    } else {
      EXPECT_EQ(plan_on.find("inlj-to-hashjoin"), std::string::npos)
          << label << ":\n" << plan_on;
    }
    const auto rows_on = NormalizeRows(ExecQuery(sess, sql));

    ExecOk(sess, "SET enable_aqe = off");
    const std::string plan_off = ExplainText(sess, sql, /*analyze=*/true);
    EXPECT_EQ(plan_off.find("inlj-to-hashjoin"), std::string::npos)
        << label << ":\n" << plan_off;
    const auto rows_off = NormalizeRows(ExecQuery(sess, sql));
    ExecOk(sess, "SET enable_aqe = on");

    EXPECT_EQ(rows_on, rows_off) << label;
  };

  // 1. INNER JOIN with pruned inner key column (`i.k` not projected!) +
  //    residual predicate.
  verify_switch_and_parity(
      "INNER pruned key + residual",
      "WITH o AS MATERIALIZED (SELECT id, k, a FROM aqe2_outer) "
      "SELECT o.id, i.payload FROM o JOIN aqe2_inner i "
      "ON o.k = i.k AND i.extra > o.a",
      /*expect_switch=*/true);

  // 2. LEFT JOIN with unmatched outer keys + residual predicate.
  verify_switch_and_parity(
      "LEFT unmatched + residual",
      "WITH o AS MATERIALIZED (SELECT id, k, a FROM aqe2_outer) "
      "SELECT o.id, i.payload FROM o LEFT JOIN aqe2_inner i "
      "ON o.k = i.k AND i.extra > o.a",
      /*expect_switch=*/true);

  // 3. RIGHT JOIN (`output_outer_first == false` remap path).
  verify_switch_and_parity(
      "RIGHT output_outer_first=false",
      "WITH o AS MATERIALIZED (SELECT id, k, a FROM aqe2_outer) "
      "SELECT i.payload, o.id FROM aqe2_inner i RIGHT JOIN o "
      "ON i.k = o.k AND i.extra > o.a",
      /*expect_switch=*/true);

  // 4. SEMI JOIN (`EXISTS` with residual predicate).
  verify_switch_and_parity(
      "SEMI EXISTS",
      "WITH o AS MATERIALIZED (SELECT id, k, a FROM aqe2_outer) "
      "SELECT o.id FROM o WHERE EXISTS ("
      "  SELECT 1 FROM aqe2_inner i WHERE i.k = o.k AND i.extra > o.a"
      ")",
      /*expect_switch=*/true);

  // 5. ANTI JOIN (`NOT EXISTS` with residual predicate).
  verify_switch_and_parity(
      "ANTI NOT EXISTS",
      "WITH o AS MATERIALIZED (SELECT id, k, a FROM aqe2_outer) "
      "SELECT o.id FROM o WHERE NOT EXISTS ("
      "  SELECT 1 FROM aqe2_inner i WHERE i.k = o.k AND i.extra > o.a"
      ")",
      /*expect_switch=*/true);

  // 6. Tight `work_mem = '64kB'` (Grace-Hash spill inside switched HashJoin)
  //    + early `LIMIT 5` cleanup must match exactly and leak 0 bytes.
  {
    ExecOk(sess, "SET work_mem = '64kB'");
    verify_switch_and_parity(
        "INNER tight work_mem spill",
        "WITH o AS MATERIALIZED (SELECT id, k, a FROM aqe2_outer) "
        "SELECT o.id, i.payload FROM o JOIN aqe2_inner i ON o.k = i.k",
        /*expect_switch=*/true);

    // Early LIMIT termination while draining/probing switched HashJoin.
    auto qr_lim = ExecQuery(
        sess,
        "WITH o AS MATERIALIZED (SELECT id, k, a FROM aqe2_outer) "
        "SELECT o.id, i.payload FROM o JOIN aqe2_inner i ON o.k = i.k LIMIT 5");
    EXPECT_EQ(qr_lim.rows.size(), 5u);
    ExecOk(sess, "RESET work_mem");
  }

  // 7. GUC guard: `enable_hashjoin = off` blocks AQE-2 switch.
  {
    ExecOk(sess, "SET enable_hashjoin = off");
    verify_switch_and_parity(
        "enable_hashjoin=off guard",
        "WITH o AS MATERIALIZED (SELECT id, k, a FROM aqe2_outer) "
        "SELECT o.id, i.payload FROM o JOIN aqe2_inner i ON o.k = i.k",
        /*expect_switch=*/false);
    ExecOk(sess, "RESET enable_hashjoin");
  }

  // 8. `inner_residual_filter` + `enable_seqscan = off` guard:
  //    (a) Pure comparison (`i.extra >= 25`) switches to HashJoin and applies
  //        `inner_residual_filter` inside the build pipeline cleanly.
  //    (b) `SET enable_seqscan = off` blocks switching `INLJ` to a
  //        `SeqScan`-built HashJoin (`inlj-to-hashjoin` absent).
  verify_switch_and_parity(
      "INNER with pure inner_residual_filter",
      "WITH o AS MATERIALIZED (SELECT id, k, a FROM aqe2_outer) "
      "SELECT o.id, i.payload FROM o JOIN aqe2_inner i "
      "ON o.k = i.k WHERE i.extra >= 25",
      /*expect_switch=*/true);

  {
    ExecOk(sess, "SET enable_seqscan = off");
    verify_switch_and_parity(
        "enable_seqscan=off guard",
        "WITH o AS MATERIALIZED (SELECT id, k, a FROM aqe2_outer) "
        "SELECT o.id, i.payload FROM o JOIN aqe2_inner i ON o.k = i.k",
        /*expect_switch=*/false);
    ExecOk(sess, "RESET enable_seqscan");
  }

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

// =============================================================================
// Task 2: AQE-3 Adaptive `HashJoin` Build/Probe Swap (`AdaptiveHashJoinSource`)
// =============================================================================

TEST(AdaptiveQueryExecTest, AdaptiveHashJoinSwapsBuildAndProbeAcrossOuterJoins) {
  auto db = OpenFreshDb("rocksql_p45b_aqe3");
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE aqe3_build (id INT PRIMARY KEY, k INT NOT NULL, "
         "v INT NOT NULL)");
  ExecOk(sess,
         "CREATE TABLE aqe3_probe (id INT PRIMARY KEY, k INT NOT NULL, "
         "w INT NOT NULL)");

  // Seed 5 rows in `aqe3_build` and 100 rows in `aqe3_probe`, then ANALYZE so
  // the optimizer puts `aqe3_build` (est=5) on Build and `aqe3_probe` (est=100)
  // on Probe.
  ExecOk(sess,
         "INSERT INTO aqe3_build "
         "SELECT g, g, g * 2 FROM generate_series(1, 5) AS g");
  ExecOk(sess,
         "INSERT INTO aqe3_probe "
         "SELECT g, (g % 80) + 1, g % 30 FROM generate_series(1, 100) AS g");
  ExecOk(sess, "ANALYZE aqe3_build");
  ExecOk(sess, "ANALYZE aqe3_probe");

  // Inflate `aqe3_build` to 1000 rows WITHOUT re-running ANALYZE (keys span
  // 1..120 so both sides have matched AND unmatched rows!), and clear online
  // row delta to simulate stale statistics.
  ExecOk(sess,
         "INSERT INTO aqe3_build "
         "SELECT g, (g % 120) + 1, g % 40 FROM generate_series(6, 1000) AS g");
  db->catalog()->ResetTableMutations(
      db->catalog()->GetTable("public", "aqe3_build").value()->table_id);

  ExecOk(sess, "SET enable_inlj = off");
  ExecOk(sess, "SET enable_mergejoin = off");

  auto verify_swap_and_parity = [&](std::string_view label,
                                    std::string_view sql,
                                    bool expect_swap) {
    ExecOk(sess, "SET enable_aqe = on");
    const std::string plan_on = ExplainText(sess, sql, /*analyze=*/true);
    if (expect_swap) {
      EXPECT_NE(plan_on.find("aqe=[build-probe-swap]"), std::string::npos)
          << label << ":\n" << plan_on;
    } else {
      EXPECT_EQ(plan_on.find("build-probe-swap"), std::string::npos)
          << label << ":\n" << plan_on;
    }
    const auto rows_on = NormalizeRows(ExecQuery(sess, sql));

    ExecOk(sess, "SET enable_aqe = off");
    const std::string plan_off = ExplainText(sess, sql, /*analyze=*/true);
    EXPECT_EQ(plan_off.find("build-probe-swap"), std::string::npos)
        << label << ":\n" << plan_off;
    const auto rows_off = NormalizeRows(ExecQuery(sess, sql));
    ExecOk(sess, "SET enable_aqe = on");

    EXPECT_EQ(rows_on, rows_off) << label;
  };

  // 1. INNER JOIN with residual condition.
  verify_swap_and_parity(
      "INNER swap + residual",
      "WITH b AS MATERIALIZED (SELECT id, k, v FROM aqe3_build) "
      "SELECT b.id, p.id, b.v + p.w FROM b JOIN aqe3_probe p "
      "ON b.k = p.k AND b.v + p.w > 20",
      /*expect_swap=*/true);

  // 2. LEFT JOIN with unmatched build rows + residual condition.
  verify_swap_and_parity(
      "LEFT swap + residual",
      "WITH b AS MATERIALIZED (SELECT id, k, v FROM aqe3_build) "
      "SELECT b.id, p.id FROM b LEFT JOIN aqe3_probe p "
      "ON b.k = p.k AND b.v > p.w",
      /*expect_swap=*/true);

  // 3. RIGHT JOIN with unmatched probe rows + residual condition.
  verify_swap_and_parity(
      "RIGHT swap + residual",
      "WITH b AS MATERIALIZED (SELECT id, k, v FROM aqe3_build) "
      "SELECT b.id, p.id FROM b RIGHT JOIN aqe3_probe p "
      "ON b.k = p.k AND b.v > p.w",
      /*expect_swap=*/true);

  // 4. FULL OUTER JOIN with unmatched rows on BOTH sides + residual condition.
  verify_swap_and_parity(
      "FULL swap + residual",
      "WITH b AS MATERIALIZED (SELECT id, k, v FROM aqe3_build) "
      "SELECT b.id, p.id FROM b FULL JOIN aqe3_probe p "
      "ON b.k = p.k AND b.v > p.w",
      /*expect_swap=*/true);

  // 5. Nested probe subplan (`HashAgg` on `aqe3_probe`, both sides
  //    materialized!) must swap cleanly and match exact results.
  verify_swap_and_parity(
      "INNER both-sides materialized",
      "WITH b AS MATERIALIZED (SELECT id, k, v FROM aqe3_build) "
      "SELECT b.id, p.sw FROM b JOIN ("
      "  SELECT k, SUM(w) AS sw FROM aqe3_probe GROUP BY k"
      ") p ON b.k = p.k",
      /*expect_swap=*/true);

  // 6. Early LIMIT on swapped HashJoin must release all memory cleanly.
  {
    auto qr = ExecQuery(
        sess,
        "WITH b AS MATERIALIZED (SELECT id, k, v FROM aqe3_build) "
        "SELECT b.id, p.id FROM b JOIN aqe3_probe p ON b.k = p.k LIMIT 7");
    EXPECT_EQ(qr.rows.size(), 7u);
  }

  // 7. Review hardening (I4): materialized build with non-zero rows whose join
  //    keys are ALL NULL (`build_ht.Empty() == true`) triggers
  //    `aqe=[empty-build-skip]` inside `AdaptiveHashJoinSource`.
  {
    const std::string null_build_sql =
        "WITH b AS MATERIALIZED ("
        "  SELECT id, NULL::INT AS k FROM aqe3_build WHERE id <= 5"
        ") "
        "SELECT COUNT(*) FROM b JOIN aqe3_probe p ON b.k = p.k";
    const std::string plan = ExplainText(sess, null_build_sql, /*analyze=*/true);
    EXPECT_NE(plan.find("aqe=[empty-build-skip]"), std::string::npos) << plan;
    auto qr = ExecQuery(sess, null_build_sql);
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt8(), 0);
  }

  // 8. Review hardening (I3): `RECURSIVE_UNION` on probe side is excluded from
  //    `AdaptiveHashJoinSource` (`SubtreeHasForbiddenAdaptiveChild`).
  {
    const std::string rec_sql =
        "WITH RECURSIVE r(n) AS ("
        "  SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 10"
        "), b AS MATERIALIZED (SELECT id, k FROM aqe3_build) "
        "SELECT COUNT(*) FROM b JOIN r ON b.k = r.n";
    const std::string plan = ExplainText(sess, rec_sql, /*analyze=*/true);
    EXPECT_EQ(plan.find("build-probe-swap"), std::string::npos) << plan;
    auto qr = ExecQuery(sess, rec_sql);
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_GT(qr.rows[0][0].GetInt8(), 0);
  }

  // 9. Review hardening (M3): `INSERT ... SELECT` root pipeline attaches
  //    `EmptyBuildGuard` and skips probe scan cleanly on empty build.
  {
    ExecOk(sess, "CREATE TABLE aqe3_ins_dst (id INT PRIMARY KEY)");
    const std::string ins_sql =
        "INSERT INTO aqe3_ins_dst "
        "SELECT p.id FROM aqe3_build b JOIN aqe3_probe p ON b.k = p.k "
        "WHERE b.v = -999";
    const std::string plan = ExplainText(sess, ins_sql, /*analyze=*/true);
    EXPECT_NE(plan.find("aqe=[empty-build-skip]"), std::string::npos) << plan;
    auto qr = ExecQuery(sess, "SELECT COUNT(*) FROM aqe3_ins_dst");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt8(), 0);
  }

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

}  // namespace
}  // namespace rocksql
