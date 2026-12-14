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
//     compile-time online stats build-side selection + parallel `HashJoin`
//     preservation.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "runtime/memory_pool.hpp"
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

TEST(AdaptiveQueryExecTest,
     AqeAndPspGucsSetShowResetAndLocalTransactionRollback) {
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

TEST(AdaptiveQueryExecTest,
     EmptyBuildShortCircuitSkipsProbeAndPreservesSafetyGates) {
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
        "WHERE s.flag = 999 AND (CASE WHEN b.id = 1 THEN 1 / 0 = 1 ELSE TRUE "
        "END)";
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

  // 5. MVCC Catalog Snapshot Isolation: an active REPEATABLE READ snapshot
  //    continues reading the pre-DDL version of `big_probe` cleanly after a
  //    concurrent `ALTER TABLE ADD COLUMN`, returning 0 rows for the empty
  //    join while rejecting references to the post-snapshot column `extra`.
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
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_FALSE(res.value().empty());
    EXPECT_TRUE(res.value()[0].rows.empty());

    auto bad_col = s2.Execute(
        "SELECT b.extra FROM small_empty s JOIN big_probe b ON s.k = b.k "
        "WHERE s.flag = 999");
    ASSERT_FALSE(bad_col.ok());
    EXPECT_EQ(bad_col.status().sql_state(), SqlState::UNDEFINED_COLUMN);
    ExecOk(s2, "ROLLBACK");
  }

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

// =============================================================================
// Task 1: AQE-4 Dynamic DOP on Materialized `CteScan` Stages
// =============================================================================

TEST(AdaptiveQueryExecTest,
     DynamicDopDowngradesSmallMaterializedCteAndScalesLarge) {
  auto db = OpenFreshDb("rocksql_p45b_aqe4", /*max_parallel_workers=*/4);
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess, "CREATE TABLE cte_src (id INT PRIMARY KEY, v INT NOT NULL)");
  ExecOk(
      sess,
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

TEST(AdaptiveQueryExecTest,
     AdaptiveInljSwitchesToHashJoinAcrossJoinTypesAndGucs) {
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

  auto verify_switch_and_parity =
      [&](std::string_view label, std::string_view sql, bool expect_switch) {
        ExecOk(sess, "SET enable_aqe = on");
        const std::string plan_on = ExplainText(sess, sql, /*analyze=*/true);
        if (expect_switch) {
          EXPECT_NE(plan_on.find("IndexNestedLoopJoin"), std::string::npos)
              << label << ":\n"
              << plan_on;
          EXPECT_NE(plan_on.find("aqe=[inlj-to-hashjoin]"), std::string::npos)
              << label << ":\n"
              << plan_on;
        } else {
          EXPECT_EQ(plan_on.find("inlj-to-hashjoin"), std::string::npos)
              << label << ":\n"
              << plan_on;
        }
        const auto rows_on = NormalizeRows(ExecQuery(sess, sql));

        ExecOk(sess, "SET enable_aqe = off");
        const std::string plan_off = ExplainText(sess, sql, /*analyze=*/true);
        EXPECT_EQ(plan_off.find("inlj-to-hashjoin"), std::string::npos)
            << label << ":\n"
            << plan_off;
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
// Compile-Time Online Stats Build-Side Selection & Native Parallel HashJoin
// =============================================================================

TEST(AdaptiveQueryExecTest,
     HashJoinPreservesParallelExecutionAndSelectsBuildSideFromOnlineStats) {
  auto db = OpenFreshDb("rocksql_hj_online_stats_par");
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE hj_grown (id INT PRIMARY KEY, k INT NOT NULL, "
         "v INT NOT NULL)");
  ExecOk(sess,
         "CREATE TABLE hj_stable (id INT PRIMARY KEY, k INT NOT NULL, "
         "w INT NOT NULL)");

  // Seed 5 rows in `hj_grown` and 100 rows in `hj_stable`, then ANALYZE so
  // the optimizer initially puts `hj_grown` (est=5) on Build (`build_first=true`).
  ExecOk(sess,
         "INSERT INTO hj_grown "
         "SELECT g, g, g * 2 FROM generate_series(1, 5) AS g");
  ExecOk(sess,
         "INSERT INTO hj_stable "
         "SELECT g, (g % 80) + 1, g % 30 FROM generate_series(1, 100) AS g");
  ExecOk(sess, "ANALYZE hj_grown");
  ExecOk(sess, "ANALYZE hj_stable");

  ExecOk(sess, "SET enable_inlj = off");
  ExecOk(sess, "SET enable_mergejoin = off");
  ExecOk(sess, "SET enable_nestloop = off");

  // Before growth: `hj_grown` (5 rows) is chosen as Build (`build_first=true`).
  {
    const std::string plan_before = ExplainText(
        sess, "SELECT b.id, p.id FROM hj_grown b JOIN hj_stable p ON b.k = p.k",
        /*analyze=*/false);
    EXPECT_NE(plan_before.find("HashJoin"), std::string::npos) << plan_before;
    EXPECT_NE(plan_before.find("build_first=true"), std::string::npos)
        << plan_before;
  }

  // Inflate `hj_grown` to 1000 rows WITHOUT re-running ANALYZE. Online
  // incremental row deltas must immediately inform the optimizer to place the
  // smaller `hj_stable` (100 rows) on Build (`build_first=false`) directly at
  // compile time — no serial runtime swap wrapper needed!
  ExecOk(sess,
         "INSERT INTO hj_grown "
         "SELECT g, (g % 120) + 1, g % 40 FROM generate_series(6, 1000) AS g");

  auto verify_online_build_and_parity = [&](std::string_view label,
                                            std::string_view sql) {
    ExecOk(sess, "SET enable_aqe = on");
    const std::string plan_on = ExplainText(sess, sql, /*analyze=*/true);
    const size_t join_pos = plan_on.find("HashJoin");
    ASSERT_NE(join_pos, std::string::npos) << label << ":\n" << plan_on;
    const size_t stable_pos = plan_on.find("SeqScan on hj_stable", join_pos);
    const size_t cte_pos = plan_on.find("CTEScan on b", join_pos);
    EXPECT_NE(stable_pos, std::string::npos) << label << ":\n" << plan_on;
    EXPECT_NE(cte_pos, std::string::npos) << label << ":\n" << plan_on;
    EXPECT_LT(stable_pos, cte_pos)
        << label << " (expected smaller hj_stable on Build before CTEScan b):\n"
        << plan_on;
    EXPECT_EQ(plan_on.find("build-probe-swap"), std::string::npos)
        << label << ":\n"
        << plan_on;
    const auto rows_on = NormalizeRows(ExecQuery(sess, sql));

    ExecOk(sess, "SET enable_aqe = off");
    const auto rows_off = NormalizeRows(ExecQuery(sess, sql));
    ExecOk(sess, "SET enable_aqe = on");

    EXPECT_EQ(rows_on, rows_off) << label;
  };

  // 1. INNER JOIN with residual condition.
  verify_online_build_and_parity(
      "INNER online build selection + residual",
      "WITH b AS MATERIALIZED (SELECT id, k, v FROM hj_grown) "
      "SELECT b.id, p.id, b.v + p.w FROM b JOIN hj_stable p "
      "ON b.k = p.k AND b.v + p.w > 20");

  // 2. LEFT JOIN with unmatched outer rows + residual condition.
  verify_online_build_and_parity(
      "LEFT online build selection + residual",
      "WITH b AS MATERIALIZED (SELECT id, k, v FROM hj_grown) "
      "SELECT b.id, p.id FROM b LEFT JOIN hj_stable p "
      "ON b.k = p.k AND b.v + p.w > 20");

  // 3. RIGHT JOIN with unmatched rows + residual condition.
  verify_online_build_and_parity(
      "RIGHT online build selection + residual",
      "WITH b AS MATERIALIZED (SELECT id, k, v FROM hj_grown) "
      "SELECT b.id, p.id FROM b RIGHT JOIN hj_stable p "
      "ON b.k = p.k AND b.v + p.w > 20");

  // 4. FULL OUTER JOIN with unmatched rows on BOTH sides + residual condition.
  verify_online_build_and_parity(
      "FULL online build selection + residual",
      "WITH b AS MATERIALIZED (SELECT id, k, v FROM hj_grown) "
      "SELECT b.id, p.id FROM b FULL JOIN hj_stable p "
      "ON b.k = p.k AND b.v + p.w > 20");

  // 5. Nested probe subplan (`HashAgg` on `hj_stable`, both sides materialized).
  verify_online_build_and_parity(
      "INNER both-sides materialized",
      "WITH b AS MATERIALIZED (SELECT id, k, v FROM hj_grown) "
      "SELECT b.id, p.sw FROM b JOIN ("
      "  SELECT k, SUM(w) AS sw FROM hj_stable GROUP BY k"
      ") p ON b.k = p.k");

  // 6. Early LIMIT on materialized HashJoin must release all memory cleanly.
  {
    auto qr = ExecQuery(
        sess,
        "WITH b AS MATERIALIZED (SELECT id, k, v FROM hj_grown) "
        "SELECT b.id, p.id FROM b JOIN hj_stable p ON b.k = p.k LIMIT 7");
    EXPECT_EQ(qr.rows.size(), 7u);
  }

  // 7. Large materialized-build `HashJoin` preserves native parallel build and
  //    probe execution (`workers=` present, no serial adaptive wrapper).
  {
    ExecOk(sess,
           "CREATE TABLE hj_big_build (id INT PRIMARY KEY, k INT NOT NULL)");
    ExecOk(sess,
           "CREATE TABLE hj_big_probe (id INT PRIMARY KEY, k INT NOT NULL)");
    ExecOk(sess,
           "INSERT INTO hj_big_build "
           "SELECT g, g % 500 FROM generate_series(1, 5000) AS g");
    ExecOk(sess,
           "INSERT INTO hj_big_probe "
           "SELECT g, g % 500 FROM generate_series(1, 6000) AS g");
    ExecOk(sess, "ANALYZE hj_big_build");
    ExecOk(sess, "ANALYZE hj_big_probe");
    ExecOk(sess, "SET max_parallel_workers_per_gather = 4");
    ExecOk(sess, "SET enable_aqe = on");

    const std::string par_sql =
        "WITH b AS MATERIALIZED (SELECT id, k FROM hj_big_build) "
        "SELECT COUNT(*) FROM b JOIN hj_big_probe p ON b.k = p.k";
    const std::string plan_par = ExplainText(sess, par_sql, /*analyze=*/true);
    EXPECT_NE(plan_par.find("workers="), std::string::npos) << plan_par;
    EXPECT_EQ(plan_par.find("build-probe-swap"), std::string::npos) << plan_par;

    auto par_qr = ExecQuery(sess, par_sql);
    ExecOk(sess, "SET max_parallel_workers_per_gather = 1");
    auto ser_qr = ExecQuery(sess, par_sql);
    ASSERT_EQ(par_qr.rows.size(), 1u);
    ASSERT_EQ(ser_qr.rows.size(), 1u);
    EXPECT_EQ(par_qr.rows[0][0].GetInt8(), ser_qr.rows[0][0].GetInt8());
    ExecOk(sess, "RESET max_parallel_workers_per_gather");
  }

  // 8. Materialized build with non-zero rows whose join keys are ALL NULL
  //    triggers AQE-1 `aqe=[empty-build-skip]`.
  {
    const std::string null_build_sql =
        "WITH b AS MATERIALIZED ("
        "  SELECT id, NULL::INT AS k FROM hj_grown WHERE id <= 5"
        ") "
        "SELECT COUNT(*) FROM b JOIN hj_stable p ON b.k = p.k";
    const std::string plan =
        ExplainText(sess, null_build_sql, /*analyze=*/true);
    EXPECT_NE(plan.find("aqe=[empty-build-skip]"), std::string::npos) << plan;
    auto qr = ExecQuery(sess, null_build_sql);
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt8(), 0);
  }

  // 9. `RECURSIVE_UNION` on probe side executes cleanly with materialized build.
  {
    const std::string rec_sql =
        "WITH RECURSIVE r(n) AS ("
        "  SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 10"
        "), b AS MATERIALIZED (SELECT id, k FROM hj_grown) "
        "SELECT COUNT(*) FROM b JOIN r ON b.k = r.n";
    auto qr = ExecQuery(sess, rec_sql);
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_GT(qr.rows[0][0].GetInt8(), 0);
  }

  // 10. `INSERT ... SELECT` root pipeline attaches `EmptyBuildGuard` and skips
  //     probe scan cleanly on empty build.
  {
    ExecOk(sess, "CREATE TABLE hj_ins_dst (id INT PRIMARY KEY)");
    const std::string ins_sql =
        "INSERT INTO hj_ins_dst "
        "SELECT p.id FROM hj_grown b JOIN hj_stable p ON b.k = p.k "
        "WHERE b.v = -999";
    const std::string plan = ExplainText(sess, ins_sql, /*analyze=*/true);
    EXPECT_NE(plan.find("aqe=[empty-build-skip]"), std::string::npos) << plan;
    auto qr = ExecQuery(sess, "SELECT COUNT(*) FROM hj_ins_dst");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt8(), 0);
  }

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

TEST(AdaptiveQueryExecTest, Aqe2SwitchesCompositePkPrefixInljToHashJoin) {
  auto db = OpenFreshDb("rocksql_aqe2_composite_pk_prefix");
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE aqe2_comp_outer (id INT PRIMARY KEY, k1 INT NOT NULL, "
         "k2 INT NOT NULL)");
  ExecOk(sess,
         "CREATE TABLE aqe2_comp_inner ("
         "k1 INT NOT NULL, k2 INT NOT NULL, v INT NOT NULL, "
         "pad TEXT NOT NULL, PRIMARY KEY (k1, k2))");

  // Seed 1 row in outer and 2,000 rows in composite-PK inner (500 k1 values x
  // 4 k2 values) so compile-time optimizer sees est_outer=1 and chooses INLJ.
  ExecOk(sess, "INSERT INTO aqe2_comp_outer VALUES (1, 1, 1)");
  ExecOk(sess,
         "INSERT INTO aqe2_comp_inner "
         "SELECT ((g - 1) / 4) + 1, ((g - 1) % 4) + 1, g, repeat('x', 80) "
         "FROM generate_series(1, 2000) AS g");
  ExecOk(sess, "ANALYZE aqe2_comp_outer");
  ExecOk(sess, "ANALYZE aqe2_comp_inner");

  // Grow outer to 300 rows WITHOUT re-running ANALYZE and reset online deltas
  // so compile-time stats stay stale (`est_outer = 1`).
  ExecOk(
      sess,
      "INSERT INTO aqe2_comp_outer "
      "SELECT g, (g % 500) + 1, (g % 4) + 1 FROM generate_series(2, 300) AS g");
  db->catalog()->ResetTableMutations(
      db->catalog()->GetTable("public", "aqe2_comp_outer").value()->table_id);
  ExecOk(sess, "SET enable_mergejoin = off");

  // 1. Composite-PK prefix probe (`o.k1 = i.k1` on `(k1, k2)`):
  //    `is_unique_point` MUST be `false` (prefix, not full key), charging range
  //    setup + multi-match row cost and switching to HashJoin with exact parity.
  {
    const std::string prefix_sql =
        "WITH o AS MATERIALIZED (SELECT id, k1 FROM aqe2_comp_outer) "
        "SELECT o.id, i.k2, i.v FROM o JOIN aqe2_comp_inner i ON o.k1 = i.k1";
    ExecOk(sess, "SET enable_aqe = on");
    const std::string plan_on = ExplainText(sess, prefix_sql, /*analyze=*/true);
    EXPECT_NE(plan_on.find("IndexNestedLoopJoin"), std::string::npos)
        << plan_on;
    EXPECT_NE(plan_on.find("aqe=[inlj-to-hashjoin]"), std::string::npos)
        << plan_on;
    const auto rows_on = NormalizeRows(ExecQuery(sess, prefix_sql));

    ExecOk(sess, "SET enable_aqe = off");
    const std::string plan_off =
        ExplainText(sess, prefix_sql, /*analyze=*/true);
    EXPECT_EQ(plan_off.find("inlj-to-hashjoin"), std::string::npos) << plan_off;
    const auto rows_off = NormalizeRows(ExecQuery(sess, prefix_sql));
    ExecOk(sess, "SET enable_aqe = on");

    EXPECT_EQ(rows_on.size(), 1200u);
    EXPECT_EQ(rows_on, rows_off);
  }

  // 2. Full composite-PK point lookup (`o.k1 = i.k1 AND o.k2 = i.k2`):
  //    `is_unique_point` IS `true` (`no_extra_lookup = true`), so 300 point
  //    probes (`300 * 11.2 = 3360`) stay on BKA INLJ rather than building a
  //    2,000-row hash table (`5300`).
  {
    const std::string full_pk_sql =
        "WITH o AS MATERIALIZED (SELECT id, k1, k2 FROM aqe2_comp_outer) "
        "SELECT o.id, i.v FROM o JOIN aqe2_comp_inner i "
        "ON o.k1 = i.k1 AND o.k2 = i.k2";
    ExecOk(sess, "SET enable_aqe = on");
    const std::string plan_on =
        ExplainText(sess, full_pk_sql, /*analyze=*/true);
    EXPECT_NE(plan_on.find("IndexNestedLoopJoin"), std::string::npos)
        << plan_on;
    EXPECT_EQ(plan_on.find("inlj-to-hashjoin"), std::string::npos) << plan_on;
    const auto rows_on = NormalizeRows(ExecQuery(sess, full_pk_sql));

    ExecOk(sess, "SET enable_aqe = off");
    const auto rows_off = NormalizeRows(ExecQuery(sess, full_pk_sql));
    ExecOk(sess, "SET enable_aqe = on");

    EXPECT_EQ(rows_on.size(), 300u);
    EXPECT_EQ(rows_on, rows_off);
  }

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

}  // namespace
}  // namespace rocksql
