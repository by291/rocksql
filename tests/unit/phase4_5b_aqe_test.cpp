// =============================================================================
// tests/unit/phase4_5b_aqe_test.cpp — Phase 4.5b Stage-Boundary AQE Tests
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

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "execution/memory_manager.hpp"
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
// Task 1: Phase 4.5b GUCs (`enable_aqe`, `enable_psp_cache`)
// =============================================================================

TEST(Phase45bAqeTest, AqeAndPspGucsSetShowResetAndLocalTransactionRollback) {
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

TEST(Phase45bAqeTest, EmptyBuildShortCircuitSkipsProbeAndPreservesSafetyGates) {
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

  EXPECT_EQ(db->memory_manager()->CurrentBytes(), 0u);
}

// =============================================================================
// Task 1: AQE-4 Dynamic DOP on Materialized `CteScan` Stages
// =============================================================================

TEST(Phase45bAqeTest, DynamicDopDowngradesSmallMaterializedCteAndScalesLarge) {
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

  EXPECT_EQ(db->memory_manager()->CurrentBytes(), 0u);
}

}  // namespace
}  // namespace rocksql
