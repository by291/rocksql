// =============================================================================
// tests/integration/partition_execution_dml_test.cpp — Partition Exec & DML
// =============================================================================
//
// End-to-end integration tests for Partitioning Stage 1B:
//   - Static & dynamic (`$1` generic plan + HashJoin RuntimeFilter) pruning
//   - N-way streaming parallel `PhysicalPartitionAppendSource`, ordered `RANGE`
//     sort elimination, streaming `LIMIT`, heterogeneous PAX/Row/Index child
//     scans with shifted `col_id`s, and `COPY parent TO`
//   - (Extended in Tasks 5–7 with parent INSERT/COPY FROM/ON CONFLICT/DELETE/
//     LockRows/UPDATE cross-partition moves/ANALYZE/PlanCache)
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "columnar/columnar_manager.hpp"
#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

struct PartExecTestDb {
  std::filesystem::path dir;
  std::filesystem::path copy_dir;
  std::unique_ptr<Database> db;
  std::unique_ptr<Session> session;

  explicit PartExecTestDb(std::string_view suffix) {
    const auto ts = std::chrono::steady_clock::now().time_since_epoch().count();
    dir = std::filesystem::temp_directory_path() /
          ("rocksql_part_exec_" + std::string(suffix) + "_" +
           std::to_string(ts));
    copy_dir = dir / "copy_out";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(copy_dir, ec);
    DbConfig cfg;
    cfg.data_dir = (dir / "db").string();
    cfg.copy_allowed_dir = copy_dir.string();
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;
    auto open_res = Database::Open(cfg);
    EXPECT_TRUE(open_res.ok()) << open_res.status().message();
    db = std::move(open_res).value();
    session = db->CreateSession();
  }

  ~PartExecTestDb() {
    session.reset();
    db.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }

  QueryResult MustExec(std::string_view sql) {
    auto res = session->Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n  -> "
                          << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  Status ExecStatus(std::string_view sql) {
    auto res = session->Execute(sql);
    return res.ok() ? Status::Ok() : res.status();
  }

  std::string ExplainText(std::string_view sql) {
    QueryResult qr = MustExec(sql);
    std::string out;
    for (const auto& row : qr.rows) {
      if (!row.empty()) {
        out += row[0].ToPgText();
        out += "\n";
      }
    }
    return out;
  }
};

TEST(PartitionExecutionDmlTest, RangeListHashParentSelectAndStaticPruning) {
  PartExecTestDb t("static_select");

  // 1. RANGE parent with 3 disjoint partitions + DEFAULT.
  t.MustExec(
      "CREATE TABLE events ("
      "  ts INT NOT NULL,"
      "  id INT NOT NULL,"
      "  val TEXT,"
      "  PRIMARY KEY (ts, id)"
      ") PARTITION BY RANGE (ts)");
  t.MustExec(
      "CREATE TABLE events_p1 PARTITION OF events "
      "FOR VALUES FROM (0) TO (100)");
  t.MustExec(
      "CREATE TABLE events_p2 PARTITION OF events "
      "FOR VALUES FROM (100) TO (200)");
  t.MustExec(
      "CREATE TABLE events_p3 PARTITION OF events "
      "FOR VALUES FROM (200) TO (300)");
  t.MustExec("CREATE TABLE events_def PARTITION OF events DEFAULT");

  t.MustExec("INSERT INTO events_p1 VALUES (10, 1, 'a'), (50, 2, 'b')");
  t.MustExec("INSERT INTO events_p2 VALUES (110, 3, 'c'), (150, 4, 'd')");
  t.MustExec("INSERT INTO events_p3 VALUES (210, 5, 'e'), (250, 6, 'f')");
  t.MustExec("INSERT INTO events_def VALUES (500, 7, 'g')");

  // Full parent scan returns all 7 rows.
  {
    auto qr = t.MustExec("SELECT COUNT(*) FROM events");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt8(), 7);
  }

  // Static pruning to 1 child (`ts = 150`) degenerates to a direct scan (no
  // `PartitionAppend`) and returns the exact row.
  {
    const std::string plan =
        t.ExplainText("EXPLAIN SELECT val FROM events WHERE ts = 150");
    EXPECT_EQ(plan.find("PartitionAppend"), std::string::npos) << plan;
    EXPECT_NE(plan.find("events_p2"), std::string::npos) << plan;

    auto qr = t.MustExec("SELECT val FROM events WHERE ts = 150");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetText(), "d");
  }

  // Contradiction (`ts > 200 AND ts < 100`) prunes to 0 children.
  {
    auto qr = t.MustExec("SELECT * FROM events WHERE ts > 200 AND ts < 100");
    EXPECT_TRUE(qr.rows.empty());
  }

  // Ordered `RANGE` concatenation eliminates `Sort` / `TopN` when `DEFAULT`
  // is pruned (`ts >= 0 AND ts < 300 ORDER BY ts ASC LIMIT 3`).
  {
    const std::string plan = t.ExplainText(
        "EXPLAIN SELECT ts, val FROM events "
        "WHERE ts >= 0 AND ts < 300 ORDER BY ts ASC LIMIT 3");
    EXPECT_NE(plan.find("PartitionAppend"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("Sort"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("TopN"), std::string::npos) << plan;

    auto qr = t.MustExec(
        "SELECT ts, val FROM events "
        "WHERE ts >= 0 AND ts < 300 ORDER BY ts ASC LIMIT 3");
    ASSERT_EQ(qr.rows.size(), 3u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 10);
    EXPECT_EQ(qr.rows[1][0].GetInt4(), 50);
    EXPECT_EQ(qr.rows[2][0].GetInt4(), 110);
  }

  // Reverse ordered `RANGE` concatenation (`ORDER BY ts DESC LIMIT 3`).
  {
    auto qr = t.MustExec(
        "SELECT ts, val FROM events "
        "WHERE ts >= 0 AND ts < 300 ORDER BY ts DESC LIMIT 3");
    ASSERT_EQ(qr.rows.size(), 3u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 250);
    EXPECT_EQ(qr.rows[1][0].GetInt4(), 210);
    EXPECT_EQ(qr.rows[2][0].GetInt4(), 150);
  }

  // 2. LIST parent with NULL bucket + DEFAULT.
  t.MustExec(
      "CREATE TABLE regions ("
      "  region TEXT,"
      "  id INT NOT NULL,"
      "  PRIMARY KEY (region, id)"
      ") PARTITION BY LIST (region)");
  // Note: PK columns are NOT NULL, so test LIST + NULL on a keyless table.
  t.MustExec(
      "CREATE TABLE reg_items (region TEXT, id INT) PARTITION BY LIST (region)");
  t.MustExec(
      "CREATE TABLE reg_us PARTITION OF reg_items FOR VALUES IN ('us', 'ca')");
  t.MustExec(
      "CREATE TABLE reg_eu PARTITION OF reg_items FOR VALUES IN ('eu', NULL)");
  t.MustExec("CREATE TABLE reg_def PARTITION OF reg_items DEFAULT");

  t.MustExec("INSERT INTO reg_us VALUES ('us', 1), ('ca', 2)");
  t.MustExec("INSERT INTO reg_eu VALUES ('eu', 3), (NULL, 4)");
  t.MustExec("INSERT INTO reg_def VALUES ('jp', 5)");

  {
    auto qr = t.MustExec(
        "SELECT id FROM reg_items WHERE region IS NULL ORDER BY id");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 4);
  }
  {
    auto qr = t.MustExec(
        "SELECT id FROM reg_items WHERE region = 'us' OR region = 'jp' "
        "ORDER BY id");
    ASSERT_EQ(qr.rows.size(), 2u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(qr.rows[1][0].GetInt4(), 5);
  }

  // 3. HASH parent with 3 remainders.
  t.MustExec(
      "CREATE TABLE sessions (sid INT PRIMARY KEY, tag TEXT) "
      "PARTITION BY HASH (sid)");
  t.MustExec(
      "CREATE TABLE sessions_0 PARTITION OF sessions "
      "FOR VALUES WITH (MODULUS 3, REMAINDER 0)");
  t.MustExec(
      "CREATE TABLE sessions_1 PARTITION OF sessions "
      "FOR VALUES WITH (MODULUS 3, REMAINDER 1)");
  t.MustExec(
      "CREATE TABLE sessions_2 PARTITION OF sessions "
      "FOR VALUES WITH (MODULUS 3, REMAINDER 2)");

  for (int i = 1; i <= 15; ++i) {
    // Route into whichever hash child accepts `i`.
    for (int r = 0; r < 3; ++r) {
      Status st = t.ExecStatus(
          "INSERT INTO sessions_" + std::to_string(r) + " VALUES (" +
          std::to_string(i) + ", 'u" + std::to_string(i) + "')");
      if (st.ok()) {
        break;
      }
    }
  }
  {
    auto qr = t.MustExec("SELECT COUNT(*) FROM sessions");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt8(), 15);
  }
  {
    auto qr = t.MustExec("SELECT tag FROM sessions WHERE sid = 7");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetText(), "u7");
  }
}

TEST(PartitionExecutionDmlTest, DynamicParamAndHashJoinRuntimeFilterPruning) {
  PartExecTestDb t("dynamic_prune");

  t.MustExec(
      "CREATE TABLE logs ("
      "  ts INT NOT NULL,"
      "  id INT NOT NULL,"
      "  msg TEXT,"
      "  PRIMARY KEY (ts, id)"
      ") PARTITION BY RANGE (ts)");
  t.MustExec(
      "CREATE TABLE logs_p1 PARTITION OF logs FOR VALUES FROM (0) TO (100)");
  t.MustExec(
      "CREATE TABLE logs_p2 PARTITION OF logs FOR VALUES FROM (100) TO (200)");
  t.MustExec(
      "CREATE TABLE logs_p3 PARTITION OF logs FOR VALUES FROM (200) TO (300)");

  for (int i = 0; i < 300; ++i) {
    const std::string tbl =
        (i < 100) ? "logs_p1" : ((i < 200) ? "logs_p2" : "logs_p3");
    t.MustExec("INSERT INTO " + tbl + " VALUES (" + std::to_string(i) + ", " +
               std::to_string(i) + ", 'm" + std::to_string(i) + "')");
  }
  t.MustExec("ANALYZE logs_p1");
  t.MustExec("ANALYZE logs_p2");
  t.MustExec("ANALYZE logs_p3");

  // 1. Generic cached plan dynamic `$1` pruning (`force_generic_plan`).
  t.MustExec("SET plan_cache_mode = 'force_generic_plan'");
  ASSERT_TRUE(
      t.session
          ->Parse("find_log", "SELECT ts, msg FROM logs WHERE ts = $1", {23u})
          .ok());
  ASSERT_TRUE(
      t.session
          ->Parse("explain_find_log",
                  "EXPLAIN ANALYZE SELECT ts, msg FROM logs WHERE ts = $1",
                  {23u})
          .ok());

  auto run_param = [&](const std::string& stmt,
                       const std::string& p1) -> PortalExecuteResult {
    EXPECT_TRUE(t.session->BindText("", stmt, {p1}).ok());
    auto res = t.session->ExecutePortal("", 0);
    EXPECT_TRUE(res.ok()) << res.status().message();
    return res.ok() ? std::move(res).value() : PortalExecuteResult{};
  };
  auto join_explain = [](const PortalExecuteResult& r) {
    std::string out;
    for (const auto& row : r.rows) {
      if (!row.empty()) {
        out += row[0].ToPgText();
        out += "\n";
      }
    }
    return out;
  };

  {
    const std::string ex = join_explain(run_param("explain_find_log", "150"));
    EXPECT_NE(ex.find("PartitionAppend"), std::string::npos) << ex;
    EXPECT_NE(ex.find("pruned_dynamic=2"), std::string::npos) << ex;
    EXPECT_NE(ex.find("(never executed)"), std::string::npos) << ex;
    EXPECT_NE(ex.find("loops=1"), std::string::npos) << ex;

    auto qr = run_param("find_log", "150");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 150);
    EXPECT_EQ(qr.rows[0][1].GetText(), "m150");
  }

  // Different parameter value dynamically prunes to a different partition!
  {
    auto qr = run_param("find_log", "250");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 250);
    EXPECT_EQ(qr.rows[0][1].GetText(), "m250");
  }

  // Parameter outside all bounds dynamically prunes ALL 3 partitions!
  {
    const std::string ex = join_explain(run_param("explain_find_log", "999"));
    EXPECT_NE(ex.find("pruned_dynamic=3"), std::string::npos) << ex;

    auto qr = run_param("find_log", "999");
    EXPECT_TRUE(qr.rows.empty());
  }

  ASSERT_TRUE(t.session->CloseStatement("find_log").ok());
  ASSERT_TRUE(t.session->CloseStatement("explain_find_log").ok());
  t.MustExec("SET plan_cache_mode = 'auto'");

  // 2. HashJoin RuntimeFilter dynamic partition pruning!
  //    Disable MergeJoin so the planner selects HashJoin + RuntimeFilter even
  //    though `PartitionAppend(ordered=true)` can also feed a zero-sort MergeJoin.
  t.MustExec("CREATE TABLE dim_keys (ts INT PRIMARY KEY, flag INT)");
  t.MustExec("INSERT INTO dim_keys VALUES (120, 1), (140, 1), (180, 1)");
  t.MustExec("ANALYZE dim_keys");
  t.MustExec("SET enable_mergejoin = off");

  {
    const std::string ex = t.ExplainText(
        "EXPLAIN ANALYZE SELECT l.ts, l.msg "
        "FROM logs l JOIN dim_keys d ON l.ts = d.ts ORDER BY l.ts");
    EXPECT_NE(ex.find("PartitionAppend"), std::string::npos) << ex;
    EXPECT_NE(ex.find("pruned_dynamic=2"), std::string::npos) << ex;
    EXPECT_NE(ex.find("(never executed)"), std::string::npos) << ex;

    auto qr = t.MustExec(
        "SELECT l.ts, l.msg FROM logs l JOIN dim_keys d ON l.ts = d.ts "
        "ORDER BY l.ts");
    ASSERT_EQ(qr.rows.size(), 3u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 120);
    EXPECT_EQ(qr.rows[1][0].GetInt4(), 140);
    EXPECT_EQ(qr.rows[2][0].GetInt4(), 180);
  }

  // Empty HashJoin build side (`WHERE d.flag = 999`, non-join column so EC
  // cannot statically prune `logs`): AQE empty-build-skip skips the entire
  // PartitionAppend stage so all 3 child partitions remain `(never executed)`!
  {
    const std::string ex = t.ExplainText(
        "EXPLAIN ANALYZE SELECT l.ts "
        "FROM logs l JOIN dim_keys d ON l.ts = d.ts WHERE d.flag = 999");
    EXPECT_NE(ex.find("empty-build-skip"), std::string::npos) << ex;
    EXPECT_NE(ex.find("(never executed)"), std::string::npos) << ex;

    auto qr = t.MustExec(
        "SELECT l.ts FROM logs l JOIN dim_keys d ON l.ts = d.ts "
        "WHERE d.flag = 999");
    EXPECT_TRUE(qr.rows.empty());
  }
  t.MustExec("SET enable_mergejoin = on");
}

TEST(PartitionExecutionDmlTest,
     HeterogeneousAccessPathsShiftedColIdsParallelAndCopyTo) {
  PartExecTestDb t("hetero_parallel_copy");

  t.MustExec(
      "CREATE TABLE metrics ("
      "  ts INT NOT NULL,"
      "  id INT NOT NULL,"
      "  tag TEXT,"
      "  amount INT,"
      "  PRIMARY KEY (ts, id)"
      ") PARTITION BY RANGE (ts)");

  // p1: PAX columnar replica child!
  t.MustExec(
      "CREATE TABLE metrics_p1 PARTITION OF metrics "
      "FOR VALUES FROM (0) TO (100) "
      "WITH (columnar_mode = 'replica')");
  // p2: Row-store child with local secondary B-Tree index on `tag`.
  t.MustExec(
      "CREATE TABLE metrics_p2 PARTITION OF metrics "
      "FOR VALUES FROM (100) TO (200)");
  t.MustExec("CREATE INDEX idx_metrics_p2_tag ON metrics_p2 (tag)");

  // p3: Standalone table with shifted `col_id`s after DROP + ADD COLUMN, then
  // ATTACH PARTITION!
  t.MustExec(
      "CREATE TABLE metrics_p3 ("
      "  ts INT NOT NULL,"
      "  id INT NOT NULL,"
      "  obsolete TEXT,"
      "  tag TEXT,"
      "  amount INT,"
      "  PRIMARY KEY (ts, id)"
      ")");
  t.MustExec("ALTER TABLE metrics_p3 DROP COLUMN obsolete");
  t.MustExec(
      "INSERT INTO metrics_p3 VALUES (210, 1, 'gamma', 300), "
      "(250, 2, 'delta', 400)");
  t.MustExec(
      "ALTER TABLE metrics ATTACH PARTITION metrics_p3 "
      "FOR VALUES FROM (200) TO (300)");

  t.MustExec(
      "INSERT INTO metrics_p1 VALUES (10, 1, 'alpha', 100), "
      "(20, 2, 'beta', 200)");
  t.MustExec(
      "INSERT INTO metrics_p2 VALUES (110, 1, 'alpha', 150), "
      "(120, 2, 'epsilon', 250)");

  // Flush `metrics_p1`'s PAX replica so p1 is genuinely served from PAX!
  if (t.db->columnar_manager() != nullptr) {
    ASSERT_TRUE(t.db->columnar_manager()->FlushAll().ok());
  }

  // Verify identical results under serial (`max_parallel_workers = 1`) and
  // parallel (`max_parallel_workers = 4`) execution across PAX + Index +
  // shifted-`col_id` RowStore children!
  for (int workers : {0, 4}) {
    t.MustExec("SET max_parallel_workers_per_gather = " +
               std::to_string(workers));
    auto qr = t.MustExec(
        "SELECT ts, tag, amount FROM metrics ORDER BY ts ASC");
    ASSERT_EQ(qr.rows.size(), 6u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 10);
    EXPECT_EQ(qr.rows[0][1].GetText(), "alpha");
    EXPECT_EQ(qr.rows[0][2].GetInt4(), 100);
    EXPECT_EQ(qr.rows[4][0].GetInt4(), 210);
    EXPECT_EQ(qr.rows[4][1].GetText(), "gamma");
    EXPECT_EQ(qr.rows[4][2].GetInt4(), 300);
    EXPECT_EQ(qr.rows[5][0].GetInt4(), 250);
    EXPECT_EQ(qr.rows[5][1].GetText(), "delta");
    EXPECT_EQ(qr.rows[5][2].GetInt4(), 400);

    auto sum_qr = t.MustExec(
        "SELECT SUM(amount) FROM metrics WHERE tag = 'alpha'");
    ASSERT_EQ(sum_qr.rows.size(), 1u);
    EXPECT_EQ(sum_qr.rows[0][0].GetInt8(), 250);
  }

  // `COPY metrics TO '<file>'` exports all 6 rows across all 3 heterogeneous
  // partitions!
  {
    const std::filesystem::path out_file = t.copy_dir / "metrics_export.csv";
    auto qr = t.MustExec("COPY metrics TO '" + out_file.string() +
                         "' (FORMAT csv)");
    EXPECT_EQ(qr.rows_affected, 6u);
    std::ifstream ifs(out_file);
    ASSERT_TRUE(ifs.good());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string exported = oss.str();
    EXPECT_NE(exported.find("alpha"), std::string::npos);
    EXPECT_NE(exported.find("gamma"), std::string::npos);
    EXPECT_NE(exported.find("delta"), std::string::npos);
  }
}

}  // namespace
}  // namespace rocksql
