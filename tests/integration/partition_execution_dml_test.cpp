// =============================================================================
// tests/integration/partition_execution_dml_test.cpp — Partition Exec & DML
// =============================================================================
//
// End-to-end integration tests for Partitioned Table Execution and DML:
//   - Static & dynamic (`$1` generic plan + HashJoin RuntimeFilter) pruning
//   - N-way streaming parallel `PhysicalPartitionAppendSource`, ordered `RANGE`
//     sort elimination, streaming `LIMIT`, heterogeneous PAX/Row/Index child
//     scans with shifted `col_id`s, and `COPY parent TO`
//   - (Extended in Tasks 5–7 with parent INSERT/COPY FROM/ON CONFLICT/DELETE/
//     LockRows/UPDATE cross-partition moves/ANALYZE/PlanCache)
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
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
    dir =
        std::filesystem::temp_directory_path() /
        ("rocksql_part_exec_" + std::string(suffix) + "_" + std::to_string(ts));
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
      "CREATE TABLE reg_items (region TEXT, id INT) PARTITION BY LIST "
      "(region)");
  t.MustExec(
      "CREATE TABLE reg_us PARTITION OF reg_items FOR VALUES IN ('us', 'ca')");
  t.MustExec(
      "CREATE TABLE reg_eu PARTITION OF reg_items FOR VALUES IN ('eu', NULL)");
  t.MustExec("CREATE TABLE reg_def PARTITION OF reg_items DEFAULT");

  t.MustExec("INSERT INTO reg_us VALUES ('us', 1), ('ca', 2)");
  t.MustExec("INSERT INTO reg_eu VALUES ('eu', 3), (NULL, 4)");
  t.MustExec("INSERT INTO reg_def VALUES ('jp', 5)");

  {
    auto qr =
        t.MustExec("SELECT id FROM reg_items WHERE region IS NULL ORDER BY id");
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
      Status st = t.ExecStatus("INSERT INTO sessions_" + std::to_string(r) +
                               " VALUES (" + std::to_string(i) + ", 'u" +
                               std::to_string(i) + "')");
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
    auto qr = t.MustExec("SELECT ts, tag, amount FROM metrics ORDER BY ts ASC");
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

    auto sum_qr =
        t.MustExec("SELECT SUM(amount) FROM metrics WHERE tag = 'alpha'");
    ASSERT_EQ(sum_qr.rows.size(), 1u);
    EXPECT_EQ(sum_qr.rows[0][0].GetInt8(), 250);
  }

  // `COPY metrics TO '<file>'` exports all 6 rows across all 3 heterogeneous
  // partitions!
  {
    const std::filesystem::path out_file = t.copy_dir / "metrics_export.csv";
    auto qr =
        t.MustExec("COPY metrics TO '" + out_file.string() + "' (FORMAT csv)");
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

TEST(PartitionExecutionDmlTest,
     ParentInsertCopyFromOnConflictCrossPartitionMoveDeleteAndLockRows) {
  PartExecTestDb t("insert_delete_lock");

  t.MustExec(
      "CREATE TABLE orders ("
      "  ts INT NOT NULL,"
      "  id INT GENERATED ALWAYS AS IDENTITY,"
      "  code TEXT NOT NULL,"
      "  note TEXT,"
      "  PRIMARY KEY (ts, id)"
      ") PARTITION BY RANGE (ts)");
  t.MustExec(
      "CREATE TABLE orders_p1 PARTITION OF orders FOR VALUES FROM (0) TO "
      "(100)");
  t.MustExec(
      "CREATE TABLE orders_p2 PARTITION OF orders FOR VALUES FROM (100) TO "
      "(200)");
  t.MustExec("CREATE UNIQUE INDEX uq_orders_ts_code ON orders (ts, code)");
  // Child-local plain B-Tree index on `orders_p1` to verify DML maintenance.
  t.MustExec("CREATE INDEX idx_orders_p1_note ON orders_p1 (note)");

  // 1. Multi-row mixed-partition `INSERT ... RETURNING` preserves exact SQL
  //    input row order and populates parent `IDENTITY` sequence!
  {
    auto qr = t.MustExec(
        "INSERT INTO orders (ts, code, note) VALUES "
        "(150, 'c1', 'n1'), (20, 'c2', 'n2'), (180, 'c3', 'n3'), (40, 'c4', "
        "'n4') "
        "RETURNING ts, id, code");
    ASSERT_EQ(qr.rows.size(), 4u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 150);
    EXPECT_EQ(qr.rows[0][2].GetText(), "c1");
    EXPECT_EQ(qr.rows[1][0].GetInt4(), 20);
    EXPECT_EQ(qr.rows[1][2].GetText(), "c2");
    EXPECT_EQ(qr.rows[2][0].GetInt4(), 180);
    EXPECT_EQ(qr.rows[2][2].GetText(), "c3");
    EXPECT_EQ(qr.rows[3][0].GetInt4(), 40);
    EXPECT_EQ(qr.rows[3][2].GetText(), "c4");
  }

  // Verify rows actually landed in their concrete child partitions!
  EXPECT_EQ(t.MustExec("SELECT COUNT(*) FROM orders_p1").rows[0][0].GetInt8(),
            2);
  EXPECT_EQ(t.MustExec("SELECT COUNT(*) FROM orders_p2").rows[0][0].GetInt8(),
            2);

  // Out-of-bounds parent `INSERT` -> `23514` (`CHECK_VIOLATION`).
  EXPECT_EQ(t.ExecStatus(
                 "INSERT INTO orders (ts, code, note) VALUES (500, 'oob', 'x')")
                .sql_state(),
            SqlState::CHECK_VIOLATION);

  // 2. `COPY orders FROM '<file>'` routes rows across both partitions!
  {
    const std::filesystem::path in_file = t.copy_dir / "orders_in.csv";
    {
      std::ofstream ofs(in_file);
      ofs << "30,c5,copy1\n130,c6,copy2\n60,c7,copy3\n";
    }
    auto qr = t.MustExec("COPY orders (ts, code, note) FROM '" +
                         in_file.string() + "' (FORMAT csv)");
    EXPECT_EQ(qr.rows_affected, 3u);
    EXPECT_EQ(t.MustExec("SELECT COUNT(*) FROM orders_p1").rows[0][0].GetInt8(),
              4);
    EXPECT_EQ(t.MustExec("SELECT COUNT(*) FROM orders_p2").rows[0][0].GetInt8(),
              3);
  }

  // 3. `ON CONFLICT DO NOTHING` + `ON CONFLICT (ts, code) DO UPDATE`:
  //    (a) Same-partition `DO UPDATE` on cascaded parent `UNIQUE INDEX`.
  {
    auto qr = t.MustExec(
        "INSERT INTO orders (ts, code, note) VALUES (20, 'c2', 'updated_same') "
        "ON CONFLICT (ts, code) DO UPDATE SET note = EXCLUDED.note "
        "RETURNING ts, code, note");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][2].GetText(), "updated_same");
  }

  //    (b) Cross-partition `DO UPDATE` row move (`ts` moves from 20 in `p1`
  //        to 125 in `p2`, updating `note` and removing old row from `p1`)!
  {
    auto qr = t.MustExec(
        "INSERT INTO orders (ts, code, note) VALUES (20, 'c2', 'moved_to_p2') "
        "ON CONFLICT (ts, code) DO UPDATE SET ts = 125, note = EXCLUDED.note "
        "RETURNING ts, code, note");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 125);
    EXPECT_EQ(qr.rows[0][1].GetText(), "c2");
    EXPECT_EQ(qr.rows[0][2].GetText(), "moved_to_p2");
    EXPECT_EQ(t.MustExec("SELECT COUNT(*) FROM orders_p1").rows[0][0].GetInt8(),
              3);
    EXPECT_EQ(t.MustExec("SELECT COUNT(*) FROM orders_p2").rows[0][0].GetInt8(),
              4);
    // Child-local index on `p1` must not return stale deleted row!
    EXPECT_EQ(
        t.MustExec("SELECT COUNT(*) FROM orders_p1 WHERE note = 'updated_same'")
            .rows[0][0]
            .GetInt8(),
        0);
  }

  //    (c) Cross-partition `DO UPDATE` colliding with an existing row in dest
  //        partition MUST raise `23505` (never re-triggering `DO UPDATE`)!
  EXPECT_EQ(
      t.ExecStatus(
           "INSERT INTO orders (ts, code, note) VALUES (40, 'c4', 'boom') "
           "ON CONFLICT (ts, code) DO UPDATE SET ts = 150, code = 'c1'")
          .sql_state(),
      SqlState::UNIQUE_VIOLATION);

  //    (d) `ON CONFLICT DO NOTHING` silently skips conflicting rows.
  {
    auto qr = t.MustExec(
        "INSERT INTO orders (ts, code, note) VALUES "
        "(150, 'c1', 'ignored'), (190, 'c8', 'fresh') "
        "ON CONFLICT (ts, code) DO NOTHING RETURNING code");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetText(), "c8");
  }

  // 4. `SELECT ... FROM orders ... FOR UPDATE SKIP LOCKED` across 2 sessions!
  {
    auto s2 = t.db->CreateSession();
    t.MustExec("BEGIN");
    auto locked_s1 =
        t.MustExec("SELECT ts, code FROM orders WHERE ts = 150 FOR UPDATE");
    ASSERT_EQ(locked_s1.rows.size(), 1u);
    EXPECT_EQ(locked_s1.rows[0][1].GetText(), "c1");

    // Session 2 with `NOWAIT` on same row -> `55P03` (`LOCK_NOT_AVAILABLE`)!
    auto nowait_res = s2->Execute(
        "SELECT ts, code FROM orders WHERE ts = 150 FOR UPDATE NOWAIT");
    ASSERT_FALSE(nowait_res.ok());
    EXPECT_EQ(nowait_res.status().sql_state(), SqlState::LOCK_NOT_AVAILABLE);

    // Session 2 with `SKIP LOCKED` skips `(150, 'c1')` and locks unlocked rows!
    auto skip_res = s2->Execute(
        "SELECT code FROM orders WHERE ts >= 100 ORDER BY ts ASC "
        "FOR UPDATE SKIP LOCKED");
    ASSERT_TRUE(skip_res.ok()) << skip_res.status().message();
    const auto& s2_rows = skip_res.value().back().rows;
    // `orders_p2` has 5 rows: `c2`(125), `c6`(130), `c1`(150, locked), `c3`(180), `c8`(190)
    ASSERT_EQ(s2_rows.size(), 4u);
    for (const auto& r : s2_rows) {
      EXPECT_NE(r[0].GetText(), "c1");
    }

    t.MustExec("COMMIT");
  }

  // 5. Partitioned `DELETE` (single-partition + multi-partition + `DELETE ...
  //    USING ... RETURNING`)!
  t.MustExec("CREATE TABLE kill_codes (code TEXT PRIMARY KEY)");
  t.MustExec("INSERT INTO kill_codes VALUES ('c5'), ('c6')");
  {
    auto qr = t.MustExec(
        "DELETE FROM orders USING kill_codes k "
        "WHERE orders.code = k.code RETURNING orders.ts, orders.code");
    ASSERT_EQ(qr.rows.size(), 2u);
  }
  {
    auto qr = t.MustExec("DELETE FROM orders WHERE ts < 100 RETURNING code");
    ASSERT_EQ(qr.rows.size(), 2u);  // `c4`(40) and `c7`(60)
  }
  EXPECT_EQ(t.MustExec("SELECT COUNT(*) FROM orders_p1").rows[0][0].GetInt8(),
            0);
  EXPECT_EQ(t.MustExec("SELECT COUNT(*) FROM orders").rows[0][0].GetInt8(), 4);
}

TEST(PartitionExecutionDmlTest,
     ParentUpdateCrossPartitionMigrationToastSwapHalloweenAndConcurrency) {
  PartExecTestDb t("part_update_migration");

  // 1. Outgoing FK target + partitioned parent with PK, secondary index,
  //    child-local partial index, and TOAST-eligible `payload` column.
  t.MustExec("CREATE TABLE tenants (tid INT PRIMARY KEY)");
  t.MustExec("INSERT INTO tenants VALUES (1), (2)");

  t.MustExec(
      "CREATE TABLE logs ("
      "ts INT NOT NULL, "
      "id INT NOT NULL, "
      "tid INT NOT NULL REFERENCES tenants(tid), "
      "tag TEXT NOT NULL, "
      "payload TEXT, "
      "PRIMARY KEY (ts, id)"
      ") PARTITION BY RANGE (ts)");
  t.MustExec(
      "CREATE TABLE logs_p1 PARTITION OF logs FOR VALUES FROM (0) TO (100)");
  t.MustExec(
      "CREATE TABLE logs_p2 PARTITION OF logs FOR VALUES FROM (100) TO (200)");
  t.MustExec(
      "CREATE TABLE logs_p3 PARTITION OF logs FOR VALUES FROM (200) TO (300)");
  t.MustExec("CREATE INDEX idx_logs_tag ON logs (tag)");
  // Child-local partial index on `logs_p1` (maintained seamlessly via parent
  // DML!).
  t.MustExec("CREATE INDEX idx_logs_p1_hot ON logs_p1 (id) WHERE tag = 'hot'");

  const std::string big_blob(6000, 'Z');
  t.MustExec(
      "INSERT INTO logs VALUES "
      "(10, 1, 1, 'hot', '" +
      big_blob +
      "'), "
      "(20, 2, 1, 'warm', 'small_2'), "
      "(110, 1, 2, 'cold', 'small_110')");

  // 2. Same-partition fast-path `UPDATE` (does not modify partition key `ts`).
  {
    auto qr = t.MustExec(
        "UPDATE logs SET tag = 'warm_updated' WHERE ts = 20 AND id = 2 "
        "RETURNING ts, id, tag");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 20);
    EXPECT_EQ(qr.rows[0][2].GetText(), "warm_updated");
  }

  // 3. Cross-partition `UPDATE` moving `(10, 1)` (with >4 KiB TOASTed payload)
  //    from `logs_p1` -> `logs_p2`, verifying child-local index cleanup, dest
  //    index insertion, and `RETURNING`.
  {
    auto qr = t.MustExec(
        "UPDATE logs SET ts = 150, tag = 'moved' WHERE ts = 10 AND id = 1 "
        "RETURNING ts, id, tag");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 150);
    EXPECT_EQ(qr.rows[0][1].GetInt4(), 1);
    EXPECT_EQ(qr.rows[0][2].GetText(), "moved");
  }
  EXPECT_EQ(t.MustExec("SELECT COUNT(*) FROM logs_p1").rows[0][0].GetInt8(), 1);
  EXPECT_EQ(t.MustExec("SELECT COUNT(*) FROM logs_p2").rows[0][0].GetInt8(), 2);
  EXPECT_EQ(t.MustExec("SELECT COUNT(*) FROM logs_p1 WHERE tag = 'hot'")
                .rows[0][0]
                .GetInt8(),
            0);

  // 4. CRITICAL TOAST INVARIANT: drop source partition `logs_p1` AFTER moving
  //    its TOASTed row to `logs_p2`, then verify the moved row in `logs_p2`
  //    still decodes the full 6,000-byte payload intact (proving fresh dest
  //    `cf_blob` allocation and zero cross-partition TOAST pointer sharing)!
  t.MustExec("DROP TABLE logs_p1");
  {
    auto qr = t.MustExec("SELECT payload FROM logs WHERE ts = 150 AND id = 1");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetText(), big_blob);
  }

  // Re-attach a fresh `logs_p1` for swap, Halloween, FROM, and concurrency tests.
  t.MustExec(
      "CREATE TABLE logs_p1 PARTITION OF logs FOR VALUES FROM (0) TO (100)");
  t.MustExec("INSERT INTO logs VALUES (50, 10, 1, 'swap_a', 'pa')");
  t.MustExec("INSERT INTO logs VALUES (150, 10, 2, 'swap_b', 'pb')");

  // 5. Simultaneous cross-partition swap (`p1 <-> p2`) in ONE statement!
  //    `(50, 10)` <-> `(150, 10)` swap keys across partitions without false
  //    `23505` because Phase-1 deletes vacate both keys before Phase-2 inserts!
  {
    auto qr = t.MustExec(
        "UPDATE logs SET ts = CASE WHEN ts = 50 THEN 150 ELSE 50 END "
        "WHERE id = 10 RETURNING ts, tag");
    ASSERT_EQ(qr.rows.size(), 2u);
  }
  EXPECT_EQ(t.MustExec("SELECT tag FROM logs_p1 WHERE ts = 50 AND id = 10")
                .rows[0][0]
                .GetText(),
            "swap_b");
  EXPECT_EQ(t.MustExec("SELECT tag FROM logs_p2 WHERE ts = 150 AND id = 10")
                .rows[0][0]
                .GetText(),
            "swap_a");

  // 6. Halloween protection: shifting rows forward (`p1 -> p2`, `p2 -> p3`) in
  //    one `UPDATE` must move each row ONCE, never re-scanning Phase-2 inserts!
  {
    auto qr = t.MustExec(
        "UPDATE logs SET ts = ts + 100 WHERE id = 10 RETURNING ts, tag");
    ASSERT_EQ(qr.rows.size(), 2u);
  }
  EXPECT_EQ(t.MustExec("SELECT COUNT(*) FROM logs_p1 WHERE id = 10")
                .rows[0][0]
                .GetInt8(),
            0);
  EXPECT_EQ(t.MustExec("SELECT tag FROM logs_p2 WHERE ts = 150 AND id = 10")
                .rows[0][0]
                .GetText(),
            "swap_b");
  EXPECT_EQ(t.MustExec("SELECT tag FROM logs_p3 WHERE ts = 250 AND id = 10")
                .rows[0][0]
                .GetText(),
            "swap_a");

  // 7. `UPDATE ... FROM ... RETURNING` with cross-partition move AND
  //    multi-match deduplication!
  t.MustExec("CREATE TABLE shifts (id INT, delta INT, label TEXT)");
  t.MustExec(
      "INSERT INTO shifts VALUES (10, -200, 'first_match'), "
      "(10, -100, 'dup_match')");
  {
    auto qr = t.MustExec(
        "UPDATE logs SET ts = logs.ts + s.delta, tag = s.label "
        "FROM shifts s WHERE logs.id = s.id AND logs.ts = 250 "
        "RETURNING logs.ts, logs.tag, s.label");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 50);
    EXPECT_EQ(qr.rows[0][1].GetText(), "first_match");
    EXPECT_EQ(qr.rows[0][2].GetText(), "first_match");
  }
  EXPECT_EQ(t.MustExec("SELECT tag FROM logs_p1 WHERE ts = 50 AND id = 10")
                .rows[0][0]
                .GetText(),
            "first_match");

  // 8. Outgoing FK enforcement on cross-partition `UPDATE` (`23503`) + missing
  //    destination partition (`23514`)!
  EXPECT_EQ(
      t.ExecStatus(
           "UPDATE logs SET ts = 260, tid = 999 WHERE ts = 50 AND id = 10")
          .sql_state(),
      SqlState::FOREIGN_KEY_VIOLATION);
  EXPECT_EQ(t.ExecStatus("UPDATE logs SET ts = 999 WHERE ts = 50 AND id = 10")
                .sql_state(),
            SqlState::CHECK_VIOLATION);
  // Original row remains intact after failed statements.
  EXPECT_EQ(t.MustExec("SELECT COUNT(*) FROM logs_p1 WHERE ts = 50 AND id = 10")
                .rows[0][0]
                .GetInt8(),
            1);

  // 9. Keyless partitioned table cross-partition `UPDATE` (fresh `_rowid`).
  t.MustExec(
      "CREATE TABLE keyless_part (ts INT NOT NULL, msg TEXT) "
      "PARTITION BY RANGE (ts)");
  t.MustExec(
      "CREATE TABLE keyless_p1 PARTITION OF keyless_part "
      "FOR VALUES FROM (0) TO (100)");
  t.MustExec(
      "CREATE TABLE keyless_p2 PARTITION OF keyless_part "
      "FOR VALUES FROM (100) TO (200)");
  t.MustExec("INSERT INTO keyless_part VALUES (10, 'a'), (20, 'b')");
  {
    auto qr =
        t.MustExec("UPDATE keyless_part SET ts = ts + 100 RETURNING ts, msg");
    ASSERT_EQ(qr.rows.size(), 2u);
  }
  EXPECT_EQ(t.MustExec("SELECT COUNT(*) FROM keyless_p1").rows[0][0].GetInt8(),
            0);
  EXPECT_EQ(t.MustExec("SELECT COUNT(*) FROM keyless_p2").rows[0][0].GetInt8(),
            2);

  // 10. Concurrent `REPEATABLE READ` `40001` conflict AND `READ COMMITTED` EPQ
  //     refresh on partitioned cross-partition `UPDATE`!
  {
    auto s1 = t.db->CreateSession();
    auto s2 = t.db->CreateSession();

    // (a) `REPEATABLE READ`: `s1` snapshots `(50, 10)`, `s2` updates `tag` and
    //     commits, `s1` attempts cross-partition `UPDATE` -> `40001`!
    ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL REPEATABLE READ").ok());
    ASSERT_TRUE(s1->Execute("SELECT COUNT(*) FROM logs").ok());
    ASSERT_TRUE(
        s2->Execute(
              "UPDATE logs SET tag = 'rr_other' WHERE ts = 50 AND id = 10")
            .ok());
    auto rr_res =
        s1->Execute("UPDATE logs SET ts = 260 WHERE ts = 50 AND id = 10");
    ASSERT_FALSE(rr_res.ok());
    EXPECT_EQ(rr_res.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    ASSERT_TRUE(s1->Execute("ROLLBACK").ok());

    // (b) `READ COMMITTED` EPQ: `s2` holds lock on `(50, 10)`, updates `tag`
    //     to `'rc_fresh'` and commits while `s1` (in `READ COMMITTED`) waits
    //     on the row lock -> `s1` refreshes `fresh_row` via EPQ and moves the
    //     FRESH `'rc_fresh'` tag across partitions to `logs_p3`!
    ASSERT_TRUE(s2->Execute("BEGIN").ok());
    ASSERT_TRUE(
        s2->Execute(
              "UPDATE logs SET tag = 'rc_fresh' WHERE ts = 50 AND id = 10")
            .ok());
    ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());

    std::atomic<bool> s1_done{false};
    Status s1_status = Status::Ok();
    std::thread worker([&]() {
      auto res =
          s1->Execute("UPDATE logs SET ts = 260 WHERE ts = 50 AND id = 10");
      if (res.ok()) {
        auto cm = s1->Execute("COMMIT");
        s1_status = cm.status();
      } else {
        s1_status = res.status();
      }
      s1_done.store(true, std::memory_order_release);
    });
    // Give `s1` a brief window to queue on `s2`'s exclusive row lock, then
    // commit `s2`.
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    ASSERT_TRUE(s2->Execute("COMMIT").ok());
    worker.join();
    ASSERT_TRUE(s1_status.ok()) << s1_status.message();

    auto moved_qr =
        t.MustExec("SELECT tag FROM logs_p3 WHERE ts = 260 AND id = 10");
    ASSERT_EQ(moved_qr.rows.size(), 1u);
    EXPECT_EQ(moved_qr.rows[0][0].GetText(), "rc_fresh");
  }
}

TEST(PartitionExecutionDmlTest,
     ParentAnalyzeBareAnalyzeShiftedColIdAndPlanCacheInvalidation) {
  PartExecTestDb t("part_analyze_plancache");

  t.MustExec(
      "CREATE TABLE sales ("
      "ts INT NOT NULL, "
      "id INT NOT NULL, "
      "region TEXT, "
      "amount INT, "
      "PRIMARY KEY (ts, id)"
      ") PARTITION BY RANGE (ts)");
  t.MustExec(
      "CREATE TABLE sales_p1 PARTITION OF sales FOR VALUES FROM (0) TO (100)");
  t.MustExec(
      "CREATE TABLE sales_p3 PARTITION OF sales FOR VALUES FROM (200) TO "
      "(300)");

  // Build a standalone table with shifted `col_id`s (by adding and dropping a
  // column before `ATTACH PARTITION`) to prove `AggregatePartitionParentStats`
  // merges child `ColumnStats` by ordinal rather than assuming identical
  // `col_id`s!
  t.MustExec(
      "CREATE TABLE sales_p2 ("
      "dropped_pad INT, "
      "ts INT NOT NULL, "
      "id INT NOT NULL, "
      "region TEXT, "
      "amount INT, "
      "PRIMARY KEY (ts, id))");
  t.MustExec("ALTER TABLE sales_p2 DROP COLUMN dropped_pad");
  t.MustExec(
      "INSERT INTO sales_p2 VALUES "
      "(110, 1, 'eu', 100), (120, 2, 'eu', 200), (130, 3, NULL, 300)");
  t.MustExec(
      "ALTER TABLE sales ATTACH PARTITION sales_p2 "
      "FOR VALUES FROM (100) TO (200)");

  t.MustExec(
      "INSERT INTO sales VALUES "
      "(10, 1, 'us', 10), (20, 2, 'us', 20), (30, 3, 'us', 30), "
      "(40, 4, NULL, 40)");

  // 1. Named `ANALYZE sales`: analyzes `sales_p1` (4 rows), `sales_p2` (3 rows,
  //    shifted col_ids), and `sales_p3` (0 rows, skipped cleanly without NULL
  //    poisoning!), then publishes aggregated parent `TableStats`.
  t.MustExec("ANALYZE sales");
  {
    auto tbl_res = t.db->catalog()->GetTable("public", "sales");
    ASSERT_TRUE(tbl_res.ok());
    const auto parent_stats =
        t.db->catalog()->GetTableStats(tbl_res.value()->table_id);
    ASSERT_NE(parent_stats, nullptr);
    EXPECT_EQ(parent_stats->row_count, 7u);

    const ColumnStats* ts_cs =
        parent_stats->FindColumnStats(tbl_res.value()->columns[0].col_id);
    ASSERT_NE(ts_cs, nullptr);
    EXPECT_EQ(ts_cs->ndv, 7u);  // Disjoint RANGE partition key: 4 + 3 = 7
    ASSERT_TRUE(ts_cs->min_val.has_value());
    ASSERT_TRUE(ts_cs->max_val.has_value());
    EXPECT_EQ(ts_cs->min_val->GetInt4(), 10);
    EXPECT_EQ(ts_cs->max_val->GetInt4(), 130);

    const ColumnStats* reg_cs =
        parent_stats->FindColumnStats(tbl_res.value()->columns[2].col_id);
    ASSERT_NE(reg_cs, nullptr);
    EXPECT_NEAR(reg_cs->null_frac, 2.0 / 7.0, 1e-6);

    const ColumnStats* amt_cs =
        parent_stats->FindColumnStats(tbl_res.value()->columns[3].col_id);
    ASSERT_NE(amt_cs, nullptr);
    ASSERT_TRUE(amt_cs->min_val.has_value());
    ASSERT_TRUE(amt_cs->max_val.has_value());
    EXPECT_EQ(amt_cs->min_val->GetInt4(), 10);
    EXPECT_EQ(amt_cs->max_val->GetInt4(), 300);

    // `pg_class.reltuples` reflects aggregated parent `TableStats::row_count`.
    auto pg_class_qr =
        t.MustExec("SELECT reltuples FROM pg_class WHERE relname = 'sales'");
    ASSERT_EQ(pg_class_qr.rows.size(), 1u);
    EXPECT_DOUBLE_EQ(pg_class_qr.rows[0][0].GetFloat8(), 7.0);
  }

  // 2. Insert into `sales_p3` and run bare `ANALYZE;`: verifies bare `ANALYZE;`
  //    analyzes concrete children first and then re-aggregates parent `sales`!
  t.MustExec("INSERT INTO sales VALUES (250, 1, 'apac', 999)");
  t.MustExec("ANALYZE");
  {
    auto tbl_res = t.db->catalog()->GetTable("public", "sales");
    ASSERT_TRUE(tbl_res.ok());
    const auto parent_stats =
        t.db->catalog()->GetTableStats(tbl_res.value()->table_id);
    ASSERT_NE(parent_stats, nullptr);
    EXPECT_EQ(parent_stats->row_count, 8u);
    const ColumnStats* ts_cs =
        parent_stats->FindColumnStats(tbl_res.value()->columns[0].col_id);
    ASSERT_NE(ts_cs, nullptr);
    EXPECT_EQ(ts_cs->max_val->GetInt4(), 250);
  }

  // 3. `PlanCache` invalidation across child-local DDL (`CREATE INDEX`,
  //    `TRUNCATE`, `DETACH`/`ATTACH`) and `ANALYZE`:
  //    Prepare a parameterized `$1` query and force generic caching via 6
  //    executions, then mutate child metadata/data and assert fresh results!
  {
    ASSERT_TRUE(
        t.session
            ->Parse("q_sales",
                    "SELECT COUNT(*) FROM sales WHERE ts >= $1 AND ts < $2",
                    {23u, 23u})
            .ok());
    auto run_prepared = [&](const char* lo, const char* hi) -> int64_t {
      auto b = t.session->BindText("p_sales", "q_sales", {lo, hi});
      EXPECT_TRUE(b.ok()) << b.message();
      auto ex = t.session->ExecutePortal("p_sales", 0);
      EXPECT_TRUE(ex.ok()) << ex.status().message();
      return ex.value().rows[0][0].GetInt8();
    };

    for (int i = 0; i < 6; ++i) {
      EXPECT_EQ(run_prepared("0", "300"), 8);
    }

    // Child-local `CREATE INDEX` + `ANALYZE` invalidates parent PlanCache.
    t.MustExec("CREATE INDEX idx_sales_p1_amt ON sales_p1 (amount)");
    t.MustExec("ANALYZE sales");
    EXPECT_EQ(run_prepared("0", "100"), 4);

    // Child `TRUNCATE` invalidates cached snapshot/storage_id cleanly.
    t.MustExec("TRUNCATE TABLE sales_p1");
    EXPECT_EQ(run_prepared("0", "300"), 4);
    EXPECT_EQ(run_prepared("0", "100"), 0);

    // `DETACH PARTITION` removes `sales_p3` from cached parent plan!
    t.MustExec("ALTER TABLE sales DETACH PARTITION sales_p3");
    EXPECT_EQ(run_prepared("0", "300"), 3);

    // `ATTACH PARTITION` restores `sales_p3` into cached parent plan!
    t.MustExec(
        "ALTER TABLE sales ATTACH PARTITION sales_p3 "
        "FOR VALUES FROM (200) TO (300)");
    EXPECT_EQ(run_prepared("0", "300"), 4);

    ASSERT_TRUE(t.session->CloseStatement("q_sales").ok());
  }

  // 4. `EXPLAIN ANALYZE` on partitioned DML acquires proper MDL and executes!
  {
    auto exp_upd = t.MustExec(
        "EXPLAIN ANALYZE UPDATE sales SET amount = amount + 1 "
        "WHERE ts = 250");
    ASSERT_FALSE(exp_upd.rows.empty());
    EXPECT_EQ(t.MustExec("SELECT amount FROM sales WHERE ts = 250")
                  .rows[0][0]
                  .GetInt4(),
              1000);

    auto exp_del =
        t.MustExec("EXPLAIN ANALYZE DELETE FROM sales WHERE ts = 250");
    ASSERT_FALSE(exp_del.rows.empty());
    EXPECT_EQ(t.MustExec("SELECT COUNT(*) FROM sales WHERE ts = 250")
                  .rows[0][0]
                  .GetInt8(),
              0);
  }
}

TEST(PartitionExecutionDmlTest,
     ConcurrentParallelScansCrossPartitionUpdatesAndSiblingDdl) {
  PartExecTestDb t("part_concurrent_stress");

  t.MustExec(
      "CREATE TABLE telemetry ("
      "ts INT NOT NULL, "
      "id INT NOT NULL, "
      "val INT NOT NULL, "
      "PRIMARY KEY (ts, id)"
      ") PARTITION BY RANGE (ts)");
  t.MustExec(
      "CREATE TABLE telemetry_p1 PARTITION OF telemetry "
      "FOR VALUES FROM (0) TO (100)");
  t.MustExec(
      "CREATE TABLE telemetry_p2 PARTITION OF telemetry "
      "FOR VALUES FROM (100) TO (200)");
  t.MustExec(
      "CREATE TABLE telemetry_p3 PARTITION OF telemetry "
      "FOR VALUES FROM (200) TO (300)");

  for (int i = 1; i <= 30; ++i) {
    const int ts = (i % 3) * 100 + i;
    t.MustExec("INSERT INTO telemetry VALUES (" + std::to_string(ts) + ", " +
               std::to_string(i) + ", " + std::to_string(i * 10) + ")");
  }

  std::atomic<bool> stop{false};
  std::atomic<int> unexpected_errors{0};

  auto is_benign_concurrency_state = [](SqlState st) {
    return st == SqlState::SERIALIZATION_FAILURE ||
           st == SqlState::DEADLOCK_DETECTED ||
           st == SqlState::LOCK_NOT_AVAILABLE;
  };

  // Worker 1 & 2: Concurrent parallel parent scans + ORDER BY + aggregation.
  auto reader_fn = [&](int worker_id) {
    auto s = t.db->CreateSession();
    (void)s->Execute("SET max_parallel_workers_per_gather = 4");
    for (int iter = 0; iter < 15 && !stop.load(std::memory_order_relaxed);
         ++iter) {
      const std::string sql =
          ((iter + worker_id) % 2 == 0)
              ? "SELECT COUNT(*), SUM(val) FROM telemetry"
              : "SELECT ts, id FROM telemetry WHERE ts >= 0 ORDER BY ts ASC "
                "LIMIT 10";
      auto res = s->Execute(sql);
      if (!res.ok() && !is_benign_concurrency_state(res.status().sql_state())) {
        unexpected_errors.fetch_add(1, std::memory_order_relaxed);
      }
    }
  };

  // Worker 3: Cross-partition `UPDATE`s toggling rows between `p1` and `p2`.
  auto writer_fn = [&]() {
    auto s = t.db->CreateSession();
    for (int iter = 0; iter < 12; ++iter) {
      const int id = (iter % 10) + 1;
      auto res = s->Execute(
          "UPDATE telemetry SET ts = CASE WHEN ts < 100 THEN ts + 100 "
          "ELSE ts - 100 END, val = val + 1 WHERE id = " +
          std::to_string(id) + " AND ts < 200");
      if (!res.ok() && !is_benign_concurrency_state(res.status().sql_state())) {
        unexpected_errors.fetch_add(1, std::memory_order_relaxed);
      }
    }
  };

  // Worker 4: Concurrent `ANALYZE` and sibling partition `CREATE`/`DROP` on a
  // disjoint `[300, 400)` range.
  auto ddl_analyze_fn = [&]() {
    auto s = t.db->CreateSession();
    for (int iter = 0; iter < 4; ++iter) {
      const std::string pname = "telemetry_tmp_" + std::to_string(iter);
      auto c_res = s->Execute("CREATE TABLE " + pname +
                              " PARTITION OF telemetry FOR VALUES FROM (300) "
                              "TO (400)");
      if (!c_res.ok() &&
          !is_benign_concurrency_state(c_res.status().sql_state())) {
        unexpected_errors.fetch_add(1, std::memory_order_relaxed);
      }
      auto a_res = s->Execute("ANALYZE telemetry");
      if (!a_res.ok() &&
          !is_benign_concurrency_state(a_res.status().sql_state())) {
        unexpected_errors.fetch_add(1, std::memory_order_relaxed);
      }
      auto d_res = s->Execute("DROP TABLE IF EXISTS " + pname);
      if (!d_res.ok() &&
          !is_benign_concurrency_state(d_res.status().sql_state())) {
        unexpected_errors.fetch_add(1, std::memory_order_relaxed);
      }
    }
  };

  std::thread t1(reader_fn, 0);
  std::thread t2(reader_fn, 1);
  std::thread t3(writer_fn);
  std::thread t4(ddl_analyze_fn);

  t3.join();
  t4.join();
  stop.store(true, std::memory_order_relaxed);
  t1.join();
  t2.join();

  EXPECT_EQ(unexpected_errors.load(), 0);
  // Total row count MUST remain strictly 30 across all concurrent cross-
  // partition moves, parallel scans, `ANALYZE`, and sibling partition DDL!
  EXPECT_EQ(t.MustExec("SELECT COUNT(*) FROM telemetry").rows[0][0].GetInt8(),
            30);
}

TEST(PartitionExecutionDmlTest,
     ReviewHardeningGeneratedKeyChildCheckVolatileSetMultiColGroupAndSidecar) {
  PartExecTestDb t("part_review_hardening");

  // 1. `GENERATED ALWAYS AS (...) STORED` partition key routing on parent
  //    `INSERT` and cross-partition `UPDATE`!
  t.MustExec(
      "CREATE TABLE gen_part ("
      "id INT NOT NULL, "
      "raw_val INT NOT NULL, "
      "bucket INT GENERATED ALWAYS AS (raw_val / 100) STORED NOT NULL, "
      "PRIMARY KEY (bucket, id)"
      ") PARTITION BY RANGE (bucket)");
  t.MustExec(
      "CREATE TABLE gen_p0 PARTITION OF gen_part FOR VALUES FROM (0) TO (1)");
  t.MustExec(
      "CREATE TABLE gen_p1 PARTITION OF gen_part FOR VALUES FROM (1) TO (2)");

  t.MustExec("INSERT INTO gen_part (id, raw_val) VALUES (1, 25), (2, 150)");
  EXPECT_EQ(t.MustExec("SELECT COUNT(*) FROM gen_p0").rows[0][0].GetInt8(), 1);
  EXPECT_EQ(t.MustExec("SELECT COUNT(*) FROM gen_p1").rows[0][0].GetInt8(), 1);

  t.MustExec("UPDATE gen_part SET raw_val = 175 WHERE id = 1");
  EXPECT_EQ(t.MustExec("SELECT COUNT(*) FROM gen_p0").rows[0][0].GetInt8(), 0);
  EXPECT_EQ(t.MustExec("SELECT COUNT(*) FROM gen_p1").rows[0][0].GetInt8(), 2);

  // 2. Child-local `CHECK` constraint enforced on parent `INSERT` / `UPDATE` /
  //    cross-partition `UPDATE`, while sibling partitions without that local
  //    check remain queryable via `SELECT` (no false contradiction pruning!).
  t.MustExec(
      "CREATE TABLE chk_part ("
      "ts INT NOT NULL, id INT NOT NULL, amount INT NOT NULL, "
      "PRIMARY KEY (ts, id)) PARTITION BY RANGE (ts)");
  t.MustExec(
      "CREATE TABLE chk_p1 PARTITION OF chk_part FOR VALUES FROM (0) TO (100)");
  t.MustExec(
      "CREATE TABLE chk_p2 PARTITION OF chk_part FOR VALUES FROM (100) TO "
      "(200)");
  t.MustExec("ALTER TABLE chk_p1 ADD CONSTRAINT chk_p1_pos CHECK (amount > 0)");

  EXPECT_EQ(t.ExecStatus("INSERT INTO chk_part VALUES (10, 1, -5)").sql_state(),
            SqlState::CHECK_VIOLATION);
  t.MustExec("INSERT INTO chk_part VALUES (10, 1, 50), (110, 2, -5)");
  // `SELECT` on parent with `amount < 0` MUST still find `(110, 2, -5)` in `p2`!
  EXPECT_EQ(t.MustExec("SELECT COUNT(*) FROM chk_part WHERE amount < 0")
                .rows[0][0]
                .GetInt8(),
            1);
  // Cross-partition `UPDATE` moving negative-amount row from `p2` into `p1`
  // MUST fail with `23514`!
  EXPECT_EQ(
      t.ExecStatus("UPDATE chk_part SET ts = 20 WHERE ts = 110 AND id = 2")
          .sql_state(),
      SqlState::CHECK_VIOLATION);
  // Same-partition `UPDATE` violating `chk_p1`'s local check MUST fail!
  EXPECT_EQ(
      t.ExecStatus("UPDATE chk_part SET amount = -1 WHERE ts = 10 AND id = 1")
          .sql_state(),
      SqlState::CHECK_VIOLATION);

  // 3. Volatile `SET` expression (`nextval()`) during partition-key-modifying
  //    `UPDATE` staying inside the same partition MUST advance sequence ONCE!
  t.MustExec("CREATE SEQUENCE vol_seq START 1");
  t.MustExec(
      "UPDATE chk_part SET ts = ts + 1, amount = nextval('vol_seq')::int "
      "WHERE ts = 10 AND id = 1");
  EXPECT_EQ(t.MustExec("SELECT amount FROM chk_part WHERE ts = 11 AND id = 1")
                .rows[0][0]
                .GetInt4(),
            1);
  EXPECT_EQ(t.MustExec("SELECT nextval('vol_seq')").rows[0][0].GetInt8(), 2);

  // 4. Multi-column `RANGE (a, b)` with shared boundary `a = 10` across
  //    adjacent partitions: `GROUP BY a, c` and `GROUP BY a` MUST NOT split
  //    groups across partitions!
  t.MustExec(
      "CREATE TABLE mc_part ("
      "a INT NOT NULL, b INT NOT NULL, c INT NOT NULL, "
      "PRIMARY KEY (a, b)) PARTITION BY RANGE (a, b)");
  t.MustExec(
      "CREATE TABLE mc_p1 PARTITION OF mc_part "
      "FOR VALUES FROM (0, 0) TO (10, 50)");
  t.MustExec(
      "CREATE TABLE mc_p2 PARTITION OF mc_part "
      "FOR VALUES FROM (10, 50) TO (20, 100)");
  t.MustExec(
      "INSERT INTO mc_part VALUES "
      "(10, 10, 1), (10, 20, 2), (10, 60, 1), (10, 70, 2)");
  {
    auto qr = t.MustExec(
        "SELECT a, c, COUNT(*) FROM mc_part GROUP BY a, c ORDER BY a, c");
    ASSERT_EQ(qr.rows.size(), 2u);
    EXPECT_EQ(qr.rows[0][1].GetInt4(), 1);
    EXPECT_EQ(qr.rows[0][2].GetInt8(), 2);
    EXPECT_EQ(qr.rows[1][1].GetInt4(), 2);
    EXPECT_EQ(qr.rows[1][2].GetInt8(), 2);
  }
  {
    auto qr = t.MustExec("SELECT a, COUNT(*) FROM mc_part GROUP BY a");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 10);
    EXPECT_EQ(qr.rows[0][1].GetInt8(), 4);
  }

  // 5. `EXPLAIN ANALYZE` on fused `Filter(SeqScan)` children under
  //    `PARTITION_APPEND` reports `loops=1` (NOT `(never executed)`).
  {
    auto qr =
        t.MustExec("EXPLAIN ANALYZE SELECT * FROM chk_part WHERE amount = 1");
    std::string plan_text;
    for (const auto& r : qr.rows) {
      plan_text += r[0].GetText();
      plan_text.push_back('\n');
    }
    EXPECT_NE(plan_text.find("loops=1"), std::string::npos) << plan_text;
    EXPECT_EQ(plan_text.find("(never executed)"), std::string::npos)
        << plan_text;
  }

  // 6. Sidecar trigram index scan on a child partition driven by parent
  //    `DELETE` / `SELECT ... FOR UPDATE` with residual filter (`decode_full
  //    == true`) — verifies `kPartitionTableIdColIdx` projection safety!
  t.MustExec(
      "CREATE TABLE docs_part ("
      "ts INT NOT NULL, id INT NOT NULL, body TEXT NOT NULL, flag INT NOT "
      "NULL, "
      "PRIMARY KEY (ts, id)) PARTITION BY RANGE (ts)");
  t.MustExec(
      "CREATE TABLE docs_p1 PARTITION OF docs_part FOR VALUES FROM (0) TO "
      "(100)");
  t.MustExec(
      "CREATE TABLE docs_p2 PARTITION OF docs_part FOR VALUES FROM (100) TO "
      "(200)");
  t.MustExec("CREATE INDEX idx_docs_p1_tri ON docs_p1 USING trigram (body)");
  t.MustExec(
      "INSERT INTO docs_part VALUES "
      "(10, 1, 'hello partitioned world', 1), "
      "(20, 2, 'hello partitioned world', 0), "
      "(110, 3, 'hello partitioned world', 1)");
  {
    auto qr = t.MustExec(
        "SELECT ts, id FROM docs_part "
        "WHERE body LIKE '%partitioned%' AND flag = 1 ORDER BY ts FOR UPDATE");
    ASSERT_EQ(qr.rows.size(), 2u);
    EXPECT_EQ(qr.rows[0][1].GetInt4(), 1);
    EXPECT_EQ(qr.rows[1][1].GetInt4(), 3);
  }
  {
    auto qr = t.MustExec(
        "DELETE FROM docs_part WHERE body LIKE '%partitioned%' AND flag = 1 "
        "RETURNING id");
    ASSERT_EQ(qr.rows.size(), 2u);
  }
  EXPECT_EQ(t.MustExec("SELECT COUNT(*) FROM docs_part").rows[0][0].GetInt8(),
            1);
}

}  // namespace
}  // namespace rocksql
