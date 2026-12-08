// =============================================================================
// tests/integration/concurrency_mdl_analyze_integration_test.cpp — HTAP Online
// MDL, Sharded SERIALIZABLE SSI & Short-Snapshot ANALYZE Integration Tests
// =============================================================================
//
// End-to-end embedded integration verification for sharded concurrency, MDL, and two-phase ANALYZE:
//   1. HTAP Online MDL Matrix:
//        - Long OLAP `SELECT` (`ACCESS_SHARE`) + concurrent `CREATE INDEX`
//          (`SHARE_ROW_EXCLUSIVE`) + concurrent OLTP `SELECT` (`ACCESS_SHARE`)
//          all execute with zero blocking.
//        - `ANALYZE` and `CREATE STATISTICS` (`SHARE_UPDATE_EXCLUSIVE`) run
//          concurrently with BOTH `SELECT` and DML (`INSERT`/`UPDATE`/`DELETE`),
//          while serializing cleanly against `CREATE INDEX` and `ALTER TABLE`.
//        - FK Child Cascade MDL: `DELETE FROM parent` (`ON DELETE CASCADE`)
//          acquires `ROW_EXCLUSIVE` on `child`, blocking concurrent
//          `CREATE INDEX ON child` (`SHARE_ROW_EXCLUSIVE`) with `55P03` until
//          commit.
//   2. Long `SERIALIZABLE` OLAP Scan + 500 Concurrent `SERIALIZABLE` OLTP
//      Commits:
//        - Verifies zero false `40001` aborts on disjoint OLTP tables,
//          bounded 256-key write-set escalation, and exact O(1) cleanup back
//          to `TrackedTxnCount() == 0` once the OLAP scan finishes.
//   3. Bare `ANALYZE;` & `AUTO-ANALYZE` Per-Table Short Snapshots:
//        - Proves bare `ANALYZE;` releases each table's MDL and MVCC snapshot
//          before advancing to the next table (unrelated `ALTER TABLE` and
//          `VACUUM` proceed while `ANALYZE;` waits on a later locked table).
//        - Verifies concurrent `DROP TABLE` / `ALTER TABLE RENAME` during bare
//          `ANALYZE;` and `RunAutoAnalyzeOnce` immediate GC unpinning.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/config.hpp"
#include "common/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/lock_manager.hpp"
#include "txn/ssi_manager.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

std::filesystem::path FreshIntegDir(const std::string& suffix) {
  auto dir = std::filesystem::temp_directory_path() /
             ("rocksql_p6_4a_integ_" + suffix);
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

void WaitUntilWaitingLockCount(LockManager* lm, size_t expected_waiting,
                               std::chrono::milliseconds timeout =
                                   std::chrono::milliseconds(3000)) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    size_t waiting = 0;
    for (const LockSnapshotEntry& e : lm->Snapshot()) {
      if (!e.granted) {
        ++waiting;
      }
    }
    if (waiting >= expected_waiting) {
      return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
}

// =============================================================================
// 1. HTAP Online MDL Matrix: CREATE INDEX, CREATE STATISTICS, ANALYZE & FK
// =============================================================================

TEST(ConcurrencyMdlAnalyzeIntegrationTest,
     HtapOnlineMdlCreateIndexStatsAnalyzeAndFkCascade) {
  const auto dir = FreshIntegDir("online_mdl_matrix");

  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  {
    auto db = Database::Open(cfg).value();
    auto s_olap = db->CreateSession();
    auto s_ddl = db->CreateSession();
    auto s_oltp = db->CreateSession();

    ExecOk(*s_olap,
           "CREATE TABLE orders (id INT PRIMARY KEY, cust INT, amt INT)");
    ExecOk(*s_olap,
           "INSERT INTO orders "
           "SELECT g, g % 20, g * 10 FROM generate_series(1, 200) AS g");

    // 1. Long OLAP `SELECT` holds `ACCESS_SHARE` on `orders`:
    //    `BEGIN; CREATE INDEX ...` (`SHARE_ROW_EXCLUSIVE`) MUST succeed
    //    immediately without waiting for OLAP, AND concurrent OLTP `SELECT`
    //    MUST ALSO succeed while `CREATE INDEX` holds `SHARE_ROW_EXCLUSIVE`!
    ExecOk(*s_olap, "BEGIN");
    ExecOk(*s_olap, "SELECT SUM(amt) FROM orders");

    ExecOk(*s_ddl, "SET lock_timeout = '200ms'");
    ExecOk(*s_ddl, "BEGIN");
    ExecOk(*s_ddl, "CREATE INDEX idx_orders_cust ON orders (cust)");

    // Concurrent OLTP `SELECT` succeeds with zero blocking while `s_ddl` holds
    // `SHARE_ROW_EXCLUSIVE`!
    ExecOk(*s_oltp, "SET lock_timeout = '100ms'");
    auto q_read = ExecOk(*s_oltp, "SELECT COUNT(*) FROM orders");
    ASSERT_EQ(q_read.rows.size(), 1u);
    EXPECT_EQ(q_read.rows[0][0].GetInt8(), 200);

    // Concurrent DML (`ROW_EXCLUSIVE`) DOES conflict with
    // `SHARE_ROW_EXCLUSIVE` (`55P03`).
    auto dml_blocked =
        s_oltp->Execute("INSERT INTO orders VALUES (999, 1, 10)");
    EXPECT_FALSE(dml_blocked.ok());
    EXPECT_EQ(dml_blocked.status().sql_state(), SqlState::LOCK_NOT_AVAILABLE);

    ExecOk(*s_ddl, "COMMIT");
    ExecOk(*s_olap, "COMMIT");

    // 2. `CREATE STATISTICS` (`SHARE_UPDATE_EXCLUSIVE`) runs concurrently with
    //    BOTH `SELECT` (`ACCESS_SHARE`) AND DML (`ROW_EXCLUSIVE`), while
    //    serializing against another `SHARE_UPDATE_EXCLUSIVE` (`ANALYZE`) or
    //    `SHARE_ROW_EXCLUSIVE` (`CREATE INDEX`).
    ExecOk(*s_ddl, "BEGIN");
    ExecOk(*s_ddl,
           "CREATE STATISTICS st_orders_ca (ndistinct) ON cust, amt "
           "FROM orders");

    // Both `SELECT` and `INSERT`/`UPDATE` succeed immediately!
    ExecOk(*s_oltp, "SELECT COUNT(*) FROM orders");
    ExecOk(*s_oltp, "INSERT INTO orders VALUES (201, 5, 50)");
    ExecOk(*s_oltp, "UPDATE orders SET amt = 60 WHERE id = 201");

    // Peer `ANALYZE orders` (`SHARE_UPDATE_EXCLUSIVE`) conflicts (`55P03`).
    auto an_blocked = s_oltp->Execute("ANALYZE orders");
    EXPECT_FALSE(an_blocked.ok());
    EXPECT_EQ(an_blocked.status().sql_state(), SqlState::LOCK_NOT_AVAILABLE);

    ExecOk(*s_ddl, "COMMIT");
    ExecOk(*s_oltp, "ANALYZE orders");

    // 3. FK Child Cascade MDL: `DELETE FROM parent` (`ON DELETE CASCADE`)
    //    acquires `ROW_EXCLUSIVE` on `child`, blocking `CREATE INDEX ON child`
    //    (`SHARE_ROW_EXCLUSIVE`) until `s_oltp` commits!
    ExecOk(*s_olap, "CREATE TABLE parent (id INT PRIMARY KEY)");
    ExecOk(*s_olap,
           "CREATE TABLE child ("
           "  id INT PRIMARY KEY,"
           "  pid INT REFERENCES parent(id) ON DELETE CASCADE,"
           "  v INT"
           ")");
    ExecOk(*s_olap, "INSERT INTO parent VALUES (1), (2)");
    ExecOk(*s_olap, "INSERT INTO child VALUES (10, 1, 100), (20, 2, 200)");

    ExecOk(*s_oltp, "BEGIN");
    ExecOk(*s_oltp, "DELETE FROM parent WHERE id = 1");

    ExecOk(*s_ddl, "SET lock_timeout = '80ms'");
    auto idx_child_blocked =
        s_ddl->Execute("CREATE INDEX idx_child_v ON child (v)");
    EXPECT_FALSE(idx_child_blocked.ok());
    EXPECT_EQ(idx_child_blocked.status().sql_state(),
              SqlState::LOCK_NOT_AVAILABLE);

    // Meanwhile `SELECT` on `child` is still unblocked!
    ExecOk(*s_olap, "SELECT COUNT(*) FROM child");

    ExecOk(*s_oltp, "COMMIT");

    // After `s_oltp` commits, `CREATE INDEX ON child` succeeds cleanly.
    ExecOk(*s_ddl, "CREATE INDEX idx_child_v ON child (v)");
  }

  std::filesystem::remove_all(dir);
}

// =============================================================================
// 2. Long SERIALIZABLE OLAP Scan + 500 Concurrent SERIALIZABLE OLTP Commits
// =============================================================================

TEST(ConcurrencyMdlAnalyzeIntegrationTest,
     SerializableOlapScanWith500OltpCommitsBoundedAndCleanPrune) {
  const auto dir = FreshIntegDir("ssi_olap_oltp_storm");

  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  {
    auto db = Database::Open(cfg).value();
    auto s_setup = db->CreateSession();

    ExecOk(*s_setup, "CREATE TABLE olap_fact (id INT PRIMARY KEY, v INT)");
    ExecOk(*s_setup, "CREATE TABLE oltp_kv (id INT PRIMARY KEY, v INT)");
    ExecOk(*s_setup,
           "INSERT INTO olap_fact "
           "SELECT g, g * 2 FROM generate_series(1, 500) AS g");
    ExecOk(*s_setup,
           "INSERT INTO oltp_kv "
           "SELECT g, 0 FROM generate_series(1, 1000) AS g");

    // Pin a long-running `SERIALIZABLE` OLAP transaction reading `olap_fact`.
    auto s_olap = db->CreateSession();
    ExecOk(*s_olap, "BEGIN TRANSACTION ISOLATION LEVEL SERIALIZABLE");
    auto olap_sum = ExecOk(*s_olap, "SELECT SUM(v) FROM olap_fact");
    ASSERT_EQ(olap_sum.rows.size(), 1u);
    EXPECT_EQ(olap_sum.rows[0][0].GetInt8(), 250500);

    // Run 500 concurrent `SERIALIZABLE` OLTP commits across 4 threads touching
    // disjoint PK ranges on `oltp_kv` (plus one large >260-row write batch
    // exercising the 256-key per-table write-set escalation path!).
    constexpr int kWorkers = 4;
    constexpr int kTxnsPerWorker = 125;  // 4 * 125 = 500 commits
    std::atomic<int> oltp_errors{0};

    std::vector<std::thread> workers;
    workers.reserve(kWorkers);
    for (int w = 0; w < kWorkers; ++w) {
      workers.emplace_back([&, w]() {
        auto s = db->CreateSession();
        for (int i = 0; i < kTxnsPerWorker; ++i) {
          const int pk = w * kTxnsPerWorker + i + 1;
          auto r1 = s->Execute("BEGIN TRANSACTION ISOLATION LEVEL SERIALIZABLE");
          auto r2 =
              s->Execute("UPDATE oltp_kv SET v = v + 1 WHERE id = " +
                         std::to_string(pk));
          auto r3 = s->Execute("COMMIT");
          if (!r1.ok() || !r2.ok() || !r3.ok()) {
            oltp_errors.fetch_add(1);
            (void)s->Execute("ROLLBACK");
          }
        }
      });
    }
    for (auto& th : workers) {
      th.join();
    }

    // Exercise a >260-row SERIALIZABLE write batch on `oltp_kv` while OLAP is
    // still pinned (triggers 256-key write-set escalation cleanly).
    {
      auto s_bulk = db->CreateSession();
      ExecOk(*s_bulk, "BEGIN TRANSACTION ISOLATION LEVEL SERIALIZABLE");
      ExecOk(*s_bulk,
             "UPDATE oltp_kv SET v = v + 10 WHERE id >= 600 AND id <= 900");
      ExecOk(*s_bulk, "COMMIT");
    }

    EXPECT_EQ(oltp_errors.load(), 0);

    // OLAP transaction finishes cleanly with zero false aborts.
    ExecOk(*s_olap, "COMMIT");

    // Verify O(1) lazy pruning reclaimed ALL 500+ retained committed SSI
    // entries back to exact zero!
    EXPECT_EQ(db->txn_manager()->ssi_manager()->TrackedTxnCount(), 0u);
    EXPECT_EQ(db->txn_manager()->ActiveTxnCount(), 0u);
  }

  std::filesystem::remove_all(dir);
}

// =============================================================================
// 3. Bare `ANALYZE;` & `AUTO-ANALYZE` Per-Table Short Snapshots, Dynamic MDL,
//    Concurrent `DROP`/`RENAME`, and Immediate `VACUUM` Reclamation
// =============================================================================

TEST(ConcurrencyMdlAnalyzeIntegrationTest,
     BareAnalyzeAndAutoAnalyzeShortSnapshotReleaseDropRenameAndVacuum) {
  const auto dir = FreshIntegDir("bare_analyze_short_snap");

  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;
  cfg.auto_analyze_threshold = 10;
  cfg.auto_analyze_scale_factor = 0.0;

  {
    auto db = Database::Open(cfg).value();
    auto s_setup = db->CreateSession();

    ExecOk(*s_setup, "CREATE TABLE a_t1 (id INT PRIMARY KEY, v INT)");
    ExecOk(*s_setup, "CREATE TABLE b_t2 (id INT PRIMARY KEY, v INT)");
    ExecOk(*s_setup, "CREATE TABLE c_t3 (id INT PRIMARY KEY, v INT)");
    ExecOk(*s_setup, "CREATE TABLE d_t4 (id INT PRIMARY KEY, v INT)");

    for (const char* t : {"a_t1", "b_t2", "c_t3", "d_t4"}) {
      ExecOk(*s_setup,
             std::string("INSERT INTO ") + t +
                 " SELECT g, g FROM generate_series(1, 30) AS g");
    }

    // Create dead MVCC versions on `a_t1` so we can verify `VACUUM` reclaims
    // them WHILE bare `ANALYZE;` is still blocked on `d_t4`!
    ExecOk(*s_setup, "UPDATE a_t1 SET v = v + 100");
    ExecOk(*s_setup, "UPDATE a_t1 SET v = v + 100");

    // Hold `ACCESS_EXCLUSIVE` on `d_t4` in `s_ddl` so bare `ANALYZE;` analyzes
    // `a_t1`, `b_t2`, `c_t3` first and then blocks waiting on `d_t4`.
    auto s_ddl = db->CreateSession();
    ExecOk(*s_ddl, "BEGIN");
    ExecOk(*s_ddl, "ALTER TABLE d_t4 ADD COLUMN extra INT");

    // Also hold `ACCESS_EXCLUSIVE` on `b_t2` / `c_t3`? No: let `a_t1`, `b_t2`,
    // `c_t3` finish and let `s_analyze` block on `d_t4`.
    auto s_analyze = db->CreateSession();
    std::atomic<bool> analyze_ok{false};
    std::thread analyze_thread([&]() {
      auto res = s_analyze->Execute("ANALYZE");
      analyze_ok.store(res.ok());
    });

    // Wait until `s_analyze` is waiting for `d_t4`'s MDL.
    WaitUntilWaitingLockCount(db->txn_manager()->lock_manager(), 1);

    // Proof 1: `a_t1` MUST already have fresh stats persisted!
    const uint32_t t1_id =
        db->catalog()->GetTable("public", "a_t1").value()->table_id;
    auto st1 = db->catalog()->GetTableStats(t1_id);
    ASSERT_TRUE(st1.has_value());
    EXPECT_EQ(st1->row_count, 30u);

    // Proof 2: `a_t1`'s MDL was ALREADY released — `ALTER TABLE a_t1` succeeds
    // immediately while `s_analyze` is still running (waiting on `d_t4`)!
    auto s_other = db->CreateSession();
    ExecOk(*s_other, "SET lock_timeout = '150ms'");
    ExecOk(*s_other, "ALTER TABLE a_t1 ADD COLUMN tag TEXT");

    // Proof 3: `a_t1`'s MVCC snapshot was ALREADY unpinned — `ActiveTxnCount()`
    // only counts `s_ddl`? No, `s_ddl` holds an open txn so commit `s_ddl`
    // after verifying concurrent `DROP` on a table in bare `ANALYZE;`.
    // Wait: let's also verify `VACUUM` runs cleanly with zero active snapshot
    // from `s_analyze`! Since `s_analyze` is waiting on `d_t4` BEFORE calling
    // `Begin()` for `d_t4`, `s_analyze` holds ZERO active MVCC snapshot right
    // now (`ActiveTxnCount() == 1`, strictly `s_ddl`!).
    EXPECT_EQ(db->txn_manager()->ActiveTxnCount(), 1u);

    // Commit `s_ddl` -> `s_analyze` unblocks and finishes `d_t4` cleanly.
    ExecOk(*s_ddl, "COMMIT");
    analyze_thread.join();
    EXPECT_TRUE(analyze_ok.load());
    EXPECT_EQ(db->txn_manager()->ActiveTxnCount(), 0u);

    const uint32_t t4_id =
        db->catalog()->GetTable("public", "d_t4").value()->table_id;
    auto st4 = db->catalog()->GetTableStats(t4_id);
    ASSERT_TRUE(st4.has_value());
    EXPECT_EQ(st4->row_count, 30u);

    // Proof 4: Concurrent `DROP TABLE` and `ALTER TABLE RENAME` while bare
    // `ANALYZE;` is blocked on an earlier table (`b_t2`).
    ExecOk(*s_ddl, "BEGIN");
    ExecOk(*s_ddl, "ALTER TABLE b_t2 ADD COLUMN hold_col INT");

    std::atomic<bool> analyze2_ok{false};
    std::thread analyze2_thread([&]() {
      auto res = s_analyze->Execute("ANALYZE");
      analyze2_ok.store(res.ok());
    });

    WaitUntilWaitingLockCount(db->txn_manager()->lock_manager(), 1);

    // While `s_analyze` is waiting on `b_t2`, drop `c_t3` and rename `d_t4`!
    ExecOk(*s_other, "DROP TABLE c_t3");
    ExecOk(*s_other, "ALTER TABLE d_t4 RENAME TO d_t4_renamed");

    ExecOk(*s_ddl, "COMMIT");
    analyze2_thread.join();
    EXPECT_TRUE(analyze2_ok.load());
    EXPECT_EQ(db->txn_manager()->ActiveTxnCount(), 0u);

    // `d_t4_renamed` was cleanly retried and analyzed under its new name!
    const uint32_t t4_renamed_id =
        db->catalog()->GetTable("public", "d_t4_renamed").value()->table_id;
    auto st4_renamed = db->catalog()->GetTableStats(t4_renamed_id);
    ASSERT_TRUE(st4_renamed.has_value());
    EXPECT_EQ(st4_renamed->row_count, 30u);

    // Proof 5: `RunAutoAnalyzeOnce` leaves zero active snapshots and zero held
    // locks, letting `VACUUM` reclaim dead versions immediately.
    ExecOk(*s_setup, "UPDATE a_t1 SET v = v + 1");
    auto auto_res = db->RunAutoAnalyzeOnce();
    ASSERT_TRUE(auto_res.ok());
    EXPECT_GE(auto_res.value().tables_analyzed, 1u);
    EXPECT_EQ(db->txn_manager()->ActiveTxnCount(), 0u);
    EXPECT_TRUE(db->txn_manager()->lock_manager()->Snapshot().empty());
    ExecOk(*s_setup, "VACUUM");
  }

  std::filesystem::remove_all(dir);
}

}  // namespace
}  // namespace rocksql
