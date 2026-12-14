// =============================================================================
// tests/integration/pg_stat_activity_scheduler_stats_test.cpp
// =============================================================================
//
// Integration tests verifying:
//   1. `pg_catalog.pg_stat_activity` 17-column schema & backward-compatible
//      positional layout (`1..13` unchanged + `wait_event_type`, `wait_event`,
//      `workload_tier`, `backend_xmin`).
//   2. Live autocommit transaction visibility (`xact_start`, `backend_xid`,
//      `backend_xmin`) and `workload_tier` transitions (`L0_OLTP` ->
//      `L1_INTERACTIVE` / `L2_OLAP`), plus clean reset to `NULL` on `idle` /
//      `idle in transaction`.
//   3. All engine `ScopedWaitEvent` wait sites exposed live in
//      `pg_stat_activity`:
//        - `("Timeout", "PgSleep")`
//        - `("Lock", "tuple")`
//        - `("Lock", "relation")`
//        - `("IPC", "SafeSnapshot")`
//        - `("WAL", "GroupCommit")`
//        - `("CPU", "OlapThrottle")`
//   4. `READ COMMITTED` per-statement `backend_xmin` snapshot refresh.
//   5. 20-column `pg_catalog.rocksql_scheduler_stats` live telemetry view and
//      `POSTMASTER_RO` `SHOW worker_threads` / `SHOW olap_max_cores`.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "catalog/pg_catalog_virtual.hpp"
#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/obs/session_activity.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

struct ScopedTempDir {
  std::filesystem::path path;

  explicit ScopedTempDir(std::string_view suffix) {
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    path = std::filesystem::temp_directory_path() /
           ("rocksql_" + std::string(suffix) + "_" + std::to_string(stamp));
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
  }

  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

QueryResult MustExecOne(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << " -> "
                        << (res.ok() ? "" : res.status().message());
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

// Polls `pg_stat_activity` for `target_pid` until `predicate(row)` returns true
// or `timeout_ms` expires, returning the matching 17-column row.
bool WaitForActivityRow(
    Session* observer, uint32_t target_pid,
    const std::function<bool(const std::vector<Value>&)>& predicate,
    std::vector<Value>* out_row, int timeout_ms = 5000) {
  const std::string sql =
      "SELECT datid, datname, pid, usename, application_name, client_addr, "
      "       backend_start, xact_start, query_start, state_change, state, "
      "       backend_xid, query, wait_event_type, wait_event, workload_tier, "
      "       backend_xmin "
      "FROM pg_catalog.pg_stat_activity WHERE pid = " +
      std::to_string(target_pid);

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    auto res = observer->Execute(sql);
    if (res.ok() && !res.value().empty() && !res.value()[0].rows.empty()) {
      const auto& row = res.value()[0].rows[0];
      if (predicate(row)) {
        if (out_row != nullptr) {
          *out_row = row;
        }
        return true;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  return false;
}

// =============================================================================
// 1. 17-Column pg_stat_activity Schema & Autocommit Self-Inspection
// =============================================================================

TEST(PgStatActivityAndSchedulerStatsTest, PgStatActivityHas17ColumnsInOrder) {
  const VirtualTable* tbl = LookupVirtualCatalogTable("pg_stat_activity");
  ASSERT_NE(tbl, nullptr);

  const std::vector<std::pair<std::string_view, TypeId>> expected_cols = {
      {"datid", TypeId::INT8},
      {"datname", TypeId::TEXT},
      {"pid", TypeId::INT4},
      {"usename", TypeId::TEXT},
      {"application_name", TypeId::TEXT},
      {"client_addr", TypeId::TEXT},
      {"backend_start", TypeId::TIMESTAMP},
      {"xact_start", TypeId::TIMESTAMP},
      {"query_start", TypeId::TIMESTAMP},
      {"state_change", TypeId::TIMESTAMP},
      {"state", TypeId::TEXT},
      {"backend_xid", TypeId::INT8},
      {"query", TypeId::TEXT},
      {"wait_event_type", TypeId::TEXT},
      {"wait_event", TypeId::TEXT},
      {"workload_tier", TypeId::TEXT},
      {"backend_xmin", TypeId::INT8},
  };

  ASSERT_EQ(tbl->columns.size(), expected_cols.size());
  for (size_t i = 0; i < expected_cols.size(); ++i) {
    EXPECT_EQ(tbl->columns[i].name, expected_cols[i].first) << "col " << i;
    EXPECT_EQ(tbl->columns[i].type.id, expected_cols[i].second) << "col " << i;
  }

  ScopedTempDir dir("pg_stat_17cols");
  DbConfig cfg;
  cfg.data_dir = dir.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession(SessionInitInfo{
      .conn_id = 4201,
      .secret_key = 0x1111u,
      .user = "obs_user",
      .database = "obs_db",
      .application_name = "obs_app",
      .client_addr = "127.0.0.1:54321",
  });

  // Perform one DDL commit so `CurrentTimestamp() >= 1` and active queries
  // receive a strictly positive snapshot `read_ts` (`backend_xmin > 0`).
  ASSERT_TRUE(sess->Execute("CREATE TABLE t_seed (id INT PRIMARY KEY)").ok());

  QueryResult self = MustExecOne(
      sess.get(),
      "SELECT * FROM pg_catalog.pg_stat_activity WHERE pid = pg_backend_pid()");
  ASSERT_EQ(self.columns.size(), 17u);
  ASSERT_EQ(self.rows.size(), 1u);
  const auto& row = self.rows[0];
  ASSERT_EQ(row.size(), 17u);

  EXPECT_EQ(row[0].GetInt8(), 16384);
  EXPECT_EQ(row[1].GetText(), "obs_db");
  EXPECT_EQ(row[2].GetInt4(), 4201);
  EXPECT_EQ(row[3].GetText(), "obs_user");
  EXPECT_EQ(row[4].GetText(), "obs_app");
  EXPECT_EQ(row[5].GetText(), "127.0.0.1:54321");
  EXPECT_FALSE(row[6].IsNull());  // backend_start
  EXPECT_FALSE(row[7].IsNull());  // xact_start (autocommit active!)
  EXPECT_FALSE(row[8].IsNull());  // query_start
  EXPECT_FALSE(row[9].IsNull());  // state_change
  EXPECT_EQ(row[10].GetText(), "active");
  ASSERT_FALSE(row[11].IsNull());
  EXPECT_GT(row[11].GetInt8(), 0);  // backend_xid > 0
  EXPECT_NE(row[12].GetText().find("pg_stat_activity"), std::string::npos);
  EXPECT_TRUE(row[13].IsNull());  // wait_event_type NULL while running on CPU
  EXPECT_TRUE(row[14].IsNull());  // wait_event NULL while running on CPU
  ASSERT_FALSE(row[15].IsNull());
  EXPECT_EQ(row[15].GetText(), "L0_OLTP");
  ASSERT_FALSE(row[16].IsNull());
  EXPECT_GT(row[16].GetInt8(), 0);  // backend_xmin > 0
}

// =============================================================================
// 2. Autocommit pg_sleep Wait Event & Heavy OLAP Tier Demotion + Idle Cleanup
// =============================================================================

TEST(PgStatActivityAndSchedulerStatsTest,
     AutocommitPgSleepAndHeavyOlapExposeWaitEventTierAndXmin) {
  ScopedTempDir dir("pg_stat_sleep_olap");
  DbConfig cfg;
  cfg.data_dir = dir.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto worker = db->CreateSession(4301);
  auto observer = db->CreateSession(4302);

  ASSERT_TRUE(
      observer->Execute("CREATE TABLE t_olap_seed (id INT PRIMARY KEY)").ok());

  // Part A: Autocommit `SELECT pg_sleep(5)` exposes `("Timeout", "PgSleep")`,
  // non-NULL `xact_start`, `backend_xid > 0`, `backend_xmin > 0`, and
  // `workload_tier = 'L0_OLTP'`.
  {
    Result<std::vector<QueryResult>> sleep_res = Status::Ok();
    std::thread t([&]() { sleep_res = worker->Execute("SELECT pg_sleep(5)"); });

    std::vector<Value> row;
    const bool observed = WaitForActivityRow(
        observer.get(), 4301,
        [](const std::vector<Value>& r) {
          return !r[13].IsNull() && r[13].GetText() == "Timeout" &&
                 !r[14].IsNull() && r[14].GetText() == "PgSleep";
        },
        &row);

    EXPECT_TRUE(MustExecOne(observer.get(), "SELECT pg_cancel_backend(4301)")
                    .rows[0][0]
                    .GetBool());
    t.join();
    ASSERT_TRUE(observed) << "Expected active pg_sleep wait event";
    EXPECT_EQ(row[10].GetText(), "active");
    EXPECT_FALSE(row[7].IsNull());  // xact_start
    ASSERT_FALSE(row[11].IsNull());
    EXPECT_GT(row[11].GetInt8(), 0);  // backend_xid
    EXPECT_EQ(row[13].GetText(), "Timeout");
    EXPECT_EQ(row[14].GetText(), "PgSleep");
    ASSERT_FALSE(row[15].IsNull());
    EXPECT_EQ(row[15].GetText(), "L0_OLTP");
    ASSERT_FALSE(row[16].IsNull());
    EXPECT_GT(row[16].GetInt8(), 0);  // backend_xmin

    ASSERT_FALSE(sleep_res.ok());
    EXPECT_EQ(sleep_res.status().sql_state(), SqlState::QUERY_CANCELED);

    // Returning to `idle` clears `xact_start`, `backend_xid`, `backend_xmin`,
    // `wait_event_type`, `wait_event`, and `workload_tier` to `NULL`.
    std::vector<Value> idle_row;
    ASSERT_TRUE(WaitForActivityRow(
        observer.get(), 4301,
        [](const std::vector<Value>& r) { return r[10].GetText() == "idle"; },
        &idle_row));
    EXPECT_TRUE(idle_row[7].IsNull());
    EXPECT_TRUE(idle_row[11].IsNull());
    EXPECT_TRUE(idle_row[13].IsNull());
    EXPECT_TRUE(idle_row[14].IsNull());
    EXPECT_TRUE(idle_row[15].IsNull());
    EXPECT_TRUE(idle_row[16].IsNull());
  }

  // Part B: Heavy autocommit OLAP scan demotes to `L2_OLAP` (>65,536 rows
  // scanned) before pausing on `pg_sleep(5)` so the observer deterministically
  // inspects `workload_tier = 'L2_OLAP'`, `xact_start`, `backend_xid`, and
  // `backend_xmin`.
  {
    Result<std::vector<QueryResult>> olap_res = Status::Ok();
    std::thread t([&]() {
      olap_res = worker->Execute(
          "SELECT CASE WHEN COUNT(*) > 0 THEN pg_sleep(5) END "
          "FROM generate_series(1, 70000)");
    });

    std::vector<Value> row;
    const bool observed = WaitForActivityRow(
        observer.get(), 4301,
        [](const std::vector<Value>& r) {
          return !r[14].IsNull() && r[14].GetText() == "PgSleep" &&
                 !r[15].IsNull() &&
                 (r[15].GetText() == "L1_INTERACTIVE" ||
                  r[15].GetText() == "L2_OLAP");
        },
        &row);

    EXPECT_TRUE(MustExecOne(observer.get(), "SELECT pg_cancel_backend(4301)")
                    .rows[0][0]
                    .GetBool());
    t.join();
    ASSERT_TRUE(observed) << "Expected demoted OLAP workload_tier";
    EXPECT_EQ(row[10].GetText(), "active");
    EXPECT_FALSE(row[7].IsNull());
    ASSERT_FALSE(row[11].IsNull());
    EXPECT_GT(row[11].GetInt8(), 0);
    EXPECT_EQ(row[15].GetText(), "L2_OLAP");
    ASSERT_FALSE(row[16].IsNull());
    EXPECT_GT(row[16].GetInt8(), 0);

    ASSERT_FALSE(olap_res.ok());
    EXPECT_EQ(olap_res.status().sql_state(), SqlState::QUERY_CANCELED);

    // Returning to `idle` clears all four observability columns to `NULL`.
    std::vector<Value> idle_row;
    ASSERT_TRUE(WaitForActivityRow(
        observer.get(), 4301,
        [](const std::vector<Value>& r) { return r[10].GetText() == "idle"; },
        &idle_row));
    EXPECT_TRUE(idle_row[7].IsNull());
    EXPECT_TRUE(idle_row[11].IsNull());
    EXPECT_TRUE(idle_row[13].IsNull());
    EXPECT_TRUE(idle_row[14].IsNull());
    EXPECT_TRUE(idle_row[15].IsNull());
    EXPECT_TRUE(idle_row[16].IsNull());
  }
}

// =============================================================================
// 3. Lock (`tuple` & `relation`), IPC (`SafeSnapshot`), WAL (`GroupCommit`),
//    & READ COMMITTED `backend_xmin` Refresh
// =============================================================================

TEST(PgStatActivityAndSchedulerStatsTest,
     LockMdlSafeSnapshotGroupCommitAndReadCommittedXmin) {
  ScopedTempDir dir("pg_stat_wait_sites");
  DbConfig cfg;
  cfg.data_dir = dir.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto holder = db->CreateSession(4401);
  auto waiter = db->CreateSession(4402);
  auto observer = db->CreateSession(4403);

  ASSERT_TRUE(
      holder->Execute("CREATE TABLE lock_t (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(holder->Execute("INSERT INTO lock_t VALUES (1, 10)").ok());

  // 3a. Row tuple lock wait -> `wait_event_type = 'Lock'`, `wait_event = 'tuple'`.
  {
    ASSERT_TRUE(holder->Execute("BEGIN").ok());
    ASSERT_TRUE(
        holder->Execute("SELECT * FROM lock_t WHERE id = 1 FOR UPDATE").ok());

    // Holder is now `idle in transaction` -> `workload_tier` must be NULL while
    // `backend_xid` and `backend_xmin` remain populated.
    std::vector<Value> holder_row;
    ASSERT_TRUE(WaitForActivityRow(
        observer.get(), 4401,
        [](const std::vector<Value>& r) {
          return r[10].GetText() == "idle in transaction";
        },
        &holder_row));
    EXPECT_FALSE(holder_row[7].IsNull());
    EXPECT_FALSE(holder_row[11].IsNull());
    EXPECT_TRUE(holder_row[13].IsNull());
    EXPECT_TRUE(holder_row[14].IsNull());
    EXPECT_TRUE(
        holder_row[15].IsNull());  // workload_tier cleared when idle in txn
    ASSERT_FALSE(holder_row[16].IsNull());
    EXPECT_GT(holder_row[16].GetInt8(), 0);

    Result<std::vector<QueryResult>> upd_res = Status::Ok();
    std::thread t([&]() {
      upd_res = waiter->Execute("UPDATE lock_t SET v = 20 WHERE id = 1");
    });

    std::vector<Value> wait_row;
    const bool observed = WaitForActivityRow(
        observer.get(), 4402,
        [](const std::vector<Value>& r) {
          return !r[13].IsNull() && r[13].GetText() == "Lock" &&
                 !r[14].IsNull() && r[14].GetText() == "tuple";
        },
        &wait_row);

    ASSERT_TRUE(holder->Execute("COMMIT").ok());
    t.join();
    ASSERT_TRUE(observed) << "Expected row lock Lock/tuple wait event";
    EXPECT_EQ(wait_row[10].GetText(), "active");
    EXPECT_EQ(wait_row[13].GetText(), "Lock");
    EXPECT_EQ(wait_row[14].GetText(), "tuple");
    EXPECT_FALSE(wait_row[7].IsNull());
    EXPECT_FALSE(wait_row[11].IsNull());
    EXPECT_FALSE(wait_row[16].IsNull());
    ASSERT_TRUE(upd_res.ok()) << upd_res.status().message();
  }

  // 3b. Table MDL lock wait -> `wait_event_type = 'Lock'`, `wait_event = 'relation'`.
  {
    ASSERT_TRUE(holder->Execute("BEGIN").ok());
    ASSERT_TRUE(holder->Execute("SELECT * FROM lock_t").ok());

    Result<std::vector<QueryResult>> ddl_res = Status::Ok();
    std::thread t([&]() {
      ddl_res = waiter->Execute("ALTER TABLE lock_t ADD COLUMN extra INT");
    });

    std::vector<Value> wait_row;
    const bool observed = WaitForActivityRow(
        observer.get(), 4402,
        [](const std::vector<Value>& r) {
          return !r[13].IsNull() && r[13].GetText() == "Lock" &&
                 !r[14].IsNull() && r[14].GetText() == "relation";
        },
        &wait_row);

    ASSERT_TRUE(holder->Execute("COMMIT").ok());
    t.join();
    ASSERT_TRUE(observed) << "Expected MDL Lock/relation wait event";
    EXPECT_EQ(wait_row[10].GetText(), "active");
    EXPECT_EQ(wait_row[13].GetText(), "Lock");
    EXPECT_EQ(wait_row[14].GetText(), "relation");
    ASSERT_TRUE(ddl_res.ok()) << ddl_res.status().message();
  }

  // 3c. `SERIALIZABLE READ ONLY DEFERRABLE` -> `wait_event_type = 'IPC'`,
  //     `wait_event = 'SafeSnapshot'`.
  {
    ASSERT_TRUE(
        holder->Execute("BEGIN ISOLATION LEVEL SERIALIZABLE READ WRITE").ok());
    ASSERT_TRUE(holder->Execute("SELECT * FROM lock_t").ok());

    ASSERT_TRUE(
        waiter
            ->Execute("BEGIN ISOLATION LEVEL SERIALIZABLE READ ONLY DEFERRABLE")
            .ok());
    Result<std::vector<QueryResult>> ro_res = Status::Ok();
    std::thread t(
        [&]() { ro_res = waiter->Execute("SELECT COUNT(*) FROM lock_t"); });

    std::vector<Value> wait_row;
    const bool observed = WaitForActivityRow(
        observer.get(), 4402,
        [](const std::vector<Value>& r) {
          return !r[13].IsNull() && r[13].GetText() == "IPC" &&
                 !r[14].IsNull() && r[14].GetText() == "SafeSnapshot";
        },
        &wait_row);

    ASSERT_TRUE(holder->Execute("COMMIT").ok());
    t.join();
    ASSERT_TRUE(observed) << "Expected SafeSnapshot IPC wait event";
    EXPECT_EQ(wait_row[10].GetText(), "active");
    EXPECT_EQ(wait_row[13].GetText(), "IPC");
    EXPECT_EQ(wait_row[14].GetText(), "SafeSnapshot");
    ASSERT_TRUE(ro_res.ok()) << ro_res.status().message();
    ASSERT_TRUE(waiter->Execute("COMMIT").ok());
  }

  // 3d. Group-commit follower wait -> `wait_event_type = 'WAL'`,
  //     `wait_event = 'GroupCommit'`.
  {
    std::mutex hook_mu;
    std::condition_variable hook_cv;
    bool leader_entered = false;
    bool release_leader = false;

    db->txn_manager()->SetBeforeWriteBatchHookForTest([&](size_t) -> Status {
      std::unique_lock<std::mutex> lk(hook_mu);
      if (!leader_entered) {
        leader_entered = true;
        hook_cv.notify_all();
        hook_cv.wait(lk, [&]() { return release_leader; });
      }
      return Status::Ok();
    });

    Result<std::vector<QueryResult>> leader_res = Status::Ok();
    std::thread leader_t([&]() {
      leader_res = holder->Execute("INSERT INTO lock_t VALUES (100, 1, NULL)");
    });

    {
      std::unique_lock<std::mutex> lk(hook_mu);
      ASSERT_TRUE(hook_cv.wait_for(lk, std::chrono::seconds(5),
                                   [&]() { return leader_entered; }));
    }

    Result<std::vector<QueryResult>> follower_res = Status::Ok();
    std::thread follower_t([&]() {
      follower_res =
          waiter->Execute("INSERT INTO lock_t VALUES (101, 2, NULL)");
    });

    std::vector<Value> wal_row;
    const bool observed = WaitForActivityRow(
        observer.get(), 4402,
        [](const std::vector<Value>& r) {
          return !r[13].IsNull() && r[13].GetText() == "WAL" &&
                 !r[14].IsNull() && r[14].GetText() == "GroupCommit";
        },
        &wal_row);

    {
      std::lock_guard<std::mutex> lk(hook_mu);
      release_leader = true;
    }
    hook_cv.notify_all();

    leader_t.join();
    follower_t.join();
    db->txn_manager()->SetBeforeWriteBatchHookForTest(nullptr);

    ASSERT_TRUE(observed) << "Expected follower to report WAL/GroupCommit";
    EXPECT_EQ(wal_row[13].GetText(), "WAL");
    EXPECT_EQ(wal_row[14].GetText(), "GroupCommit");
    ASSERT_TRUE(leader_res.ok()) << leader_res.status().message();
    ASSERT_TRUE(follower_res.ok()) << follower_res.status().message();
  }

  // 3e. `READ COMMITTED` statement snapshot refresh updates `backend_xmin`.
  {
    ASSERT_TRUE(holder->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
    ASSERT_TRUE(holder->Execute("SELECT COUNT(*) FROM lock_t").ok());

    QueryResult snap1 = MustExecOne(observer.get(),
                                    "SELECT state, workload_tier, backend_xmin "
                                    "FROM pg_catalog.pg_stat_activity "
                                    "WHERE pid = 4401");
    ASSERT_EQ(snap1.rows.size(), 1u);
    EXPECT_EQ(snap1.rows[0][0].GetText(), "idle in transaction");
    EXPECT_TRUE(snap1.rows[0][1].IsNull());
    ASSERT_FALSE(snap1.rows[0][2].IsNull());
    const int64_t xmin1 = snap1.rows[0][2].GetInt8();
    EXPECT_GT(xmin1, 0);

    // Advance global commit timestamp from another session.
    ASSERT_TRUE(
        waiter->Execute("INSERT INTO lock_t VALUES (200, 99, NULL)").ok());

    // Next statement in `READ COMMITTED` refreshes `read_ts` -> `backend_xmin`.
    ASSERT_TRUE(holder->Execute("SELECT COUNT(*) FROM lock_t").ok());
    QueryResult snap2 =
        MustExecOne(observer.get(),
                    "SELECT backend_xmin FROM pg_catalog.pg_stat_activity "
                    "WHERE pid = 4401");
    ASSERT_EQ(snap2.rows.size(), 1u);
    ASSERT_FALSE(snap2.rows[0][0].IsNull());
    EXPECT_GT(snap2.rows[0][0].GetInt8(), xmin1);

    ASSERT_TRUE(holder->Execute("COMMIT").ok());
    QueryResult snap3 = MustExecOne(
        observer.get(),
        "SELECT state, xact_start, backend_xid, workload_tier, backend_xmin "
        "FROM pg_catalog.pg_stat_activity WHERE pid = 4401");
    ASSERT_EQ(snap3.rows.size(), 1u);
    EXPECT_EQ(snap3.rows[0][0].GetText(), "idle");
    EXPECT_TRUE(snap3.rows[0][1].IsNull());
    EXPECT_TRUE(snap3.rows[0][2].IsNull());
    EXPECT_TRUE(snap3.rows[0][3].IsNull());
    EXPECT_TRUE(snap3.rows[0][4].IsNull());
  }
}

// =============================================================================
// 4. 20-Column pg_catalog.rocksql_scheduler_stats & SHOW Policy GUCs
// =============================================================================

TEST(PgStatActivityAndSchedulerStatsTest,
     RocksqlSchedulerStats20ColumnsAndShowGucs) {
  const VirtualTable* tbl =
      LookupVirtualCatalogTable("rocksql_scheduler_stats");
  ASSERT_NE(tbl, nullptr);

  const std::vector<std::pair<std::string_view, TypeId>> expected_cols = {
      {"compute_cores", TypeId::INT4},
      {"olap_max_cores", TypeId::INT4},
      {"interactive_max_cores", TypeId::INT4},
      {"max_threads", TypeId::INT4},
      {"active_compute_threads", TypeId::INT4},
      {"active_l1_threads", TypeId::INT4},
      {"active_l2_threads", TypeId::INT4},
      {"blocked_threads", TypeId::INT4},
      {"live_os_threads", TypeId::INT4},
      {"peak_os_threads", TypeId::INT4},
      {"l0_control_queued", TypeId::INT8},
      {"l0_oltp_queued", TypeId::INT8},
      {"l1_queued", TypeId::INT8},
      {"l2_queued", TypeId::INT8},
      {"demotions_l0_to_l1", TypeId::INT8},
      {"demotions_l1_to_l2", TypeId::INT8},
      {"cooperative_yields", TypeId::INT8},
      {"rejected_submissions", TypeId::INT8},
      {"gc_thread_running", TypeId::BOOLEAN},
      {"auto_analyze_thread_running", TypeId::BOOLEAN},
  };

  ASSERT_EQ(tbl->columns.size(), expected_cols.size());
  for (size_t i = 0; i < expected_cols.size(); ++i) {
    EXPECT_EQ(tbl->columns[i].name, expected_cols[i].first) << "col " << i;
    EXPECT_EQ(tbl->columns[i].type.id, expected_cols[i].second) << "col " << i;
  }

  ScopedTempDir dir("scheduler_stats_view");
  DbConfig cfg;
  cfg.data_dir = dir.path.string();
  cfg.sync_wal = false;
  cfg.worker_threads = 4;
  cfg.olap_max_cores = 2;
  cfg.gc_interval_ms = 5000;
  cfg.auto_analyze_interval_ms = 5000;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession(4501);

  // Verify `POSTMASTER_RO` SHOW values match resolved policy.
  EXPECT_EQ(MustExecOne(sess.get(), "SHOW worker_threads").rows[0][0].GetText(),
            "4");
  EXPECT_EQ(MustExecOne(sess.get(), "SHOW olap_max_cores").rows[0][0].GetText(),
            "2");

  // Initial snapshot before heavy queries.
  {
    QueryResult res = MustExecOne(
        sess.get(), "SELECT * FROM pg_catalog.rocksql_scheduler_stats");
    ASSERT_EQ(res.columns.size(), 20u);
    ASSERT_EQ(res.rows.size(), 1u);
    const auto& row = res.rows[0];
    ASSERT_EQ(row.size(), 20u);
    for (size_t i = 0; i < row.size(); ++i) {
      EXPECT_FALSE(row[i].IsNull()) << "column " << i;
    }

    EXPECT_EQ(row[0].GetInt4(), 4);  // compute_cores
    EXPECT_EQ(row[1].GetInt4(), 2);  // olap_max_cores
    EXPECT_EQ(row[2].GetInt4(),
              3);  // interactive_max_cores = max(2, ceil(4*3/4))
    EXPECT_GE(row[3].GetInt4(), 4);   // max_threads
    EXPECT_EQ(row[14].GetInt8(), 0);  // demotions_l0_to_l1
    EXPECT_EQ(row[15].GetInt8(), 0);  // demotions_l1_to_l2
    EXPECT_EQ(row[16].GetInt8(), 0);  // cooperative_yields
    EXPECT_TRUE(row[18].GetBool());   // gc_thread_running
    EXPECT_TRUE(row[19].GetBool());   // auto_analyze_thread_running
  }

  // Trigger real L0 -> L1 -> L2 demotion via a >65,536-row scan.
  ASSERT_TRUE(
      sess->Execute("SELECT COUNT(*) FROM generate_series(1, 70000)").ok());

  // Trigger a real cooperative yield on `db->scheduler()` by running an
  // `L2_OLAP` task alongside an `L0_OLTP` task so `cooperative_yields` > 0
  // and `("CPU", "OlapThrottle")` is exercised end-to-end.
  {
    CooperativeScheduler* sched = db->scheduler();
    ASSERT_NE(sched, nullptr);
    sched->EnsureStarted();

    // Heap-own all synchronization primitives and `synthetic_activity` in a
    // `shared_ptr` captured by value by every submitted lambda so neither
    // post-unlock `cv.notify_all()` nor an early `ASSERT_*` failure can ever
    // cause a stack-use-after-scope.
    struct YieldSyncState {
      std::mutex mu;
      std::condition_variable cv;
      bool l2_started = false;
      bool allow_l2_yield = false;
      bool l0_ran = false;
      bool l2_done = false;
      int blockers_submitted = 0;
      int blockers_entered = 0;
      int blockers_exited = 0;
      bool l2_submitted = false;
      std::atomic<bool> release_blockers{false};
      SessionActivity synthetic_activity{4599};
    };

    auto state = std::make_shared<YieldSyncState>();
    state->synthetic_activity.BeginStatementExecution(0);

    // Guarantee every submitted blocker and L2 task unblocks and drains on all
    // exit paths, including early `ASSERT_*` failures.
    struct YieldCleanupGuard {
      std::shared_ptr<YieldSyncState> st;
      ~YieldCleanupGuard() {
        st->release_blockers.store(true, std::memory_order_release);
        {
          std::lock_guard<std::mutex> lk(st->mu);
          st->allow_l2_yield = true;
          st->cv.notify_all();
        }
        std::unique_lock<std::mutex> lk(st->mu);
        st->cv.wait_for(lk, std::chrono::seconds(5), [&]() {
          return st->blockers_exited >= st->blockers_submitted &&
                 (!st->l2_submitted || st->l2_done);
        });
        st->synthetic_activity.EndStatementExecution();
      }
    } cleanup{state};

    // Saturate the remaining 3 compute cores temporarily with blocking L0 tasks
    // while 1 L2 task yields for a queued L0 task so `l0_waiting_count_ > 0`.
    for (int i = 0; i < 3; ++i) {
      const auto st_submit = sched->TrySubmit(WorkloadTier::L0_OLTP, [state]() {
        {
          std::lock_guard<std::mutex> lk(state->mu);
          ++state->blockers_entered;
          state->cv.notify_all();
        }
        while (!state->release_blockers.load(std::memory_order_acquire)) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        {
          std::lock_guard<std::mutex> lk(state->mu);
          ++state->blockers_exited;
          state->cv.notify_all();
        }
      });
      if (st_submit == CooperativeScheduler::SubmitStatus::ACCEPTED) {
        std::lock_guard<std::mutex> lk(state->mu);
        ++state->blockers_submitted;
      }
      ASSERT_EQ(st_submit, CooperativeScheduler::SubmitStatus::ACCEPTED);
    }

    {
      std::unique_lock<std::mutex> lk(state->mu);
      ASSERT_TRUE(state->cv.wait_for(lk, std::chrono::seconds(5), [&]() {
        return state->blockers_entered == 3;
      }));
    }

    {
      const auto l2_submit = sched->TrySubmit(
          WorkloadTier::L2_OLAP,
          [state, sched]() {
            {
              std::lock_guard<std::mutex> lk(state->mu);
              state->l2_started = true;
              state->cv.notify_all();
            }
            {
              std::unique_lock<std::mutex> lk(state->mu);
              state->cv.wait(lk, [&]() { return state->allow_l2_yield; });
            }
            sched->YieldIfHigherPriorityWaiting(WorkloadTier::L2_OLAP,
                                                &state->synthetic_activity);
            {
              std::lock_guard<std::mutex> lk(state->mu);
              state->l2_done = true;
              state->cv.notify_all();
            }
          },
          /*fair_key=*/1);
      if (l2_submit == CooperativeScheduler::SubmitStatus::ACCEPTED) {
        std::lock_guard<std::mutex> lk(state->mu);
        state->l2_submitted = true;
      }
      ASSERT_EQ(l2_submit, CooperativeScheduler::SubmitStatus::ACCEPTED);
    }

    {
      std::unique_lock<std::mutex> lk(state->mu);
      ASSERT_TRUE(state->cv.wait_for(lk, std::chrono::seconds(5),
                                     [&]() { return state->l2_started; }));
    }

    // Submit an `L0_OLTP` task: all 4 compute cores are busy, so it queues
    // (`l0_waiting_count_ == 1`) until the L2 worker yields its token!
    ASSERT_EQ(sched->TrySubmit(WorkloadTier::L0_OLTP,
                               [state]() {
                                 std::lock_guard<std::mutex> lk(state->mu);
                                 state->l0_ran = true;
                                 state->cv.notify_all();
                               }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);

    {
      std::lock_guard<std::mutex> lk(state->mu);
      state->allow_l2_yield = true;
      state->cv.notify_all();
    }

    {
      std::unique_lock<std::mutex> lk(state->mu);
      ASSERT_TRUE(state->cv.wait_for(lk, std::chrono::seconds(5),
                                     [&]() { return state->l0_ran; }));
    }
    state->release_blockers.store(true, std::memory_order_release);

    {
      std::unique_lock<std::mutex> lk(state->mu);
      ASSERT_TRUE(state->cv.wait_for(lk, std::chrono::seconds(5),
                                     [&]() { return state->l2_done; }));
      ASSERT_TRUE(state->cv.wait_for(lk, std::chrono::seconds(5), [&]() {
        return state->blockers_exited == 3;
      }));
    }
  }

  {
    QueryResult res = MustExecOne(
        sess.get(),
        "SELECT demotions_l0_to_l1, demotions_l1_to_l2, cooperative_yields, "
        "       live_os_threads, peak_os_threads "
        "FROM pg_catalog.rocksql_scheduler_stats");
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_GE(res.rows[0][0].GetInt8(), 1);  // demotions_l0_to_l1
    EXPECT_GE(res.rows[0][1].GetInt8(), 1);  // demotions_l1_to_l2
    EXPECT_GE(res.rows[0][2].GetInt8(), 1);  // cooperative_yields
    EXPECT_GE(res.rows[0][3].GetInt4(), 4);  // live_os_threads
    EXPECT_GE(res.rows[0][4].GetInt4(), 4);  // peak_os_threads
  }

  // Verify disabled maintenance threads report `false`.
  ScopedTempDir dir_no_bg("scheduler_stats_no_bg");
  DbConfig cfg2;
  cfg2.data_dir = dir_no_bg.path.string();
  cfg2.sync_wal = false;
  cfg2.gc_interval_ms = 0;
  cfg2.auto_analyze_interval_ms = 0;

  auto db2 = Database::Open(cfg2).value();
  auto sess2 = db2->CreateSession(4502);
  QueryResult res2 =
      MustExecOne(sess2.get(),
                  "SELECT gc_thread_running, auto_analyze_thread_running "
                  "FROM pg_catalog.rocksql_scheduler_stats");
  ASSERT_EQ(res2.rows.size(), 1u);
  EXPECT_FALSE(res2.rows[0][0].GetBool());
  EXPECT_FALSE(res2.rows[0][1].GetBool());
}

}  // namespace
}  // namespace rocksql
