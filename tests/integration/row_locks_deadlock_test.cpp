// =============================================================================
// tests/integration/row_locks_deadlock_test.cpp — Phase 2.1 Embedded Tests
// =============================================================================
//
// Embedded end-to-end integration tests for Phase 2.1 Row-Level Locking,
// `SELECT ... FOR UPDATE / FOR SHARE`, EvalPlanQual (EPQ), Wait-For-Graph
// Deadlock Detection, Savepoint Lock Scoping, `lock_timeout`, and `pg_locks`:
//
//   1. Area 1 — Row locking modes (`FOR UPDATE`, `FOR NO KEY UPDATE`,
//      `FOR SHARE`, `FOR KEY SHARE`), `OF tbl`, `NOWAIT` (`55P03`), and
//      `SKIP LOCKED` (`ORDER BY id LIMIT 1` job queue, 1-row streaming past
//      the 1024-row chunk boundary, and partial-lock rollback on joins).
//   2. Area 2 — `READ COMMITTED` single-table EPQ (`bal = bal + 10` zero lost
//      update, predicate-disqualified row skip & lock release, deleted row
//      skip & lock release, secondary/unique index key refresh on `DELETE`
//      verified via `IndexScan`, `SELECT ... FOR UPDATE` column refresh, and
//      multi-table `JOIN ... FOR UPDATE` `40001` serialization).
//   3. Area 3 — `REPEATABLE READ` concurrent modification (`40001`) on waiting
//      `SELECT ... FOR UPDATE`, `UPDATE`, and `DELETE`.
//   4. Area 4 — Immediate Wait-For-Graph deadlock detection (`40P01`) across
//      AB-BA cycles (including failing-statement lock rollback while in `'E'`)
//      and dual `SHARE -> EXCLUSIVE` upgrade deadlocks.
//   5. Area 5 — Savepoint `ROLLBACK TO` releasing post-savepoint row locks and
//      downgrading `SHARE -> EXCLUSIVE` upgrades back to `SHARE`.
//   6. Area 6 — `lock_timeout` (`55P03`) on both row locks and `Catalog`
//      `schema_lock_` DDL waits, plus transactional GUC lifecycle (`SET`,
//      `SET LOCAL`, `SHOW`, `RESET`, `RESET ALL`, savepoints, `DbConfig`).
//   7. Area 7 — Live `pg_catalog.pg_locks` joined with `pg_catalog.pg_class`
//      and `pg_catalog.pg_stat_activity`, plus lock-free admin visibility
//      while DDL writers queue on `schema_lock_`.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <future>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "common/config.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

using namespace rocksql;

namespace {

struct ScopedTempDir {
  std::filesystem::path path;

  explicit ScopedTempDir(const std::string& name)
      : path(std::filesystem::temp_directory_path() / name) {
    std::filesystem::remove_all(path);
  }

  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

QueryResult MustExecOne(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  EXPECT_TRUE(res.ok()) << sql << " failed: " << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value()[0]);
}

std::string ShowOne(Session* sess, std::string_view param) {
  QueryResult qr = MustExecOne(sess, std::string("SHOW ") + std::string(param));
  EXPECT_EQ(qr.command_tag, "SHOW");
  EXPECT_EQ(qr.columns.size(), 1u);
  EXPECT_EQ(qr.rows.size(), 1u);
  if (qr.rows.empty() || qr.rows[0].empty()) {
    return {};
  }
  return qr.rows[0][0].GetText();
}

// Polls `pg_catalog.pg_stat_activity` (lock-free admin view) until `target_pid`
// enters `expected_state`, avoiding fragile fixed-duration sleeps under load.
bool WaitForSessionState(Session* observer, uint32_t target_pid,
                         std::string_view expected_state) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  const std::string sql =
      "SELECT state FROM pg_catalog.pg_stat_activity WHERE pid = " +
      std::to_string(target_pid);
  while (std::chrono::steady_clock::now() < deadline) {
    auto res = observer->Execute(sql);
    if (res.ok() && !res.value().empty() && !res.value()[0].rows.empty()) {
      if (res.value()[0].rows[0][0].GetText() == expected_state) {
        return true;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return false;
}

// Polls `pg_catalog.pg_locks` (lock-free admin view) until `target_pid` has at
// least one lock entry matching `(mode, granted)` so concurrent thread tests
// synchronize directly on `LockManager` state rather than guessing with sleep.
bool WaitForLockEntry(Session* observer, uint32_t target_pid,
                      std::string_view mode, bool granted) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  std::string sql = "SELECT COUNT(*) FROM pg_catalog.pg_locks WHERE pid = " +
                    std::to_string(target_pid) +
                    " AND granted = " + (granted ? "true" : "false");
  if (!mode.empty()) {
    sql += " AND mode = '" + std::string(mode) + "'";
  }
  while (std::chrono::steady_clock::now() < deadline) {
    auto res = observer->Execute(sql);
    if (res.ok() && !res.value().empty() && !res.value()[0].rows.empty()) {
      if (res.value()[0].rows[0][0].GetInt8() > 0) {
        return true;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return false;
}

int64_t CountLocksForPid(Session* observer, uint32_t target_pid,
                         std::optional<bool> granted = std::nullopt) {
  std::string sql = "SELECT COUNT(*) FROM pg_catalog.pg_locks WHERE pid = " +
                    std::to_string(target_pid);
  if (granted.has_value()) {
    sql += " AND granted = ";
    sql += (*granted ? "true" : "false");
  }
  QueryResult qr = MustExecOne(observer, sql);
  return qr.rows.empty() ? -1 : qr.rows[0][0].GetInt8();
}

// =============================================================================
// Area 1: FOR UPDATE/SHARE/NO KEY UPDATE/KEY SHARE, OF tbl, NOWAIT, SKIP LOCKED
// =============================================================================

TEST(RowLocksDeadlockTest, ModesNowaitOfTargetsAndSkipLockedStreaming) {
  ScopedTempDir tmp("rocksql_p21_area1_modes_skip_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();
  auto s3 = db->CreateSession();
  auto obs = db->CreateSession();

  ASSERT_TRUE(
      s1->Execute("CREATE TABLE t1 (id INT PRIMARY KEY, v INT NOT NULL)").ok());
  ASSERT_TRUE(
      s1->Execute("CREATE TABLE t2 (id INT PRIMARY KEY, v INT NOT NULL)").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO t1 VALUES (1, 10), (2, 20)").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO t2 VALUES (1, 100), (2, 200)").ok());

  // 1. Shared lock coexistence (`FOR SHARE` + `FOR KEY SHARE`) vs exclusive
  //    conflict (`FOR UPDATE` / `FOR NO KEY UPDATE`) with `NOWAIT` (`55P03`).
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  ASSERT_EQ(MustExecOne(s1.get(), "SELECT v FROM t1 WHERE id = 1 FOR SHARE")
                .rows[0][0]
                .GetInt4(),
            10);

  ASSERT_TRUE(s2->Execute("BEGIN").ok());
  ASSERT_EQ(MustExecOne(s2.get(), "SELECT v FROM t1 WHERE id = 1 FOR KEY SHARE")
                .rows[0][0]
                .GetInt4(),
            10);
  EXPECT_EQ(CountLocksForPid(obs.get(), s1->conn_id(), true), 1);
  EXPECT_EQ(CountLocksForPid(obs.get(), s2->conn_id(), true), 1);

  for (const char* excl_nowait : {
           "SELECT v FROM t1 WHERE id = 1 FOR UPDATE NOWAIT",
           "SELECT v FROM t1 WHERE id = 1 FOR NO KEY UPDATE NOWAIT",
       }) {
    auto res = s3->Execute(excl_nowait);
    EXPECT_FALSE(res.ok()) << excl_nowait;
    EXPECT_EQ(res.status().sql_state(), SqlState::LOCK_NOT_AVAILABLE)
        << excl_nowait;
  }

  ASSERT_TRUE(s2->Execute("COMMIT").ok());
  ASSERT_TRUE(s1->Execute("COMMIT").ok());

  // Reverse direction: `FOR NO KEY UPDATE` blocks `FOR SHARE` and
  // `FOR KEY SHARE` (`NOWAIT` returns `55P03`).
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  ASSERT_TRUE(
      s1->Execute("SELECT v FROM t1 WHERE id = 1 FOR NO KEY UPDATE").ok());
  for (const char* nowait_sql : {
           "SELECT v FROM t1 WHERE id = 1 FOR SHARE NOWAIT",
           "SELECT v FROM t1 WHERE id = 1 FOR KEY SHARE NOWAIT",
           "SELECT v FROM t1 WHERE id = 1 FOR UPDATE NOWAIT",
       }) {
    auto res = s2->Execute(nowait_sql);
    EXPECT_FALSE(res.ok()) << nowait_sql;
    EXPECT_EQ(res.status().sql_state(), SqlState::LOCK_NOT_AVAILABLE)
        << nowait_sql;
  }

  // Deterministic blocking wait: `FOR SHARE` blocks behind `FOR NO KEY UPDATE`
  // until the holder commits, and `FOR UPDATE` blocks behind `FOR SHARE`.
  ASSERT_TRUE(s1->Execute("COMMIT").ok());
  {
    ASSERT_TRUE(s1->Execute("BEGIN").ok());
    ASSERT_TRUE(
        s1->Execute("SELECT v FROM t1 WHERE id = 1 FOR NO KEY UPDATE").ok());

    Result<std::vector<QueryResult>> w_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    std::thread w([&]() {
      w_res = s2->Execute("SELECT v FROM t1 WHERE id = 1 FOR SHARE");
    });
    ASSERT_TRUE(WaitForLockEntry(obs.get(), s2->conn_id(), "ShareLock", false));
    ASSERT_TRUE(s1->Execute("COMMIT").ok());
    w.join();
    ASSERT_TRUE(w_res.ok()) << w_res.status().message();
    EXPECT_EQ(w_res.value()[0].rows[0][0].GetInt4(), 10);
  }
  {
    ASSERT_TRUE(s1->Execute("BEGIN").ok());
    ASSERT_TRUE(s1->Execute("SELECT v FROM t1 WHERE id = 1 FOR SHARE").ok());

    Result<std::vector<QueryResult>> w_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    std::thread w([&]() {
      w_res = s2->Execute("SELECT v FROM t1 WHERE id = 1 FOR UPDATE");
    });
    ASSERT_TRUE(
        WaitForLockEntry(obs.get(), s2->conn_id(), "ExclusiveLock", false));
    ASSERT_TRUE(s1->Execute("COMMIT").ok());
    w.join();
    ASSERT_TRUE(w_res.ok()) << w_res.status().message();
    EXPECT_EQ(w_res.value()[0].rows[0][0].GetInt4(), 10);
  }

  // 2. Multi-table `JOIN ... FOR UPDATE OF t1` locks only `t1`, leaving `t2`
  //    unlocked for a concurrent `FOR UPDATE NOWAIT` on `t2`.
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  QueryResult join_of_res = MustExecOne(
      s1.get(),
      "SELECT t1.v, t2.v FROM t1 JOIN t2 ON t1.id = t2.id "
      "WHERE t1.id = 1 FOR UPDATE OF t1");
  ASSERT_EQ(join_of_res.rows.size(), 1u);
  EXPECT_EQ(join_of_res.rows[0][0].GetInt4(), 10);
  EXPECT_EQ(join_of_res.rows[0][1].GetInt4(), 100);

  // `t2` row 1 is unlocked, while `t1` row 1 rejects `NOWAIT` with `55P03`.
  ASSERT_TRUE(
      s2->Execute("SELECT v FROM t2 WHERE id = 1 FOR UPDATE NOWAIT").ok());
  EXPECT_EQ(s2->Execute("SELECT v FROM t1 WHERE id = 1 FOR UPDATE NOWAIT")
                .status()
                .sql_state(),
            SqlState::LOCK_NOT_AVAILABLE);
  ASSERT_TRUE(s1->Execute("COMMIT").ok());

  // Mixed targets `FOR UPDATE OF t1 FOR SHARE OF t2`:
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  ASSERT_TRUE(s1->Execute(
                    "SELECT t1.id FROM t1 JOIN t2 ON t1.id = t2.id "
                    "WHERE t1.id = 2 FOR UPDATE OF t1 FOR SHARE OF t2")
                  .ok());
  EXPECT_EQ(s2->Execute("SELECT id FROM t1 WHERE id = 2 FOR SHARE NOWAIT")
                .status()
                .sql_state(),
            SqlState::LOCK_NOT_AVAILABLE);
  ASSERT_TRUE(
      s2->Execute("SELECT id FROM t2 WHERE id = 2 FOR SHARE NOWAIT").ok());
  EXPECT_EQ(s2->Execute("SELECT id FROM t2 WHERE id = 2 FOR UPDATE NOWAIT")
                .status()
                .sql_state(),
            SqlState::LOCK_NOT_AVAILABLE);
  ASSERT_TRUE(s1->Execute("COMMIT").ok());

  // 3. `ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED` job queue across 3
  //    concurrent sessions: locks strictly 3 distinct rows with zero overlap.
  ASSERT_TRUE(
      s1->Execute("CREATE TABLE jobs (id INT PRIMARY KEY, body TEXT NOT NULL)")
          .ok());
  ASSERT_TRUE(
      s1->Execute("INSERT INTO jobs VALUES (1, 'a'), (2, 'b'), (3, 'c')").ok());

  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  ASSERT_TRUE(s2->Execute("BEGIN").ok());
  ASSERT_TRUE(s3->Execute("BEGIN").ok());

  // Run the 3 `LIMIT 1 FOR UPDATE SKIP LOCKED` claims concurrently to ensure
  // `LockManager` + `PhysicalLockRows` serialize cleanly without duplicates.
  std::promise<void> go_promise;
  std::shared_future<void> go = go_promise.get_future().share();
  std::atomic<int> ready{0};
  int32_t claimed1 = -1;
  int32_t claimed2 = -1;
  int32_t claimed3 = -1;

  auto claim_worker = [&](Session* sess, int32_t* out_id) {
    ready.fetch_add(1, std::memory_order_release);
    go.wait();
    QueryResult qr = MustExecOne(
        sess, "SELECT id FROM jobs ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED");
    ASSERT_EQ(qr.rows.size(), 1u);
    *out_id = qr.rows[0][0].GetInt4();
  };

  std::thread j1(claim_worker, s1.get(), &claimed1);
  std::thread j2(claim_worker, s2.get(), &claimed2);
  std::thread j3(claim_worker, s3.get(), &claimed3);
  while (ready.load(std::memory_order_acquire) < 3) {
    std::this_thread::yield();
  }
  go_promise.set_value();
  j1.join();
  j2.join();
  j3.join();

  const std::set<int32_t> claimed_set{claimed1, claimed2, claimed3};
  EXPECT_EQ(claimed_set, (std::set<int32_t>{1, 2, 3}));
  EXPECT_EQ(CountLocksForPid(obs.get(), s1->conn_id(), true), 1);
  EXPECT_EQ(CountLocksForPid(obs.get(), s2->conn_id(), true), 1);
  EXPECT_EQ(CountLocksForPid(obs.get(), s3->conn_id(), true), 1);

  // A 4th session sees all 3 rows locked and skips cleanly (0 rows).
  EXPECT_TRUE(
      MustExecOne(
          obs.get(),
          "SELECT id FROM jobs ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED")
          .rows.empty());

  ASSERT_TRUE(s1->Execute("COMMIT").ok());
  ASSERT_TRUE(s2->Execute("COMMIT").ok());
  ASSERT_TRUE(s3->Execute("COMMIT").ok());

  // 4. 1-row streaming under `LIMIT` (> 1024 rows = > `kStandardVectorSize`):
  //    verifies `LIMIT 1 FOR UPDATE SKIP LOCKED` does NOT over-lock a
  //    1024-row execution chunk.
  ASSERT_TRUE(
      s1->Execute("CREATE TABLE big_jobs (id INT PRIMARY KEY, v INT NOT NULL)")
          .ok());
  {
    std::string batch = "INSERT INTO big_jobs VALUES ";
    for (int i = 1; i <= 1100; ++i) {
      if (i > 1) {
        batch += ", ";
      }
      batch += "(" + std::to_string(i) + ", " + std::to_string(i * 10) + ")";
    }
    ASSERT_TRUE(s1->Execute(batch).ok());
  }

  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  QueryResult bj1 = MustExecOne(
      s1.get(),
      "SELECT id FROM big_jobs ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED");
  ASSERT_EQ(bj1.rows.size(), 1u);
  EXPECT_EQ(bj1.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(CountLocksForPid(obs.get(), s1->conn_id(), true), 1);

  // `s2` must claim id=2 immediately (NOT id=1025!).
  QueryResult bj2 = MustExecOne(
      s2.get(),
      "SELECT id FROM big_jobs ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED");
  ASSERT_EQ(bj2.rows.size(), 1u);
  EXPECT_EQ(bj2.rows[0][0].GetInt4(), 2);
  ASSERT_TRUE(s1->Execute("COMMIT").ok());

  // 5. Multi-target & self-join `SKIP LOCKED` rollback invariant:
  //    - If `(t1=1, t2=1)` locks `t1=1` and then skips on locked `t2=1`, the
  //      partial lock on `t1=1` MUST be rolled back with zero phantom lock.
  //    - On a self-join where row 1 already locked `a=1, b=2`, when row 2
  //      re-entrantly sees `a=1` and skips on locked `b=3`, `a=1` and `b=2`
  //      MUST remain locked!
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  ASSERT_TRUE(s1->Execute("SELECT id FROM t2 WHERE id = 1 FOR UPDATE").ok());

  ASSERT_TRUE(s2->Execute("BEGIN").ok());
  QueryResult join_skip = MustExecOne(
      s2.get(),
      "SELECT t1.id, t2.id FROM t1 JOIN t2 ON t1.id = t2.id "
      "ORDER BY t1.id FOR UPDATE SKIP LOCKED");
  ASSERT_EQ(join_skip.rows.size(), 1u);
  EXPECT_EQ(join_skip.rows[0][0].GetInt4(), 2);
  EXPECT_EQ(join_skip.rows[0][1].GetInt4(), 2);

  // `t1` row 1 was NOT leaked as a phantom lock by `s2`.
  ASSERT_TRUE(
      s3->Execute("SELECT id FROM t1 WHERE id = 1 FOR UPDATE NOWAIT").ok());
  ASSERT_TRUE(s2->Execute("COMMIT").ok());
  ASSERT_TRUE(s1->Execute("COMMIT").ok());

  ASSERT_TRUE(
      s1->Execute("CREATE TABLE sj (id INT PRIMARY KEY, v INT NOT NULL)").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO sj VALUES (1, 1), (2, 2), (3, 3)").ok());
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  ASSERT_TRUE(s1->Execute("SELECT id FROM sj WHERE id = 3 FOR UPDATE").ok());

  ASSERT_TRUE(s2->Execute("BEGIN").ok());
  QueryResult sj_res = MustExecOne(
      s2.get(),
      "SELECT a.id, b.id FROM sj a JOIN sj b ON a.id < b.id "
      "ORDER BY a.id, b.id FOR UPDATE SKIP LOCKED");
  // `(1, 2)` is emitted; `(1, 3)` and `(2, 3)` skip on `b=3` while preserving
  // `s2`'s held locks on `id=1` and `id=2`.
  ASSERT_EQ(sj_res.rows.size(), 1u);
  EXPECT_EQ(sj_res.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(sj_res.rows[0][1].GetInt4(), 2);
  EXPECT_EQ(s3->Execute("SELECT id FROM sj WHERE id = 1 FOR UPDATE NOWAIT")
                .status()
                .sql_state(),
            SqlState::LOCK_NOT_AVAILABLE);
  EXPECT_EQ(s3->Execute("SELECT id FROM sj WHERE id = 2 FOR UPDATE NOWAIT")
                .status()
                .sql_state(),
            SqlState::LOCK_NOT_AVAILABLE);

  ASSERT_TRUE(s2->Execute("COMMIT").ok());
  ASSERT_TRUE(s1->Execute("COMMIT").ok());
}

// =============================================================================
// Area 2: READ COMMITTED Single-Table EPQ & Multi-Table Join 40001
// =============================================================================

TEST(RowLocksDeadlockTest, ReadCommittedSingleTableEpqAndJoinSerialization) {
  ScopedTempDir tmp("rocksql_p21_area2_epq_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();
  auto s3 = db->CreateSession();
  auto obs = db->CreateSession();

  ASSERT_TRUE(s1->Execute(
                    "CREATE TABLE acct ("
                    "  id INT PRIMARY KEY,"
                    "  bal INT NOT NULL,"
                    "  status TEXT NOT NULL"
                    ")")
                  .ok());
  ASSERT_TRUE(
      s1->Execute("INSERT INTO acct VALUES (1, 100, 'active'), (2, 50, 'hold')")
          .ok());

  // 1. Concurrent `UPDATE acct SET bal = bal + 10 WHERE id = 1` across two
  //    `READ COMMITTED` sessions: `100 -> 110 -> 120` with zero lost updates.
  ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
  ASSERT_TRUE(s1->Execute("UPDATE acct SET bal = bal + 10 WHERE id = 1").ok());

  ASSERT_TRUE(s2->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
  Result<std::vector<QueryResult>> s2_upd =
      Status::Error(SqlState::INTERNAL_ERROR, "not run");
  std::thread t2([&]() {
    s2_upd = s2->Execute("UPDATE acct SET bal = bal + 10 WHERE id = 1");
  });
  ASSERT_TRUE(
      WaitForLockEntry(obs.get(), s2->conn_id(), "ExclusiveLock", false));

  ASSERT_TRUE(s1->Execute("COMMIT").ok());
  t2.join();
  ASSERT_TRUE(s2_upd.ok()) << s2_upd.status().message();
  EXPECT_EQ(s2_upd.value()[0].command_tag, "UPDATE 1");
  ASSERT_TRUE(s2->Execute("COMMIT").ok());

  EXPECT_EQ(MustExecOne(obs.get(), "SELECT bal FROM acct WHERE id = 1")
                .rows[0][0]
                .GetInt4(),
            120);

  // 2. Concurrent `UPDATE` moving a row out of the waiting statement's `WHERE`
  //    predicate causes waiting `UPDATE`, `DELETE`, and `SELECT ... FOR UPDATE`
  //    to skip the row AND immediately release its newly acquired lock.
  for (const char* waiting_stmt : {
           "UPDATE acct SET bal = 999 WHERE id = 1 AND status = 'active'",
           "DELETE FROM acct WHERE id = 1 AND status = 'active'",
           "SELECT bal FROM acct WHERE id = 1 AND status = 'active' FOR UPDATE",
       }) {
    ASSERT_TRUE(
        s1->Execute("UPDATE acct SET bal = 100, status = 'active' WHERE id = 1")
            .ok());

    ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
    ASSERT_TRUE(
        s1->Execute("UPDATE acct SET status = 'inactive' WHERE id = 1").ok());

    ASSERT_TRUE(s2->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
    Result<std::vector<QueryResult>> w_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    std::thread w([&]() { w_res = s2->Execute(waiting_stmt); });
    ASSERT_TRUE(
        WaitForLockEntry(obs.get(), s2->conn_id(), "ExclusiveLock", false));

    ASSERT_TRUE(s1->Execute("COMMIT").ok());
    w.join();
    ASSERT_TRUE(w_res.ok()) << waiting_stmt << ": " << w_res.status().message();
    if (std::string_view(waiting_stmt).starts_with("UPDATE")) {
      EXPECT_EQ(w_res.value()[0].command_tag, "UPDATE 0") << waiting_stmt;
    } else if (std::string_view(waiting_stmt).starts_with("DELETE")) {
      EXPECT_EQ(w_res.value()[0].command_tag, "DELETE 0") << waiting_stmt;
    } else {
      EXPECT_TRUE(w_res.value()[0].rows.empty()) << waiting_stmt;
    }

    // Critical EPQ lock-release check BEFORE `s2` commits: `s2` must not retain
    // a lock on the skipped row!
    EXPECT_EQ(CountLocksForPid(obs.get(), s2->conn_id()), 0) << waiting_stmt;
    ASSERT_TRUE(
        s3->Execute("SELECT id FROM acct WHERE id = 1 FOR UPDATE NOWAIT").ok())
        << waiting_stmt;

    ASSERT_TRUE(s2->Execute("COMMIT").ok());
    EXPECT_EQ(MustExecOne(obs.get(), "SELECT bal, status FROM acct WHERE id = 1")
                  .rows[0][0]
                  .GetInt4(),
              100);
  }

  // 3. Concurrent `DELETE` of target row causes waiting `UPDATE`, `DELETE`, and
  //    `SELECT ... FOR UPDATE` to skip the deleted row and release its lock.
  for (int attempt = 0; attempt < 3; ++attempt) {
    const int32_t pk = 10 + attempt;
    ASSERT_TRUE(s1->Execute("INSERT INTO acct VALUES (" + std::to_string(pk) +
                            ", 50, 'active')")
                    .ok());

    const std::string wait_sql =
        (attempt == 0)
            ? ("UPDATE acct SET bal = 999 WHERE id = " + std::to_string(pk))
            : (attempt == 1)
                  ? ("DELETE FROM acct WHERE id = " + std::to_string(pk))
                  : ("SELECT bal FROM acct WHERE id = " + std::to_string(pk) +
                     " FOR UPDATE");

    ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
    ASSERT_TRUE(
        s1->Execute("DELETE FROM acct WHERE id = " + std::to_string(pk)).ok());

    ASSERT_TRUE(s2->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
    Result<std::vector<QueryResult>> w_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    std::thread w([&]() { w_res = s2->Execute(wait_sql); });
    ASSERT_TRUE(
        WaitForLockEntry(obs.get(), s2->conn_id(), "ExclusiveLock", false));

    ASSERT_TRUE(s1->Execute("COMMIT").ok());
    w.join();
    ASSERT_TRUE(w_res.ok()) << wait_sql << ": " << w_res.status().message();
    if (attempt == 0) {
      EXPECT_EQ(w_res.value()[0].command_tag, "UPDATE 0");
    } else if (attempt == 1) {
      EXPECT_EQ(w_res.value()[0].command_tag, "DELETE 0");
    } else {
      EXPECT_TRUE(w_res.value()[0].rows.empty());
    }
    EXPECT_EQ(CountLocksForPid(obs.get(), s2->conn_id()), 0);
    ASSERT_TRUE(s2->Execute("COMMIT").ok());
  }

  // 4. Waiting `SELECT ... FOR UPDATE` observes the refreshed committed column
  //    value (even when the PK `id` is omitted from the SELECT projection list).
  ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
  ASSERT_TRUE(s1->Execute("UPDATE acct SET bal = 777 WHERE id = 1").ok());

  ASSERT_TRUE(s2->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
  Result<std::vector<QueryResult>> sel_epq =
      Status::Error(SqlState::INTERNAL_ERROR, "not run");
  std::thread t_sel([&]() {
    sel_epq = s2->Execute(
        "SELECT bal, bal * 2, status FROM acct WHERE id = 1 FOR UPDATE");
  });
  ASSERT_TRUE(
      WaitForLockEntry(obs.get(), s2->conn_id(), "ExclusiveLock", false));

  ASSERT_TRUE(s1->Execute("COMMIT").ok());
  t_sel.join();
  ASSERT_TRUE(sel_epq.ok()) << sel_epq.status().message();
  ASSERT_EQ(sel_epq.value()[0].rows.size(), 1u);
  EXPECT_EQ(sel_epq.value()[0].rows[0][0].GetInt4(), 777);
  EXPECT_EQ(sel_epq.value()[0].rows[0][1].GetInt4(), 1554);
  EXPECT_EQ(sel_epq.value()[0].rows[0][2].GetText(), "inactive");
  ASSERT_TRUE(s2->Execute("COMMIT").ok());

  // 5. Concurrent `UPDATE` changing indexed columns followed by waiting `DELETE`:
  //    `DELETE` refreshes the row and tombstones the NEW index keys (verified on
  //    both a UNIQUE index and a non-unique secondary index via `IndexScan`!).
  ASSERT_TRUE(s1->Execute(
                    "CREATE TABLE idx_items ("
                    "  id INT PRIMARY KEY,"
                    "  code TEXT NOT NULL,"
                    "  grp INT NOT NULL,"
                    "  val INT NOT NULL"
                    ")")
                  .ok());
  ASSERT_TRUE(
      s1->Execute("CREATE UNIQUE INDEX idx_items_code ON idx_items (code)")
          .ok());
  ASSERT_TRUE(
      s1->Execute("CREATE INDEX idx_items_grp ON idx_items (grp)").ok());
  {
    std::string ins = "INSERT INTO idx_items VALUES ";
    for (int i = 1; i <= 50; ++i) {
      if (i > 1) {
        ins += ", ";
      }
      const std::string code = (i == 1) ? "old_code" : ("c_" + std::to_string(i));
      const int grp = (i == 1) ? 100 : (1000 + i);
      ins += "(" + std::to_string(i) + ", '" + code + "', " +
             std::to_string(grp) + ", " + std::to_string(i * 10) + ")";
    }
    ASSERT_TRUE(s1->Execute(ins).ok());
  }
  ASSERT_TRUE(s1->Execute("ANALYZE idx_items").ok());

  // Confirm optimizer chooses `IndexScan` on both indexes before running EPQ.
  {
    QueryResult exp_u = MustExecOne(
        obs.get(), "EXPLAIN SELECT id FROM idx_items WHERE code = 'new_code'");
    EXPECT_NE(exp_u.rows.back()[0].GetText().find("IndexScan"),
              std::string::npos);
    EXPECT_NE(exp_u.rows.back()[0].GetText().find("idx_items_code"),
              std::string::npos);

    QueryResult exp_g = MustExecOne(
        obs.get(), "EXPLAIN SELECT id FROM idx_items WHERE grp = 200");
    EXPECT_NE(exp_g.rows.back()[0].GetText().find("IndexScan"),
              std::string::npos);
    EXPECT_NE(exp_g.rows.back()[0].GetText().find("idx_items_grp"),
              std::string::npos);
  }

  ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
  ASSERT_TRUE(
      s1->Execute("UPDATE idx_items SET code = 'new_code', grp = 200 WHERE id = 1")
          .ok());

  ASSERT_TRUE(s2->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
  Result<std::vector<QueryResult>> del_epq =
      Status::Error(SqlState::INTERNAL_ERROR, "not run");
  std::thread t_del(
      [&]() { del_epq = s2->Execute("DELETE FROM idx_items WHERE id = 1"); });
  ASSERT_TRUE(
      WaitForLockEntry(obs.get(), s2->conn_id(), "ExclusiveLock", false));

  ASSERT_TRUE(s1->Execute("COMMIT").ok());
  t_del.join();
  ASSERT_TRUE(del_epq.ok()) << del_epq.status().message();
  EXPECT_EQ(del_epq.value()[0].command_tag, "DELETE 1");
  ASSERT_TRUE(s2->Execute("COMMIT").ok());

  // Both covering (`SELECT id`) and non-covering (`SELECT val`) `IndexScan`
  // queries on the NEW and OLD index keys must find 0 rows and zero dangling
  // index references.
  for (const char* probe_sql : {
           "SELECT id FROM idx_items WHERE code = 'new_code'",
           "SELECT val FROM idx_items WHERE code = 'new_code'",
           "SELECT id FROM idx_items WHERE code = 'old_code'",
           "SELECT val FROM idx_items WHERE code = 'old_code'",
           "SELECT id FROM idx_items WHERE grp = 200",
           "SELECT val FROM idx_items WHERE grp = 200",
           "SELECT id FROM idx_items WHERE grp = 100",
           "SELECT val FROM idx_items WHERE grp = 100",
       }) {
    QueryResult qr = MustExecOne(obs.get(), probe_sql);
    EXPECT_TRUE(qr.rows.empty()) << probe_sql;
  }

  // Unique constraint on `'new_code'` must also be free for reuse.
  ASSERT_TRUE(
      obs->Execute("INSERT INTO idx_items VALUES (99, 'new_code', 200, 990)")
          .ok());

  // 6. Multi-table `JOIN ... FOR UPDATE` (and `JOIN ... FOR UPDATE OF a`) under
  //    `READ COMMITTED` returns `40001` (`SERIALIZATION_FAILURE`) when a joined
  //    row is concurrently modified while waiting.
  ASSERT_TRUE(
      s1->Execute("CREATE TABLE j1 (id INT PRIMARY KEY, v INT NOT NULL)").ok());
  ASSERT_TRUE(
      s1->Execute("CREATE TABLE j2 (id INT PRIMARY KEY, v INT NOT NULL)").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO j1 VALUES (1, 10)").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO j2 VALUES (1, 20)").ok());

  for (const char* join_lock_sql : {
           "SELECT j1.v, j2.v FROM j1 JOIN j2 ON j1.id = j2.id "
           "WHERE j1.id = 1 FOR UPDATE",
           "SELECT j1.v, j2.v FROM j1 JOIN j2 ON j1.id = j2.id "
           "WHERE j1.id = 1 FOR UPDATE OF j1",
       }) {
    ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
    ASSERT_TRUE(s1->Execute("UPDATE j1 SET v = v + 1 WHERE id = 1").ok());

    ASSERT_TRUE(s2->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
    Result<std::vector<QueryResult>> j_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    std::thread tj([&]() { j_res = s2->Execute(join_lock_sql); });
    ASSERT_TRUE(
        WaitForLockEntry(obs.get(), s2->conn_id(), "ExclusiveLock", false));

    ASSERT_TRUE(s1->Execute("COMMIT").ok());
    tj.join();
    EXPECT_FALSE(j_res.ok()) << join_lock_sql;
    EXPECT_EQ(j_res.status().sql_state(), SqlState::SERIALIZATION_FAILURE)
        << join_lock_sql;
    EXPECT_EQ(s2->TransactionStatusChar(), 'E');
    ASSERT_TRUE(s2->Execute("ROLLBACK").ok());
  }
}

// =============================================================================
// Area 3: REPEATABLE READ Concurrent Update (40001)
// =============================================================================

TEST(RowLocksDeadlockTest, RepeatableReadConcurrentUpdateRaises40001) {
  ScopedTempDir tmp("rocksql_p21_area3_rr_40001_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();
  auto obs = db->CreateSession();

  ASSERT_TRUE(
      s1->Execute("CREATE TABLE rr (id INT PRIMARY KEY, v INT NOT NULL)").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO rr VALUES (1, 100)").ok());

  // Waiting `SELECT ... FOR UPDATE`, waiting `UPDATE`, and waiting `DELETE`
  // under default `REPEATABLE READ` all block while `s1` holds row 1, then
  // immediately abort with `40001` (`SERIALIZATION_FAILURE`) once `s1` commits
  // a modification.
  for (const char* waiter_sql : {
           "SELECT v FROM rr WHERE id = 1 FOR UPDATE",
           "UPDATE rr SET v = 999 WHERE id = 1",
           "DELETE FROM rr WHERE id = 1",
       }) {
    ASSERT_TRUE(s1->Execute("BEGIN").ok());
    ASSERT_TRUE(s2->Execute("BEGIN").ok());
    // Force `s2` to establish its `REPEATABLE READ` snapshot before `s1`
    // commits (note `s2`'s snapshot was already pinned on `BEGIN` in RockSQL).
    EXPECT_EQ(
        MustExecOne(s2.get(), "SELECT v FROM rr WHERE id = 1").rows[0][0].GetInt4(),
        100);

    ASSERT_TRUE(s1->Execute("UPDATE rr SET v = v + 1 WHERE id = 1").ok());

    Result<std::vector<QueryResult>> w_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    std::thread tw([&]() { w_res = s2->Execute(waiter_sql); });
    ASSERT_TRUE(
        WaitForLockEntry(obs.get(), s2->conn_id(), "ExclusiveLock", false));

    ASSERT_TRUE(s1->Execute("COMMIT").ok());
    tw.join();

    EXPECT_FALSE(w_res.ok()) << waiter_sql;
    EXPECT_EQ(w_res.status().sql_state(), SqlState::SERIALIZATION_FAILURE)
        << waiter_sql;
    EXPECT_EQ(s2->TransactionStatusChar(), 'E') << waiter_sql;
    ASSERT_TRUE(s2->Execute("ROLLBACK").ok());
    EXPECT_EQ(s2->TransactionStatusChar(), 'I');

    ASSERT_TRUE(obs->Execute("UPDATE rr SET v = 100 WHERE id = 1").ok());
  }
}

// =============================================================================
// Area 4: Deadlock Detection (40P01)
// =============================================================================

TEST(RowLocksDeadlockTest, DeadlockDetectionAbBaAndUpgradeDeadlock) {
  ScopedTempDir tmp("rocksql_p21_area4_deadlock_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();
  auto s3 = db->CreateSession();
  auto obs = db->CreateSession();

  ASSERT_TRUE(
      s1->Execute("CREATE TABLE dl (id INT PRIMARY KEY, v INT NOT NULL)").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO dl VALUES (1, 10), (2, 20), (3, 30)").ok());

  // 1. Deterministic AB-BA deadlock where the victim's failing multi-row
  //    statement acquires row 3 before deadlocking on row 1:
  //      - Victim fails immediately with `40P01`.
  //      - Victim's failing statement rolls back row 3's lock IMMEDIATELY (even
  //        before `ROLLBACK`) while keeping victim in `'E'` until `ROLLBACK`.
  //      - `ROLLBACK` releases victim's earlier lock on row 2 so survivor `s1`
  //        finishes and commits cleanly.
  {
    ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
    ASSERT_TRUE(s1->Execute("SELECT id FROM dl WHERE id = 1 FOR UPDATE").ok());

    ASSERT_TRUE(s2->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
    ASSERT_TRUE(s2->Execute("SELECT id FROM dl WHERE id = 2 FOR UPDATE").ok());

    Result<std::vector<QueryResult>> s1_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    std::thread t1([&]() {
      s1_res = s1->Execute("UPDATE dl SET v = v + 100 WHERE id = 2");
    });
    ASSERT_TRUE(
        WaitForLockEntry(obs.get(), s1->conn_id(), "ExclusiveLock", false));

    const auto t0 = std::chrono::steady_clock::now();
    // `ORDER BY id DESC` visits row 3 first (acquiring row 3 lock inside this
    // statement), then tries row 1 -> immediate `40P01` cycle `s2 -> s1 -> s2`.
    auto s2_res = s2->Execute(
        "SELECT id FROM dl WHERE id <> 2 ORDER BY id DESC FOR UPDATE");
    const auto elapsed = std::chrono::steady_clock::now() - t0;

    EXPECT_FALSE(s2_res.ok());
    EXPECT_EQ(s2_res.status().sql_state(), SqlState::DEADLOCK_DETECTED);
    EXPECT_LT(elapsed, std::chrono::milliseconds(2000));

    // Victim stays in failed transaction state `'E'` until `ROLLBACK`, yet its
    // failing statement's lock on row 3 was ALREADY rolled back!
    EXPECT_EQ(s2->TransactionStatusChar(), 'E');
    EXPECT_EQ(s2->Execute("SELECT 1").status().sql_state(),
              SqlState::IN_FAILED_SQL_TRANSACTION);
    ASSERT_TRUE(
        s3->Execute("SELECT id FROM dl WHERE id = 3 FOR UPDATE NOWAIT").ok());

    // `ROLLBACK` returns victim to `'I'` and releases row 2 so `s1` commits.
    ASSERT_TRUE(s2->Execute("ROLLBACK").ok());
    EXPECT_EQ(s2->TransactionStatusChar(), 'I');
    t1.join();
    ASSERT_TRUE(s1_res.ok()) << s1_res.status().message();
    ASSERT_TRUE(s1->Execute("COMMIT").ok());
    EXPECT_EQ(MustExecOne(obs.get(), "SELECT v FROM dl WHERE id = 2")
                  .rows[0][0]
                  .GetInt4(),
              120);
  }

  // 2. Concurrent symmetric AB-BA deadlock across two threads synchronized at a
  //    barrier: strictly one aborts with `40P01` and rolls back, while the
  //    survivor finishes and commits cleanly.
  {
    ASSERT_TRUE(s1->Execute("BEGIN").ok());
    ASSERT_TRUE(s2->Execute("BEGIN").ok());
    ASSERT_TRUE(s1->Execute("UPDATE dl SET v = 11 WHERE id = 1").ok());
    ASSERT_TRUE(s2->Execute("UPDATE dl SET v = 22 WHERE id = 2").ok());

    std::promise<void> go_promise;
    std::shared_future<void> go = go_promise.get_future().share();
    std::atomic<int> ready{0};
    std::atomic<int> deadlock_count{0};
    std::atomic<int> commit_count{0};

    auto ab_ba_worker = [&](Session* sess, const char* target_sql) {
      ready.fetch_add(1, std::memory_order_release);
      go.wait();
      auto res = sess->Execute(target_sql);
      if (res.ok()) {
        ASSERT_TRUE(sess->Execute("COMMIT").ok());
        commit_count.fetch_add(1, std::memory_order_relaxed);
      } else {
        EXPECT_EQ(res.status().sql_state(), SqlState::DEADLOCK_DETECTED);
        EXPECT_EQ(sess->TransactionStatusChar(), 'E');
        ASSERT_TRUE(sess->Execute("ROLLBACK").ok());
        EXPECT_EQ(sess->TransactionStatusChar(), 'I');
        deadlock_count.fetch_add(1, std::memory_order_relaxed);
      }
    };

    std::thread w1(ab_ba_worker, s1.get(), "UPDATE dl SET v = 12 WHERE id = 2");
    std::thread w2(ab_ba_worker, s2.get(), "UPDATE dl SET v = 21 WHERE id = 1");
    while (ready.load(std::memory_order_acquire) < 2) {
      std::this_thread::yield();
    }
    go_promise.set_value();
    w1.join();
    w2.join();

    EXPECT_EQ(deadlock_count.load(), 1);
    EXPECT_EQ(commit_count.load(), 1);
    EXPECT_EQ(CountLocksForPid(obs.get(), s1->conn_id()), 0);
    EXPECT_EQ(CountLocksForPid(obs.get(), s2->conn_id()), 0);
  }

  // 3. Dual `SHARE -> EXCLUSIVE` lock upgrade deadlock (both deterministic and
  //    symmetric): exactly one aborts with `40P01` and the other upgrades and
  //    commits cleanly.
  {
    ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
    ASSERT_TRUE(s2->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
    ASSERT_TRUE(s1->Execute("SELECT id FROM dl WHERE id = 1 FOR SHARE").ok());
    ASSERT_TRUE(s2->Execute("SELECT id FROM dl WHERE id = 1 FOR SHARE").ok());

    Result<std::vector<QueryResult>> upg1_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    std::thread u1([&]() {
      upg1_res = s1->Execute("UPDATE dl SET v = 500 WHERE id = 1");
    });
    ASSERT_TRUE(
        WaitForLockEntry(obs.get(), s1->conn_id(), "ExclusiveLock", false));

    auto upg2_res = s2->Execute("SELECT id FROM dl WHERE id = 1 FOR UPDATE");
    EXPECT_FALSE(upg2_res.ok());
    EXPECT_EQ(upg2_res.status().sql_state(), SqlState::DEADLOCK_DETECTED);
    EXPECT_EQ(s2->TransactionStatusChar(), 'E');

    ASSERT_TRUE(s2->Execute("ROLLBACK").ok());
    u1.join();
    ASSERT_TRUE(upg1_res.ok()) << upg1_res.status().message();
    ASSERT_TRUE(s1->Execute("COMMIT").ok());
    EXPECT_EQ(MustExecOne(obs.get(), "SELECT v FROM dl WHERE id = 1")
                  .rows[0][0]
                  .GetInt4(),
              500);
  }
}

// =============================================================================
// Area 5: Savepoint ROLLBACK TO Releases & Downgrades Row Locks
// =============================================================================

TEST(RowLocksDeadlockTest, SavepointRollbackReleasesAndDowngradesLocks) {
  ScopedTempDir tmp("rocksql_p21_area5_savepoint_locks_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();
  auto obs = db->CreateSession();

  ASSERT_TRUE(
      s1->Execute("CREATE TABLE sp_t (id INT PRIMARY KEY, v INT NOT NULL)")
          .ok());
  ASSERT_TRUE(
      s1->Execute("INSERT INTO sp_t VALUES (1, 10), (2, 20), (3, 30)").ok());

  // 1. Post-savepoint `FOR UPDATE` locks are released on `ROLLBACK TO sp1`,
  //    while pre-savepoint locks stay held and `RELEASE sp2` preserves locks.
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  ASSERT_TRUE(s1->Execute("SELECT id FROM sp_t WHERE id = 1 FOR UPDATE").ok());
  ASSERT_TRUE(s1->Execute("SAVEPOINT sp1").ok());
  ASSERT_TRUE(s1->Execute("SELECT id FROM sp_t WHERE id = 2 FOR UPDATE").ok());

  EXPECT_EQ(s2->Execute("SELECT id FROM sp_t WHERE id = 2 FOR UPDATE NOWAIT")
                .status()
                .sql_state(),
            SqlState::LOCK_NOT_AVAILABLE);

  ASSERT_TRUE(s1->Execute("ROLLBACK TO SAVEPOINT sp1").ok());
  // Row 2 released immediately, while row 1 stays exclusively locked.
  ASSERT_TRUE(
      s2->Execute("SELECT id FROM sp_t WHERE id = 2 FOR UPDATE NOWAIT").ok());
  EXPECT_EQ(s2->Execute("SELECT id FROM sp_t WHERE id = 1 FOR UPDATE NOWAIT")
                .status()
                .sql_state(),
            SqlState::LOCK_NOT_AVAILABLE);

  ASSERT_TRUE(s1->Execute("SAVEPOINT sp2").ok());
  ASSERT_TRUE(s1->Execute("SELECT id FROM sp_t WHERE id = 3 FOR UPDATE").ok());
  ASSERT_TRUE(s1->Execute("RELEASE SAVEPOINT sp2").ok());
  EXPECT_EQ(s2->Execute("SELECT id FROM sp_t WHERE id = 3 FOR UPDATE NOWAIT")
                .status()
                .sql_state(),
            SqlState::LOCK_NOT_AVAILABLE);
  ASSERT_TRUE(s1->Execute("COMMIT").ok());

  // 2. Pre-savepoint `FOR SHARE` upgraded to `FOR UPDATE` after `SAVEPOINT sp1`
  //    is downgraded back to `FOR SHARE` on `ROLLBACK TO sp1` (and wakes any
  //    waiter actively blocked on `FOR SHARE`!).
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  ASSERT_TRUE(s1->Execute("SELECT id FROM sp_t WHERE id = 1 FOR SHARE").ok());
  ASSERT_TRUE(s1->Execute("SAVEPOINT sp1").ok());
  ASSERT_TRUE(s1->Execute("SELECT id FROM sp_t WHERE id = 1 FOR UPDATE").ok());

  // While upgraded to EXCLUSIVE, `s2` `FOR SHARE NOWAIT` fails with `55P03`
  // and `s2` blocking `FOR SHARE` queues behind `s1`.
  EXPECT_EQ(s2->Execute("SELECT id FROM sp_t WHERE id = 1 FOR SHARE NOWAIT")
                .status()
                .sql_state(),
            SqlState::LOCK_NOT_AVAILABLE);

  Result<std::vector<QueryResult>> share_wait_res =
      Status::Error(SqlState::INTERNAL_ERROR, "not run");
  std::thread share_waiter([&]() {
    share_wait_res = s2->Execute("SELECT id FROM sp_t WHERE id = 1 FOR SHARE");
  });
  ASSERT_TRUE(WaitForLockEntry(obs.get(), s2->conn_id(), "ShareLock", false));

  // `ROLLBACK TO sp1` downgrades `s1` back to `ShareLock` and wakes `s2`!
  ASSERT_TRUE(s1->Execute("ROLLBACK TO sp1").ok());
  share_waiter.join();
  ASSERT_TRUE(share_wait_res.ok()) << share_wait_res.status().message();
  EXPECT_EQ(share_wait_res.value()[0].rows[0][0].GetInt4(), 1);

  // Confirm `s1` still holds `ShareLock` (`FOR SHARE NOWAIT` succeeds, while
  // `FOR UPDATE NOWAIT` fails with `55P03`).
  ASSERT_TRUE(
      s2->Execute("SELECT id FROM sp_t WHERE id = 1 FOR SHARE NOWAIT").ok());
  EXPECT_EQ(s2->Execute("SELECT id FROM sp_t WHERE id = 1 FOR UPDATE NOWAIT")
                .status()
                .sql_state(),
            SqlState::LOCK_NOT_AVAILABLE);
  ASSERT_TRUE(s1->Execute("COMMIT").ok());
}

// =============================================================================
// Area 6: lock_timeout (55P03) on Row Locks & Schema Lock + GUC Semantics
// =============================================================================

TEST(RowLocksDeadlockTest, LockTimeoutRowSchemaLockAndGucLifecycle) {
  ScopedTempDir tmp("rocksql_p21_area6_lock_timeout_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.lock_timeout_ms = 1200;

  auto db = Database::Open(cfg).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();
  auto obs = db->CreateSession();

  ASSERT_TRUE(
      s1->Execute("CREATE TABLE lt (id INT PRIMARY KEY, v INT NOT NULL)").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO lt VALUES (1, 10)").ok());

  // 1. Transactional `lock_timeout` GUC semantics: baseline, `SET`, `SET
  //    LOCAL`, `SHOW`, `RESET`, `RESET ALL`, savepoints, commit/rollback,
  //    invalid duration (`22023`), and `FAILED_TXN` (`25P02`).
  EXPECT_EQ(ShowOne(s2.get(), "lock_timeout"), "1200ms");

  EXPECT_EQ(
      MustExecOne(s2.get(), "SET LOCAL lock_timeout = '50ms'").command_tag,
      "SET");
  EXPECT_EQ(ShowOne(s2.get(), "lock_timeout"), "1200ms");

  EXPECT_EQ(MustExecOne(s2.get(), "SET lock_timeout = '2s'").command_tag,
            "SET");
  EXPECT_EQ(ShowOne(s2.get(), "lock_timeout"), "2s");

  ASSERT_TRUE(s2->Execute("BEGIN").ok());
  ASSERT_TRUE(s2->Execute("SET lock_timeout = '90ms'").ok());
  ASSERT_TRUE(s2->Execute("SAVEPOINT sp1").ok());
  ASSERT_TRUE(s2->Execute("SET LOCAL lock_timeout = '300ms'").ok());
  EXPECT_EQ(ShowOne(s2.get(), "lock_timeout"), "300ms");
  ASSERT_TRUE(s2->Execute("ROLLBACK TO sp1").ok());
  EXPECT_EQ(ShowOne(s2.get(), "lock_timeout"), "90ms");
  ASSERT_TRUE(s2->Execute("SET LOCAL lock_timeout = '500ms'").ok());
  EXPECT_EQ(ShowOne(s2.get(), "lock_timeout"), "500ms");
  ASSERT_TRUE(s2->Execute("COMMIT").ok());
  EXPECT_EQ(ShowOne(s2.get(), "lock_timeout"), "90ms");

  ASSERT_TRUE(s2->Execute("BEGIN").ok());
  ASSERT_TRUE(s2->Execute("SET lock_timeout = '777ms'").ok());
  EXPECT_EQ(ShowOne(s2.get(), "lock_timeout"), "777ms");
  ASSERT_TRUE(s2->Execute("ROLLBACK").ok());
  EXPECT_EQ(ShowOne(s2.get(), "lock_timeout"), "90ms");

  ASSERT_TRUE(s2->Execute("BEGIN; SAVEPOINT sp_r; RESET ALL;").ok());
  EXPECT_EQ(ShowOne(s2.get(), "lock_timeout"), "1200ms");
  ASSERT_TRUE(s2->Execute("ROLLBACK TO sp_r").ok());
  EXPECT_EQ(ShowOne(s2.get(), "lock_timeout"), "90ms");
  ASSERT_TRUE(s2->Execute("ROLLBACK").ok());

  EXPECT_EQ(MustExecOne(s2.get(), "RESET lock_timeout").command_tag, "RESET");
  EXPECT_EQ(ShowOne(s2.get(), "lock_timeout"), "1200ms");

  ASSERT_TRUE(s2->Execute("SET lock_timeout = '5s'").ok());
  EXPECT_EQ(MustExecOne(s2.get(), "RESET ALL").command_tag, "RESET");
  EXPECT_EQ(ShowOne(s2.get(), "lock_timeout"), "1200ms");

  EXPECT_EQ(s2->Execute("SET lock_timeout = -1").status().sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  ASSERT_TRUE(s2->Execute("BEGIN").ok());
  EXPECT_EQ(s2->Execute("SET LOCAL lock_timeout = '10us'")
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(s2->TransactionStatusChar(), 'E');
  EXPECT_EQ(s2->Execute("SHOW lock_timeout").status().sql_state(),
            SqlState::IN_FAILED_SQL_TRANSACTION);
  ASSERT_TRUE(s2->Execute("ROLLBACK").ok());

  // 2. `lock_timeout` aborts blocked row-lock waiter with `55P03` within
  //    bounded time and leaves zero leaked waiter entries in `pg_locks`.
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  ASSERT_TRUE(s1->Execute("SELECT id FROM lt WHERE id = 1 FOR UPDATE").ok());

  ASSERT_TRUE(s2->Execute("SET lock_timeout = '60ms'").ok());
  ASSERT_TRUE(s2->Execute("BEGIN").ok());
  {
    const auto t0 = std::chrono::steady_clock::now();
    auto row_timeout_res =
        s2->Execute("SELECT id FROM lt WHERE id = 1 FOR UPDATE");
    const auto elapsed = std::chrono::steady_clock::now() - t0;

    EXPECT_FALSE(row_timeout_res.ok());
    EXPECT_EQ(row_timeout_res.status().sql_state(),
              SqlState::LOCK_NOT_AVAILABLE);
    EXPECT_NE(row_timeout_res.status().message().find("lock timeout"),
              std::string::npos);
    EXPECT_GE(elapsed, std::chrono::milliseconds(40));
    EXPECT_LT(elapsed, std::chrono::milliseconds(2000));
    EXPECT_EQ(s2->TransactionStatusChar(), 'E');
  }
  ASSERT_TRUE(s2->Execute("ROLLBACK").ok());

  // Verify zero waiter rows remain in `pg_locks`, only `s1`'s granted lock.
  EXPECT_EQ(CountLocksForPid(obs.get(), s2->conn_id()), 0);
  EXPECT_EQ(CountLocksForPid(obs.get(), s1->conn_id(), true), 1);
  ASSERT_TRUE(s1->Execute("COMMIT").ok());

  // 3. `lock_timeout` aborts blocked DDL (`CREATE TABLE` / `DROP TABLE`)
  //    waiting on `Catalog::schema_lock_` (`SharedGate`) with `55P03`:
  //    Case A: `s1` holds `txn_schema_lock_` via open `BEGIN; SELECT * FROM lt;`.
  ASSERT_TRUE(s1->Execute("BEGIN; SELECT * FROM lt;").ok());
  {
    const auto t0 = std::chrono::steady_clock::now();
    auto ddl_timeout_res = s2->Execute("DROP TABLE lt");
    const auto elapsed = std::chrono::steady_clock::now() - t0;

    EXPECT_FALSE(ddl_timeout_res.ok());
    EXPECT_EQ(ddl_timeout_res.status().sql_state(),
              SqlState::LOCK_NOT_AVAILABLE);
    EXPECT_LT(elapsed, std::chrono::milliseconds(2000));
  }
  ASSERT_TRUE(s1->Execute("COMMIT").ok());

  //    Case B: `s1` holds shared `schema_lock_` inside an active long query
  //    (`SELECT id, pg_sleep(5) FROM lt FOR UPDATE`), while `s2` attempts
  //    `CREATE TABLE` under `lock_timeout = '60ms'`, then `obs` cancels `s1`.
  //    Because `PhysicalLockRows` acquires the row lock strictly AFTER
  //    `Session` acquires shared `schema_lock_` and BEFORE `PhysicalProjection`
  //    evaluates `pg_sleep(5)`, waiting on `pg_locks` (`granted = true`) is
  //    100% deterministic with zero race against `ScopedStatementActivity`.
  {
    Result<std::vector<QueryResult>> sleep_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    std::thread sleeper([&]() {
      sleep_res =
          s1->Execute("SELECT id, pg_sleep(5) FROM lt FOR UPDATE");
    });
    ASSERT_TRUE(
        WaitForLockEntry(obs.get(), s1->conn_id(), "ExclusiveLock", true));

    const auto t0 = std::chrono::steady_clock::now();
    auto ddl_timeout_res =
        s2->Execute("CREATE TABLE blocked_during_query (id INT PRIMARY KEY)");
    const auto elapsed = std::chrono::steady_clock::now() - t0;

    EXPECT_FALSE(ddl_timeout_res.ok());
    EXPECT_EQ(ddl_timeout_res.status().sql_state(),
              SqlState::LOCK_NOT_AVAILABLE);
    EXPECT_LT(elapsed, std::chrono::milliseconds(1500));

    ASSERT_TRUE(
        obs->Execute("SELECT pg_cancel_backend(" +
                     std::to_string(s1->conn_id()) + ")")
            .ok());
    sleeper.join();
    EXPECT_FALSE(sleep_res.ok());
    EXPECT_EQ(sleep_res.status().sql_state(), SqlState::QUERY_CANCELED);
  }

  // Once `s1` releases `schema_lock_`, `s2`'s DDL succeeds immediately.
  ASSERT_TRUE(s2->Execute("CREATE TABLE unblocked_ddl (id INT PRIMARY KEY)").ok());
  ASSERT_TRUE(s2->Execute("DROP TABLE lt").ok());
}

// =============================================================================
// Area 7: Live pg_catalog.pg_locks Visibility & Lock-Free Admin Read
// =============================================================================

TEST(RowLocksDeadlockTest, PgLocksLiveObservabilityAndLockFreeAdminRead) {
  ScopedTempDir tmp("rocksql_p21_area7_pg_locks_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto holder = db->CreateSession(SessionInitInfo{
      0, 0, "rocksql", "rocksql", "lock_holder_app", ""});
  auto waiter = db->CreateSession(SessionInitInfo{
      0, 0, "rocksql", "rocksql", "lock_waiter_app", ""});
  auto ddl_sess = db->CreateSession();
  auto obs = db->CreateSession();

  ASSERT_TRUE(
      holder->Execute("CREATE TABLE t_a (id INT PRIMARY KEY, v INT NOT NULL)")
          .ok());
  ASSERT_TRUE(
      holder->Execute("CREATE TABLE t_b (id INT PRIMARY KEY, v INT NOT NULL)")
          .ok());
  ASSERT_TRUE(
      holder->Execute("CREATE TABLE t_ddl (id INT PRIMARY KEY)").ok());
  ASSERT_TRUE(holder->Execute("INSERT INTO t_a VALUES (1, 10)").ok());
  ASSERT_TRUE(holder->Execute("INSERT INTO t_b VALUES (1, 20)").ok());

  // Empty before any lock is acquired.
  EXPECT_EQ(
      MustExecOne(obs.get(), "SELECT COUNT(*) FROM pg_catalog.pg_locks")
          .rows[0][0]
          .GetInt8(),
      0);

  // `holder` acquires `ExclusiveLock` on `t_a(1)` and `ShareLock` on `t_b(1)`.
  ASSERT_TRUE(holder->Execute("BEGIN").ok());
  ASSERT_TRUE(
      holder->Execute("SELECT id FROM t_a WHERE id = 1 FOR UPDATE").ok());
  ASSERT_TRUE(
      holder->Execute("SELECT id FROM t_b WHERE id = 1 FOR SHARE").ok());

  // `waiter` blocks trying to acquire `FOR UPDATE` on `t_a(1)`.
  Result<std::vector<QueryResult>> waiter_res =
      Status::Error(SqlState::INTERNAL_ERROR, "not run");
  std::thread t_wait([&]() {
    waiter_res =
        waiter->Execute("SELECT v FROM t_a WHERE id = 1 FOR UPDATE");
  });
  ASSERT_TRUE(
      WaitForLockEntry(obs.get(), waiter->conn_id(), "ExclusiveLock", false));

  // Verify full join `pg_catalog.pg_locks l JOIN pg_catalog.pg_class c JOIN
  // pg_catalog.pg_stat_activity a` showing both granted holders AND blocked
  // waiter live!
  {
    QueryResult joined = MustExecOne(
        obs.get(),
        "SELECT l.locktype, c.relname, l.mode, l.granted, a.state, "
        "       a.application_name, l.database, l.transactionid > 0, "
        "       l.waitstart IS NOT NULL "
        "FROM pg_catalog.pg_locks l "
        "JOIN pg_catalog.pg_class c ON l.relation = c.oid "
        "JOIN pg_catalog.pg_stat_activity a ON l.pid = a.pid "
        "ORDER BY l.granted DESC, c.relname");
    ASSERT_EQ(joined.rows.size(), 3u);

    // Row 0: holder on `t_a` (`ExclusiveLock`, `granted = true`, `waitstart NULL`)
    EXPECT_EQ(joined.rows[0][0].GetText(), "tuple");
    EXPECT_EQ(joined.rows[0][1].GetText(), "t_a");
    EXPECT_EQ(joined.rows[0][2].GetText(), "ExclusiveLock");
    EXPECT_TRUE(joined.rows[0][3].GetBool());
    EXPECT_EQ(joined.rows[0][4].GetText(), "idle in transaction");
    EXPECT_EQ(joined.rows[0][5].GetText(), "lock_holder_app");
    EXPECT_EQ(joined.rows[0][6].GetInt8(), 16384);
    EXPECT_TRUE(joined.rows[0][7].GetBool());
    EXPECT_FALSE(joined.rows[0][8].GetBool());

    // Row 1: holder on `t_b` (`ShareLock`, `granted = true`, `waitstart NULL`)
    EXPECT_EQ(joined.rows[1][0].GetText(), "tuple");
    EXPECT_EQ(joined.rows[1][1].GetText(), "t_b");
    EXPECT_EQ(joined.rows[1][2].GetText(), "ShareLock");
    EXPECT_TRUE(joined.rows[1][3].GetBool());
    EXPECT_EQ(joined.rows[1][4].GetText(), "idle in transaction");
    EXPECT_EQ(joined.rows[1][5].GetText(), "lock_holder_app");
    EXPECT_FALSE(joined.rows[1][8].GetBool());

    // Row 2: waiter on `t_a` (`ExclusiveLock`, `granted = false`, `waitstart NOT NULL`)
    EXPECT_EQ(joined.rows[2][0].GetText(), "tuple");
    EXPECT_EQ(joined.rows[2][1].GetText(), "t_a");
    EXPECT_EQ(joined.rows[2][2].GetText(), "ExclusiveLock");
    EXPECT_FALSE(joined.rows[2][3].GetBool());
    EXPECT_EQ(joined.rows[2][4].GetText(), "active");
    EXPECT_EQ(joined.rows[2][5].GetText(), "lock_waiter_app");
    EXPECT_TRUE(joined.rows[2][7].GetBool());
    EXPECT_TRUE(joined.rows[2][8].GetBool());
  }

  // Queue a DDL writer (`DROP TABLE t_ddl`) on `Catalog::schema_lock_` so
  // `waiting_writers > 0`: explicitly schema-qualified `pg_catalog.pg_locks`
  // joined with `pg_catalog.pg_stat_activity` must remain lock-free and
  // immediately observable without blocking behind the queued DDL writer!
  Result<std::vector<QueryResult>> ddl_res =
      Status::Error(SqlState::INTERNAL_ERROR, "not run");
  std::thread t_ddl([&]() { ddl_res = ddl_sess->Execute("DROP TABLE t_ddl"); });
  ASSERT_TRUE(WaitForSessionState(obs.get(), ddl_sess->conn_id(), "active"));

  {
    const auto t0 = std::chrono::steady_clock::now();
    QueryResult admin_view = MustExecOne(
        obs.get(),
        "SELECT l.pid, l.mode, l.granted, a.application_name, a.state "
        "FROM pg_catalog.pg_locks l "
        "JOIN pg_catalog.pg_stat_activity a ON l.pid = a.pid "
        "ORDER BY l.granted DESC, l.mode");
    const auto elapsed = std::chrono::steady_clock::now() - t0;
    EXPECT_LT(elapsed, std::chrono::milliseconds(2000));
    ASSERT_EQ(admin_view.rows.size(), 3u);
    EXPECT_EQ(admin_view.rows[0][1].GetText(), "ExclusiveLock");
    EXPECT_TRUE(admin_view.rows[0][2].GetBool());
    EXPECT_EQ(admin_view.rows[1][1].GetText(), "ShareLock");
    EXPECT_TRUE(admin_view.rows[1][2].GetBool());
    EXPECT_EQ(admin_view.rows[2][1].GetText(), "ExclusiveLock");
    EXPECT_FALSE(admin_view.rows[2][2].GetBool());
    EXPECT_EQ(admin_view.rows[2][4].GetText(), "active");
  }

  ASSERT_TRUE(holder->Execute("COMMIT").ok());
  t_wait.join();
  ASSERT_TRUE(waiter_res.ok()) << waiter_res.status().message();
  EXPECT_EQ(waiter_res.value()[0].rows[0][0].GetInt4(), 10);

  t_ddl.join();
  ASSERT_TRUE(ddl_res.ok()) << ddl_res.status().message();

  EXPECT_EQ(
      MustExecOne(obs.get(), "SELECT COUNT(*) FROM pg_catalog.pg_locks")
          .rows[0][0]
          .GetInt8(),
      0);
}

// =============================================================================
// Area 8: READ COMMITTED EPQ Destination PK / UNIQUE Key Validation After Wait
// =============================================================================

TEST(RowLocksDeadlockTest, ReadCommittedEpqUniqueAndPkReuseAfterLockWait) {
  ScopedTempDir tmp("rocksql_p21_area8_epq_unique_pk_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();
  auto obs = db->CreateSession();

  ASSERT_TRUE(
      s1->Execute(
            "CREATE TABLE items (id INT PRIMARY KEY, tag TEXT NOT NULL)")
          .ok());
  ASSERT_TRUE(
      s1->Execute("CREATE UNIQUE INDEX items_tag_uq ON items(tag)").ok());
  ASSERT_TRUE(
      s1->Execute("INSERT INTO items VALUES (1, 'a'), (2, 'z')").ok());

  // 1. Reusing a newly vacated UNIQUE key after lock wait:
  //    `s1` updates `(1, 'a') -> (1, 'b')` while `s2` (`READ COMMITTED`) waits
  //    on row 1 trying `UPDATE items SET tag = 'a' WHERE id = 1`. Once `s1`
  //    commits (tombstoning `'a'`), `s2`'s `Finalize()` inspects the latest
  //    committed version of `'a'` instead of its stale pre-wait `read_ts_` and
  //    succeeds cleanly instead of raising a false `23505`.
  {
    ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
    ASSERT_TRUE(s2->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());

    ASSERT_TRUE(s1->Execute("UPDATE items SET tag = 'b' WHERE id = 1").ok());

    Result<std::vector<QueryResult>> s2_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    std::thread t2([&]() {
      s2_res = s2->Execute("UPDATE items SET tag = 'a' WHERE id = 1");
    });
    ASSERT_TRUE(
        WaitForLockEntry(obs.get(), s2->conn_id(), "ExclusiveLock", false));

    ASSERT_TRUE(s1->Execute("COMMIT").ok());
    t2.join();
    ASSERT_TRUE(s2_res.ok()) << s2_res.status().message();
    ASSERT_TRUE(s2->Execute("COMMIT").ok());

    QueryResult check =
        MustExecOne(obs.get(), "SELECT tag FROM items WHERE id = 1");
    ASSERT_EQ(check.rows.size(), 1u);
    EXPECT_EQ(check.rows[0][0].GetText(), "a");
  }

  // 2. Concurrent UNIQUE insert committed while waiter blocked:
  //    `s1` holds row 1 AND inserts `(3, 'x')`, while `s2` (`READ COMMITTED`)
  //    waits on row 1 trying `UPDATE items SET tag = 'x' WHERE id = 1`. After
  //    `s1` commits, `s2`'s `Finalize()` immediately detects `'x'` via latest
  //    committed lookup and raises `23505` during `UPDATE` (not deferred to
  //    `COMMIT`).
  {
    ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
    ASSERT_TRUE(s2->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());

    ASSERT_TRUE(s1->Execute("UPDATE items SET tag = 'a2' WHERE id = 1").ok());
    ASSERT_TRUE(s1->Execute("INSERT INTO items VALUES (3, 'x')").ok());

    Result<std::vector<QueryResult>> s2_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    std::thread t2([&]() {
      s2_res = s2->Execute("UPDATE items SET tag = 'x' WHERE id = 1");
    });
    ASSERT_TRUE(
        WaitForLockEntry(obs.get(), s2->conn_id(), "ExclusiveLock", false));

    ASSERT_TRUE(s1->Execute("COMMIT").ok());
    t2.join();
    EXPECT_FALSE(s2_res.ok());
    EXPECT_EQ(s2_res.status().sql_state(), SqlState::UNIQUE_VIOLATION);
    EXPECT_EQ(s2->TransactionStatusChar(), 'E');
    ASSERT_TRUE(s2->Execute("ROLLBACK").ok());
  }

  // 3. Reusing a newly vacated destination PK after lock wait:
  //    `s1` updates row 1 and deletes row 2 while `s2` (`READ COMMITTED`) waits
  //    on row 1 trying `UPDATE items SET id = 2 WHERE id = 1`. After `s1`
  //    commits, `s2` locks `pk(2)`, sees the committed tombstone, and succeeds
  //    without a false `23505`!
  {
    ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
    ASSERT_TRUE(s2->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());

    ASSERT_TRUE(s1->Execute("UPDATE items SET tag = 'a3' WHERE id = 1").ok());
    ASSERT_TRUE(s1->Execute("DELETE FROM items WHERE id = 2").ok());

    Result<std::vector<QueryResult>> s2_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    std::thread t2([&]() {
      s2_res = s2->Execute("UPDATE items SET id = 2 WHERE id = 1");
    });
    ASSERT_TRUE(
        WaitForLockEntry(obs.get(), s2->conn_id(), "ExclusiveLock", false));

    ASSERT_TRUE(s1->Execute("COMMIT").ok());
    t2.join();
    ASSERT_TRUE(s2_res.ok()) << s2_res.status().message();
    ASSERT_TRUE(s2->Execute("COMMIT").ok());

    QueryResult rows =
        MustExecOne(obs.get(), "SELECT id, tag FROM items ORDER BY id");
    ASSERT_EQ(rows.rows.size(), 2u);
    EXPECT_EQ(rows.rows[0][0].GetInt4(), 2);
    EXPECT_EQ(rows.rows[0][1].GetText(), "a3");
    EXPECT_EQ(rows.rows[1][0].GetInt4(), 3);
    EXPECT_EQ(rows.rows[1][1].GetText(), "x");
  }
}

// =============================================================================
// Area 9: Keyless Table (Hidden `_rowid`) FOR UPDATE, SKIP LOCKED & EPQ
// =============================================================================

TEST(RowLocksDeadlockTest, KeylessTableHiddenRowIdForUpdateSkipLockedAndEpq) {
  ScopedTempDir tmp("rocksql_p21_area9_keyless_rowid_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();
  auto obs = db->CreateSession();

  // Table with NO explicit PRIMARY KEY — uses hidden `_rowid` as lock key.
  ASSERT_TRUE(
      s1->Execute("CREATE TABLE keyless (k INT NOT NULL, v INT NOT NULL)")
          .ok());
  ASSERT_TRUE(
      s1->Execute("INSERT INTO keyless VALUES (1, 10), (2, 20), (3, 30)").ok());

  // 1. `ORDER BY k LIMIT 1 FOR UPDATE SKIP LOCKED` locks distinct hidden
  //    `_rowid` entries across two sessions without overlap.
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  ASSERT_TRUE(s2->Execute("BEGIN").ok());

  QueryResult r1 = MustExecOne(
      s1.get(),
      "SELECT k, v FROM keyless ORDER BY k LIMIT 1 FOR UPDATE SKIP LOCKED");
  ASSERT_EQ(r1.rows.size(), 1u);
  EXPECT_EQ(r1.rows[0][0].GetInt4(), 1);

  QueryResult r2 = MustExecOne(
      s2.get(),
      "SELECT k, v FROM keyless ORDER BY k LIMIT 1 FOR UPDATE SKIP LOCKED");
  ASSERT_EQ(r2.rows.size(), 1u);
  EXPECT_EQ(r2.rows[0][0].GetInt4(), 2);

  ASSERT_TRUE(s1->Execute("COMMIT").ok());
  ASSERT_TRUE(s2->Execute("COMMIT").ok());

  // 2. Concurrent `READ COMMITTED` `UPDATE keyless SET v = v + 10 WHERE k = 1`
  //    serializes on the hidden `_rowid` lock and refreshes via EPQ (`10 -> 20
  //    -> 30`, zero lost update).
  ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
  ASSERT_TRUE(s2->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());

  ASSERT_TRUE(s1->Execute("UPDATE keyless SET v = v + 10 WHERE k = 1").ok());

  Result<std::vector<QueryResult>> s2_upd =
      Status::Error(SqlState::INTERNAL_ERROR, "not run");
  std::thread t2([&]() {
    s2_upd = s2->Execute("UPDATE keyless SET v = v + 10 WHERE k = 1");
  });
  ASSERT_TRUE(
      WaitForLockEntry(obs.get(), s2->conn_id(), "ExclusiveLock", false));

  ASSERT_TRUE(s1->Execute("COMMIT").ok());
  t2.join();
  ASSERT_TRUE(s2_upd.ok()) << s2_upd.status().message();
  ASSERT_TRUE(s2->Execute("COMMIT").ok());

  QueryResult final_row =
      MustExecOne(obs.get(), "SELECT v FROM keyless WHERE k = 1");
  ASSERT_EQ(final_row.rows.size(), 1u);
  EXPECT_EQ(final_row.rows[0][0].GetInt4(), 30);
}

}  // namespace
