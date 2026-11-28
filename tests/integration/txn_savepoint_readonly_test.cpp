// =============================================================================
// tests/integration/txn_savepoint_readonly_test.cpp — Phase 1.1 Session Tests
// =============================================================================
//
// Integration tests for Phase 1.1 Session Transaction Control:
//   1. SavepointRecoveryAndShadowing (Review Focus #2)
//   2. ReadCommittedSavepointGcWatermarkAndConflict (Review Focus #1)
//   3. ReadOnlyAndSetTransactionSemantics (Review Focus #4)
//   4. CommitAndRollbackAndChain (Review Focus #5)
//   5. ExtendedQuerySavepointRecoveryAndPortals (Review Focus #3)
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

#include "common/config.hpp"
#include "common/status.hpp"
#include "common/value.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/txn_manager.hpp"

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

std::vector<int32_t> QueryIntIds(Session* sess, const std::string& sql) {
  auto res = sess->Execute(sql);
  EXPECT_TRUE(res.ok()) << sql << " failed: " << res.status().message();
  std::vector<int32_t> out;
  if (!res.ok() || res.value().empty()) {
    return out;
  }
  for (const auto& row : res.value()[0].rows) {
    out.push_back(row[0].GetInt4());
  }
  return out;
}

// Polls lock-free `pg_catalog.pg_locks` until `pid` is visibly queued as a
// blocked lock waiter (`granted = false`), avoiding racy fixed-duration sleeps.
bool WaitForBlockedLockWaiter(Session* obs, uint64_t pid,
                              std::chrono::milliseconds timeout =
                                  std::chrono::milliseconds(3000)) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  const std::string sql =
      "SELECT COUNT(*) FROM pg_catalog.pg_locks WHERE pid = " +
      std::to_string(pid) + " AND NOT granted";
  while (std::chrono::steady_clock::now() < deadline) {
    auto res = obs->Execute(sql);
    if (res.ok() && !res.value().empty() && !res.value()[0].rows.empty() &&
        res.value()[0].rows[0][0].GetInt8() > 0) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  return false;
}

}  // namespace

TEST(TxnSavepointReadOnlyTest, SavepointRecoveryAndShadowing) {
  ScopedTempDir tmp("rocksql_sp_recovery_shadow_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE items (id INT PRIMARY KEY, val INT NOT NULL)")
          .ok());

  // 1. IDLE rejections for savepoint commands -> 25P01 ('I').
  EXPECT_EQ(sess->Execute("SAVEPOINT sp_idle").status().sql_state(),
            SqlState::NO_ACTIVE_SQL_TRANSACTION);
  EXPECT_EQ(sess->TransactionStatusChar(), 'I');

  EXPECT_EQ(sess->Execute("ROLLBACK TO sp_idle").status().sql_state(),
            SqlState::NO_ACTIVE_SQL_TRANSACTION);
  EXPECT_EQ(sess->TransactionStatusChar(), 'I');

  EXPECT_EQ(sess->Execute("RELEASE sp_idle").status().sql_state(),
            SqlState::NO_ACTIVE_SQL_TRANSACTION);
  EXPECT_EQ(sess->TransactionStatusChar(), 'I');

  // 2. Basic FAILED_TXN recovery via ROLLBACK TO SAVEPOINT after 23505.
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  EXPECT_EQ(sess->TransactionStatusChar(), 'T');
  ASSERT_TRUE(sess->Execute("INSERT INTO items VALUES (1, 10)").ok());

  auto sp_res = sess->Execute("SAVEPOINT sp1");
  ASSERT_TRUE(sp_res.ok()) << sp_res.status().message();
  EXPECT_EQ(sp_res.value()[0].command_tag, "SAVEPOINT");
  EXPECT_EQ(sess->TransactionStatusChar(), 'T');

  auto dup = sess->Execute("INSERT INTO items VALUES (1, 999)");
  EXPECT_FALSE(dup.ok());
  EXPECT_EQ(dup.status().sql_state(), SqlState::UNIQUE_VIOLATION);
  EXPECT_EQ(sess->TransactionStatusChar(), 'E');

  auto ignored = sess->Execute("SELECT * FROM items");
  EXPECT_FALSE(ignored.ok());
  EXPECT_EQ(ignored.status().sql_state(), SqlState::IN_FAILED_SQL_TRANSACTION);
  EXPECT_EQ(sess->TransactionStatusChar(), 'E');

  // SAVEPOINT and RELEASE in FAILED_TXN are also rejected with 25P02.
  EXPECT_EQ(sess->Execute("SAVEPOINT sp_err").status().sql_state(),
            SqlState::IN_FAILED_SQL_TRANSACTION);
  EXPECT_EQ(sess->Execute("RELEASE sp1").status().sql_state(),
            SqlState::IN_FAILED_SQL_TRANSACTION);

  // Missing savepoint in FAILED_TXN returns 3B001 and stays 'E'.
  EXPECT_EQ(sess->Execute("ROLLBACK TO missing_sp").status().sql_state(),
            SqlState::INVALID_SAVEPOINT_SPECIFICATION);
  EXPECT_EQ(sess->TransactionStatusChar(), 'E');

  auto rb_sp = sess->Execute("ROLLBACK TO SAVEPOINT sp1");
  ASSERT_TRUE(rb_sp.ok()) << rb_sp.status().message();
  EXPECT_EQ(rb_sp.value()[0].command_tag, "ROLLBACK");
  EXPECT_EQ(sess->TransactionStatusChar(), 'T');

  ASSERT_TRUE(sess->Execute("INSERT INTO items VALUES (2, 20)").ok());
  ASSERT_TRUE(sess->Execute("COMMIT").ok());
  EXPECT_EQ(sess->TransactionStatusChar(), 'I');

  EXPECT_EQ(QueryIntIds(sess.get(), "SELECT id FROM items ORDER BY id"),
            (std::vector<int32_t>{1, 2}));

  // 3. Recovery from syntax error (42601), NOT NULL (23502), div-by-zero (22012),
  //    and missing savepoint in IN_TXN (3B001 -> 'E').
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(sess->Execute("SAVEPOINT sp_err_kinds").ok());

  EXPECT_EQ(sess->Execute("SELECT FROM WHERE").status().sql_state(),
            SqlState::SYNTAX_ERROR);
  EXPECT_EQ(sess->TransactionStatusChar(), 'E');
  ASSERT_TRUE(sess->Execute("ROLLBACK WORK TO SAVEPOINT sp_err_kinds").ok());
  EXPECT_EQ(sess->TransactionStatusChar(), 'T');

  EXPECT_EQ(sess->Execute("INSERT INTO items VALUES (3, NULL)")
                .status()
                .sql_state(),
            SqlState::NOT_NULL_VIOLATION);
  EXPECT_EQ(sess->TransactionStatusChar(), 'E');
  ASSERT_TRUE(sess->Execute("ROLLBACK TRANSACTION TO sp_err_kinds").ok());
  EXPECT_EQ(sess->TransactionStatusChar(), 'T');

  EXPECT_EQ(sess->Execute("SELECT 1 / 0").status().sql_state(),
            SqlState::DIVISION_BY_ZERO);
  EXPECT_EQ(sess->TransactionStatusChar(), 'E');
  ASSERT_TRUE(sess->Execute("ROLLBACK TO sp_err_kinds").ok());
  EXPECT_EQ(sess->TransactionStatusChar(), 'T');

  EXPECT_EQ(sess->Execute("ROLLBACK TO no_such_sp").status().sql_state(),
            SqlState::INVALID_SAVEPOINT_SPECIFICATION);
  EXPECT_EQ(sess->TransactionStatusChar(), 'E');
  ASSERT_TRUE(sess->Execute("ROLLBACK TO sp_err_kinds").ok());
  EXPECT_EQ(sess->TransactionStatusChar(), 'T');

  auto rel_res = sess->Execute("RELEASE SAVEPOINT sp_err_kinds");
  ASSERT_TRUE(rel_res.ok());
  EXPECT_EQ(rel_res.value()[0].command_tag, "RELEASE");
  EXPECT_EQ(sess->Execute("RELEASE sp_err_kinds").status().sql_state(),
            SqlState::INVALID_SAVEPOINT_SPECIFICATION);
  EXPECT_EQ(sess->TransactionStatusChar(), 'E');
  ASSERT_TRUE(sess->Execute("ROLLBACK").ok());

  // 4. Recovery from READ ONLY violation (25006) via ROLLBACK TO SAVEPOINT.
  ASSERT_TRUE(sess->Execute("BEGIN READ ONLY").ok());
  ASSERT_TRUE(sess->Execute("SAVEPOINT sp_ro").ok());
  EXPECT_EQ(
      sess->Execute("INSERT INTO items VALUES (99, 99)").status().sql_state(),
      SqlState::READ_ONLY_SQL_TRANSACTION);
  EXPECT_EQ(sess->TransactionStatusChar(), 'E');
  ASSERT_TRUE(sess->Execute("ROLLBACK TO sp_ro").ok());
  EXPECT_EQ(sess->TransactionStatusChar(), 'T');
  EXPECT_EQ(QueryIntIds(sess.get(), "SELECT id FROM items ORDER BY id"),
            (std::vector<int32_t>{1, 2}));
  ASSERT_TRUE(sess->Execute("COMMIT").ok());

  // 5. Duplicate savepoint name shadowing + repeatable ROLLBACK TO + RELEASE.
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(sess->Execute("SAVEPOINT a").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO items VALUES (10, 100)").ok());
  ASSERT_TRUE(sess->Execute("SAVEPOINT a").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO items VALUES (20, 200)").ok());
  EXPECT_EQ(QueryIntIds(sess.get(), "SELECT id FROM items ORDER BY id"),
            (std::vector<int32_t>{1, 2, 10, 20}));

  // First ROLLBACK TO a hits inner 'a', discarding 20 while keeping 10.
  ASSERT_TRUE(sess->Execute("ROLLBACK TO a").ok());
  EXPECT_EQ(QueryIntIds(sess.get(), "SELECT id FROM items ORDER BY id"),
            (std::vector<int32_t>{1, 2, 10}));

  // Inner 'a' remains alive on stack for repeatable ROLLBACK TO a.
  ASSERT_TRUE(sess->Execute("INSERT INTO items VALUES (30, 300)").ok());
  ASSERT_TRUE(sess->Execute("ROLLBACK TO a").ok());
  EXPECT_EQ(QueryIntIds(sess.get(), "SELECT id FROM items ORDER BY id"),
            (std::vector<int32_t>{1, 2, 10}));

  // Releasing inner 'a' preserves 10 and re-exposes outer 'a'.
  ASSERT_TRUE(sess->Execute("RELEASE a").ok());
  EXPECT_EQ(QueryIntIds(sess.get(), "SELECT id FROM items ORDER BY id"),
            (std::vector<int32_t>{1, 2, 10}));

  // Second ROLLBACK TO a now hits outer 'a', rolling back 10 as well.
  ASSERT_TRUE(sess->Execute("ROLLBACK TO a").ok());
  EXPECT_EQ(QueryIntIds(sess.get(), "SELECT id FROM items ORDER BY id"),
            (std::vector<int32_t>{1, 2}));
  ASSERT_TRUE(sess->Execute("COMMIT").ok());

  // 6. DELETE -> SAVEPOINT a -> INSERT same key -> SAVEPOINT a -> UPDATE ->
  //    ROLLBACK TO a -> RELEASE a -> ROLLBACK TO a -> COMMIT verifies deleted.
  ASSERT_TRUE(sess->Execute("INSERT INTO items VALUES (50, 500)").ok());

  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(sess->Execute("DELETE FROM items WHERE id = 50").ok());
  ASSERT_TRUE(sess->Execute("SAVEPOINT a").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO items VALUES (50, 501)").ok());
  ASSERT_TRUE(sess->Execute("SAVEPOINT a").ok());
  ASSERT_TRUE(sess->Execute("UPDATE items SET val = 502 WHERE id = 50").ok());

  auto v_upd = sess->Execute("SELECT val FROM items WHERE id = 50");
  ASSERT_TRUE(v_upd.ok());
  ASSERT_EQ(v_upd.value()[0].rows.size(), 1u);
  EXPECT_EQ(v_upd.value()[0].rows[0][0].GetInt4(), 502);

  ASSERT_TRUE(sess->Execute("ROLLBACK TO a").ok());
  auto v_ins = sess->Execute("SELECT val FROM items WHERE id = 50");
  ASSERT_TRUE(v_ins.ok());
  ASSERT_EQ(v_ins.value()[0].rows.size(), 1u);
  EXPECT_EQ(v_ins.value()[0].rows[0][0].GetInt4(), 501);

  ASSERT_TRUE(sess->Execute("RELEASE a").ok());
  ASSERT_TRUE(sess->Execute("ROLLBACK TO a").ok());

  auto v_del = sess->Execute("SELECT val FROM items WHERE id = 50");
  ASSERT_TRUE(v_del.ok());
  EXPECT_TRUE(v_del.value()[0].rows.empty());

  ASSERT_TRUE(sess->Execute("COMMIT").ok());
  auto v_final = sess->Execute("SELECT val FROM items WHERE id = 50");
  ASSERT_TRUE(v_final.ok());
  EXPECT_TRUE(v_final.value()[0].rows.empty());
}

TEST(TxnSavepointReadOnlyTest, ReadCommittedSavepointGcWatermarkAndConflict) {
  ScopedTempDir tmp("rocksql_rc_sp_gc_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();

  ASSERT_TRUE(
      s1->Execute("CREATE TABLE kv (id INT PRIMARY KEY, val INT NOT NULL)").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO kv VALUES (0, 100), (1, 100)").ok());

  // Part A: When no pre-savepoint write pins the GC watermark, rolling back a
  // post-savepoint write under READ COMMITTED releases both the write and its
  // row lock on id=1, and allows OldestActiveReadTs() to advance on the next
  // statement's snapshot refresh.
  ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
  ASSERT_TRUE(s1->Execute("SAVEPOINT sp_only").ok());
  const uint64_t ts_before_write = db->txn_manager()->CurrentTimestamp();
  ASSERT_TRUE(s1->Execute("UPDATE kv SET val = 200 WHERE id = 1").ok());

  ASSERT_TRUE(s2->Execute("UPDATE kv SET val = 300 WHERE id = 0").ok());
  const uint64_t ts_after_s2 = db->txn_manager()->CurrentTimestamp();
  ASSERT_GT(ts_after_s2, ts_before_write);

  // Before ROLLBACK TO, s1's write on id=1 pins OldestActiveReadTs() at ts_before_write.
  ASSERT_TRUE(s1->Execute("SELECT 1").ok());
  EXPECT_EQ(db->txn_manager()->OldestActiveReadTs(), ts_before_write);

  ASSERT_TRUE(s1->Execute("ROLLBACK TO sp_only").ok());
  // Post-savepoint row lock on id=1 was released so s2 updates id=1 immediately.
  ASSERT_TRUE(s2->Execute("UPDATE kv SET val = 350 WHERE id = 1").ok());

  auto after_rb = s1->Execute("SELECT val FROM kv WHERE id = 1");
  ASSERT_TRUE(after_rb.ok());
  ASSERT_EQ(after_rb.value()[0].rows.size(), 1u);
  EXPECT_EQ(after_rb.value()[0].rows[0][0].GetInt4(), 350);
  EXPECT_GE(db->txn_manager()->OldestActiveReadTs(), ts_after_s2);
  ASSERT_TRUE(s1->Execute("COMMIT").ok());

  // Part B: Pre-savepoint write to k0 (id=0) + post-savepoint write to k1 (id=1).
  // Rolling back to s1 releases k1's write & row lock immediately while
  // preserving k0's write, GC watermark pin, and EXCLUSIVE row lock until COMMIT.
  ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
  const uint64_t k0_conflict_ts = db->txn_manager()->CurrentTimestamp();
  ASSERT_TRUE(s1->Execute("UPDATE kv SET val = 111 WHERE id = 0").ok());
  ASSERT_TRUE(s1->Execute("SAVEPOINT s1").ok());
  ASSERT_TRUE(s1->Execute("UPDATE kv SET val = 222 WHERE id = 1").ok());

  // Concurrent session trying to update k1 blocks on s1's lock until
  // ROLLBACK TO s1 releases k1's post-savepoint lock.
  std::atomic<bool> k1_done{false};
  Result<std::vector<QueryResult>> k1_res =
      Status::Error(SqlState::INTERNAL_ERROR, "not started");
  std::thread k1_thread([&]() {
    k1_res = s2->Execute("UPDATE kv SET val = 400 WHERE id = 1");
    k1_done.store(true, std::memory_order_release);
  });

  auto obs = db->CreateSession();
  ASSERT_TRUE(WaitForBlockedLockWaiter(obs.get(), s2->conn_id()));
  EXPECT_FALSE(k1_done.load(std::memory_order_acquire));

  ASSERT_TRUE(s1->Execute("ROLLBACK TO s1").ok());
  k1_thread.join();
  ASSERT_TRUE(k1_res.ok()) << k1_res.status().message();

  auto seen_k1 = s1->Execute("SELECT val FROM kv WHERE id = 1");
  ASSERT_TRUE(seen_k1.ok());
  EXPECT_EQ(seen_k1.value()[0].rows[0][0].GetInt4(), 400);
  EXPECT_EQ(db->txn_manager()->OldestActiveReadTs(), k0_conflict_ts);

  // Meanwhile k0 remains exclusively locked by s1 until s1 commits; a
  // REPEATABLE READ s2 updating k0 blocks until s1 commits `111`, then fails
  // with 40001 instead of overwriting `111`.
  ASSERT_TRUE(s2->Execute("BEGIN").ok());
  std::atomic<bool> k0_done{false};
  Result<std::vector<QueryResult>> k0_res =
      Status::Error(SqlState::INTERNAL_ERROR, "not started");
  std::thread k0_thread([&]() {
    k0_res = s2->Execute("UPDATE kv SET val = 500 WHERE id = 0");
    k0_done.store(true, std::memory_order_release);
  });

  ASSERT_TRUE(WaitForBlockedLockWaiter(obs.get(), s2->conn_id()));
  EXPECT_FALSE(k0_done.load(std::memory_order_acquire));

  ASSERT_TRUE(s1->Execute("COMMIT").ok());
  EXPECT_EQ(s1->TransactionStatusChar(), 'I');

  k0_thread.join();
  EXPECT_FALSE(k0_res.ok());
  EXPECT_EQ(k0_res.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
  ASSERT_TRUE(s2->Execute("ROLLBACK").ok());

  // Verify k0 retains s1's committed value 111 and k1 retains 400.
  EXPECT_EQ(s2->Execute("SELECT val FROM kv WHERE id = 0")
                .value()[0]
                .rows[0][0]
                .GetInt4(),
            111);
  EXPECT_EQ(s2->Execute("SELECT val FROM kv WHERE id = 1")
                .value()[0]
                .rows[0][0]
                .GetInt4(),
            400);
}

TEST(TxnSavepointReadOnlyTest, ReadOnlyAndSetTransactionSemantics) {
  ScopedTempDir tmp("rocksql_readonly_set_txn_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();
  auto writer = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE t (id INT PRIMARY KEY, v INT NOT NULL)").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO t VALUES (1, 10)").ok());

  // 1. BEGIN READ ONLY: SELECT & EXPLAIN INSERT succeed; DML & EXPLAIN ANALYZE
  //    INSERT fail with 25006 and transition to 'E' (recoverable via ROLLBACK TO).
  ASSERT_TRUE(sess->Execute("BEGIN READ ONLY").ok());
  EXPECT_EQ(sess->TransactionStatusChar(), 'T');

  ASSERT_TRUE(sess->Execute("SELECT * FROM t").ok());
  auto exp_ins = sess->Execute("EXPLAIN INSERT INTO t VALUES (2, 20)");
  ASSERT_TRUE(exp_ins.ok()) << exp_ins.status().message();
  EXPECT_EQ(exp_ins.value()[0].command_tag, "EXPLAIN");
  ASSERT_TRUE(sess->Execute("EXPLAIN ANALYZE SELECT * FROM t").ok());

  ASSERT_TRUE(sess->Execute("SAVEPOINT sp_ro").ok());
  for (const char* bad_sql : {
           "INSERT INTO t VALUES (2, 20)",
           "UPDATE t SET v = 99 WHERE id = 1",
           "DELETE FROM t WHERE id = 1",
           "EXPLAIN ANALYZE INSERT INTO t VALUES (2, 20)",
           "EXPLAIN ANALYZE UPDATE t SET v = 99",
           "EXPLAIN ANALYZE DELETE FROM t",
       }) {
    auto res = sess->Execute(bad_sql);
    EXPECT_FALSE(res.ok()) << bad_sql;
    EXPECT_EQ(res.status().sql_state(), SqlState::READ_ONLY_SQL_TRANSACTION)
        << bad_sql;
    EXPECT_EQ(sess->TransactionStatusChar(), 'E') << bad_sql;
    ASSERT_TRUE(sess->Execute("ROLLBACK TO sp_ro").ok());
    EXPECT_EQ(sess->TransactionStatusChar(), 'T');
  }
  ASSERT_TRUE(sess->Execute("COMMIT").ok());
  EXPECT_EQ(QueryIntIds(sess.get(), "SELECT id FROM t ORDER BY id"),
            (std::vector<int32_t>{1}));

  // 2. SET TRANSACTION semantics:
  //    - In IDLE: warning-free "SET" no-op.
  auto idle_set = sess->Execute("SET TRANSACTION READ ONLY");
  ASSERT_TRUE(idle_set.ok()) << idle_set.status().message();
  EXPECT_EQ(idle_set.value()[0].command_tag, "SET");
  EXPECT_EQ(sess->TransactionStatusChar(), 'I');

  //    - In IN_TXN: EXPLAIN (without ANALYZE) does NOT set query_executed_,
  //      so SET TRANSACTION succeeds afterwards and updates active txn mode/iso.
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(sess->Execute("EXPLAIN SELECT * FROM t").ok());
  auto set_in_txn = sess->Execute(
      "SET TRANSACTION ISOLATION LEVEL READ COMMITTED, READ ONLY");
  ASSERT_TRUE(set_in_txn.ok()) << set_in_txn.status().message();
  EXPECT_EQ(set_in_txn.value()[0].command_tag, "SET");

  // Verify READ COMMITTED took effect (sees concurrent update) and READ ONLY
  // took effect (rejects INSERT with 25006).
  ASSERT_TRUE(writer->Execute("UPDATE t SET v = 15 WHERE id = 1").ok());
  EXPECT_EQ(sess->Execute("SELECT v FROM t WHERE id = 1")
                .value()[0]
                .rows[0][0]
                .GetInt4(),
            15);

  EXPECT_EQ(
      sess->Execute("INSERT INTO t VALUES (2, 20)").status().sql_state(),
      SqlState::READ_ONLY_SQL_TRANSACTION);
  EXPECT_EQ(sess->TransactionStatusChar(), 'E');
  ASSERT_TRUE(sess->Execute("ROLLBACK").ok());

  //    - After SELECT -> SET TRANSACTION fails with 25001 -> 'E'.
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(sess->Execute("SELECT * FROM t").ok());
  EXPECT_EQ(sess->Execute("SET TRANSACTION READ ONLY").status().sql_state(),
            SqlState::ACTIVE_SQL_TRANSACTION);
  EXPECT_EQ(sess->TransactionStatusChar(), 'E');
  ASSERT_TRUE(sess->Execute("ROLLBACK").ok());

  //    - After EXPLAIN ANALYZE SELECT -> SET TRANSACTION fails with 25001 -> 'E'.
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(sess->Execute("EXPLAIN ANALYZE SELECT * FROM t").ok());
  EXPECT_EQ(sess->Execute("SET TRANSACTION READ ONLY").status().sql_state(),
            SqlState::ACTIVE_SQL_TRANSACTION);
  EXPECT_EQ(sess->TransactionStatusChar(), 'E');
  ASSERT_TRUE(sess->Execute("ROLLBACK").ok());

  //    - Inside a SAVEPOINT (even before any query) -> SET TRANSACTION fails 25001 -> 'E'.
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(sess->Execute("SAVEPOINT sp1").ok());
  EXPECT_EQ(sess->Execute("SET TRANSACTION READ ONLY").status().sql_state(),
            SqlState::ACTIVE_SQL_TRANSACTION);
  EXPECT_EQ(sess->TransactionStatusChar(), 'E');
  ASSERT_TRUE(sess->Execute("ROLLBACK").ok());

  // 3. SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY:
  auto set_sess = sess->Execute(
      "SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY");
  ASSERT_TRUE(set_sess.ok());
  EXPECT_EQ(set_sess.value()[0].command_tag, "SET");

  // Blocks auto-commit DML, DDL, and EXPLAIN ANALYZE DML with 25006.
  for (const char* ro_blocked : {
           "INSERT INTO t VALUES (2, 20)",
           "UPDATE t SET v = 0",
           "DELETE FROM t",
           "CREATE TABLE t2 (x INT)",
           "DROP TABLE t",
           "EXPLAIN ANALYZE INSERT INTO t VALUES (2, 20)",
       }) {
    auto res = sess->Execute(ro_blocked);
    EXPECT_FALSE(res.ok()) << ro_blocked;
    EXPECT_EQ(res.status().sql_state(), SqlState::READ_ONLY_SQL_TRANSACTION)
        << ro_blocked;
    EXPECT_EQ(sess->TransactionStatusChar(), 'I') << ro_blocked;
  }

  // Allows SELECT, EXPLAIN INSERT, EXPLAIN ANALYZE SELECT, VACUUM, ANALYZE.
  ASSERT_TRUE(sess->Execute("SELECT * FROM t").ok());
  ASSERT_TRUE(sess->Execute("EXPLAIN INSERT INTO t VALUES (2, 20)").ok());
  ASSERT_TRUE(sess->Execute("EXPLAIN ANALYZE SELECT * FROM t").ok());
  ASSERT_TRUE(sess->Execute("VACUUM").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE t").ok());

  // BEGIN READ WRITE overrides session READ ONLY default.
  ASSERT_TRUE(sess->Execute("BEGIN READ WRITE").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO t VALUES (2, 20)").ok());
  ASSERT_TRUE(sess->Execute("COMMIT").ok());
  EXPECT_EQ(QueryIntIds(sess.get(), "SELECT id FROM t ORDER BY id"),
            (std::vector<int32_t>{1, 2}));

  // Bare BEGIN still inherits session READ ONLY default.
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  EXPECT_EQ(
      sess->Execute("INSERT INTO t VALUES (3, 30)").status().sql_state(),
      SqlState::READ_ONLY_SQL_TRANSACTION);
  ASSERT_TRUE(sess->Execute("ROLLBACK").ok());

  // 4. Transactional GUC rollback of SET SESSION CHARACTERISTICS:
  ASSERT_TRUE(sess->Execute(
                      "SET SESSION CHARACTERISTICS AS TRANSACTION READ WRITE")
                  .ok());

  // Inside BEGIN ... ROLLBACK, session default reverts to READ WRITE.
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(sess->Execute(
                      "SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
                  .ok());
  // Does not alter the already-active READ WRITE transaction.
  ASSERT_TRUE(sess->Execute("INSERT INTO t VALUES (3, 30)").ok());
  ASSERT_TRUE(sess->Execute("ROLLBACK").ok());
  // Session default reverted to READ WRITE, so auto-commit INSERT succeeds.
  ASSERT_TRUE(sess->Execute("INSERT INTO t VALUES (4, 40)").ok());

  // Inside SAVEPOINT ... ROLLBACK TO, session default also reverts cleanly.
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(sess->Execute("SAVEPOINT sp_guc").ok());
  ASSERT_TRUE(sess->Execute(
                      "SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
                  .ok());
  ASSERT_TRUE(sess->Execute("ROLLBACK TO sp_guc").ok());
  ASSERT_TRUE(sess->Execute("COMMIT").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO t VALUES (5, 50)").ok());

  // Committed SET SESSION CHARACTERISTICS persists after COMMIT.
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(sess->Execute(
                      "SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
                  .ok());
  ASSERT_TRUE(sess->Execute("COMMIT").ok());
  EXPECT_EQ(
      sess->Execute("INSERT INTO t VALUES (6, 60)").status().sql_state(),
      SqlState::READ_ONLY_SQL_TRANSACTION);

  ASSERT_TRUE(sess->Execute(
                      "SET SESSION CHARACTERISTICS AS TRANSACTION READ WRITE")
                  .ok());
}

TEST(TxnSavepointReadOnlyTest, CommitAndRollbackAndChain) {
  ScopedTempDir tmp("rocksql_and_chain_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();
  auto other = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE c (id INT PRIMARY KEY, v INT NOT NULL)").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO c VALUES (1, 10)").ok());

  // 1. COMMIT AND CHAIN / ROLLBACK AND CHAIN in IDLE -> 25P01.
  EXPECT_EQ(sess->Execute("COMMIT AND CHAIN").status().sql_state(),
            SqlState::NO_ACTIVE_SQL_TRANSACTION);
  EXPECT_EQ(sess->TransactionStatusChar(), 'I');

  EXPECT_EQ(sess->Execute("ROLLBACK AND CHAIN").status().sql_state(),
            SqlState::NO_ACTIVE_SQL_TRANSACTION);
  EXPECT_EQ(sess->TransactionStatusChar(), 'I');

  // 2. Inherit explicit READ COMMITTED + READ ONLY across COMMIT AND CHAIN,
  //    ROLLBACK AND CHAIN (in 'E'), and COMMIT AND CHAIN (in 'E' -> "ROLLBACK").
  ASSERT_TRUE(
      sess->Execute("BEGIN ISOLATION LEVEL READ COMMITTED, READ ONLY").ok());
  EXPECT_EQ(sess->TransactionStatusChar(), 'T');
  ASSERT_TRUE(sess->Execute("SELECT * FROM c").ok());

  auto cc1 = sess->Execute("COMMIT AND CHAIN");
  ASSERT_TRUE(cc1.ok()) << cc1.status().message();
  EXPECT_EQ(cc1.value()[0].command_tag, "COMMIT");
  EXPECT_EQ(sess->TransactionStatusChar(), 'T');

  // Chained txn is READ COMMITTED (observes concurrent commit) and READ ONLY.
  ASSERT_TRUE(other->Execute("UPDATE c SET v = 20 WHERE id = 1").ok());
  EXPECT_EQ(sess->Execute("SELECT v FROM c WHERE id = 1")
                .value()[0]
                .rows[0][0]
                .GetInt4(),
            20);
  EXPECT_EQ(
      sess->Execute("INSERT INTO c VALUES (2, 20)").status().sql_state(),
      SqlState::READ_ONLY_SQL_TRANSACTION);
  EXPECT_EQ(sess->TransactionStatusChar(), 'E');

  // ROLLBACK AND CHAIN in 'E' recovers to 'T' with "ROLLBACK" and keeps READ ONLY.
  auto rc1 = sess->Execute("ROLLBACK AND CHAIN");
  ASSERT_TRUE(rc1.ok()) << rc1.status().message();
  EXPECT_EQ(rc1.value()[0].command_tag, "ROLLBACK");
  EXPECT_EQ(sess->TransactionStatusChar(), 'T');
  EXPECT_EQ(
      sess->Execute("INSERT INTO c VALUES (2, 20)").status().sql_state(),
      SqlState::READ_ONLY_SQL_TRANSACTION);
  EXPECT_EQ(sess->TransactionStatusChar(), 'E');

  // COMMIT AND CHAIN in 'E' emits "ROLLBACK" and still chains into 'T' with READ ONLY.
  auto cc_err = sess->Execute("COMMIT AND CHAIN");
  ASSERT_TRUE(cc_err.ok()) << cc_err.status().message();
  EXPECT_EQ(cc_err.value()[0].command_tag, "ROLLBACK");
  EXPECT_EQ(sess->TransactionStatusChar(), 'T');
  EXPECT_EQ(
      sess->Execute("INSERT INTO c VALUES (2, 20)").status().sql_state(),
      SqlState::READ_ONLY_SQL_TRANSACTION);
  ASSERT_TRUE(sess->Execute("ROLLBACK").ok());
  EXPECT_EQ(sess->TransactionStatusChar(), 'I');

  // ROLLBACK AND CHAIN in 'T' discards buffered writes, returns "ROLLBACK",
  // and keeps the active READ COMMITTED + READ WRITE characteristics.
  ASSERT_TRUE(
      sess->Execute("BEGIN ISOLATION LEVEL READ COMMITTED, READ WRITE").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO c VALUES (99, 99)").ok());
  auto rc_active = sess->Execute("ROLLBACK AND CHAIN");
  ASSERT_TRUE(rc_active.ok()) << rc_active.status().message();
  EXPECT_EQ(rc_active.value()[0].command_tag, "ROLLBACK");
  EXPECT_EQ(sess->TransactionStatusChar(), 'T');
  EXPECT_TRUE(
      sess->Execute("SELECT id FROM c WHERE id = 99").value()[0].rows.empty());
  ASSERT_TRUE(sess->Execute("COMMIT").ok());
  EXPECT_EQ(sess->TransactionStatusChar(), 'I');

  // 3. COMMIT AND CHAIN hitting commit-time conflict (`23505` on concurrent
  //    duplicate INSERT) aborts cleanly to 'I' (no chained txn).
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO c VALUES (50, 100)").ok());
  ASSERT_TRUE(other->Execute("INSERT INTO c VALUES (50, 200)").ok());

  auto cc_conflict = sess->Execute("COMMIT AND CHAIN");
  EXPECT_FALSE(cc_conflict.ok());
  EXPECT_EQ(cc_conflict.status().sql_state(), SqlState::UNIQUE_VIOLATION);
  EXPECT_EQ(sess->TransactionStatusChar(), 'I');

  // Confirm we are truly in IDLE (BEGIN succeeds without 25001).
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(sess->Execute("ROLLBACK").ok());

  // 4. DDL fairness: Session A looping COMMIT AND CHAIN must NOT starve
  //    Session B issuing CREATE TABLE t_fair (SharedGate unlocks & re-acquires).
  auto sess_a = db->CreateSession();
  auto sess_b = db->CreateSession();
  ASSERT_TRUE(sess_a->Execute("BEGIN").ok());

  std::atomic<bool> stop_a{false};
  std::atomic<int> chain_iters{0};
  std::thread thread_a([&]() {
    while (!stop_a.load(std::memory_order_acquire)) {
      auto st = sess_a->Execute("COMMIT AND CHAIN");
      if (!st.ok()) {
        ADD_FAILURE() << "COMMIT AND CHAIN failed: " << st.status().message();
        break;
      }
      chain_iters.fetch_add(1, std::memory_order_release);
    }
  });

  while (chain_iters.load(std::memory_order_acquire) < 5) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  const auto ddl_start = std::chrono::steady_clock::now();
  auto ddl_res = sess_b->Execute("CREATE TABLE t_fair (id INT PRIMARY KEY)");
  const auto ddl_elapsed =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now() - ddl_start);

  ASSERT_TRUE(ddl_res.ok()) << ddl_res.status().message();
  EXPECT_LT(ddl_elapsed.count(), 2000);

  stop_a.store(true, std::memory_order_release);
  thread_a.join();
  ASSERT_TRUE(sess_a->Execute("COMMIT").ok());
}

TEST(TxnSavepointReadOnlyTest, ExtendedQuerySavepointRecoveryAndPortals) {
  ScopedTempDir tmp("rocksql_ext_sp_portal_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE p (id INT PRIMARY KEY, v INT NOT NULL)").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO p VALUES (1, 10), (2, 20)").ok());

  ASSERT_TRUE(sess->Parse("sel", "SELECT v FROM p WHERE id = $1", {}).ok());
  ASSERT_TRUE(sess->Parse("ins", "INSERT INTO p VALUES ($1, $2)", {}).ok());

  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  EXPECT_EQ(sess->TransactionStatusChar(), 'T');

  // Portal p_before opened BEFORE SAVEPOINT sp1.
  ASSERT_TRUE(sess->Bind("p_before", "sel", {}, {"1"}, {}).ok());
  ASSERT_TRUE(sess->Execute("SAVEPOINT sp1").ok());

  // Portal p_after opened AFTER SAVEPOINT sp1.
  ASSERT_TRUE(sess->Bind("p_after", "sel", {}, {"2"}, {}).ok());

  // Insert row 3, then cause FAILED_TXN via duplicate key on row 1.
  ASSERT_TRUE(sess->Bind("", "ins", {}, {"3", "30"}, {}).ok());
  ASSERT_TRUE(sess->ExecutePortal("", 0).ok());

  ASSERT_TRUE(sess->Bind("", "ins", {}, {"1", "999"}, {}).ok());
  auto dup_res = sess->ExecutePortal("", 0);
  EXPECT_FALSE(dup_res.ok());
  EXPECT_EQ(dup_res.status().sql_state(), SqlState::UNIQUE_VIOLATION);
  EXPECT_EQ(sess->TransactionStatusChar(), 'E');

  // Parse/Bind/ExecutePortal for non-recovery stmts rejected with 25P02.
  EXPECT_EQ(sess->Parse("s_fail", "SELECT 1", {}).sql_state(),
            SqlState::IN_FAILED_SQL_TRANSACTION);
  EXPECT_EQ(sess->Bind("p_fail", "sel", {}, {"1"}, {}).sql_state(),
            SqlState::IN_FAILED_SQL_TRANSACTION);
  EXPECT_EQ(sess->ExecutePortal("p_before", 0).status().sql_state(),
            SqlState::IN_FAILED_SQL_TRANSACTION);

  // Extended Query ROLLBACK TO SAVEPOINT sp1 recovers 'E' -> 'T', keeps
  // p_before intact, and drops p_after (and p_rb itself cleanly without UAF).
  ASSERT_TRUE(sess->Parse("rb_sp", "ROLLBACK TO SAVEPOINT sp1", {}).ok());
  ASSERT_TRUE(sess->Bind("p_rb", "rb_sp", {}, {}, {}).ok());
  auto rb_exec = sess->ExecutePortal("p_rb", 0);
  ASSERT_TRUE(rb_exec.ok()) << rb_exec.status().message();
  EXPECT_EQ(rb_exec.value().command_tag, "ROLLBACK");
  EXPECT_FALSE(rb_exec.value().suspended);
  EXPECT_EQ(sess->TransactionStatusChar(), 'T');

  // p_before is still describable and executable!
  auto desc_before = sess->DescribePortal("p_before");
  ASSERT_TRUE(desc_before.ok()) << desc_before.status().message();
  EXPECT_TRUE(desc_before.value().returns_rows);

  auto exec_before = sess->ExecutePortal("p_before", 0);
  ASSERT_TRUE(exec_before.ok()) << exec_before.status().message();
  ASSERT_EQ(exec_before.value().rows.size(), 1u);
  EXPECT_EQ(exec_before.value().rows[0][0].GetInt4(), 10);

  // p_after was closed by ROLLBACK TO SAVEPOINT sp1 -> 34000 on DescribePortal.
  EXPECT_EQ(sess->DescribePortal("p_after").status().sql_state(),
            SqlState::INVALID_CURSOR_NAME);
  EXPECT_EQ(sess->TransactionStatusChar(), 'E');

  // Recover again via ROLLBACK TO SAVEPOINT sp1, verify row 3 was rolled back,
  // then COMMIT AND CHAIN via Extended Query clears portals and stays 'T'.
  ASSERT_TRUE(sess->Bind("p_rb", "rb_sp", {}, {}, {}).ok());
  ASSERT_TRUE(sess->ExecutePortal("p_rb", 0).ok());
  EXPECT_EQ(sess->TransactionStatusChar(), 'T');
  EXPECT_EQ(QueryIntIds(sess.get(), "SELECT id FROM p ORDER BY id"),
            (std::vector<int32_t>{1, 2}));

  ASSERT_TRUE(sess->Parse("cc", "COMMIT AND CHAIN", {}).ok());
  ASSERT_TRUE(sess->Bind("p_cc", "cc", {}, {}, {}).ok());
  auto cc_exec = sess->ExecutePortal("p_cc", 0);
  ASSERT_TRUE(cc_exec.ok()) << cc_exec.status().message();
  EXPECT_EQ(cc_exec.value().command_tag, "COMMIT");
  EXPECT_FALSE(cc_exec.value().suspended);
  EXPECT_EQ(sess->TransactionStatusChar(), 'T');

  // p_before was cleared by COMMIT AND CHAIN (34000, transitions 'T' -> 'E').
  EXPECT_EQ(sess->DescribePortal("p_before").status().sql_state(),
            SqlState::INVALID_CURSOR_NAME);
  EXPECT_EQ(sess->TransactionStatusChar(), 'E');

  // Extended Query COMMIT AND CHAIN in FAILED_TXN returns "ROLLBACK" and stays 'T'.
  ASSERT_TRUE(sess->Bind("p_cc_err", "cc", {}, {}, {}).ok());
  auto cc_err_exec = sess->ExecutePortal("p_cc_err", 0);
  ASSERT_TRUE(cc_err_exec.ok()) << cc_err_exec.status().message();
  EXPECT_EQ(cc_err_exec.value().command_tag, "ROLLBACK");
  EXPECT_EQ(sess->TransactionStatusChar(), 'T');

  // RELEASE SAVEPOINT clamps surviving portals' savepoint depths so a new
  // sibling savepoint rollback does not drop portals bound before it.
  ASSERT_TRUE(sess->Execute("SAVEPOINT s_outer").ok());
  ASSERT_TRUE(sess->Execute("SAVEPOINT s_inner").ok());
  ASSERT_TRUE(sess->Bind("p_mid", "sel", {}, {"1"}, {}).ok());
  ASSERT_TRUE(sess->Execute("RELEASE SAVEPOINT s_inner").ok());
  ASSERT_TRUE(sess->Execute("SAVEPOINT s_new").ok());
  ASSERT_TRUE(sess->Bind("p_new", "sel", {}, {"2"}, {}).ok());
  ASSERT_TRUE(sess->Execute("ROLLBACK TO SAVEPOINT s_new").ok());
  ASSERT_TRUE(sess->DescribePortal("p_mid").ok());
  EXPECT_EQ(sess->DescribePortal("p_new").status().sql_state(),
            SqlState::INVALID_CURSOR_NAME);
  ASSERT_TRUE(sess->Execute("ROLLBACK TO SAVEPOINT s_outer").ok());
  EXPECT_EQ(sess->DescribePortal("p_mid").status().sql_state(),
            SqlState::INVALID_CURSOR_NAME);

  ASSERT_TRUE(sess->Execute("ROLLBACK").ok());
  EXPECT_EQ(sess->TransactionStatusChar(), 'I');
}
