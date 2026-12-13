// =============================================================================
// tests/integration/session_timeouts_activity_test.cpp — Tests
// =============================================================================
//
// Embedded integration tests for Task 3:
//   1. Transactional GUCs (`SET`/`SET LOCAL`/`SHOW`/`RESET`/`RESET ALL`),
//      savepoint rollback/release, startup `DbConfig` + `SessionInitInfo`
//      baselines, read-only GUC rejections (`0A000`), unknown GUCs (`42704`),
//      invalid durations (`22023`), and Extended Query `SHOW`/`SET`.
//   2. `statement_timeout` interrupting `pg_sleep`, CPU-bound multi-way cross
//      joins, and DDL blocked on `Catalog::schema_lock_` (`57014`), plus
//      `IN_TXN -> FAILED_TXN` (`'E'`) recovery and intra-batch GUC changes.
//   3. Embedded `idle_in_transaction_session_timeout` (`25P03`) across Simple &
//      Extended Query, releasing MVCC snapshots and `schema_lock_`.
//   4. Live `pg_catalog.pg_stat_activity`, `pg_backend_pid()`,
//      `pg_cancel_backend(pid)`, and `pg_terminate_backend(pid)` (`57P01`).
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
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

// Polls `pg_stat_activity` from `observer` until `target_pid` enters `state`
// (bounded to 3s so broken code fails loudly instead of hanging forever).
bool WaitForSessionState(Session* observer, uint32_t target_pid,
                         std::string_view expected_state) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(3);
  const std::string sql =
      "SELECT state FROM pg_catalog.pg_stat_activity WHERE pid = " +
      std::to_string(target_pid);
  while (std::chrono::steady_clock::now() < deadline) {
    auto res = observer->Execute(sql);
    if (res.ok() && !res.value().empty() && !res.value()[0].rows.empty()) {
      const std::string& st = res.value()[0].rows[0][0].GetText();
      if (st == expected_state) {
        return true;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return false;
}

TEST(SessionTimeoutsActivityTest, TransactionalGucLifecycleAndBaseline) {
  ScopedTempDir tmp("rocksql_p13_guc_lifecycle_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.statement_timeout_ms = 2500;
  cfg.idle_in_transaction_timeout_ms = 4000;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession(SessionInitInfo{
      /*conn_id=*/0,
      /*secret_key=*/0,
      /*user=*/"alice",
      /*database=*/"appdb",
      /*application_name=*/"init_app",
      /*client_addr=*/"10.1.2.3",
  });

  // 1. Startup `DbConfig` + `SessionInitInfo` baselines & read-only SHOWs.
  EXPECT_GE(sess->conn_id(), 1'000'000u);
  EXPECT_EQ(ShowOne(sess.get(), "statement_timeout"), "2500ms");
  EXPECT_EQ(ShowOne(sess.get(), "idle_in_transaction_session_timeout"), "4s");
  EXPECT_EQ(ShowOne(sess.get(), "application_name"), "init_app");
  EXPECT_EQ(ShowOne(sess.get(), "server_version"), "16.0 (RockSQL)");
  EXPECT_EQ(ShowOne(sess.get(), "transaction_isolation"), "repeatable read");
  EXPECT_EQ(ShowOne(sess.get(), "transaction_read_only"), "off");
  EXPECT_EQ(ShowOne(sess.get(), "default_transaction_isolation"),
            "repeatable read");
  EXPECT_EQ(ShowOne(sess.get(), "default_transaction_read_only"), "off");

  // 2. IDLE `SET LOCAL` returns `"SET"` without persisting; `SET` persists.
  EXPECT_EQ(MustExecOne(sess.get(), "SET LOCAL statement_timeout = '75ms'")
                .command_tag,
            "SET");
  EXPECT_EQ(ShowOne(sess.get(), "statement_timeout"), "2500ms");

  EXPECT_EQ(
      MustExecOne(sess.get(), "SET statement_timeout = '3s'").command_tag,
      "SET");
  EXPECT_EQ(ShowOne(sess.get(), "statement_timeout"), "3s");

  // 3. `SET`/`RESET`/`SHOW` are allowed inside `READ ONLY` transactions, and
  //    `SAVEPOINT`/`ROLLBACK TO`/`RELEASE`/`COMMIT` handle `SET` vs `SET LOCAL`.
  ASSERT_TRUE(
      sess->Execute("BEGIN ISOLATION LEVEL READ COMMITTED, READ ONLY").ok());
  EXPECT_EQ(ShowOne(sess.get(), "transaction_isolation"), "read committed");
  EXPECT_EQ(ShowOne(sess.get(), "transaction_read_only"), "on");

  ASSERT_TRUE(sess->Execute("SET statement_timeout = '120ms'").ok());
  ASSERT_TRUE(sess->Execute("SET LOCAL application_name = 'local_app'").ok());
  ASSERT_TRUE(sess->Execute("SAVEPOINT sp1").ok());
  ASSERT_TRUE(sess->Execute("SET statement_timeout = '5s'").ok());
  ASSERT_TRUE(sess->Execute("SET application_name = 'sp1_app'").ok());
  EXPECT_EQ(ShowOne(sess.get(), "statement_timeout"), "5s");
  EXPECT_EQ(ShowOne(sess.get(), "application_name"), "sp1_app");

  ASSERT_TRUE(sess->Execute("ROLLBACK TO sp1").ok());
  EXPECT_EQ(ShowOne(sess.get(), "statement_timeout"), "120ms");
  EXPECT_EQ(ShowOne(sess.get(), "application_name"), "local_app");

  ASSERT_TRUE(sess->Execute("SAVEPOINT sp2").ok());
  ASSERT_TRUE(sess->Execute("SET LOCAL statement_timeout = '9s'").ok());
  ASSERT_TRUE(sess->Execute("RELEASE sp2").ok());
  EXPECT_EQ(ShowOne(sess.get(), "statement_timeout"), "9s");

  // `COMMIT` keeps `SET statement_timeout = '120ms'` while discarding
  // `SET LOCAL statement_timeout = '9s'` and `SET LOCAL application_name`.
  ASSERT_TRUE(sess->Execute("COMMIT").ok());
  EXPECT_EQ(ShowOne(sess.get(), "statement_timeout"), "120ms");
  EXPECT_EQ(ShowOne(sess.get(), "application_name"), "init_app");
  EXPECT_EQ(sess->activity()->Snapshot().application_name, "init_app");

  // 4. Full `ROLLBACK` reverts both `SET` and `SET LOCAL` mutations made in txn.
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(sess->Execute("SET statement_timeout = '999ms'").ok());
  ASSERT_TRUE(sess->Execute("SET application_name = 'rolled_back_app'").ok());
  EXPECT_EQ(sess->activity()->Snapshot().application_name, "rolled_back_app");
  ASSERT_TRUE(sess->Execute("ROLLBACK").ok());
  EXPECT_EQ(ShowOne(sess.get(), "statement_timeout"), "120ms");
  EXPECT_EQ(ShowOne(sess.get(), "application_name"), "init_app");
  EXPECT_EQ(sess->activity()->Snapshot().application_name, "init_app");

  // 5. `RESET ALL` resets all writable GUCs to `reset_gucs_` AND resets
  //    `session_default_txn_chars_`, participating in savepoint rollback.
  ASSERT_TRUE(
      sess->Execute(
              "SET statement_timeout = '111ms';"
              "SET idle_in_transaction_session_timeout = '222ms';"
              "SET application_name = 'changed';"
              "SET SESSION CHARACTERISTICS AS TRANSACTION ISOLATION LEVEL READ "
              "COMMITTED, READ ONLY;")
          .ok());
  ASSERT_TRUE(sess->Execute("BEGIN; SAVEPOINT s; RESET ALL;").ok());
  EXPECT_EQ(ShowOne(sess.get(), "statement_timeout"), "2500ms");
  EXPECT_EQ(ShowOne(sess.get(), "idle_in_transaction_session_timeout"), "4s");
  EXPECT_EQ(ShowOne(sess.get(), "application_name"), "init_app");
  EXPECT_EQ(ShowOne(sess.get(), "default_transaction_isolation"),
            "repeatable read");
  EXPECT_EQ(ShowOne(sess.get(), "default_transaction_read_only"), "off");

  ASSERT_TRUE(sess->Execute("ROLLBACK TO s").ok());
  EXPECT_EQ(ShowOne(sess.get(), "statement_timeout"), "111ms");
  EXPECT_EQ(ShowOne(sess.get(), "idle_in_transaction_session_timeout"),
            "222ms");
  EXPECT_EQ(ShowOne(sess.get(), "application_name"), "changed");
  EXPECT_EQ(ShowOne(sess.get(), "default_transaction_isolation"),
            "read committed");
  EXPECT_EQ(ShowOne(sess.get(), "default_transaction_read_only"), "on");
  ASSERT_TRUE(sess->Execute("ROLLBACK").ok());

  QueryResult reset_all = MustExecOne(sess.get(), "RESET ALL");
  EXPECT_EQ(reset_all.command_tag, "RESET");
  EXPECT_EQ(ShowOne(sess.get(), "statement_timeout"), "2500ms");
  EXPECT_EQ(ShowOne(sess.get(), "idle_in_transaction_session_timeout"), "4s");
  EXPECT_EQ(ShowOne(sess.get(), "application_name"), "init_app");
  EXPECT_EQ(ShowOne(sess.get(), "default_transaction_isolation"),
            "repeatable read");
  EXPECT_EQ(ShowOne(sess.get(), "default_transaction_read_only"), "off");

  // `SET ... TO DEFAULT` ("SET") vs `RESET <name>` ("RESET").
  ASSERT_TRUE(sess->Execute("SET statement_timeout = '1s'").ok());
  EXPECT_EQ(
      MustExecOne(sess.get(), "SET statement_timeout TO DEFAULT").command_tag,
      "SET");
  EXPECT_EQ(ShowOne(sess.get(), "statement_timeout"), "2500ms");

  ASSERT_TRUE(sess->Execute("SET application_name = 'temp_name'").ok());
  EXPECT_EQ(
      MustExecOne(sess.get(), "RESET application_name").command_tag, "RESET");
  EXPECT_EQ(ShowOne(sess.get(), "application_name"), "init_app");

  // 6. Read-only (`0A000`), unknown (`42704`), invalid duration (`22023`), and
  //    `FAILED_TXN` (`25P02`) rejections.
  for (const char* ro_sql : {"SET server_version = '17.0'",
                             "RESET transaction_isolation",
                             "SET transaction_read_only = 'on'",
                             "RESET default_transaction_isolation",
                             "SET default_transaction_read_only = 'on'"}) {
    auto res = sess->Execute(ro_sql);
    EXPECT_FALSE(res.ok()) << ro_sql;
    EXPECT_EQ(res.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED)
        << ro_sql;
  }

  for (const char* unk_sql :
       {"SET nonexistent_guc_param = '64MB'", "SHOW nonexistent_guc_param",
        "RESET nonexistent_guc_param"}) {
    auto res = sess->Execute(unk_sql);
    EXPECT_FALSE(res.ok()) << unk_sql;
    EXPECT_EQ(res.status().sql_state(), SqlState::UNDEFINED_OBJECT) << unk_sql;
  }

  for (const char* bad_dur :
       {"SET statement_timeout = -1", "SET statement_timeout = 1.5",
        "SET statement_timeout = '10us'", "SET statement_timeout = '25d'",
        "SET statement_timeout = ''",
        "SET LOCAL idle_in_transaction_session_timeout = -5"}) {
    auto res = sess->Execute(bad_dur);
    EXPECT_FALSE(res.ok()) << bad_dur;
    EXPECT_EQ(res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE)
        << bad_dur;
  }

  // `FAILED_TXN` rejects `SET`/`SHOW`/`RESET` with `25P02`.
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  EXPECT_EQ(sess->Execute("SET statement_timeout = -1").status().sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(sess->TransactionStatusChar(), 'E');
  EXPECT_EQ(sess->Execute("SHOW statement_timeout").status().sql_state(),
            SqlState::IN_FAILED_SQL_TRANSACTION);
  EXPECT_EQ(sess->Execute("SET application_name = 'x'").status().sql_state(),
            SqlState::IN_FAILED_SQL_TRANSACTION);
  EXPECT_EQ(sess->Execute("RESET ALL").status().sql_state(),
            SqlState::IN_FAILED_SQL_TRANSACTION);
  ASSERT_TRUE(sess->Execute("ROLLBACK").ok());

  // 7. Extended Query `Parse`/`DescribeStatement`/`Bind`/`DescribePortal`/
  //    `ExecutePortal` for `SET` and `SHOW`.
  ASSERT_TRUE(
      sess->Parse("st_set", "SET statement_timeout = '777ms'", {}).ok());
  auto set_desc = sess->DescribeStatement("st_set");
  ASSERT_TRUE(set_desc.ok());
  EXPECT_FALSE(set_desc.value().returns_rows);
  EXPECT_TRUE(set_desc.value().columns.empty());
  ASSERT_TRUE(sess->BindText("p_set", "st_set", {}).ok());
  auto set_pdesc = sess->DescribePortal("p_set");
  ASSERT_TRUE(set_pdesc.ok());
  EXPECT_FALSE(set_pdesc.value().returns_rows);
  auto set_exec = sess->ExecutePortal("p_set", 0);
  ASSERT_TRUE(set_exec.ok());
  EXPECT_EQ(set_exec.value().command_tag, "SET");

  ASSERT_TRUE(sess->Parse("st_show", "SHOW statement_timeout", {}).ok());
  auto show_desc = sess->DescribeStatement("st_show");
  ASSERT_TRUE(show_desc.ok());
  EXPECT_TRUE(show_desc.value().returns_rows);
  ASSERT_EQ(show_desc.value().columns.size(), 1u);
  EXPECT_EQ(show_desc.value().columns[0].name, "statement_timeout");
  EXPECT_EQ(show_desc.value().columns[0].type, LogicalType{TypeId::TEXT});

  ASSERT_TRUE(sess->BindText("p_show", "st_show", {}).ok());
  auto show_pdesc = sess->DescribePortal("p_show");
  ASSERT_TRUE(show_pdesc.ok());
  EXPECT_TRUE(show_pdesc.value().returns_rows);
  ASSERT_EQ(show_pdesc.value().columns.size(), 1u);

  auto show_exec = sess->ExecutePortal("p_show", 0);
  ASSERT_TRUE(show_exec.ok());
  EXPECT_EQ(show_exec.value().command_tag, "SHOW");
  ASSERT_EQ(show_exec.value().rows.size(), 1u);
  EXPECT_EQ(show_exec.value().rows[0][0].GetText(), "777ms");
}

TEST(SessionTimeoutsActivityTest,
     StatementTimeoutInterruptsSleepCrossJoinAndBlockedDdl) {
  ScopedTempDir tmp("rocksql_p13_stmt_timeout_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();
  auto peer = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE items (id INT PRIMARY KEY, v INT)").ok());

  // 1. `pg_sleep` edge cases: NULL -> NULL, <= 0 / NaN -> "", +inf -> 22023.
  {
    QueryResult edge = MustExecOne(
        sess.get(),
        "SELECT pg_sleep(NULL), pg_sleep(0), pg_sleep(-2.5), "
        "       pg_sleep('NaN'::float8), pg_sleep(0.005)");
    ASSERT_EQ(edge.rows.size(), 1u);
    EXPECT_TRUE(edge.rows[0][0].IsNull());
    EXPECT_EQ(edge.rows[0][1].GetText(), "");
    EXPECT_EQ(edge.rows[0][2].GetText(), "");
    EXPECT_EQ(edge.rows[0][3].GetText(), "");
    EXPECT_EQ(edge.rows[0][4].GetText(), "");

    auto inf_res = sess->Execute("SELECT pg_sleep('Infinity'::float8)");
    EXPECT_FALSE(inf_res.ok());
    EXPECT_EQ(inf_res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
  }

  // 2. Intra-batch `SET statement_timeout = '40ms'; SELECT pg_sleep(5);`
  //    arms `40ms` on the second statement and aborts cleanly with `57014`.
  {
    const auto t0 = std::chrono::steady_clock::now();
    auto res =
        sess->Execute("SET statement_timeout = '40ms'; SELECT pg_sleep(5);");
    const auto elapsed = std::chrono::steady_clock::now() - t0;
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::QUERY_CANCELED);
    EXPECT_NE(res.status().message().find("statement timeout"),
              std::string::npos);
    EXPECT_LT(elapsed, std::chrono::milliseconds(500));
    EXPECT_EQ(sess->TransactionStatusChar(), 'I');
  }

  // 3. CPU-bound multi-way cross-join (`5000 x 5000 = 25M` pairs) aborts
  //    promptly at `40ms` -> `57014`.
  {
    const auto t0 = std::chrono::steady_clock::now();
    auto res = sess->Execute(
        "SELECT COUNT(*) "
        "FROM generate_series(1, 5000) AS a(x) "
        "CROSS JOIN generate_series(1, 5000) AS b(y) "
        "WHERE a.x + b.y = -1");
    const auto elapsed = std::chrono::steady_clock::now() - t0;
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::QUERY_CANCELED);
    EXPECT_LT(elapsed, std::chrono::milliseconds(500));
  }

  // 4. Explicit transaction `IN_TXN -> FAILED_TXN` ('E') on timeout, and clean
  //    recovery via `ROLLBACK` and `ROLLBACK TO SAVEPOINT`.
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO items VALUES (1, 100)").ok());
  ASSERT_TRUE(sess->Execute("SAVEPOINT sp_before_sleep").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO items VALUES (2, 200)").ok());

  auto timed_out = sess->Execute("SELECT pg_sleep(5)");
  EXPECT_FALSE(timed_out.ok());
  EXPECT_EQ(timed_out.status().sql_state(), SqlState::QUERY_CANCELED);
  EXPECT_EQ(sess->TransactionStatusChar(), 'E');

  ASSERT_TRUE(sess->Execute("ROLLBACK TO sp_before_sleep").ok());
  EXPECT_EQ(sess->TransactionStatusChar(), 'T');
  ASSERT_TRUE(sess->Execute("COMMIT").ok());
  EXPECT_EQ(sess->TransactionStatusChar(), 'I');

  QueryResult after_sp = MustExecOne(sess.get(), "SELECT id FROM items");
  ASSERT_EQ(after_sp.rows.size(), 1u);
  EXPECT_EQ(after_sp.rows[0][0].GetInt4(), 1);

  // 5. Same-table DDL (`CREATE INDEX ... ON items`, `ShareRowExclusiveLock`)
  //    blocked on `items` `RowExclusiveLock` MDL held by `peer`'s open DML
  //    transaction times out promptly at `40ms` (`57014`) and succeeds once
  //    `peer` commits.
  ASSERT_TRUE(
      peer->Execute("BEGIN; UPDATE items SET v = v WHERE id = 1;").ok());
  {
    const auto t0 = std::chrono::steady_clock::now();
    auto ddl_res =
        sess->Execute("CREATE INDEX idx_blocked_items ON items (id)");
    const auto elapsed = std::chrono::steady_clock::now() - t0;
    EXPECT_FALSE(ddl_res.ok());
    EXPECT_EQ(ddl_res.status().sql_state(), SqlState::QUERY_CANCELED);
    EXPECT_LT(elapsed, std::chrono::milliseconds(500));
  }

  ASSERT_TRUE(peer->Execute("COMMIT").ok());
  ASSERT_TRUE(
      sess->Execute("CREATE INDEX idx_blocked_items ON items (id)").ok());
}

TEST(SessionTimeoutsActivityTest,
     EmbeddedIdleInTransactionTimeoutReleasesLocksAndWatermark) {
  ScopedTempDir tmp("rocksql_p13_idle_in_txn_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();

  ASSERT_TRUE(s1->Execute("CREATE TABLE t (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO t VALUES (1, 10)").ok());

  // 1. Simple Query idle-in-transaction timeout (`25P03`) aborts txn, releases
  //    `OldestActiveReadTs()` & `txn_schema_lock_`, and marks session terminated.
  ASSERT_TRUE(
      s1->Execute("SET idle_in_transaction_session_timeout = '60ms'").ok());
  ASSERT_TRUE(s1->Execute("BEGIN; UPDATE t SET v = 99 WHERE id = 1;").ok());
  EXPECT_EQ(s1->TransactionStatusChar(), 'T');
  EXPECT_NE(db->txn_manager()->OldestActiveReadTs(),
            db->txn_manager()->CurrentTimestamp() + 1);

  std::this_thread::sleep_for(std::chrono::milliseconds(100));

  auto expired = s1->Execute("SELECT 1");
  EXPECT_FALSE(expired.ok());
  EXPECT_EQ(expired.status().sql_state(),
            SqlState::IDLE_IN_TRANSACTION_SESSION_TIMEOUT);
  EXPECT_EQ(s1->TransactionStatusChar(), 'I');
  EXPECT_TRUE(s1->activity()->IsTerminated());

  // `s1`'s held table MDL MUST be released so `s2` DDL on `t` succeeds
  // immediately without blocking, and uncommitted update `v = 99` is rolled back.
  ASSERT_TRUE(s2->Execute("CREATE INDEX idx_t_unblock ON t (v)").ok());
  ASSERT_TRUE(s2->Execute("DROP INDEX idx_t_unblock").ok());
  EXPECT_EQ(MustExecOne(s2.get(), "SELECT v FROM t WHERE id = 1")
                .rows[0][0]
                .GetInt4(),
            10);

  // Subsequent calls on the terminated session return `57P01` (`ADMIN_SHUTDOWN`).
  auto after_term = s1->Execute("SELECT 1");
  EXPECT_FALSE(after_term.ok());
  EXPECT_EQ(after_term.status().sql_state(), SqlState::ADMIN_SHUTDOWN);

  // 2. Extended Query keeps idle timer fresh while protocol messages arrive
  //    within timeout, then expires cleanly (`25P03`) after idling past `150ms`.
  auto s3 = db->CreateSession();
  ASSERT_TRUE(
      s3->Execute("SET idle_in_transaction_session_timeout = '150ms'").ok());
  ASSERT_TRUE(s3->Execute("BEGIN").ok());
  ASSERT_TRUE(s3->Parse("q", "SELECT v FROM t WHERE id = 1", {}).ok());
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  ASSERT_TRUE(s3->BindText("p", "q", {}).ok());
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  ASSERT_TRUE(s3->DescribePortal("p").ok());
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  auto exec_ok = s3->ExecutePortal("p", 0);
  ASSERT_TRUE(exec_ok.ok()) << exec_ok.status().message();
  EXPECT_EQ(exec_ok.value().rows[0][0].GetInt4(), 10);

  std::this_thread::sleep_for(std::chrono::milliseconds(220));
  Status bind_expired = s3->BindText("p2", "q", {});
  EXPECT_FALSE(bind_expired.ok());
  EXPECT_EQ(bind_expired.sql_state(),
            SqlState::IDLE_IN_TRANSACTION_SESSION_TIMEOUT);
  EXPECT_EQ(s3->TransactionStatusChar(), 'I');
  ASSERT_TRUE(s2->Execute("CREATE INDEX idx_t_unblock_ext ON t (v)").ok());
  ASSERT_TRUE(s2->Execute("DROP INDEX idx_t_unblock_ext").ok());
}

TEST(SessionTimeoutsActivityTest, PgStatActivityAndBackendControlFunctions) {
  ScopedTempDir tmp("rocksql_p13_stat_activity_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto s1 = db->CreateSession(SessionInitInfo{
      /*conn_id=*/0,
      /*secret_key=*/0,
      /*user=*/"u1",
      /*database=*/"db1",
      /*application_name=*/"app1",
      /*client_addr=*/"127.0.0.1",
  });
  auto s2 = db->CreateSession();

  const uint32_t pid1 = s1->conn_id();
  const uint32_t pid2 = s2->conn_id();
  ASSERT_NE(pid1, pid2);
  ASSERT_TRUE(
      s1->Execute("CREATE TABLE t (id INT PRIMARY KEY, v INT)").ok());

  // 1. `pg_backend_pid()` and self-inspection in `pg_stat_activity`.
  EXPECT_EQ(MustExecOne(s1.get(), "SELECT pg_backend_pid()")
                .rows[0][0]
                .GetInt4(),
            static_cast<int32_t>(pid1));
  EXPECT_EQ(MustExecOne(s2.get(), "SELECT pg_backend_pid()")
                .rows[0][0]
                .GetInt4(),
            static_cast<int32_t>(pid2));

  {
    QueryResult self = MustExecOne(
        s1.get(),
        "SELECT datid, datname, pid, usename, application_name, client_addr, "
        "       backend_start, xact_start, query_start, state_change, state, "
        "       backend_xid, query, backend_xmin "
        "FROM pg_catalog.pg_stat_activity "
        "WHERE pid = pg_backend_pid()");
    ASSERT_EQ(self.rows.size(), 1u);
    EXPECT_EQ(self.rows[0][0].GetInt8(), 16384);
    EXPECT_EQ(self.rows[0][1].GetText(), "db1");
    EXPECT_EQ(self.rows[0][2].GetInt4(), static_cast<int32_t>(pid1));
    EXPECT_EQ(self.rows[0][3].GetText(), "u1");
    EXPECT_EQ(self.rows[0][4].GetText(), "app1");
    EXPECT_EQ(self.rows[0][5].GetText(), "127.0.0.1");
    EXPECT_FALSE(self.rows[0][6].IsNull());
    EXPECT_FALSE(self.rows[0][7].IsNull());  // Active autocommit exposes xact_start
    EXPECT_FALSE(self.rows[0][8].IsNull());
    EXPECT_FALSE(self.rows[0][9].IsNull());
    EXPECT_EQ(self.rows[0][10].GetText(), "active");
    ASSERT_FALSE(self.rows[0][11].IsNull());  // Active autocommit exposes backend_xid
    EXPECT_GT(self.rows[0][11].GetInt8(), 0);
    EXPECT_NE(self.rows[0][12].GetText().find("pg_stat_activity"),
              std::string::npos);
    ASSERT_FALSE(self.rows[0][13].IsNull());  // Active autocommit exposes backend_xmin
    EXPECT_GT(self.rows[0][13].GetInt8(), 0);
  }

  // 2. Peer visibility of `s1` across `idle in transaction`, `aborted`, and `idle`.
  ASSERT_TRUE(s1->Execute("BEGIN; INSERT INTO t VALUES (1, 10);").ok());
  {
    QueryResult peer_view = MustExecOne(
        s2.get(),
        "SELECT state, xact_start, backend_xid, query, client_addr "
        "FROM pg_stat_activity WHERE pid = " +
            std::to_string(pid1));
    ASSERT_EQ(peer_view.rows.size(), 1u);
    EXPECT_EQ(peer_view.rows[0][0].GetText(), "idle in transaction");
    EXPECT_FALSE(peer_view.rows[0][1].IsNull());
    EXPECT_FALSE(peer_view.rows[0][2].IsNull());
    EXPECT_GT(peer_view.rows[0][2].GetInt8(), 0);
    EXPECT_EQ(peer_view.rows[0][3].GetText(), "BEGIN; INSERT INTO t VALUES (1, 10);");
    EXPECT_EQ(peer_view.rows[0][4].GetText(), "127.0.0.1");
  }

  // `s2` has empty `client_addr` -> `NULL` in `pg_stat_activity`.
  {
    QueryResult s2_view = MustExecOne(
        s1.get(),
        "SELECT client_addr, state FROM pg_stat_activity WHERE pid = " +
            std::to_string(pid2));
    ASSERT_EQ(s2_view.rows.size(), 1u);
    EXPECT_TRUE(s2_view.rows[0][0].IsNull());
    EXPECT_EQ(s2_view.rows[0][1].GetText(), "idle");
  }

  // Failing a statement inside `s1`'s txn moves state to
  // `"idle in transaction (aborted)"`.
  EXPECT_EQ(s1->Execute("SELECT 1 / 0").status().sql_state(),
            SqlState::DIVISION_BY_ZERO);
  EXPECT_EQ(MustExecOne(s2.get(),
                        "SELECT state FROM pg_stat_activity WHERE pid = " +
                            std::to_string(pid1))
                .rows[0][0]
                .GetText(),
            "idle in transaction (aborted)");

  ASSERT_TRUE(s1->Execute("ROLLBACK").ok());
  {
    QueryResult idle_view = MustExecOne(
        s2.get(),
        "SELECT state, xact_start, backend_xid, backend_xmin "
        "FROM pg_stat_activity WHERE pid = " +
            std::to_string(pid1));
    ASSERT_EQ(idle_view.rows.size(), 1u);
    EXPECT_EQ(idle_view.rows[0][0].GetText(), "idle");
    EXPECT_TRUE(idle_view.rows[0][1].IsNull());
    EXPECT_TRUE(idle_view.rows[0][2].IsNull());
    EXPECT_TRUE(idle_view.rows[0][3].IsNull());
  }

  // 3. `pg_cancel_backend`: NULL -> NULL, missing PID -> false, idle -> true.
  {
    QueryResult ctl_edge = MustExecOne(
        s1.get(),
        "SELECT pg_cancel_backend(NULL), pg_cancel_backend(999999), "
        "       pg_terminate_backend(NULL), pg_terminate_backend(999999), "
        "       pg_cancel_backend(" +
            std::to_string(pid2) + ")");
    ASSERT_EQ(ctl_edge.rows.size(), 1u);
    EXPECT_TRUE(ctl_edge.rows[0][0].IsNull());
    EXPECT_FALSE(ctl_edge.rows[0][1].GetBool());
    EXPECT_TRUE(ctl_edge.rows[0][2].IsNull());
    EXPECT_FALSE(ctl_edge.rows[0][3].GetBool());
    EXPECT_TRUE(ctl_edge.rows[0][4].GetBool());
  }

  // 4. `pg_cancel_backend(pid1)` cancels concurrent `pg_sleep(5)` (`57014`) and
  //    leaves `s1` healthy for subsequent queries.
  {
    Result<std::vector<QueryResult>> sleep_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    std::chrono::steady_clock::duration elapsed{};
    std::thread worker([&]() {
      const auto t0 = std::chrono::steady_clock::now();
      sleep_res = s1->Execute("SELECT pg_sleep(5)");
      elapsed = std::chrono::steady_clock::now() - t0;
    });

    ASSERT_TRUE(WaitForSessionState(s2.get(), pid1, "active"));
    EXPECT_TRUE(MustExecOne(s2.get(),
                            "SELECT pg_cancel_backend(" + std::to_string(pid1) +
                                ")")
                    .rows[0][0]
                    .GetBool());
    worker.join();

    EXPECT_FALSE(sleep_res.ok());
    EXPECT_EQ(sleep_res.status().sql_state(), SqlState::QUERY_CANCELED);
    EXPECT_NE(sleep_res.status().message().find("user request"),
              std::string::npos);
    EXPECT_LT(elapsed, std::chrono::milliseconds(500));

    // Session `s1` remains completely healthy after user cancel.
    EXPECT_EQ(MustExecOne(s1.get(), "SELECT 42").rows[0][0].GetInt4(), 42);
  }

  // 5. `pg_cancel_backend(pid1)` cancels DDL (`ShareRowExclusiveLock`) blocked
  //    on table `t` `RowExclusiveLock` MDL.
  {
    ASSERT_TRUE(s2->Execute("BEGIN; UPDATE t SET v = v WHERE id = 1;").ok());
    Result<std::vector<QueryResult>> ddl_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    std::thread ddl_worker([&]() {
      ddl_res = s1->Execute("CREATE INDEX idx_cancelled_ddl ON t (v)");
    });

    auto s3 = db->CreateSession();
    ASSERT_TRUE(WaitForSessionState(s3.get(), pid1, "active"));
    EXPECT_TRUE(MustExecOne(s3.get(),
                            "SELECT pg_cancel_backend(" + std::to_string(pid1) +
                                ")")
                    .rows[0][0]
                    .GetBool());
    ddl_worker.join();
    ASSERT_TRUE(s2->Execute("COMMIT").ok());

    EXPECT_FALSE(ddl_res.ok());
    EXPECT_EQ(ddl_res.status().sql_state(), SqlState::QUERY_CANCELED);
  }

  // 6. `pg_terminate_backend` terminates an active query in an explicit txn
  //    (`57P01`) and immediately releases table `t` MDL so `s2` DDL runs.
  {
    Result<std::vector<QueryResult>> term_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    std::thread worker([&]() {
      term_res = s1->Execute("BEGIN; SELECT * FROM t; SELECT pg_sleep(5);");
    });

    ASSERT_TRUE(WaitForSessionState(s2.get(), pid1, "active"));
    EXPECT_TRUE(MustExecOne(s2.get(),
                            "SELECT pg_terminate_backend(" +
                                std::to_string(pid1) + ")")
                    .rows[0][0]
                    .GetBool());
    worker.join();

    EXPECT_FALSE(term_res.ok());
    EXPECT_EQ(term_res.status().sql_state(), SqlState::ADMIN_SHUTDOWN);
    EXPECT_EQ(s1->TransactionStatusChar(), 'I');

    // `s1`'s lock and active txn were released immediately on `57P01`.
    ASSERT_TRUE(
        s2->Execute("CREATE INDEX idx_after_active_term ON t (v)").ok());
    ASSERT_TRUE(s2->Execute("DROP INDEX idx_after_active_term").ok());
    EXPECT_EQ(s1->Execute("SELECT 1").status().sql_state(),
              SqlState::ADMIN_SHUTDOWN);
  }

  // 7. `pg_terminate_backend` on an idle embedded session holding table MDL
  //    causes its next call to return `57P01` and release `t`'s MDL lock,
  //    and destroying a session unregisters it from `pg_stat_activity`.
  {
    auto s_idle = db->CreateSession();
    const uint32_t pid_idle = s_idle->conn_id();
    ASSERT_TRUE(s_idle->Execute("BEGIN; SELECT * FROM t;").ok());

    EXPECT_TRUE(MustExecOne(s2.get(),
                            "SELECT pg_terminate_backend(" +
                                std::to_string(pid_idle) + ")")
                    .rows[0][0]
                    .GetBool());
    EXPECT_EQ(s_idle->Execute("SELECT 1").status().sql_state(),
              SqlState::ADMIN_SHUTDOWN);
    EXPECT_EQ(s_idle->TransactionStatusChar(), 'I');
    ASSERT_TRUE(
        s2->Execute("CREATE INDEX idx_after_idle_term ON t (v)").ok());
    ASSERT_TRUE(s2->Execute("DROP INDEX idx_after_idle_term").ok());

    s_idle.reset();
    EXPECT_EQ(
        MustExecOne(s2.get(),
                    "SELECT COUNT(*) FROM pg_stat_activity WHERE pid = " +
                        std::to_string(pid_idle))
            .rows[0][0]
            .GetInt8(),
        0);
  }
}

}  // namespace
