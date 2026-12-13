// =============================================================================
// tests/integration/listen_notify_integration_test.cpp
// =============================================================================
//
// End-to-end SQL integration tests for Native Transactional `LISTEN / NOTIFY`:
//   1. `LISTEN`, `UNLISTEN`, `UNLISTEN *`, `NOTIFY`, `pg_notify()` (including
//      `NULL` payload coercion & `22023` bounds), case-sensitive quoted vs
//      case-folded unquoted channels, `SELECT * FROM pg_listening_channels()`,
//      `RESET ALL` invariance, and `pg_catalog.rocksql_notify_stats`.
//   2. Full transactional & nested `SAVEPOINT` semantics: rollback, savepoint
//      unwind, same-txn `(channel, payload)` deduplication, `LISTEN` + `NOTIFY`
//      self-notification in one commit, `COMMIT AND CHAIN` / `ROLLBACK AND
//      CHAIN`, `BEGIN READ ONLY`, and `FAILED_TXN` (`25P02`) rejection.
//   3. Failed-statement rollback (`1/0` after `pg_notify`), `EXPLAIN ANALYZE`,
//      parallel `SELECT pg_notify(...) FROM big_table` (5,000 rows, 4 workers),
//      and MVCC commit-before-notify row visibility guarantee.
//   4. Extended Query (`Parse`/`Bind`/`Describe`/`Execute`) for utility
//      `LISTEN`/`UNLISTEN`/`NOTIFY` & parameterized `pg_notify($1, $2)`, plus
//      slow-listener `drop-oldest` isolation & telemetry.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

class NullBatchSink final : public ResultBatchSink {
 public:
  void ConsumeChunkSlice(const DataChunk& /*chunk*/, size_t /*start_row*/,
                         size_t /*row_count*/,
                         const TimeZoneSpec* /*tz*/) override {}
};

class ListenNotifyIntegrationTest : public ::testing::Test {
 protected:
  void SetUp() override { OpenDb(DbConfig{}); }

  void TearDown() override {
    db_.reset();
    std::error_code ec;
    std::filesystem::remove_all(db_dir_, ec);
  }

  void OpenDb(DbConfig cfg) {
    db_.reset();
    if (db_dir_.empty()) {
      const auto* info =
          ::testing::UnitTest::GetInstance()->current_test_info();
      const auto nonce =
          std::chrono::steady_clock::now().time_since_epoch().count();
      db_dir_ = std::filesystem::temp_directory_path() /
                ("rocksql_notify_integ_" + std::string(info->name()) + "_" +
                 std::to_string(nonce));
      std::filesystem::remove_all(db_dir_);
    }
    cfg.data_dir = db_dir_.string();
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;
    auto res = Database::Open(cfg);
    ASSERT_TRUE(res.ok()) << res.status().message();
    db_ = std::move(res).value();
  }

  QueryResult ExecOk(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                          << "\n  error: " << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  Status ExecErr(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_FALSE(res.ok()) << "Expected SQL failure: " << sql;
    return res.ok() ? Status::Ok() : res.status();
  }

  std::vector<std::string> CollectTextCol(const QueryResult& qr,
                                          size_t col = 0) {
    std::vector<std::string> out;
    out.reserve(qr.rows.size());
    for (const auto& row : qr.rows) {
      out.push_back(row[col].GetText());
    }
    return out;
  }

  std::filesystem::path db_dir_;
  std::unique_ptr<Database> db_;
};

// -----------------------------------------------------------------------------
// 1. Basic LISTEN / UNLISTEN / NOTIFY, pg_notify, Case Rules & Telemetry
// -----------------------------------------------------------------------------
TEST_F(ListenNotifyIntegrationTest,
       BasicListenUnlistenNotifyPgNotifyAndVirtualCatalog) {
  auto listener = db_->CreateSession();
  auto sender = db_->CreateSession();

  // Unquoted identifier folds to lowercase (`Orders` -> `orders`); quoted
  // identifier preserves case (`"MixedCase"`).
  QueryResult r_l1 = ExecOk(*listener, "LISTEN Orders");
  EXPECT_EQ(r_l1.command_tag, "LISTEN");
  ExecOk(*listener, "LISTEN \"MixedCase\"");

  // `RESET ALL` must NOT disturb `LISTEN` subscriptions (PostgreSQL rule).
  ExecOk(*listener, "RESET ALL");

  QueryResult chans =
      ExecOk(*listener, "SELECT * FROM pg_listening_channels()");
  EXPECT_EQ(CollectTextCol(chans),
            (std::vector<std::string>{"MixedCase", "orders"}));

  // Verify `rocksql_notify_stats` live listener/channel counts.
  QueryResult st1 =
      ExecOk(*sender,
             "SELECT active_listeners, active_channels, total_subscriptions "
             "FROM pg_catalog.rocksql_notify_stats");
  ASSERT_EQ(st1.rows.size(), 1u);
  EXPECT_EQ(st1.rows[0][0].GetInt8(), 1);
  EXPECT_EQ(st1.rows[0][1].GetInt8(), 2);
  EXPECT_EQ(st1.rows[0][2].GetInt8(), 2);

  // `NOTIFY` with and without payload + `pg_notify` with exact case and NULL.
  QueryResult r_n1 = ExecOk(*sender, "NOTIFY orders, 'hello world'");
  EXPECT_EQ(r_n1.command_tag, "NOTIFY");
  ExecOk(*sender, "NOTIFY orders");
  QueryResult r_p1 =
      ExecOk(*sender, "SELECT pg_notify('MixedCase', 'case_hit')");
  ASSERT_EQ(r_p1.rows.size(), 1u);
  EXPECT_EQ(r_p1.rows[0][0].GetText(), "");
  ExecOk(*sender, "SELECT pg_notify('orders', NULL)");
  // Non-matching case (`mixedcase` != `MixedCase`) must NOT match listener.
  ExecOk(*sender, "SELECT pg_notify('mixedcase', 'miss')");

  auto evs = listener->DrainPendingNotifications();
  ASSERT_EQ(evs.size(), 4u);
  EXPECT_EQ(evs[0].channel, "orders");
  EXPECT_EQ(evs[0].payload, "hello world");
  EXPECT_EQ(evs[0].sender_pid, sender->conn_id());
  EXPECT_EQ(evs[1].channel, "orders");
  EXPECT_EQ(evs[1].payload, "");
  EXPECT_EQ(evs[2].channel, "MixedCase");
  EXPECT_EQ(evs[2].payload, "case_hit");
  EXPECT_EQ(evs[3].channel, "orders");
  EXPECT_EQ(evs[3].payload, "");

  // Validation guards: empty channel, NULL channel, >63B channel, >8000B payload.
  EXPECT_EQ(ExecErr(*sender, "SELECT pg_notify('', 'x')").sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(ExecErr(*sender, "SELECT pg_notify(NULL, 'x')").sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(ExecErr(*sender, fmt::format("SELECT pg_notify('{}', 'x')",
                                         std::string(64, 'a')))
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(ExecErr(*sender, fmt::format("SELECT pg_notify('orders', '{}')",
                                         std::string(8001, 'b')))
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // `UNLISTEN orders` then `UNLISTEN *`.
  QueryResult r_u1 = ExecOk(*listener, "UNLISTEN orders");
  EXPECT_EQ(r_u1.command_tag, "UNLISTEN");
  EXPECT_EQ(CollectTextCol(
                ExecOk(*listener, "SELECT * FROM pg_listening_channels()")),
            (std::vector<std::string>{"MixedCase"}));

  ExecOk(*listener, "UNLISTEN *");
  EXPECT_TRUE(
      ExecOk(*listener, "SELECT * FROM pg_listening_channels()").rows.empty());
}

// -----------------------------------------------------------------------------
// 2. Transactional Commit, Rollback, Savepoints, Dedup, READ ONLY & AND CHAIN
// -----------------------------------------------------------------------------
TEST_F(ListenNotifyIntegrationTest,
       TransactionalCommitRollbackSavepointsDedupAndChainedTxn) {
  auto s1 = db_->CreateSession();
  auto s2 = db_->CreateSession();

  // 2a. `BEGIN; LISTEN ch; ROLLBACK;` must NOT subscribe.
  ExecOk(*s1, "BEGIN");
  ExecOk(*s1, "LISTEN ch");
  // Uncommitted `LISTEN` is not visible in `pg_listening_channels()` yet.
  EXPECT_TRUE(
      ExecOk(*s1, "SELECT * FROM pg_listening_channels()").rows.empty());
  ExecOk(*s1, "ROLLBACK");
  EXPECT_TRUE(
      ExecOk(*s1, "SELECT * FROM pg_listening_channels()").rows.empty());

  // 2b. `BEGIN; LISTEN ch; NOTIFY ch, 'self'; COMMIT;` delivers to self!
  ExecOk(*s1, "BEGIN");
  ExecOk(*s1, "LISTEN ch");
  ExecOk(*s1, "NOTIFY ch, 'self'");
  EXPECT_FALSE(s1->HasPendingNotifications());
  ExecOk(*s1, "COMMIT");
  {
    auto evs = s1->DrainPendingNotifications();
    ASSERT_EQ(evs.size(), 1u);
    EXPECT_EQ(evs[0].channel, "ch");
    EXPECT_EQ(evs[0].payload, "self");
  }

  // 2c. Nested savepoints + `(channel, payload)` deduplication in one txn.
  ExecOk(*s2, "BEGIN");
  ExecOk(*s2, "NOTIFY ch, 'dup'");
  ExecOk(*s2, "NOTIFY ch, 'dup'");
  ExecOk(*s2, "SAVEPOINT sp1");
  ExecOk(*s2, "NOTIFY ch, 'rolled_back'");
  ExecOk(*s2, "SAVEPOINT sp2");
  ExecOk(*s2, "NOTIFY ch, 'deep_rolled_back'");
  ExecOk(*s2, "ROLLBACK TO SAVEPOINT sp1");
  ExecOk(*s2, "NOTIFY ch, 'kept'");
  ExecOk(*s2, "RELEASE SAVEPOINT sp1");
  EXPECT_FALSE(s1->HasPendingNotifications());
  ExecOk(*s2, "COMMIT");
  {
    auto evs = s1->DrainPendingNotifications();
    ASSERT_EQ(evs.size(), 2u);
    EXPECT_EQ(evs[0].payload, "dup");
    EXPECT_EQ(evs[1].payload, "kept");
  }

  // 2d. `BEGIN READ ONLY; NOTIFY ...; COMMIT;` is allowed (PG parity).
  ExecOk(*s2, "BEGIN READ ONLY");
  ExecOk(*s2, "NOTIFY ch, 'from_ro'");
  ExecOk(*s2, "COMMIT");
  {
    auto evs = s1->DrainPendingNotifications();
    ASSERT_EQ(evs.size(), 1u);
    EXPECT_EQ(evs[0].payload, "from_ro");
  }

  // 2e. `COMMIT AND CHAIN` and `ROLLBACK AND CHAIN` preserve staging boundaries.
  ExecOk(*s2, "BEGIN");
  ExecOk(*s2, "NOTIFY ch, 'chain_1'");
  ExecOk(*s2, "COMMIT AND CHAIN");
  {
    auto evs = s1->DrainPendingNotifications();
    ASSERT_EQ(evs.size(), 1u);
    EXPECT_EQ(evs[0].payload, "chain_1");
  }
  ExecOk(*s2, "NOTIFY ch, 'chain_aborted'");
  ExecOk(*s2, "ROLLBACK AND CHAIN");
  EXPECT_FALSE(s1->HasPendingNotifications());
  ExecOk(*s2, "NOTIFY ch, 'chain_3'");
  ExecOk(*s2, "COMMIT");
  {
    auto evs = s1->DrainPendingNotifications();
    ASSERT_EQ(evs.size(), 1u);
    EXPECT_EQ(evs[0].payload, "chain_3");
  }

  // 2f. `FAILED_TXN` rejects `LISTEN`, `UNLISTEN`, and `NOTIFY` with `25P02`.
  ExecOk(*s2, "BEGIN");
  EXPECT_FALSE(ExecErr(*s2, "SELECT 1/0").ok());
  EXPECT_EQ(ExecErr(*s2, "LISTEN ch").sql_state(),
            SqlState::IN_FAILED_SQL_TRANSACTION);
  EXPECT_EQ(ExecErr(*s2, "UNLISTEN ch").sql_state(),
            SqlState::IN_FAILED_SQL_TRANSACTION);
  EXPECT_EQ(ExecErr(*s2, "NOTIFY ch, 'no'").sql_state(),
            SqlState::IN_FAILED_SQL_TRANSACTION);
  ExecOk(*s2, "ROLLBACK");
}

// -----------------------------------------------------------------------------
// 3. Statement Rollback, EXPLAIN ANALYZE, Parallel Scan & MVCC Visibility
// -----------------------------------------------------------------------------
TEST_F(ListenNotifyIntegrationTest,
       StatementRollbackExplainAnalyzeParallelScanAndMvccVisibility) {
  auto listener = db_->CreateSession();
  auto writer = db_->CreateSession();

  ExecOk(*writer, "CREATE TABLE nums (id INT PRIMARY KEY)");
  ExecOk(*writer, "INSERT INTO nums VALUES (1), (2)");
  ExecOk(*listener, "LISTEN ch");

  // 3a. Autocommit statement failing mid-execution (`1 / (2 - id)`) MUST roll
  //     back row 1's staged `pg_notify`!
  EXPECT_FALSE(
      ExecErr(*writer,
              "SELECT pg_notify('ch', id::text), 1 / (2 - id) FROM nums "
              "ORDER BY id")
          .ok());
  EXPECT_FALSE(listener->HasPendingNotifications());

  // 3b. `EXPLAIN ANALYZE SELECT pg_notify(...)` publishes on autocommit,
  //     defers until commit in `IN_TXN`, and discards on rollback.
  ExecOk(*writer, "EXPLAIN ANALYZE SELECT pg_notify('ch', 'ea_auto')");
  {
    auto evs = listener->DrainPendingNotifications();
    ASSERT_EQ(evs.size(), 1u);
    EXPECT_EQ(evs[0].payload, "ea_auto");
  }
  ExecOk(*writer, "BEGIN");
  ExecOk(*writer, "EXPLAIN ANALYZE SELECT pg_notify('ch', 'ea_txn')");
  EXPECT_FALSE(listener->HasPendingNotifications());
  ExecOk(*writer, "COMMIT");
  {
    auto evs = listener->DrainPendingNotifications();
    ASSERT_EQ(evs.size(), 1u);
    EXPECT_EQ(evs[0].payload, "ea_txn");
  }

  // 3c. Parallel scan `SELECT pg_notify('par_ch', id::text) FROM big_tbl`
  //     (5,000 rows, 4 parallel workers) must be 100% race-free with zero loss!
  ExecOk(*writer, "CREATE TABLE big_tbl (id INT PRIMARY KEY)");
  ExecOk(*writer,
         "INSERT INTO big_tbl SELECT g FROM generate_series(1, 5000) AS g");
  ExecOk(*writer, "ANALYZE big_tbl");
  ExecOk(*writer, "SET max_parallel_workers_per_gather = 4");
  ExecOk(*listener, "LISTEN par_ch");

  ExecOk(*writer, "SELECT pg_notify('par_ch', id::text) FROM big_tbl");
  auto par_evs = listener->DrainPendingNotifications();
  ASSERT_EQ(par_evs.size(), 5000u);
  std::set<std::string> seen;
  for (const auto& ev : par_evs) {
    EXPECT_EQ(ev.channel, "par_ch");
    seen.insert(ev.payload);
  }
  EXPECT_EQ(seen.size(), 5000u);

  // 3d. MVCC Commit-Before-Notify visibility guarantee: when the wakeup hook
  //     fires on `listener`, the row inserted by `writer` MUST ALREADY be
  //     visible to a fresh `SELECT`!
  ExecOk(*writer, "CREATE TABLE jobs (id INT PRIMARY KEY, state TEXT)");
  ExecOk(*listener, "LISTEN job_ready");
  std::atomic<bool> saw_committed_row{false};
  listener->notify_state()->SetWakeupCallback([&]() {
    auto reader = db_->CreateSession();
    auto qr = reader->Execute("SELECT state FROM jobs WHERE id = 42");
    if (qr.ok() && !qr.value().empty() && !qr.value().back().rows.empty() &&
        qr.value().back().rows[0][0].GetText() == "ready") {
      saw_committed_row.store(true, std::memory_order_release);
    }
  });

  ExecOk(*writer, "BEGIN");
  ExecOk(*writer, "INSERT INTO jobs VALUES (42, 'ready')");
  ExecOk(*writer, "NOTIFY job_ready, '42'");
  EXPECT_FALSE(saw_committed_row.load(std::memory_order_acquire));
  ExecOk(*writer, "COMMIT");
  EXPECT_TRUE(saw_committed_row.load(std::memory_order_acquire));
  listener->notify_state()->ClearWakeupCallback();
}

// -----------------------------------------------------------------------------
// 4. Extended Query Protocol & Slow-Listener `drop-oldest` Isolation
// -----------------------------------------------------------------------------
TEST_F(ListenNotifyIntegrationTest,
       ExtendedQueryUtilityStatementsAndSlowListenerOverflow) {
  DbConfig tight_cfg;
  tight_cfg.notify_mailbox_max_messages = 4;
  OpenDb(tight_cfg);

  auto slow = db_->CreateSession();
  auto fast = db_->CreateSession();

  // 4a. Extended Query `Parse` / `Bind` / `Describe` / `Execute` for `LISTEN`.
  ASSERT_TRUE(slow->Parse("st_listen", "LISTEN ext_ch", {}).ok());
  auto desc = slow->DescribeStatement("st_listen");
  ASSERT_TRUE(desc.ok());
  EXPECT_FALSE(desc.value().returns_rows);
  EXPECT_TRUE(desc.value().param_types.empty());
  ASSERT_TRUE(slow->BindValues("p_listen", "st_listen", {}).ok());
  uint64_t rows = 0;
  NullBatchSink sink;
  auto ex_res = slow->ExecutePortalBatch("p_listen", 0, true, &rows, sink);
  ASSERT_TRUE(ex_res.ok()) << ex_res.status().message();
  EXPECT_TRUE(ex_res.value().finished);
  EXPECT_EQ(
      CollectTextCol(ExecOk(*slow, "SELECT * FROM pg_listening_channels()")),
      (std::vector<std::string>{"ext_ch"}));

  // 4b. Parameterized Extended Query `SELECT pg_notify($1, $2)`!
  ExecOk(*fast, "LISTEN ext_ch");
  ASSERT_TRUE(fast->Parse("st_pnotify", "SELECT pg_notify($1, $2)", {}).ok());
  std::vector<std::string> fast_payloads;
  for (int i = 1; i <= 7; ++i) {
    ASSERT_TRUE(fast->BindValues("p_pn", "st_pnotify",
                                 {Value::MakeText("ext_ch"),
                                  Value::MakeText("msg_" + std::to_string(i))})
                    .ok());
    rows = 0;
    auto pn_ex = fast->ExecutePortalBatch("p_pn", 0, true, &rows, sink);
    ASSERT_TRUE(pn_ex.ok()) << pn_ex.status().message();
    for (const auto& ev : fast->DrainPendingNotifications()) {
      fast_payloads.push_back(ev.payload);
    }
  }

  // Healthy sibling received all 7 messages with zero loss; slow listener
  // retained the newest 4 (`msg_4..msg_7`) and dropped 3 oldest!
  EXPECT_EQ(fast_payloads,
            (std::vector<std::string>{"msg_1", "msg_2", "msg_3", "msg_4",
                                      "msg_5", "msg_6", "msg_7"}));

  auto slow_evs = slow->DrainPendingNotifications();
  ASSERT_EQ(slow_evs.size(), 4u);
  EXPECT_EQ(slow_evs[0].payload, "msg_4");
  EXPECT_EQ(slow_evs[3].payload, "msg_7");

  QueryResult stats =
      ExecOk(*fast,
             "SELECT total_published, total_delivered, total_dropped, "
             "       pending_notifications "
             "FROM pg_catalog.rocksql_notify_stats");
  ASSERT_EQ(stats.rows.size(), 1u);
  EXPECT_EQ(stats.rows[0][0].GetInt8(), 7);
  EXPECT_EQ(stats.rows[0][1].GetInt8(), 11);  // 7 fast + 4 slow
  EXPECT_EQ(stats.rows[0][2].GetInt8(), 3);
  EXPECT_EQ(stats.rows[0][3].GetInt8(), 0);
}

}  // namespace
}  // namespace rocksql
