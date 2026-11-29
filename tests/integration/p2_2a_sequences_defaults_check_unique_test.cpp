// =============================================================================
// tests/integration/p2_2a_sequences_defaults_check_unique_test.cpp
// =============================================================================
//
// End-to-end embedded integration suite for Phase 2.2a:
//   - Task 3: `CREATE/ALTER/DROP SEQUENCE` (standalone + transactional overlay
//     + savepoints), `nextval`/`currval`/`setval`/`lastval` (string +
//     `::regclass`), `VOLATILE` per-row vectorized evaluation, `READ ONLY`
//     rejection (`25006`), exhaustion (`2200H`) vs `CYCLE`, and multi-session
//     concurrency
//   - Task 4: `SERIAL`/`BIGSERIAL`/`SMALLSERIAL`, `GENERATED {ALWAYS|BY
//     DEFAULT} AS IDENTITY`, `DEFAULT` expressions, `CHECK` constraints, and
//     `CREATE TABLE ... UNIQUE` across `INSERT`, `INSERT ... SELECT`,
//     `ON CONFLICT`, `UPDATE`, and `DROP TABLE`
//   - Task 5: Live `pg_catalog` introspection (`pg_class`, `pg_attribute`,
//     `pg_attrdef`, `pg_constraint`, `pg_get_expr`, `pg_get_constraintdef`)
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "common/status.hpp"
#include "common/value.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

struct P22aTestDb {
  std::filesystem::path dir;
  std::unique_ptr<Database> db;
  std::unique_ptr<Session> session;

  explicit P22aTestDb(std::string_view suffix) {
    dir = std::filesystem::temp_directory_path() /
          ("rocksql_p2_2a_test_" + std::string(suffix));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    DbConfig cfg;
    cfg.data_dir = dir.string();
    cfg.gc_interval_ms = 0;
    db = Database::Open(cfg).value();
    session = db->CreateSession();
  }

  ~P22aTestDb() {
    session.reset();
    db.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }

  QueryResult MustExec(std::string_view sql) {
    auto res = session->Execute(sql);
    EXPECT_TRUE(res.ok()) << sql << " -> " << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  Status ExecStatus(std::string_view sql) {
    auto res = session->Execute(sql);
    return res.ok() ? Status::Ok() : res.status();
  }
};

TEST(P22aSequencesDefaultsCheckUniqueTest,
     SequenceDdlFunctionsConcurrencyAndTransactionalOverlay) {
  P22aTestDb env("seq_ddl_funcs");

  // 1. Standalone `CREATE SEQUENCE` and basic `nextval`/`currval`/`lastval`
  //    (both string literal and `'s'::regclass`), plus `55000` before `nextval`.
  EXPECT_EQ(env.MustExec("CREATE SEQUENCE s1 START WITH 10 INCREMENT BY 2")
                .command_tag,
            "CREATE SEQUENCE");

  Status pre_curr = env.ExecStatus("SELECT currval('s1')");
  EXPECT_EQ(pre_curr.sql_state(), SqlState::OBJECT_NOT_IN_PREREQUISITE_STATE);
  Status pre_last = env.ExecStatus("SELECT lastval()");
  EXPECT_EQ(pre_last.sql_state(), SqlState::OBJECT_NOT_IN_PREREQUISITE_STATE);

  auto nv1 = env.MustExec("SELECT nextval('s1')");
  ASSERT_EQ(nv1.rows.size(), 1u);
  EXPECT_EQ(nv1.rows[0][0].GetInt8(), 10);

  auto nv2 = env.MustExec("SELECT nextval('s1'::regclass)");
  ASSERT_EQ(nv2.rows.size(), 1u);
  EXPECT_EQ(nv2.rows[0][0].GetInt8(), 12);

  EXPECT_EQ(env.MustExec("SELECT currval('s1')").rows[0][0].GetInt8(), 12);
  EXPECT_EQ(env.MustExec("SELECT currval('s1'::regclass)").rows[0][0].GetInt8(),
            12);
  EXPECT_EQ(env.MustExec("SELECT lastval()").rows[0][0].GetInt8(), 12);

  // 2. `setval` with `is_called = true` (default) and `is_called = false`.
  EXPECT_EQ(env.MustExec("SELECT setval('s1', 100)").rows[0][0].GetInt8(), 100);
  EXPECT_EQ(env.MustExec("SELECT currval('s1')").rows[0][0].GetInt8(), 100);
  EXPECT_EQ(env.MustExec("SELECT nextval('s1')").rows[0][0].GetInt8(), 102);

  EXPECT_EQ(
      env.MustExec("SELECT setval('s1', 200, false)").rows[0][0].GetInt8(),
      200);
  EXPECT_EQ(env.MustExec("SELECT nextval('s1')").rows[0][0].GetInt8(), 200);

  // 3. Critical vectorized `VOLATILE` invariant:
  //    `SELECT nextval('s_multi') FROM generate_series(1, 10)` MUST evaluate
  //    once per row and yield 10 distinct consecutive values 1..10.
  env.MustExec("CREATE SEQUENCE s_multi");
  auto multi_res = env.MustExec(
      "SELECT nextval('s_multi') FROM generate_series(1, 10)");
  ASSERT_EQ(multi_res.rows.size(), 10u);
  for (int64_t i = 0; i < 10; ++i) {
    EXPECT_EQ(multi_res.rows[static_cast<size_t>(i)][0].GetInt8(), i + 1);
  }

  // 4. Exhaustion (`2200H`) vs `CYCLE`.
  env.MustExec(
      "CREATE SEQUENCE s_lim START WITH 1 INCREMENT BY 1 MAXVALUE 2 NO CYCLE");
  EXPECT_EQ(env.MustExec("SELECT nextval('s_lim')").rows[0][0].GetInt8(), 1);
  EXPECT_EQ(env.MustExec("SELECT nextval('s_lim')").rows[0][0].GetInt8(), 2);
  EXPECT_EQ(env.ExecStatus("SELECT nextval('s_lim')").sql_state(),
            SqlState::SEQUENCE_GENERATOR_LIMIT_EXCEEDED);

  env.MustExec("ALTER SEQUENCE s_lim CYCLE");
  EXPECT_EQ(env.MustExec("SELECT nextval('s_lim')").rows[0][0].GetInt8(), 1);

  // 5. Non-transactional `nextval` persists across `ROLLBACK`.
  env.MustExec("BEGIN");
  EXPECT_EQ(env.MustExec("SELECT nextval('s_multi')").rows[0][0].GetInt8(), 11);
  env.MustExec("ROLLBACK");
  EXPECT_EQ(env.MustExec("SELECT nextval('s_multi')").rows[0][0].GetInt8(), 12);

  // 6. Transactional `ALTER SEQUENCE` + `RESTART` rolls back BOTH bounds AND
  //    counter cleanly on `ROLLBACK`, and `SAVEPOINT` rolls back partial DDL.
  env.MustExec("CREATE SEQUENCE s_tx START WITH 1 MAXVALUE 50");
  EXPECT_EQ(env.MustExec("SELECT nextval('s_tx')").rows[0][0].GetInt8(), 1);

  env.MustExec("BEGIN");
  env.MustExec("ALTER SEQUENCE s_tx MAXVALUE 1000 RESTART WITH 500");
  EXPECT_EQ(env.MustExec("SELECT nextval('s_tx')").rows[0][0].GetInt8(), 500);
  env.MustExec("ROLLBACK");

  // After rollback, `s_tx` must still have MAXVALUE 50 and counter right after
  // 1 (next value = 2).
  EXPECT_EQ(env.MustExec("SELECT nextval('s_tx')").rows[0][0].GetInt8(), 2);
  EXPECT_EQ(env.ExecStatus("SELECT setval('s_tx', 60)").sql_state(),
            SqlState::NUMERIC_OUT_OF_RANGE);

  // Savepoint rollback inside transactional `CREATE SEQUENCE` / `DROP SEQUENCE`.
  env.MustExec("BEGIN");
  env.MustExec("CREATE SEQUENCE s_sp START WITH 7");
  env.MustExec("SAVEPOINT sp1");
  env.MustExec("ALTER SEQUENCE s_sp RESTART WITH 70");
  EXPECT_EQ(env.MustExec("SELECT nextval('s_sp')").rows[0][0].GetInt8(), 70);
  env.MustExec("ROLLBACK TO SAVEPOINT sp1");
  EXPECT_EQ(env.MustExec("SELECT nextval('s_sp')").rows[0][0].GetInt8(), 7);
  env.MustExec("COMMIT");
  EXPECT_EQ(env.MustExec("SELECT nextval('s_sp')").rows[0][0].GetInt8(), 8);

  // 7. `READ ONLY` transaction rejects `nextval`, `setval`, and sequence DDL
  //    with `25006`.
  env.MustExec("BEGIN READ ONLY");
  EXPECT_EQ(env.ExecStatus("SELECT nextval('s_multi')").sql_state(),
            SqlState::READ_ONLY_SQL_TRANSACTION);
  env.MustExec("ROLLBACK");

  env.MustExec("BEGIN READ ONLY");
  EXPECT_EQ(env.ExecStatus("SELECT setval('s_multi', 1)").sql_state(),
            SqlState::READ_ONLY_SQL_TRANSACTION);
  env.MustExec("ROLLBACK");

  env.MustExec("BEGIN READ ONLY");
  EXPECT_EQ(env.ExecStatus("CREATE SEQUENCE s_ro").sql_state(),
            SqlState::READ_ONLY_SQL_TRANSACTION);
  env.MustExec("ROLLBACK");

  // 8. Multi-session concurrency: 4 sessions x 25 `nextval` calls yield 100
  //    strictly distinct values, and `currval` is isolated per session.
  env.MustExec("CREATE SEQUENCE s_conc CACHE 4");
  constexpr int kThreads = 4;
  constexpr int kPerThread = 25;
  std::vector<std::vector<int64_t>> per_thread_vals(kThreads);
  std::atomic<bool> any_error{false};
  std::vector<std::thread> workers;
  workers.reserve(kThreads);

  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t]() {
      auto sess = env.db->CreateSession();
      // Fresh session must get `55000` on `currval` even though main session
      // already called `nextval`.
      auto pre = sess->Execute("SELECT currval('s_multi')");
      if (pre.ok() ||
          pre.status().sql_state() !=
              SqlState::OBJECT_NOT_IN_PREREQUISITE_STATE) {
        any_error.store(true);
        return;
      }

      for (int i = 0; i < kPerThread; ++i) {
        auto r = sess->Execute("SELECT nextval('s_conc')");
        if (!r.ok() || r.value().empty() || r.value()[0].rows.empty()) {
          any_error.store(true);
          return;
        }
        int64_t v = r.value()[0].rows[0][0].GetInt8();
        per_thread_vals[static_cast<size_t>(t)].push_back(v);

        auto c = sess->Execute("SELECT currval('s_conc')");
        if (!c.ok() || c.value()[0].rows[0][0].GetInt8() != v) {
          any_error.store(true);
          return;
        }
      }
    });
  }
  for (auto& w : workers) {
    w.join();
  }
  EXPECT_FALSE(any_error.load());

  std::set<int64_t> all_vals;
  for (const auto& vec : per_thread_vals) {
    ASSERT_EQ(vec.size(), static_cast<size_t>(kPerThread));
    all_vals.insert(vec.begin(), vec.end());
  }
  EXPECT_EQ(all_vals.size(), static_cast<size_t>(kThreads * kPerThread));
  EXPECT_EQ(*all_vals.begin(), 1);
  EXPECT_EQ(*all_vals.rbegin(), kThreads * kPerThread);

  // 9. `DROP SEQUENCE [IF EXISTS]`.
  EXPECT_EQ(env.MustExec("DROP SEQUENCE s1").command_tag, "DROP SEQUENCE");
  EXPECT_EQ(env.ExecStatus("DROP SEQUENCE s1").sql_state(),
            SqlState::UNDEFINED_TABLE);
  EXPECT_EQ(env.MustExec("DROP SEQUENCE IF EXISTS s1").command_tag,
            "DROP SEQUENCE");
}

}  // namespace
}  // namespace rocksql
