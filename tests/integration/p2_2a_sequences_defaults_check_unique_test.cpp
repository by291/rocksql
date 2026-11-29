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

TEST(P22aSequencesDefaultsCheckUniqueTest,
     DefaultsIdentitySerialCheckAndUniqueEndToEnd) {
  P22aTestDb env("defaults_identity_check_unique");

  // 1. `SERIAL` / `BIGSERIAL` / `SMALLSERIAL` + `pg_get_serial_sequence` +
  //    `DEFAULT VALUES` + `VALUES (DEFAULT)` + `INSERT ... SELECT` multi-row
  //    VOLATILE sequence generation (10 rows -> 10 distinct IDs!).
  env.MustExec(
      "CREATE TABLE t_ser ("
      "  id SERIAL PRIMARY KEY,"
      "  big BIGSERIAL,"
      "  sm SMALLSERIAL,"
      "  label TEXT DEFAULT 'def_' || 'x',"
      "  score INT DEFAULT 10 + 5"
      ")");

  EXPECT_EQ(env.MustExec("SELECT pg_get_serial_sequence('t_ser', 'id')")
                .rows[0][0]
                .GetText(),
            "public.t_ser_id_seq");
  EXPECT_EQ(env.MustExec("SELECT pg_get_serial_sequence('t_ser', 'big')")
                .rows[0][0]
                .GetText(),
            "public.t_ser_big_seq");
  EXPECT_TRUE(env.MustExec("SELECT pg_get_serial_sequence('t_ser', 'label')")
                  .rows[0][0]
                  .IsNull());

  auto r_def = env.MustExec("INSERT INTO t_ser DEFAULT VALUES RETURNING *");
  ASSERT_EQ(r_def.rows.size(), 1u);
  EXPECT_EQ(r_def.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(r_def.rows[0][1].GetInt8(), 1);
  EXPECT_EQ(r_def.rows[0][2].GetInt4(), 1);
  EXPECT_EQ(r_def.rows[0][3].GetText(), "def_x");
  EXPECT_EQ(r_def.rows[0][4].GetInt4(), 15);

  auto r_val_def = env.MustExec(
      "INSERT INTO t_ser (id, label, score) VALUES (DEFAULT, 'custom', "
      "DEFAULT) RETURNING id, big, sm, label, score");
  ASSERT_EQ(r_val_def.rows.size(), 1u);
  EXPECT_EQ(r_val_def.rows[0][0].GetInt4(), 2);
  EXPECT_EQ(r_val_def.rows[0][1].GetInt8(), 2);
  EXPECT_EQ(r_val_def.rows[0][2].GetInt4(), 2);
  EXPECT_EQ(r_val_def.rows[0][3].GetText(), "custom");
  EXPECT_EQ(r_val_def.rows[0][4].GetInt4(), 15);

  // `INSERT ... SELECT` omitting `SERIAL` and `DEFAULT` columns across 10 rows
  // MUST generate 10 distinct consecutive `id`s (3..12), never collapsing into
  // a single constant!
  auto r_sel = env.MustExec(
      "INSERT INTO t_ser (label) SELECT 'row' FROM generate_series(1, 10) "
      "RETURNING id, score");
  ASSERT_EQ(r_sel.rows.size(), 10u);
  for (int i = 0; i < 10; ++i) {
    EXPECT_EQ(r_sel.rows[static_cast<size_t>(i)][0].GetInt4(), 3 + i);
    EXPECT_EQ(r_sel.rows[static_cast<size_t>(i)][1].GetInt4(), 15);
  }

  // `UPDATE ... SET col = DEFAULT`.
  auto r_upd_def = env.MustExec(
      "UPDATE t_ser SET label = DEFAULT, score = DEFAULT WHERE id = 2 "
      "RETURNING label, score");
  ASSERT_EQ(r_upd_def.rows.size(), 1u);
  EXPECT_EQ(r_upd_def.rows[0][0].GetText(), "def_x");
  EXPECT_EQ(r_upd_def.rows[0][1].GetInt4(), 15);

  // 2. `GENERATED ALWAYS AS IDENTITY` & `GENERATED BY DEFAULT AS IDENTITY`
  //    with sequence options, `OVERRIDING {SYSTEM|USER} VALUE`, and `428C9`.
  env.MustExec(
      "CREATE TABLE t_ident ("
      "  id INT GENERATED ALWAYS AS IDENTITY (START WITH 100 INCREMENT BY 5) "
      "    PRIMARY KEY,"
      "  code BIGINT GENERATED BY DEFAULT AS IDENTITY (START WITH 1000),"
      "  val INT DEFAULT 0"
      ")");

  auto i1 = env.MustExec(
      "INSERT INTO t_ident (val) VALUES (7) RETURNING id, code, val");
  ASSERT_EQ(i1.rows.size(), 1u);
  EXPECT_EQ(i1.rows[0][0].GetInt4(), 100);
  EXPECT_EQ(i1.rows[0][1].GetInt8(), 1000);
  EXPECT_EQ(i1.rows[0][2].GetInt4(), 7);

  // Explicit non-DEFAULT value into `ALWAYS` without `OVERRIDING` -> `428C9`.
  EXPECT_EQ(
      env.ExecStatus("INSERT INTO t_ident (id, val) VALUES (999, 1)")
          .sql_state(),
      SqlState::GENERATED_ALWAYS);
  EXPECT_EQ(
      env.ExecStatus("INSERT INTO t_ident (id, val) SELECT 999, 1")
          .sql_state(),
      SqlState::GENERATED_ALWAYS);
  EXPECT_EQ(
      env.ExecStatus("UPDATE t_ident SET id = 999 WHERE id = 100").sql_state(),
      SqlState::GENERATED_ALWAYS);

  // `OVERRIDING SYSTEM VALUE` accepts explicit value into `ALWAYS`.
  auto i2 = env.MustExec(
      "INSERT INTO t_ident (id, code, val) OVERRIDING SYSTEM VALUE "
      "VALUES (555, 7777, 9) RETURNING id, code, val");
  ASSERT_EQ(i2.rows.size(), 1u);
  EXPECT_EQ(i2.rows[0][0].GetInt4(), 555);
  EXPECT_EQ(i2.rows[0][1].GetInt8(), 7777);

  // `OVERRIDING USER VALUE` discards user value and uses sequence for BOTH
  // `ALWAYS` and `BY DEFAULT` (in both `VALUES` and `INSERT ... SELECT`).
  auto i3 = env.MustExec(
      "INSERT INTO t_ident (id, code, val) OVERRIDING USER VALUE "
      "VALUES (888, 9999, 11) RETURNING id, code, val");
  ASSERT_EQ(i3.rows.size(), 1u);
  EXPECT_EQ(i3.rows[0][0].GetInt4(), 105);
  EXPECT_EQ(i3.rows[0][1].GetInt8(), 1001);

  auto i4 = env.MustExec(
      "INSERT INTO t_ident (id, code, val) OVERRIDING USER VALUE "
      "SELECT 777, 8888, 12 RETURNING id, code, val");
  ASSERT_EQ(i4.rows.size(), 1u);
  EXPECT_EQ(i4.rows[0][0].GetInt4(), 110);
  EXPECT_EQ(i4.rows[0][1].GetInt8(), 1002);

  // `UPDATE SET id = DEFAULT` is allowed even on `GENERATED ALWAYS`.
  auto i_upd = env.MustExec(
      "UPDATE t_ident SET id = DEFAULT WHERE id = 555 RETURNING id");
  ASSERT_EQ(i_upd.rows.size(), 1u);
  EXPECT_EQ(i_upd.rows[0][0].GetInt4(), 115);

  // 3. `CHECK` constraints (column & table-level, named & auto-named):
  //    - `23514` on FALSE, pass on TRUE & NULL
  //    - `23514` BEFORE `ON CONFLICT DO NOTHING` probing!
  //    - `23514` inside `ON CONFLICT DO UPDATE`
  //    - `23514` in `UPDATE` fast path and PK-shifting slow path
  //    - `ON CONFLICT DO UPDATE SET col = DEFAULT`
  env.MustExec(
      "CREATE TABLE t_chk ("
      "  id INT PRIMARY KEY,"
      "  a INT DEFAULT 10 CHECK (a > 0),"
      "  b INT,"
      "  CONSTRAINT chk_sum CHECK (a + b >= 10)"
      ")");

  env.MustExec("INSERT INTO t_chk (id, a, b) VALUES (1, 5, 6)");
  // NULL evaluates `CHECK` to UNKNOWN -> passes per SQL standard.
  env.MustExec("INSERT INTO t_chk (id, a, b) VALUES (2, NULL, NULL)");

  // Violation on plain `INSERT` -> `23514`.
  EXPECT_EQ(
      env.ExecStatus("INSERT INTO t_chk (id, a, b) VALUES (3, -1, 20)")
          .sql_state(),
      SqlState::CHECK_VIOLATION);
  EXPECT_EQ(
      env.ExecStatus("INSERT INTO t_chk (id, a, b) VALUES (3, 2, 3)")
          .sql_state(),
      SqlState::CHECK_VIOLATION);

  // Proposed-row `CHECK` MUST run BEFORE `ON CONFLICT DO NOTHING` probing!
  // Row `id = 1` already exists, yet `a = -5` violates `CHECK` -> MUST return
  // `23514`, NOT silently succeed with `INSERT 0 0`.
  EXPECT_EQ(env.ExecStatus(
                   "INSERT INTO t_chk (id, a, b) VALUES (1, -5, 20) "
                   "ON CONFLICT (id) DO NOTHING")
                .sql_state(),
            SqlState::CHECK_VIOLATION);

  // `ON CONFLICT DO UPDATE` violating `CHECK` -> `23514`.
  EXPECT_EQ(env.ExecStatus(
                   "INSERT INTO t_chk (id, a, b) VALUES (1, 5, 6) "
                   "ON CONFLICT (id) DO UPDATE SET a = -1")
                .sql_state(),
            SqlState::CHECK_VIOLATION);

  // `ON CONFLICT DO UPDATE SET a = DEFAULT` restores default (`10`).
  auto r_upsert_def = env.MustExec(
      "INSERT INTO t_chk (id, a, b) VALUES (1, 5, 6) "
      "ON CONFLICT (id) DO UPDATE SET a = DEFAULT RETURNING a, b");
  ASSERT_EQ(r_upsert_def.rows.size(), 1u);
  EXPECT_EQ(r_upsert_def.rows[0][0].GetInt4(), 10);
  EXPECT_EQ(r_upsert_def.rows[0][1].GetInt4(), 6);

  // `UPDATE` fast path (non-PK) violating `CHECK` -> `23514`.
  EXPECT_EQ(
      env.ExecStatus("UPDATE t_chk SET b = -5 WHERE id = 1").sql_state(),
      SqlState::CHECK_VIOLATION);

  // `UPDATE` PK-shifting slow path violating `CHECK` -> `23514`.
  EXPECT_EQ(
      env.ExecStatus("UPDATE t_chk SET id = 99, a = -1 WHERE id = 1")
          .sql_state(),
      SqlState::CHECK_VIOLATION);

  // 4. `CREATE TABLE` validation errors:
  //    - non-bool `CHECK` -> `42804`
  //    - aggregate in `CHECK` / `DEFAULT` -> `42803`
  //    - subquery in `CHECK` / `DEFAULT` -> `0A000`
  //    - stray `DEFAULT` in `SELECT` -> `42601`
  EXPECT_EQ(env.ExecStatus("CREATE TABLE bad1 (a INT CHECK (a + 1))")
                .sql_state(),
            SqlState::DATATYPE_MISMATCH);
  EXPECT_EQ(env.ExecStatus("CREATE TABLE bad2 (a INT CHECK (COUNT(a) > 0))")
                .sql_state(),
            SqlState::GROUPING_ERROR);
  EXPECT_EQ(env.ExecStatus("CREATE TABLE bad3 (a INT DEFAULT SUM(1))")
                .sql_state(),
            SqlState::GROUPING_ERROR);
  EXPECT_EQ(
      env.ExecStatus("CREATE TABLE bad4 (a INT CHECK (a IN (SELECT id FROM t_chk)))")
          .sql_state(),
      SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(
      env.ExecStatus("CREATE TABLE bad5 (a INT DEFAULT (SELECT 1))")
          .sql_state(),
      SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(env.ExecStatus("SELECT DEFAULT").sql_state(),
            SqlState::SYNTAX_ERROR);

  // 5. `CREATE TABLE ... UNIQUE` (inline & composite, named & auto-named),
  //    `23505`, `ON CONFLICT`, `2BP01` guards, and `DROP TABLE` cascade cleanup.
  env.MustExec(
      "CREATE TABLE t_uq ("
      "  id SERIAL PRIMARY KEY,"
      "  email TEXT UNIQUE,"
      "  tenant INT,"
      "  code TEXT,"
      "  CONSTRAINT uq_tenant_code UNIQUE (tenant, code)"
      ")");

  env.MustExec(
      "INSERT INTO t_uq (email, tenant, code) VALUES ('a@b.c', 1, 'k1')");
  EXPECT_EQ(env.ExecStatus(
                   "INSERT INTO t_uq (email, tenant, code) "
                   "VALUES ('a@b.c', 2, 'k2')")
                .sql_state(),
            SqlState::UNIQUE_VIOLATION);
  EXPECT_EQ(env.ExecStatus(
                   "INSERT INTO t_uq (email, tenant, code) "
                   "VALUES ('x@y.z', 1, 'k1')")
                .sql_state(),
            SqlState::UNIQUE_VIOLATION);

  // `ON CONFLICT ON CONSTRAINT uq_tenant_code DO NOTHING`.
  auto r_onconf = env.MustExec(
      "INSERT INTO t_uq (email, tenant, code) VALUES ('x@y.z', 1, 'k1') "
      "ON CONFLICT ON CONSTRAINT uq_tenant_code DO NOTHING");
  EXPECT_EQ(r_onconf.rows_affected, 0u);

  // `2BP01` dependency guards:
  //   - cannot `DROP INDEX` a constraint-backed UNIQUE index
  //   - cannot `DROP SEQUENCE` an owned `SERIAL`/`IDENTITY` sequence
  //   - cannot `ALTER SEQUENCE OWNED BY` an `IDENTITY` sequence
  EXPECT_EQ(env.ExecStatus("DROP INDEX uq_tenant_code").sql_state(),
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  EXPECT_EQ(env.ExecStatus("DROP SEQUENCE t_uq_id_seq").sql_state(),
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  EXPECT_EQ(
      env.ExecStatus("ALTER SEQUENCE t_ident_id_seq OWNED BY NONE").sql_state(),
      SqlState::DEPENDENT_OBJECTS_STILL_EXIST);

  // `DROP TABLE` cascades to owned sequences & constraint indexes.
  env.MustExec("DROP TABLE t_uq");
  EXPECT_EQ(env.ExecStatus("SELECT nextval('t_uq_id_seq')").sql_state(),
            SqlState::UNDEFINED_TABLE);

  // 6. Concurrent `DROP TABLE` vs `INSERT DEFAULT VALUES` MDL serialization:
  //    Tx1 holds `SHARE` on `t_ident` (and `t_ident_id_seq`), concurrent
  //    `DROP TABLE t_ident` blocks cleanly until Tx1 commits rather than racing.
  auto s1 = env.db->CreateSession();
  auto s2 = env.db->CreateSession();
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO t_ident DEFAULT VALUES").ok());

  std::atomic<bool> drop_done{false};
  Status drop_st = Status::Ok();
  std::thread dropper([&]() {
    auto r = s2->Execute("DROP TABLE t_ident");
    drop_st = r.ok() ? Status::Ok() : r.status();
    drop_done.store(true);
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  EXPECT_FALSE(drop_done.load());
  ASSERT_TRUE(s1->Execute("COMMIT").ok());

  dropper.join();
  EXPECT_TRUE(drop_st.ok()) << drop_st.message();
  EXPECT_EQ(env.ExecStatus("SELECT nextval('t_ident_id_seq')").sql_state(),
            SqlState::UNDEFINED_TABLE);
}

TEST(P22aSequencesDefaultsCheckUniqueTest,
     PgCatalogMetadataAndPsqlIntrospection) {
  P22aTestDb env("pg_catalog_introspection");

  env.MustExec(
      "CREATE TABLE inv ("
      "  id SERIAL PRIMARY KEY,"
      "  seq_a INT GENERATED ALWAYS AS IDENTITY,"
      "  seq_d INT GENERATED BY DEFAULT AS IDENTITY,"
      "  sku TEXT UNIQUE,"
      "  qty INT DEFAULT 1 + 2 CHECK (qty >= 0),"
      "  price INT,"
      "  CONSTRAINT uq_qty_price UNIQUE (qty, price),"
      "  CONSTRAINT chk_price CHECK (price IS NULL OR price > 0)"
      ")");
  env.MustExec("CREATE UNIQUE INDEX idx_inv_price ON inv (price)");
  env.MustExec("CREATE SEQUENCE standalone_seq");

  // 1. `pg_class` includes sequences with `relkind = 'S'` and reports accurate
  //    `relchecks = 2` on `inv`.
  auto rel_inv = env.MustExec(
      "SELECT oid, relkind, relchecks FROM pg_catalog.pg_class "
      "WHERE relname = 'inv'");
  ASSERT_EQ(rel_inv.rows.size(), 1u);
  const int64_t inv_oid = rel_inv.rows[0][0].GetInt8();
  EXPECT_EQ(rel_inv.rows[0][1].GetText(), "r");
  EXPECT_EQ(rel_inv.rows[0][2].GetInt4(), 2);

  auto seqs = env.MustExec(
      "SELECT relname, relkind FROM pg_catalog.pg_class "
      "WHERE relkind = 'S' ORDER BY relname");
  ASSERT_EQ(seqs.rows.size(), 4u);
  EXPECT_EQ(seqs.rows[0][0].GetText(), "inv_id_seq");
  EXPECT_EQ(seqs.rows[1][0].GetText(), "inv_seq_a_seq");
  EXPECT_EQ(seqs.rows[2][0].GetText(), "inv_seq_d_seq");
  EXPECT_EQ(seqs.rows[3][0].GetText(), "standalone_seq");

  // 2. `pg_attribute` + `pg_attrdef` + `pg_get_expr(d.adbin, d.adrelid)`
  //    (exact `psql \d` column metadata query shape).
  auto cols = env.MustExec(
      "SELECT a.attname, a.atthasdef, a.attidentity, "
      "  (SELECT pg_catalog.pg_get_expr(d.adbin, d.adrelid) "
      "   FROM pg_catalog.pg_attrdef d "
      "   WHERE d.adrelid = a.attrelid AND d.adnum = a.attnum AND a.atthasdef) "
      "FROM pg_catalog.pg_attribute a "
      "WHERE a.attrelid = " + std::to_string(inv_oid) +
      "  AND a.attnum > 0 AND NOT a.attisdropped "
      "ORDER BY a.attnum");
  ASSERT_EQ(cols.rows.size(), 6u);

  // `id SERIAL`: atthasdef=true, attidentity='', default contains nextval(...)
  EXPECT_EQ(cols.rows[0][0].GetText(), "id");
  EXPECT_TRUE(cols.rows[0][1].GetBool());
  EXPECT_EQ(cols.rows[0][2].GetText(), "");
  EXPECT_FALSE(cols.rows[0][3].IsNull());
  EXPECT_NE(cols.rows[0][3].GetText().find("nextval"), std::string::npos);

  // `seq_a GENERATED ALWAYS AS IDENTITY`: atthasdef=false, attidentity='a'
  EXPECT_EQ(cols.rows[1][0].GetText(), "seq_a");
  EXPECT_FALSE(cols.rows[1][1].GetBool());
  EXPECT_EQ(cols.rows[1][2].GetText(), "a");
  EXPECT_TRUE(cols.rows[1][3].IsNull());

  // `seq_d GENERATED BY DEFAULT AS IDENTITY`: atthasdef=false, attidentity='d'
  EXPECT_EQ(cols.rows[2][0].GetText(), "seq_d");
  EXPECT_FALSE(cols.rows[2][1].GetBool());
  EXPECT_EQ(cols.rows[2][2].GetText(), "d");
  EXPECT_TRUE(cols.rows[2][3].IsNull());

  // `qty INT DEFAULT 1 + 2`: atthasdef=true, pg_get_expr returns '(1 + 2)'
  EXPECT_EQ(cols.rows[4][0].GetText(), "qty");
  EXPECT_TRUE(cols.rows[4][1].GetBool());
  EXPECT_FALSE(cols.rows[4][3].IsNull());
  EXPECT_NE(cols.rows[4][3].GetText().find("1"), std::string::npos);

  // 3. `pg_constraint` + `pg_get_constraintdef(oid)`:
  //    - 1 PRIMARY KEY (`'p'`), 2 `CREATE TABLE ... UNIQUE` (`'u'`), 2 `CHECK`
  //      (`'c'`) = 5 constraints total.
  //    - Standalone `CREATE UNIQUE INDEX idx_inv_price` MUST NOT appear in
  //      `pg_constraint`, while `ON CONFLICT ON CONSTRAINT idx_inv_price` still
  //      works.
  auto cons = env.MustExec(
      "SELECT conname, contype, pg_catalog.pg_get_constraintdef(oid) "
      "FROM pg_catalog.pg_constraint "
      "WHERE conrelid = " + std::to_string(inv_oid) +
      " ORDER BY contype, conname");
  ASSERT_EQ(cons.rows.size(), 5u);

  // `'c'` constraints: `chk_price`, `inv_qty_check`
  EXPECT_EQ(cons.rows[0][0].GetText(), "chk_price");
  EXPECT_EQ(cons.rows[0][1].GetText(), "c");
  EXPECT_EQ(cons.rows[0][2].GetText().substr(0, 6), "CHECK ");

  EXPECT_EQ(cons.rows[1][0].GetText(), "inv_qty_check");
  EXPECT_EQ(cons.rows[1][1].GetText(), "c");
  EXPECT_EQ(cons.rows[1][2].GetText().substr(0, 6), "CHECK ");

  // `'p'` constraint: `inv_pkey` -> `PRIMARY KEY (id)`
  EXPECT_EQ(cons.rows[2][0].GetText(), "inv_pkey");
  EXPECT_EQ(cons.rows[2][1].GetText(), "p");
  EXPECT_EQ(cons.rows[2][2].GetText(), "PRIMARY KEY (id)");

  // `'u'` constraints: `inv_sku_key`, `uq_qty_price` (NO `idx_inv_price`!)
  EXPECT_EQ(cons.rows[3][0].GetText(), "inv_sku_key");
  EXPECT_EQ(cons.rows[3][1].GetText(), "u");
  EXPECT_EQ(cons.rows[3][2].GetText(), "UNIQUE (sku)");

  EXPECT_EQ(cons.rows[4][0].GetText(), "uq_qty_price");
  EXPECT_EQ(cons.rows[4][1].GetText(), "u");
  EXPECT_EQ(cons.rows[4][2].GetText(), "UNIQUE (qty, price)");

  // Unknown OID returns NULL from `pg_get_constraintdef`.
  EXPECT_TRUE(
      env.MustExec("SELECT pg_catalog.pg_get_constraintdef(999999999)")
          .rows[0][0]
          .IsNull());

  // Standalone `CREATE UNIQUE INDEX` still works with `ON CONFLICT ON CONSTRAINT`.
  env.MustExec("INSERT INTO inv (sku, price) VALUES ('s1', 50)");
  auto oc_idx = env.MustExec(
      "INSERT INTO inv (sku, price) VALUES ('s2', 50) "
      "ON CONFLICT ON CONSTRAINT idx_inv_price DO NOTHING");
  EXPECT_EQ(oc_idx.rows_affected, 0u);
}

TEST(P22aSequencesDefaultsCheckUniqueTest, ReviewFindingsRegressionSuite) {
  P22aTestDb env("review_findings");

  // ---------------------------------------------------------------------------
  // Critical #1: Cross-namespace & transactional auto-generated name collisions
  // ---------------------------------------------------------------------------
  env.MustExec("CREATE TABLE ns_tbl (id INT PRIMARY KEY, v INT)");
  EXPECT_FALSE(env.ExecStatus("CREATE INDEX ns_tbl ON ns_tbl (v)").ok());
  EXPECT_FALSE(env.ExecStatus("CREATE INDEX ns_tbl_pkey ON ns_tbl (v)").ok());
  EXPECT_FALSE(env.ExecStatus("CREATE SEQUENCE ns_tbl_pkey").ok());

  // Concurrent Tx1 stages `CREATE TABLE t_race (id SERIAL, code TEXT UNIQUE)`
  // while Tx2 commits `CREATE SEQUENCE t_race_id_seq` -> Tx1 COMMIT MUST fail
  // cleanly rather than writing duplicate sequence names to `cf_meta`.
  auto s1 = env.db->CreateSession();
  auto s2 = env.db->CreateSession();
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  ASSERT_TRUE(
      s1->Execute("CREATE TABLE t_race (id SERIAL, code TEXT UNIQUE)").ok());
  ASSERT_TRUE(s2->Execute("CREATE SEQUENCE t_race_id_seq").ok());
  auto commit_res = s1->Execute("COMMIT");
  EXPECT_FALSE(commit_res.ok());

  // ---------------------------------------------------------------------------
  // Important #1: `FormatExpr` / `ParseExpr` on array ops & reserved keywords
  // ---------------------------------------------------------------------------
  env.MustExec(
      "CREATE TABLE t_arr ("
      "  id INT PRIMARY KEY,"
      "  status TEXT CHECK (status = ANY('{a,b}')),"
      "  arr TEXT CHECK (arr[1] = 'x')"
      ")");
  env.MustExec("INSERT INTO t_arr VALUES (1, 'a', '{x,y}')");
  EXPECT_EQ(
      env.ExecStatus("INSERT INTO t_arr VALUES (2, 'z', '{x,y}')").sql_state(),
      SqlState::CHECK_VIOLATION);
  EXPECT_EQ(
      env.ExecStatus("INSERT INTO t_arr VALUES (3, 'a', '{z,y}')").sql_state(),
      SqlState::CHECK_VIOLATION);

  auto arr_cons = env.MustExec(
      "SELECT pg_catalog.pg_get_constraintdef(c.oid) "
      "FROM pg_catalog.pg_constraint c "
      "JOIN pg_catalog.pg_class r ON r.oid = c.conrelid "
      "WHERE r.relname = 't_arr' AND c.contype = 'c'");
  for (const auto& row : arr_cons.rows) {
    EXPECT_EQ(row[0].GetText().find("__array_"), std::string::npos)
        << row[0].GetText();
  }

  env.MustExec("CREATE TABLE t_kw (\"order\" INT CHECK (\"order\" > 0))");
  env.MustExec("INSERT INTO t_kw VALUES (5)");
  EXPECT_EQ(env.ExecStatus("INSERT INTO t_kw VALUES (-1)").sql_state(),
            SqlState::CHECK_VIOLATION);

  // ---------------------------------------------------------------------------
  // Important #2: Quoted/mixed-case/apostrophe `SERIAL` table & column names
  // ---------------------------------------------------------------------------
  env.MustExec("CREATE TABLE \"Orders\" (\"Id\" SERIAL PRIMARY KEY, v INT)");
  auto r_q1 =
      env.MustExec("INSERT INTO \"Orders\" (v) VALUES (10), (20) RETURNING \"Id\"");
  ASSERT_EQ(r_q1.rows.size(), 2u);
  EXPECT_EQ(r_q1.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(r_q1.rows[1][0].GetInt4(), 2);

  env.MustExec("CREATE TABLE \"a'b\" (id SERIAL PRIMARY KEY, v INT)");
  auto r_q2 = env.MustExec("INSERT INTO \"a'b\" (v) VALUES (7) RETURNING id");
  ASSERT_EQ(r_q2.rows.size(), 1u);
  EXPECT_EQ(r_q2.rows[0][0].GetInt4(), 1);

  // ---------------------------------------------------------------------------
  // Important #3: `PredicatePushdown` must NOT duplicate `VOLATILE` `nextval`
  // ---------------------------------------------------------------------------
  env.MustExec("CREATE SEQUENCE s_push");
  auto push_res = env.MustExec(
      "SELECT id FROM ("
      "  SELECT nextval('s_push') AS id, x FROM (VALUES (1), (2), (3)) AS v(x)"
      ") AS sub WHERE id > 1");
  ASSERT_EQ(push_res.rows.size(), 2u);
  EXPECT_EQ(push_res.rows[0][0].GetInt8(), 2);
  EXPECT_EQ(push_res.rows[1][0].GetInt8(), 3);
  EXPECT_EQ(env.MustExec("SELECT nextval('s_push')").rows[0][0].GetInt8(), 4);

  // ---------------------------------------------------------------------------
  // Important #4: Transactional `ALTER SEQUENCE` without `RESTART` preserves
  // non-transactional `nextval` and does not rewind concurrent dynamic `nextval`
  // ---------------------------------------------------------------------------
  env.MustExec("CREATE SEQUENCE s_alt");
  env.MustExec("BEGIN");
  env.MustExec("ALTER SEQUENCE s_alt MAXVALUE 1000");
  EXPECT_EQ(env.MustExec("SELECT nextval('s_alt')").rows[0][0].GetInt8(), 1);
  env.MustExec("ROLLBACK");
  // Non-transactional `nextval` MUST NOT rewind on rollback.
  EXPECT_EQ(env.MustExec("SELECT nextval('s_alt')").rows[0][0].GetInt8(), 2);

  // Dynamic `nextval(col)` on Tx2 while Tx1 runs `ALTER SEQUENCE` (no RESTART).
  env.MustExec("CREATE SEQUENCE s_dyn");
  env.MustExec("CREATE TABLE seq_names (name TEXT)");
  env.MustExec("INSERT INTO seq_names VALUES ('s_dyn'), ('s_dyn'), ('s_dyn')");
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  ASSERT_TRUE(s1->Execute("ALTER SEQUENCE s_dyn MAXVALUE 1000").ok());
  ASSERT_TRUE(s2->Execute("SELECT nextval(name) FROM seq_names").ok());
  ASSERT_TRUE(s1->Execute("COMMIT").ok());
  // Next value MUST continue from 4, never rewinding back to 1!
  EXPECT_EQ(env.MustExec("SELECT nextval('s_dyn')").rows[0][0].GetInt8(), 4);

  // ---------------------------------------------------------------------------
  // Important #5: Constraint-name uniqueness across PK, UNIQUE, and CHECK
  // ---------------------------------------------------------------------------
  EXPECT_EQ(
      env.ExecStatus(
             "CREATE TABLE dup_c1 (id INT PRIMARY KEY, "
             "CONSTRAINT dup_c1_pkey CHECK (id > 0))")
          .sql_state(),
      SqlState::DUPLICATE_OBJECT);
  EXPECT_EQ(
      env.ExecStatus(
             "CREATE TABLE dup_c2 (a INT, CONSTRAINT c_same UNIQUE (a), "
             "CONSTRAINT c_same CHECK (a > 0))")
          .sql_state(),
      SqlState::DUPLICATE_OBJECT);

  // ---------------------------------------------------------------------------
  // Minor #1: `::regclass` unescaping `""` -> `"`
  // ---------------------------------------------------------------------------
  env.MustExec("CREATE SEQUENCE \"q\"\"seq\"");
  EXPECT_EQ(
      env.MustExec("SELECT nextval('\"q\"\"seq\"'::regclass)").rows[0][0].GetInt8(),
      1);

  // ---------------------------------------------------------------------------
  // Minor #5: `ALTER SEQUENCE` direction flip flushes `seq_val` on disk
  // ---------------------------------------------------------------------------
  env.MustExec("CREATE SEQUENCE s_flip START WITH 1 INCREMENT BY 1 CACHE 16");
  EXPECT_EQ(env.MustExec("SELECT nextval('s_flip')").rows[0][0].GetInt8(), 1);
  EXPECT_EQ(env.MustExec("SELECT nextval('s_flip')").rows[0][0].GetInt8(), 2);
  env.MustExec(
      "ALTER SEQUENCE s_flip INCREMENT BY -1 MINVALUE -100 MAXVALUE 100");
  // Simulate crash/reopen right after direction flip without calling nextval.
  s1.reset();
  s2.reset();
  env.session.reset();
  env.db.reset();
  {
    DbConfig cfg;
    cfg.data_dir = env.dir.string();
    cfg.gc_interval_ms = 0;
    env.db = Database::Open(cfg).value();
    env.session = env.db->CreateSession();
  }
  // After restart, descending sequence MUST step down from 2 -> 1 (not from old
  // ascending HWM 16 -> 15!).
  EXPECT_EQ(env.MustExec("SELECT nextval('s_flip')").rows[0][0].GetInt8(), 1);
}

}  // namespace
}  // namespace rocksql
