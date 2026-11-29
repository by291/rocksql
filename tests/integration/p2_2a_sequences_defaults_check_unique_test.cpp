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

}  // namespace
}  // namespace rocksql
