// =============================================================================
// tests/integration/upsert_and_join_dml_test.cpp — DML Suite
// =============================================================================
//
// Verifies `, `UPDATE... FROM`,
// `DELETE ... USING`, and `WITH ... UPDATE / DELETE`):
//   - Task 1: `ON CONFLICT` parsing, arbiter resolution (omitted / column-list
//     / `ON CONSTRAINT`), `EXCLUDED` vs target table scoping, subquery
//     pre-planning, MDL extraction, and `EXPLAIN` rendering
//   - Task 2: `PhysicalInsert` `ON CONFLICT DO NOTHING / DO UPDATE` execution,
//     intra-statement `21000` / vacated-key reuse, PK & unique index value
//     maintenance, `RETURNING`, and concurrent `READ COMMITTED` / `REPEATABLE
//     READ` behavior
//   - Task 3: `UPDATE ... FROM`, `DELETE ... USING`, and `WITH ... UPDATE /
//     DELETE` planning, Optimizer (`HashJoin`, `IndexScan`, `ColumnPruning`),
//     and MDL extraction
//   - Task 4: Multi-table `UPDATE` / `DELETE` execution, target-PK
//     deduplication, `fast_chunk` full-width slicing, slow-path spilled
//     `RETURNING`, and concurrent `40001` conflict detection
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "parser/parser.hpp"
#include "server/database.hpp"
#include "server/mdl_extractor.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

struct P21bTestDb {
  std::filesystem::path dir;
  std::unique_ptr<Database> db;
  std::unique_ptr<Session> session;

  explicit P21bTestDb(std::string_view suffix, uint64_t spill_bytes = 0) {
    dir = std::filesystem::temp_directory_path() /
          ("rocksql_p2_1b_test_" + std::string(suffix));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    DbConfig cfg;
    cfg.data_dir = dir.string();
    cfg.gc_interval_ms = 0;
    if (spill_bytes > 0) {
      cfg.txn_buffer_spill_bytes = spill_bytes;
    }
    db = Database::Open(cfg).value();
    session = db->CreateSession();
  }

  ~P21bTestDb() {
    session.reset();
    db.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
};

QueryResult MustExec(Session& s, std::string_view sql) {
  auto res = s.Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                        << "\n  error: " << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value()[0]);
}

std::string MustExplain(Session& s, std::string_view sql) {
  QueryResult qr = MustExec(s, sql);
  std::string out;
  for (const auto& row : qr.rows) {
    out += row[0].GetText();
    out.push_back('\n');
  }
  return out;
}

void ExpectError(Session& s, std::string_view sql, SqlState expected_state) {
  auto res = s.Execute(sql);
  EXPECT_FALSE(res.ok()) << "Expected SQL error for: " << sql;
  if (!res.ok()) {
    EXPECT_EQ(res.status().sql_state(), expected_state)
        << "SQL: " << sql << " -> " << res.status().message();
  }
}

// Verifies Task 1: `INSERT ... ON CONFLICT` parsing, arbiter resolution,
// `EXCLUDED` vs target table scoping, subquery pre-planning (`InitPlan`),
// `EXPLAIN` rendering, semantic validation errors, and MDL extraction.
TEST(UpsertAndJoinDmlTest, OnConflictParseBindPlanExplainAndValidation) {
  P21bTestDb env("on_conflict_plan");

  MustExec(*env.session,
           "CREATE TABLE users ("
           "  id INT PRIMARY KEY,"
           "  email TEXT,"
           "  v INT"
           ")");
  MustExec(*env.session, "CREATE UNIQUE INDEX uq_users_email ON users (email)");
  MustExec(*env.session, "CREATE INDEX idx_users_v ON users (v)");
  MustExec(*env.session, "CREATE TABLE bonus (k INT PRIMARY KEY, delta INT)");

  // 1. `EXPLAIN` for `ON CONFLICT DO NOTHING` (omitted arbiter).
  const std::string exp_nothing = MustExplain(
      *env.session,
      "EXPLAIN INSERT INTO users VALUES (1, 'a@x', 10) ON CONFLICT DO NOTHING");
  EXPECT_NE(exp_nothing.find("Insert into users (on_conflict=DO NOTHING)"),
            std::string::npos)
      << exp_nothing;

  // 2. `EXPLAIN` for `ON CONFLICT (id) DO UPDATE ... RETURNING *` with target
  //    alias, `EXCLUDED`, `WHERE`, and an uncorrelated subquery (`InitPlan`).
  const std::string exp_update =
      MustExplain(*env.session,
                  "EXPLAIN INSERT INTO users AS u VALUES (1, 'a@x', 10) "
                  "ON CONFLICT (id) DO UPDATE "
                  "  SET v = u.v + EXCLUDED.v + (SELECT COUNT(*) FROM bonus) "
                  "  WHERE u.v < 100 "
                  "RETURNING u.id, u.v");
  EXPECT_NE(exp_update.find(
                "Insert into users (on_conflict=DO UPDATE, returning=true)"),
            std::string::npos)
      << exp_update;
  EXPECT_NE(exp_update.find("InitPlan"), std::string::npos) << exp_update;

  // 3. Unique secondary index arbiter & `ON CONSTRAINT` arbiter bind cleanly.
  const std::string exp_uq =
      MustExplain(*env.session,
                  "EXPLAIN INSERT INTO users VALUES (2, 'b@x', 20) "
                  "ON CONFLICT (email) DO UPDATE SET v = EXCLUDED.v");
  EXPECT_NE(exp_uq.find("Insert into users (on_conflict=DO UPDATE)"),
            std::string::npos)
      << exp_uq;

  const std::string exp_con =
      MustExplain(*env.session,
                  "EXPLAIN INSERT INTO users VALUES (2, 'b@x', 20) "
                  "ON CONFLICT ON CONSTRAINT uq_users_email DO NOTHING");
  EXPECT_NE(exp_con.find("Insert into users (on_conflict=DO NOTHING)"),
            std::string::npos)
      << exp_con;

  const std::string exp_pkey = MustExplain(
      *env.session,
      "EXPLAIN INSERT INTO users VALUES (2, 'b@x', 20) "
      "ON CONFLICT ON CONSTRAINT users_pkey DO UPDATE SET v = EXCLUDED.v");
  EXPECT_NE(exp_pkey.find("Insert into users (on_conflict=DO UPDATE)"),
            std::string::npos)
      << exp_pkey;

  // 4. Semantic validation errors:
  //    - Non-unique column arbiter -> `42P10` (`INVALID_COLUMN_REFERENCE`).
  ExpectError(*env.session,
              "EXPLAIN INSERT INTO users VALUES (1, 'a@x', 10) "
              "ON CONFLICT (v) DO NOTHING",
              SqlState::INVALID_COLUMN_REFERENCE);

  //    - Unknown constraint name -> `42704` (`UNDEFINED_OBJECT`).
  ExpectError(*env.session,
              "EXPLAIN INSERT INTO users VALUES (1, 'a@x', 10) "
              "ON CONFLICT ON CONSTRAINT no_such_con DO NOTHING",
              SqlState::UNDEFINED_OBJECT);

  //    - `DO UPDATE` without arbiter -> `42601` (`SYNTAX_ERROR`).
  ExpectError(*env.session,
              "EXPLAIN INSERT INTO users VALUES (1, 'a@x', 10) "
              "ON CONFLICT DO UPDATE SET v = 1",
              SqlState::SYNTAX_ERROR);

  //    - Ambiguous unqualified column reference in `DO UPDATE` -> `42702`.
  ExpectError(*env.session,
              "EXPLAIN INSERT INTO users VALUES (1, 'a@x', 10) "
              "ON CONFLICT (id) DO UPDATE SET v = v + 1",
              SqlState::AMBIGUOUS_COLUMN);

  //    - Target aliased as `excluded` collides with `EXCLUDED` -> `42712`.
  ExpectError(*env.session,
              "EXPLAIN INSERT INTO users AS excluded VALUES (1, 'a@x', 10) "
              "ON CONFLICT (id) DO UPDATE SET v = 1",
              SqlState::DUPLICATE_ALIAS);

  //    - `EXCLUDED` is NOT visible inside `RETURNING` -> `42P01` / `42703`.
  auto ret_excl = env.session->Execute(
      "EXPLAIN INSERT INTO users VALUES (1, 'a@x', 10) "
      "ON CONFLICT (id) DO UPDATE SET v = EXCLUDED.v RETURNING EXCLUDED.v");
  EXPECT_FALSE(ret_excl.ok());

  //    - Partial index predicate in arbiter now matches compatible unique
  //      indexes (`uq_users_email`).
  const std::string exp_partial_arb =
      MustExplain(*env.session,
                  "EXPLAIN INSERT INTO users VALUES (1, 'a@x', 10) "
                  "ON CONFLICT (email) WHERE email IS NOT NULL DO NOTHING");
  EXPECT_NE(exp_partial_arb.find("Insert into users (on_conflict=DO NOTHING)"),
            std::string::npos)
      << exp_partial_arb;

  // 5. `ExtractMdlTargets` locks tables read inside `DO UPDATE SET / WHERE`.
  auto parsed = Parser::Parse(
      "INSERT INTO users VALUES (1, 'a@x', 10) "
      "ON CONFLICT (id) DO UPDATE "
      "  SET v = EXCLUDED.v + (SELECT COUNT(*) FROM bonus)");
  ASSERT_TRUE(parsed.ok()) << parsed.status().message();
  const std::vector<MdlLockTarget> targets =
      ExtractMdlTargets(*parsed.value()[0], env.db->catalog()->View());
  std::unordered_set<std::string> locked_tables;
  for (const MdlLockTarget& t : targets) {
    if (t.kind == LockResourceKind::RELATION) {
      locked_tables.insert(t.name);
    }
  }
  EXPECT_TRUE(locked_tables.contains("users"));
  EXPECT_TRUE(locked_tables.contains("bonus"));
}

// Verifies Task 2 end-to-end execution of `INSERT ... ON CONFLICT DO NOTHING`
// and `DO UPDATE`, covering PK & unique secondary index arbiters, `ON
// CONSTRAINT`, NULL distinctness, `WHERE` skip, keyless `_rowid` preservation,
// PK-change rewriting unchanged non-NULL unique index values, `21000`
// double-affect, `23505` non-arbiter conflict, intra-statement vacated-key
// reuse, and `RETURNING`.
TEST(UpsertAndJoinDmlTest,
     OnConflictDoNothingAndDoUpdateExecutionAndReturning) {
  P21bTestDb env("on_conflict_exec");

  MustExec(*env.session,
           "CREATE TABLE users ("
           "  id INT PRIMARY KEY,"
           "  email TEXT,"
           "  v INT NOT NULL"
           ")");
  MustExec(*env.session, "CREATE UNIQUE INDEX uq_users_email ON users (email)");
  MustExec(*env.session, "CREATE TABLE keyless_u (code TEXT, v INT)");
  MustExec(*env.session,
           "CREATE UNIQUE INDEX uq_keyless_code ON keyless_u (code)");

  // 1. Seed initial rows.
  MustExec(*env.session,
           "INSERT INTO users VALUES (1, 'a@x', 10), (2, 'b@x', 20)");

  // 2. Omitted-arbiter `DO NOTHING` skips PK conflict, unique index conflict,
  //    and intra-statement duplicate, returning only newly inserted rows.
  QueryResult dn1 = MustExec(*env.session,
                             "INSERT INTO users VALUES "
                             "  (1, 'new1@x', 1), "
                             "  (3, 'b@x', 2), "
                             "  (4, 'd@x', 40), "
                             "  (4, 'd2@x', 41), "
                             "  (5, NULL, 50), "
                             "  (6, NULL, 60) "
                             "ON CONFLICT DO NOTHING RETURNING id, email, v");
  EXPECT_EQ(dn1.command_tag, "INSERT 0 3");
  EXPECT_EQ(dn1.rows_affected, 3u);
  ASSERT_EQ(dn1.rows.size(), 3u);
  EXPECT_EQ(dn1.rows[0][0].GetInt4(), 4);
  EXPECT_EQ(dn1.rows[1][0].GetInt4(), 5);
  EXPECT_TRUE(dn1.rows[1][1].IsNull());
  EXPECT_EQ(dn1.rows[2][0].GetInt4(), 6);
  EXPECT_TRUE(dn1.rows[2][1].IsNull());

  // 3. Explicit `(email)` arbiter `DO NOTHING` still raises `23505` on a
  //    non-arbiter PK violation.
  ExpectError(*env.session,
              "INSERT INTO users VALUES (1, 'brand_new@x', 99) "
              "ON CONFLICT (email) DO NOTHING",
              SqlState::UNIQUE_VIOLATION);

  // 4. `ON CONFLICT (id) DO UPDATE SET ... WHERE ... RETURNING *`:
  //    - id=1 (`v=10 < 15`): updates to `v = 10 + 5 = 15`, returned!
  //    - id=2 (`v=20 >= 15`): skipped by `WHERE`, NOT mutated, NOT returned!
  //    - id=7: inserted freshly (`v = 70`), returned!
  QueryResult du1 = MustExec(*env.session,
                             "INSERT INTO users AS u VALUES "
                             "  (1, 'a@x', 5), "
                             "  (2, 'b@x', 5), "
                             "  (7, 'g@x', 70) "
                             "ON CONFLICT (id) DO UPDATE "
                             "  SET v = u.v + EXCLUDED.v "
                             "  WHERE u.v < 15 "
                             "RETURNING u.id, u.v");
  EXPECT_EQ(du1.command_tag, "INSERT 0 2");
  ASSERT_EQ(du1.rows.size(), 2u);
  EXPECT_EQ(du1.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(du1.rows[0][1].GetInt4(), 15);
  EXPECT_EQ(du1.rows[1][0].GetInt4(), 7);
  EXPECT_EQ(du1.rows[1][1].GetInt4(), 70);

  // Verify id=2 stayed unchanged at `v = 20`.
  QueryResult check2 =
      MustExec(*env.session, "SELECT v FROM users WHERE id = 2");
  ASSERT_EQ(check2.rows.size(), 1u);
  EXPECT_EQ(check2.rows[0][0].GetInt4(), 20);

  // 5. Unique secondary index arbiter `ON CONFLICT (email) DO UPDATE` updating
  //    the row AND changing its PK (`id: 1 -> 101`) while keeping `email='a@x'`
  //    unchanged: verifies the unchanged non-NULL unique index value rewrites
  //    its embedded PK (`101`) so an index lookup on `email = 'a@x'` succeeds!
  QueryResult du_pk =
      MustExec(*env.session,
               "INSERT INTO users VALUES (999, 'a@x', 500) "
               "ON CONFLICT (email) DO UPDATE SET id = 101, v = EXCLUDED.v "
               "RETURNING id, email, v");
  EXPECT_EQ(du_pk.command_tag, "INSERT 0 1");
  ASSERT_EQ(du_pk.rows.size(), 1u);
  EXPECT_EQ(du_pk.rows[0][0].GetInt4(), 101);
  EXPECT_EQ(du_pk.rows[0][1].GetText(), "a@x");
  EXPECT_EQ(du_pk.rows[0][2].GetInt4(), 500);

  QueryResult by_email =
      MustExec(*env.session, "SELECT id, v FROM users WHERE email = 'a@x'");
  ASSERT_EQ(by_email.rows.size(), 1u);
  EXPECT_EQ(by_email.rows[0][0].GetInt4(), 101);
  EXPECT_EQ(by_email.rows[0][1].GetInt4(), 500);

  // 6. Intra-statement vacated-key reuse:
  //    Row 1 conflicts on `id=2`, shifts its PK `2 -> 202` (vacating `id=2`);
  //    Row 2 in the SAME statement inserts fresh `id=2` cleanly!
  QueryResult reuse =
      MustExec(*env.session,
               "INSERT INTO users VALUES (2, 'b@x', 222), (2, 'b_new@x', 2) "
               "ON CONFLICT (id) DO UPDATE SET id = 202, v = EXCLUDED.v "
               "RETURNING id, email, v");
  EXPECT_EQ(reuse.command_tag, "INSERT 0 2");
  ASSERT_EQ(reuse.rows.size(), 2u);
  EXPECT_EQ(reuse.rows[0][0].GetInt4(), 202);
  EXPECT_EQ(reuse.rows[1][0].GetInt4(), 2);
  EXPECT_EQ(reuse.rows[1][1].GetText(), "b_new@x");

  // 7. Same-statement double-affect in `DO UPDATE` raises `21000`.
  ExpectError(*env.session,
              "INSERT INTO users VALUES (4, 'd@x', 1), (4, 'd@x', 2) "
              "ON CONFLICT (id) DO UPDATE SET v = EXCLUDED.v",
              SqlState::CARDINALITY_VIOLATION);

  // 8. Keyless table with unique secondary index `ON CONFLICT ON CONSTRAINT`
  //    preserves hidden `_rowid` and excludes it from `RETURNING *`.
  MustExec(*env.session, "INSERT INTO keyless_u VALUES ('k1', 10)");
  QueryResult kl_up =
      MustExec(*env.session,
               "INSERT INTO keyless_u VALUES ('k1', 99), ('k2', 20) "
               "ON CONFLICT ON CONSTRAINT uq_keyless_code "
               "  DO UPDATE SET v = keyless_u.v + EXCLUDED.v "
               "RETURNING *");
  EXPECT_EQ(kl_up.command_tag, "INSERT 0 2");
  ASSERT_EQ(kl_up.columns.size(), 2u);
  ASSERT_EQ(kl_up.rows.size(), 2u);
  EXPECT_EQ(kl_up.rows[0][0].GetText(), "k1");
  EXPECT_EQ(kl_up.rows[0][1].GetInt4(), 109);
  EXPECT_EQ(kl_up.rows[1][0].GetText(), "k2");
  EXPECT_EQ(kl_up.rows[1][1].GetInt4(), 20);
}

// Verifies Task 2 concurrent `ON CONFLICT` behavior:
//   1. Two concurrent `READ COMMITTED` sessions running `INSERT ... ON CONFLICT
//      (id) DO UPDATE` serialize on the PK row lock so the second session sees
//      the first session's committed row and runs `DO UPDATE` (no `23505`).
//   2. Concurrent `READ COMMITTED` `DELETE` + `INSERT ... ON CONFLICT DO
//      NOTHING` inserts the new row cleanly instead of dropping it on stale
//      snapshot visibility.
//   3. Concurrent `REPEATABLE READ` conflicting commit raises `40001`.
TEST(UpsertAndJoinDmlTest, OnConflictConcurrentReadCommittedAndRepeatableRead) {
  P21bTestDb env("on_conflict_conc");

  MustExec(*env.session, "CREATE TABLE counters (id INT PRIMARY KEY, v INT)");

  std::unique_ptr<Session> s2 = env.db->CreateSession();
  MustExec(*env.session,
           "SET SESSION CHARACTERISTICS AS TRANSACTION ISOLATION LEVEL "
           "READ COMMITTED");
  MustExec(*s2,
           "SET SESSION CHARACTERISTICS AS TRANSACTION ISOLATION LEVEL "
           "READ COMMITTED");

  // 1. Concurrent `READ COMMITTED` `ON CONFLICT (id) DO UPDATE` race on new key.
  MustExec(*env.session, "BEGIN");
  MustExec(*env.session,
           "INSERT INTO counters VALUES (1, 10) "
           "ON CONFLICT (id) DO UPDATE SET v = counters.v + EXCLUDED.v");

  std::promise<QueryResult> upsert_promise;
  auto upsert_future = upsert_promise.get_future();
  std::thread t_upsert([&]() {
    QueryResult qr =
        MustExec(*s2,
                 "INSERT INTO counters VALUES (1, 5) "
                 "ON CONFLICT (id) DO UPDATE SET v = counters.v + EXCLUDED.v "
                 "RETURNING id, v");
    upsert_promise.set_value(std::move(qr));
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  MustExec(*env.session, "COMMIT");
  t_upsert.join();

  QueryResult upsert_res = upsert_future.get();
  EXPECT_EQ(upsert_res.command_tag, "INSERT 0 1");
  ASSERT_EQ(upsert_res.rows.size(), 1u);
  EXPECT_EQ(upsert_res.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(upsert_res.rows[0][1].GetInt4(), 15);

  // 2. Concurrent `READ COMMITTED` `DELETE` followed by `INSERT ... ON CONFLICT
  //    DO NOTHING`: once `s1` commits the delete, `s2` must observe the
  //    tombstone via `GetLatestCommittedRow` and insert `(1, 99)` cleanly.
  MustExec(*env.session, "BEGIN");
  MustExec(*env.session, "DELETE FROM counters WHERE id = 1");

  std::promise<QueryResult> del_ins_promise;
  auto del_ins_future = del_ins_promise.get_future();
  std::thread t_del_ins([&]() {
    QueryResult qr =
        MustExec(*s2,
                 "INSERT INTO counters VALUES (1, 99) ON CONFLICT DO NOTHING "
                 "RETURNING id, v");
    del_ins_promise.set_value(std::move(qr));
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  MustExec(*env.session, "COMMIT");
  t_del_ins.join();

  QueryResult del_ins_res = del_ins_future.get();
  EXPECT_EQ(del_ins_res.command_tag, "INSERT 0 1");
  ASSERT_EQ(del_ins_res.rows.size(), 1u);
  EXPECT_EQ(del_ins_res.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(del_ins_res.rows[0][1].GetInt4(), 99);

  // 3. `REPEATABLE READ` concurrent conflicting commit raises `40001`.
  MustExec(*s2, "BEGIN ISOLATION LEVEL REPEATABLE READ");
  MustExec(*s2, "SELECT COUNT(*) FROM counters");  // Pin snapshot read_ts.
  MustExec(*env.session, "UPDATE counters SET v = 200 WHERE id = 1");

  ExpectError(*s2,
              "INSERT INTO counters VALUES (1, 1) "
              "ON CONFLICT (id) DO UPDATE SET v = counters.v + EXCLUDED.v",
              SqlState::SERIALIZATION_FAILURE);
  MustExec(*s2, "ROLLBACK");
}

// Verifies Task 3: `UPDATE ... FROM`, `DELETE ... USING`, and `WITH ... UPDATE
// / DELETE` parsing, binding (`42712` duplicate alias check), standard
// `LogicalJoin` planning, Optimizer (`HashJoin`, `IndexScan`, `ColumnPruning`
// preserving target columns while pruning unused `FROM`/`USING` columns), and
// canonical MDL extraction.
TEST(UpsertAndJoinDmlTest, UpdateFromDeleteUsingWithCtePlanOptimizerAndMdl) {
  P21bTestDb env("update_from_plan");

  MustExec(*env.session,
           "CREATE TABLE big_t (id INT PRIMARY KEY, v INT, note TEXT)");
  MustExec(*env.session,
           "CREATE TABLE small_s (id INT PRIMARY KEY, v INT, tag TEXT, "
           "unused_a INT, unused_b TEXT)");

  // 1. `EXPLAIN UPDATE big_t SET v = small_s.v FROM small_s WHERE big_t.id =
  //    small_s.id` uses an equi-join (`MergeJoin` on PK-ordered scans or
  //    `HashJoin`) and prunes `unused_a` / `unused_b` / `tag` from `small_s`
  //    while keeping ALL `big_t` columns intact.
  const std::string upd_exp =
      MustExplain(*env.session,
                  "EXPLAIN UPDATE big_t SET v = small_s.v "
                  "FROM small_s WHERE big_t.id = small_s.id");
  EXPECT_NE(upd_exp.find("Update big_t"), std::string::npos) << upd_exp;
  EXPECT_TRUE(upd_exp.find("MergeJoin") != std::string::npos ||
              upd_exp.find("HashJoin") != std::string::npos)
      << upd_exp;
  EXPECT_NE(upd_exp.find("cols=[id, v]"), std::string::npos) << upd_exp;
  EXPECT_EQ(upd_exp.find("unused_a"), std::string::npos) << upd_exp;
  EXPECT_EQ(upd_exp.find("unused_b"), std::string::npos) << upd_exp;

  // 2. Selective PK predicate on `small_s` picks `IndexScan on small_s`.
  const std::string upd_idx_exp = MustExplain(
      *env.session,
      "EXPLAIN UPDATE big_t SET v = small_s.v "
      "FROM small_s WHERE big_t.id = small_s.id AND small_s.id = 42");
  EXPECT_NE(upd_idx_exp.find("IndexScan on small_s using PRIMARY"),
            std::string::npos)
      << upd_idx_exp;

  // 3. `DELETE ... USING ... RETURNING` exposes both target and `USING` cols.
  const std::string del_exp =
      MustExplain(*env.session,
                  "EXPLAIN DELETE FROM big_t AS t USING small_s AS s "
                  "WHERE t.id = s.id RETURNING t.id, s.tag");
  EXPECT_NE(del_exp.find("Projection (id, tag)"), std::string::npos) << del_exp;
  EXPECT_NE(del_exp.find("Delete from big_t (returning=true)"),
            std::string::npos)
      << del_exp;
  EXPECT_TRUE(del_exp.find("MergeJoin") != std::string::npos ||
              del_exp.find("HashJoin") != std::string::npos)
      << del_exp;
  EXPECT_EQ(del_exp.find("unused_a"), std::string::npos) << del_exp;

  // 4. `WITH` CTE on `UPDATE` and `DELETE`.
  const std::string with_upd_exp = MustExplain(
      *env.session,
      "EXPLAIN WITH src AS (SELECT id, v FROM small_s WHERE id > 0) "
      "UPDATE big_t SET v = src.v FROM src WHERE big_t.id = src.id");
  EXPECT_NE(with_upd_exp.find("Update big_t"), std::string::npos)
      << with_upd_exp;
  EXPECT_TRUE(with_upd_exp.find("MergeJoin") != std::string::npos ||
              with_upd_exp.find("HashJoin") != std::string::npos)
      << with_upd_exp;

  const std::string with_del_exp = MustExplain(
      *env.session,
      "EXPLAIN WITH src AS (SELECT id FROM small_s) "
      "DELETE FROM big_t USING src WHERE big_t.id = src.id RETURNING big_t.id");
  EXPECT_NE(with_del_exp.find("Delete from big_t (returning=true)"),
            std::string::npos)
      << with_del_exp;

  // 5. Duplicate table/alias between target and `FROM`/`USING` fails (`42712`).
  ExpectError(*env.session,
              "EXPLAIN UPDATE big_t SET v = 1 FROM big_t WHERE big_t.id = 1",
              SqlState::DUPLICATE_ALIAS);
  ExpectError(*env.session,
              "EXPLAIN DELETE FROM big_t AS x USING small_s AS x "
              "WHERE x.id = 1",
              SqlState::DUPLICATE_ALIAS);

  // 6. `ExtractMdlTargets` locks target + `FROM`/`USING` + `WITH` CTE tables.
  auto parsed = Parser::Parse(
      "WITH c AS (SELECT id, v FROM small_s) "
      "UPDATE big_t SET v = c.v FROM c WHERE big_t.id = c.id");
  ASSERT_TRUE(parsed.ok()) << parsed.status().message();
  const std::vector<MdlLockTarget> targets =
      ExtractMdlTargets(*parsed.value()[0], env.db->catalog()->View());
  std::unordered_set<std::string> locked_tables;
  for (const MdlLockTarget& t : targets) {
    if (t.kind == LockResourceKind::RELATION) {
      locked_tables.insert(t.name);
    }
  }
  EXPECT_TRUE(locked_tables.contains("big_t"));
  EXPECT_TRUE(locked_tables.contains("small_s"));
}

// Verifies Task 4 end-to-end execution of `UPDATE ... FROM`, `DELETE ...
// USING`, and `WITH ... UPDATE / DELETE`, including:
//   - Multi-table `UPDATE ... FROM ... RETURNING t.*, s.tag` with `JoinOrder`
//     placing small `FROM` table on build side
//   - Duplicate target-row deduplication (`seen_target_pks_`) and full-width
//     `fast_chunk` slicing when a target row joins multiple `FROM`/`USING` rows
//   - Slow-path PK-shifting `UPDATE ... FROM ... RETURNING t.id, s.tag`
//     (and spilled slow-path compatibility)
//   - Keyless table `UPDATE ... FROM` & `DELETE ... USING`
//   - `WITH ... UPDATE` & `WITH ... DELETE`
//   - Concurrent modification of a target row raising `40001`
TEST(UpsertAndJoinDmlTest,
     UpdateFromDeleteUsingExecutionDedupSlowPathReturningAndConcurrency) {
  P21bTestDb env("update_from_exec");

  MustExec(*env.session,
           "CREATE TABLE items (id INT PRIMARY KEY, v INT, label TEXT)");
  MustExec(*env.session,
           "CREATE TABLE deltas (k INT PRIMARY KEY, item_id INT, dv INT, "
           "tag TEXT)");
  MustExec(*env.session, "CREATE TABLE keyless_t (a INT, b TEXT)");

  MustExec(
      *env.session,
      "INSERT INTO items VALUES "
      "  (1, 10, 'one'), (2, 20, 'two'), (3, 30, 'three'), (4, 40, 'four')");
  // Notice `item_id = 1` appears TWICE (`k=10` and `k=11`) to test dedup!
  MustExec(*env.session,
           "INSERT INTO deltas VALUES "
           "  (10, 1, 5, 'd1a'), "
           "  (11, 1, 50, 'd1b'), "
           "  (12, 2, 7, 'd2')");

  // 1. `UPDATE ... FROM ... RETURNING t.id, t.v, s.tag` with duplicate match
  //    on `id = 1`: `id = 1` must be updated AT MOST ONCE (not `10 + 5 + 50`),
  //    and `id = 2` updated to `27`, returning exactly 2 rows (`UPDATE 2`).
  QueryResult u1 = MustExec(*env.session,
                            "UPDATE items AS t SET v = t.v + s.dv "
                            "FROM deltas AS s WHERE t.id = s.item_id "
                            "RETURNING t.id, t.v, s.tag");
  EXPECT_EQ(u1.command_tag, "UPDATE 2");
  EXPECT_EQ(u1.rows_affected, 2u);
  ASSERT_EQ(u1.rows.size(), 2u);

  int32_t v1_seen = -1;
  int32_t v2_seen = -1;
  for (const auto& r : u1.rows) {
    if (r[0].GetInt4() == 1) {
      v1_seen = r[1].GetInt4();
      EXPECT_TRUE(r[2].GetText() == "d1a" || r[2].GetText() == "d1b");
    } else if (r[0].GetInt4() == 2) {
      v2_seen = r[1].GetInt4();
      EXPECT_EQ(r[2].GetText(), "d2");
    }
  }
  EXPECT_TRUE(v1_seen == 15 || v1_seen == 60) << "Unexpected v1=" << v1_seen;
  EXPECT_EQ(v2_seen, 27);

  // 2. Slow-path PK-shifting `UPDATE ... FROM ... RETURNING t.id, t.label, s.tag`.
  MustExec(
      *env.session,
      "CREATE TABLE pk_map (old_id INT PRIMARY KEY, new_id INT, tag TEXT)");
  MustExec(*env.session,
           "INSERT INTO pk_map VALUES (3, 300, 'm3'), (4, 400, 'm4')");

  QueryResult u_slow =
      MustExec(*env.session,
               "UPDATE items AS t SET id = m.new_id, label = m.tag "
               "FROM pk_map AS m WHERE t.id = m.old_id "
               "RETURNING t.id, t.label, m.tag");
  EXPECT_EQ(u_slow.command_tag, "UPDATE 2");
  ASSERT_EQ(u_slow.rows.size(), 2u);
  std::unordered_set<int32_t> moved_ids;
  for (const auto& r : u_slow.rows) {
    moved_ids.insert(r[0].GetInt4());
    EXPECT_EQ(r[1].GetText(), r[2].GetText());
  }
  EXPECT_TRUE(moved_ids.contains(300));
  EXPECT_TRUE(moved_ids.contains(400));

  // 3. `DELETE ... USING ... RETURNING t.id, s.tag` with duplicate `USING`
  //    matches on `id = 1`: must delete `id = 1` and `id = 2` cleanly once
  //    each (`DELETE 2`), returning both target and `USING` columns.
  QueryResult d1 = MustExec(
      *env.session,
      "DELETE FROM items AS t USING deltas AS s WHERE t.id = s.item_id "
      "RETURNING t.id, s.tag");
  EXPECT_EQ(d1.command_tag, "DELETE 2");
  ASSERT_EQ(d1.rows.size(), 2u);

  QueryResult rem = MustExec(*env.session, "SELECT id FROM items ORDER BY id");
  ASSERT_EQ(rem.rows.size(), 2u);
  EXPECT_EQ(rem.rows[0][0].GetInt4(), 300);
  EXPECT_EQ(rem.rows[1][0].GetInt4(), 400);

  // 4. `WITH ... UPDATE` and `WITH ... DELETE` end-to-end.
  QueryResult wu =
      MustExec(*env.session,
               "WITH bump AS (SELECT 300 AS target_id, 999 AS new_v) "
               "UPDATE items SET v = bump.new_v FROM bump "
               "WHERE items.id = bump.target_id RETURNING items.id, items.v");
  EXPECT_EQ(wu.command_tag, "UPDATE 1");
  ASSERT_EQ(wu.rows.size(), 1u);
  EXPECT_EQ(wu.rows[0][0].GetInt4(), 300);
  EXPECT_EQ(wu.rows[0][1].GetInt4(), 999);

  QueryResult wd =
      MustExec(*env.session,
               "WITH gone AS (SELECT 400 AS target_id) "
               "DELETE FROM items USING gone WHERE items.id = gone.target_id "
               "RETURNING items.id");
  EXPECT_EQ(wd.command_tag, "DELETE 1");
  ASSERT_EQ(wd.rows.size(), 1u);
  EXPECT_EQ(wd.rows[0][0].GetInt4(), 400);

  // 5. Keyless table `UPDATE ... FROM` and `DELETE ... USING` (`RETURNING *`
  //    never leaks `_rowid`).
  MustExec(*env.session, "INSERT INTO keyless_t VALUES (300, 'init')");
  QueryResult klu =
      MustExec(*env.session,
               "UPDATE keyless_t SET b = items.label FROM items "
               "WHERE keyless_t.a = items.id RETURNING keyless_t.*");
  EXPECT_EQ(klu.command_tag, "UPDATE 1");
  ASSERT_EQ(klu.columns.size(), 2u);
  ASSERT_EQ(klu.rows.size(), 1u);
  EXPECT_EQ(klu.rows[0][1].GetText(), "m3");

  QueryResult kld =
      MustExec(*env.session,
               "DELETE FROM keyless_t USING items WHERE keyless_t.a = items.id "
               "RETURNING keyless_t.*");
  EXPECT_EQ(kld.command_tag, "DELETE 1");
  ASSERT_EQ(kld.columns.size(), 2u);
  ASSERT_EQ(kld.rows.size(), 1u);

  // 6. Concurrent modification of a target row during `UPDATE ... FROM` under
  //    `READ COMMITTED` raises `40001` (`allow_single_table_epq = false`).
  std::unique_ptr<Session> s2 = env.db->CreateSession();
  MustExec(*s2,
           "SET SESSION CHARACTERISTICS AS TRANSACTION ISOLATION LEVEL "
           "READ COMMITTED");

  MustExec(*env.session, "BEGIN");
  MustExec(*env.session, "UPDATE items SET v = 1234 WHERE id = 300");

  std::promise<Status> conc_promise;
  auto conc_future = conc_promise.get_future();
  std::thread t_conc([&]() {
    auto res = s2->Execute(
        "UPDATE items SET v = items.v + 1 FROM pk_map "
        "WHERE items.id = pk_map.new_id");
    conc_promise.set_value(res.ok() ? Status::Ok() : res.status());
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  MustExec(*env.session, "COMMIT");
  t_conc.join();

  const Status conc_st = conc_future.get();
  EXPECT_FALSE(conc_st.ok());
  EXPECT_EQ(conc_st.sql_state(), SqlState::SERIALIZATION_FAILURE);
}

TEST(UpsertAndJoinDmlTest, ConcurrencySpillAndEdgeCases) {
  P21bTestDb env("review_fixes", /*spill_bytes=*/128);

  MustExec(*env.session,
           "CREATE TABLE users (id INT PRIMARY KEY, email TEXT, v INT)");
  MustExec(*env.session, "CREATE UNIQUE INDEX uq_users_email ON users (email)");

  // Finding 2: Non-default column ordering (`DESC`, `NULLS FIRST`, `ASC`) in
  // `ON CONFLICT` arbiter must be rejected with `0A000`.
  ExpectError(*env.session,
              "INSERT INTO users VALUES (1, 'a@x', 10) "
              "ON CONFLICT (email DESC) DO NOTHING",
              SqlState::FEATURE_NOT_SUPPORTED);
  ExpectError(*env.session,
              "INSERT INTO users VALUES (1, 'a@x', 10) "
              "ON CONFLICT (email NULLS FIRST) DO NOTHING",
              SqlState::FEATURE_NOT_SUPPORTED);
  ExpectError(*env.session,
              "INSERT INTO users VALUES (1, 'a@x', 10) "
              "ON CONFLICT (email ASC) DO NOTHING",
              SqlState::FEATURE_NOT_SUPPORTED);

  // Finding 1a: Concurrent `ON CONFLICT (id)` inserting `(1, 'a@x', 10)` vs
  // `READ COMMITTED` `ON CONFLICT (email) DO UPDATE` inserting `(2, 'a@x', 20)`
  // must serialize via canonical unique-index locking instead of racing into
  // commit-time `23505`.
  std::unique_ptr<Session> s_rc = env.db->CreateSession();
  MustExec(*s_rc,
           "SET SESSION CHARACTERISTICS AS TRANSACTION ISOLATION LEVEL "
           "READ COMMITTED");

  MustExec(*env.session, "BEGIN");
  MustExec(*env.session,
           "INSERT INTO users VALUES (1, 'a@x', 10) "
           "ON CONFLICT (id) DO NOTHING");

  std::promise<Status> p1;
  auto f1 = p1.get_future();
  std::thread t1([&]() {
    auto res = s_rc->Execute(
        "INSERT INTO users VALUES (2, 'a@x', 20) "
        "ON CONFLICT (email) DO UPDATE SET v = users.v + EXCLUDED.v");
    p1.set_value(res.ok() ? Status::Ok() : res.status());
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  MustExec(*env.session, "COMMIT");
  t1.join();
  EXPECT_TRUE(f1.get().ok());

  QueryResult after_f1a =
      MustExec(*env.session, "SELECT id, email, v FROM users ORDER BY id");
  ASSERT_EQ(after_f1a.rows.size(), 1u);
  EXPECT_EQ(after_f1a.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(after_f1a.rows[0][1].GetText(), "a@x");
  EXPECT_EQ(after_f1a.rows[0][2].GetInt4(), 30);

  // Finding 1b: Symmetric case — `ON CONFLICT (email)` inserts `(10, 'b@x', 5)`
  // while concurrent `ON CONFLICT (id) DO UPDATE` inserts `(10, 'other@x', 7)`.
  MustExec(*env.session, "BEGIN");
  MustExec(*env.session,
           "INSERT INTO users VALUES (10, 'b@x', 5) "
           "ON CONFLICT (email) DO NOTHING");

  std::promise<Status> p2;
  auto f2 = p2.get_future();
  std::thread t2([&]() {
    auto res = s_rc->Execute(
        "INSERT INTO users VALUES (10, 'other@x', 7) "
        "ON CONFLICT (id) DO UPDATE SET v = users.v + EXCLUDED.v");
    p2.set_value(res.ok() ? Status::Ok() : res.status());
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  MustExec(*env.session, "COMMIT");
  t2.join();
  EXPECT_TRUE(f2.get().ok());

  QueryResult after_f1b =
      MustExec(*env.session, "SELECT v FROM users WHERE id = 10");
  ASSERT_EQ(after_f1b.rows.size(), 1u);
  EXPECT_EQ(after_f1b.rows[0][0].GetInt4(), 12);

  // Finding 1c: Concurrent `DELETE WHERE id = 10` + `ON CONFLICT (email)
  // DO NOTHING` waits for `DELETE` commit via `idx -> pk` locking and inserts
  // cleanly once `'b@x'` is tombstoned.
  MustExec(*env.session, "BEGIN");
  MustExec(*env.session, "DELETE FROM users WHERE id = 10");

  std::promise<Result<std::vector<QueryResult>>> p3;
  auto f3 = p3.get_future();
  std::thread t3([&]() {
    p3.set_value(
        s_rc->Execute("INSERT INTO users VALUES (11, 'b@x', 77) "
                      "ON CONFLICT (email) DO NOTHING RETURNING id"));
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  MustExec(*env.session, "COMMIT");
  t3.join();
  auto r3 = f3.get();
  ASSERT_TRUE(r3.ok()) << r3.status().message();
  ASSERT_EQ(r3.value()[0].rows.size(), 1u);
  EXPECT_EQ(r3.value()[0].rows[0][0].GetInt4(), 11);

  // Finding 3: Under `REPEATABLE READ`, `ON CONFLICT DO NOTHING` skips
  // concurrently updated or concurrently inserted rows cleanly (`INSERT 0 0`)
  // instead of raising `40001`.
  std::unique_ptr<Session> s_rr = env.db->CreateSession();
  MustExec(*s_rr, "BEGIN ISOLATION LEVEL REPEATABLE READ");
  MustExec(*s_rr, "SELECT COUNT(*) FROM users");  // Pin RR snapshot.

  // Concurrent update of existing row `id = 1` + insert of new row `id = 20`.
  MustExec(*env.session, "UPDATE users SET v = 999 WHERE id = 1");
  MustExec(*env.session, "INSERT INTO users VALUES (20, 'c@x', 42)");

  QueryResult rr_dn1 = MustExec(
      *s_rr,
      "INSERT INTO users VALUES (1, 'x@x', 1) ON CONFLICT (id) DO NOTHING");
  EXPECT_EQ(rr_dn1.command_tag, "INSERT 0 0");
  EXPECT_EQ(rr_dn1.rows_affected, 0u);

  QueryResult rr_dn2 = MustExec(
      *s_rr,
      "INSERT INTO users VALUES (20, 'y@x', 1) ON CONFLICT (id) DO NOTHING");
  EXPECT_EQ(rr_dn2.command_tag, "INSERT 0 0");
  EXPECT_EQ(rr_dn2.rows_affected, 0u);
  MustExec(*s_rr, "COMMIT");

  // Finding 4: Composite order-insensitive arbiter `ON CONFLICT (b, a)`,
  // duplicate column / assignment / `_rowid` errors, correlated `SubPlan`
  // inside `DO UPDATE`, `INSERT ... SELECT ... ON CONFLICT`, `WITH ... INSERT
  // ... ON CONFLICT`, and actual spilled `UpdatePlanBuffer::returning_extra_encoded`.
  MustExec(*env.session,
           "CREATE TABLE comp (a INT, b INT, v INT, PRIMARY KEY (a, b))");
  MustExec(*env.session, "INSERT INTO comp VALUES (1, 2, 10)");
  QueryResult comp_up =
      MustExec(*env.session,
               "INSERT INTO comp VALUES (1, 2, 5) "
               "ON CONFLICT (b, a) DO UPDATE SET v = comp.v + EXCLUDED.v "
               "RETURNING a, b, v");
  ASSERT_EQ(comp_up.rows.size(), 1u);
  EXPECT_EQ(comp_up.rows[0][2].GetInt4(), 15);

  ExpectError(*env.session,
              "INSERT INTO comp VALUES (1, 2, 5) "
              "ON CONFLICT (a, a) DO NOTHING",
              SqlState::SYNTAX_ERROR);
  ExpectError(*env.session,
              "INSERT INTO comp VALUES (1, 2, 5) "
              "ON CONFLICT (a, b) DO UPDATE SET v = 1, v = 2",
              SqlState::SYNTAX_ERROR);
  MustExec(*env.session, "CREATE TABLE keyless_err (a INT)");
  ExpectError(*env.session,
              "INSERT INTO keyless_err VALUES (1) "
              "ON CONFLICT (_rowid) DO NOTHING",
              SqlState::UNDEFINED_COLUMN);

  // Correlated subquery inside `DO UPDATE SET` and `INSERT ... SELECT` + `WITH`.
  MustExec(*env.session, "CREATE TABLE weights (k INT PRIMARY KEY, w INT)");
  MustExec(*env.session, "INSERT INTO weights VALUES (1, 7), (2, 11)");
  QueryResult corr_up = MustExec(
      *env.session,
      "WITH src(id, email, v) AS (VALUES (1, 'a@x', 3), (30, 'd@x', 4)) "
      "INSERT INTO users SELECT id, email, v FROM src "
      "ON CONFLICT (id) DO UPDATE "
      "SET v = EXCLUDED.v + (SELECT w FROM weights WHERE k = EXCLUDED.id) "
      "WHERE EXISTS (SELECT 1 FROM weights WHERE k = users.id) "
      "RETURNING id, v");
  EXPECT_EQ(corr_up.command_tag, "INSERT 0 2");
  ASSERT_EQ(corr_up.rows.size(), 2u);
  for (const auto& r : corr_up.rows) {
    if (r[0].GetInt4() == 1) {
      EXPECT_EQ(r[1].GetInt4(), 10);  // 3 + weights(1)=7
    } else {
      EXPECT_EQ(r[0].GetInt4(), 30);
      EXPECT_EQ(r[1].GetInt4(), 4);
    }
  }

  // Actual spilled slow-path `UPDATE ... FROM ... RETURNING` (`spill_bytes=128`
  // with 60 PK-shifting rows forces `plans_spill_` encode/decode round-trip of
  // `returning_extra_encoded`).
  MustExec(*env.session,
           "CREATE TABLE sp_t (id INT PRIMARY KEY, payload TEXT)");
  MustExec(*env.session,
           "CREATE TABLE sp_s (old_id INT PRIMARY KEY, new_id INT, tag TEXT)");
  for (int i = 1; i <= 60; ++i) {
    MustExec(*env.session, "INSERT INTO sp_t VALUES (" + std::to_string(i) +
                               ", 'row_" + std::to_string(i) +
                               "_padding_for_spill')");
    MustExec(*env.session, "INSERT INTO sp_s VALUES (" + std::to_string(i) +
                               ", " + std::to_string(i + 1000) + ", 'tag_" +
                               std::to_string(i) + "')");
  }

  QueryResult sp_upd =
      MustExec(*env.session,
               "UPDATE sp_t AS t SET id = s.new_id FROM sp_s AS s "
               "WHERE t.id = s.old_id RETURNING t.id, t.payload, s.tag");
  EXPECT_EQ(sp_upd.command_tag, "UPDATE 60");
  ASSERT_EQ(sp_upd.rows.size(), 60u);
  std::unordered_set<int32_t> sp_ids;
  for (const auto& r : sp_upd.rows) {
    const int32_t new_id = r[0].GetInt4();
    const int32_t old_id = new_id - 1000;
    sp_ids.insert(new_id);
    EXPECT_EQ(r[1].GetText(),
              "row_" + std::to_string(old_id) + "_padding_for_spill");
    EXPECT_EQ(r[2].GetText(), "tag_" + std::to_string(old_id));
  }
  EXPECT_EQ(sp_ids.size(), 60u);

  // Target-side `IndexScan` in `UPDATE ... FROM` (selective PK predicate on
  // target table).
  QueryResult exp_tgt_idx =
      MustExec(*env.session,
               "EXPLAIN UPDATE sp_t SET payload = sp_s.tag FROM sp_s "
               "WHERE sp_t.id = 1001 AND sp_s.old_id = 1");
  std::string exp_text;
  for (const auto& r : exp_tgt_idx.rows) {
    exp_text += r[0].GetText() + "\n";
  }
  EXPECT_NE(exp_text.find("IndexScan on sp_t"), std::string::npos) << exp_text;
}

}  // namespace
}  // namespace rocksql
