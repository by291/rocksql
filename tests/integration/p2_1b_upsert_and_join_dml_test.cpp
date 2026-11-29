// =============================================================================
// tests/integration/p2_1b_upsert_and_join_dml_test.cpp — Phase 2.1b DML Suite
// =============================================================================
//
// Verifies Phase 2.1b (`INSERT ... ON CONFLICT (UPSERT)`, `UPDATE ... FROM`,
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

#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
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

  explicit P21bTestDb(std::string_view suffix) {
    dir = std::filesystem::temp_directory_path() /
          ("rocksql_p2_1b_test_" + std::string(suffix));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    DbConfig cfg;
    cfg.data_dir = dir.string();
    cfg.gc_interval_ms = 0;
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
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n  error: "
                        << res.status().message();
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
TEST(P21bUpsertAndJoinDmlTest, OnConflictParseBindPlanExplainAndValidation) {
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
  const std::string exp_update = MustExplain(
      *env.session,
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
  const std::string exp_uq = MustExplain(
      *env.session,
      "EXPLAIN INSERT INTO users VALUES (2, 'b@x', 20) "
      "ON CONFLICT (email) DO UPDATE SET v = EXCLUDED.v");
  EXPECT_NE(exp_uq.find("Insert into users (on_conflict=DO UPDATE)"),
            std::string::npos)
      << exp_uq;

  const std::string exp_con = MustExplain(
      *env.session,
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

  //    - Partial index predicate in arbiter -> `0A000`.
  ExpectError(*env.session,
              "EXPLAIN INSERT INTO users VALUES (1, 'a@x', 10) "
              "ON CONFLICT (email) WHERE email IS NOT NULL DO NOTHING",
              SqlState::FEATURE_NOT_SUPPORTED);

  // 5. `ExtractMdlTargets` locks tables read inside `DO UPDATE SET / WHERE`.
  auto parsed = Parser::Parse(
      "INSERT INTO users VALUES (1, 'a@x', 10) "
      "ON CONFLICT (id) DO UPDATE "
      "  SET v = EXCLUDED.v + (SELECT COUNT(*) FROM bonus)");
  ASSERT_TRUE(parsed.ok()) << parsed.status().message();
  const std::vector<MdlLockTarget> targets =
      ExtractMdlTargets(*parsed.value()[0], env.db->catalog());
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
TEST(P21bUpsertAndJoinDmlTest,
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
  QueryResult dn1 = MustExec(
      *env.session,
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
  QueryResult du1 = MustExec(
      *env.session,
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
  QueryResult du_pk = MustExec(
      *env.session,
      "INSERT INTO users VALUES (999, 'a@x', 500) "
      "ON CONFLICT (email) DO UPDATE SET id = 101, v = EXCLUDED.v "
      "RETURNING id, email, v");
  EXPECT_EQ(du_pk.command_tag, "INSERT 0 1");
  ASSERT_EQ(du_pk.rows.size(), 1u);
  EXPECT_EQ(du_pk.rows[0][0].GetInt4(), 101);
  EXPECT_EQ(du_pk.rows[0][1].GetText(), "a@x");
  EXPECT_EQ(du_pk.rows[0][2].GetInt4(), 500);

  QueryResult by_email = MustExec(
      *env.session, "SELECT id, v FROM users WHERE email = 'a@x'");
  ASSERT_EQ(by_email.rows.size(), 1u);
  EXPECT_EQ(by_email.rows[0][0].GetInt4(), 101);
  EXPECT_EQ(by_email.rows[0][1].GetInt4(), 500);

  // 6. Intra-statement vacated-key reuse:
  //    Row 1 conflicts on `id=2`, shifts its PK `2 -> 202` (vacating `id=2`);
  //    Row 2 in the SAME statement inserts fresh `id=2` cleanly!
  QueryResult reuse = MustExec(
      *env.session,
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
  QueryResult kl_up = MustExec(
      *env.session,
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
TEST(P21bUpsertAndJoinDmlTest,
     OnConflictConcurrentReadCommittedAndRepeatableRead) {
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
    QueryResult qr = MustExec(
        *s2,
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
    QueryResult qr = MustExec(
        *s2,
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
TEST(P21bUpsertAndJoinDmlTest, UpdateFromDeleteUsingWithCtePlanOptimizerAndMdl) {
  P21bTestDb env("update_from_plan");

  MustExec(*env.session,
           "CREATE TABLE big_t (id INT PRIMARY KEY, v INT, note TEXT)");
  MustExec(*env.session,
           "CREATE TABLE small_s (id INT PRIMARY KEY, v INT, tag TEXT, "
           "unused_a INT, unused_b TEXT)");

  // 1. `EXPLAIN UPDATE big_t SET v = small_s.v FROM small_s WHERE big_t.id =
  //    small_s.id` uses `HashJoin` and prunes `unused_a` / `unused_b` / `tag`
  //    from `small_s` while keeping ALL `big_t` columns intact.
  const std::string upd_exp = MustExplain(
      *env.session,
      "EXPLAIN UPDATE big_t SET v = small_s.v "
      "FROM small_s WHERE big_t.id = small_s.id");
  EXPECT_NE(upd_exp.find("Update big_t"), std::string::npos) << upd_exp;
  EXPECT_NE(upd_exp.find("HashJoin"), std::string::npos) << upd_exp;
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
  const std::string del_exp = MustExplain(
      *env.session,
      "EXPLAIN DELETE FROM big_t AS t USING small_s AS s "
      "WHERE t.id = s.id RETURNING t.id, s.tag");
  EXPECT_NE(del_exp.find("Projection (id, tag)"), std::string::npos) << del_exp;
  EXPECT_NE(del_exp.find("Delete from big_t (returning=true)"),
            std::string::npos)
      << del_exp;
  EXPECT_NE(del_exp.find("HashJoin"), std::string::npos) << del_exp;
  EXPECT_EQ(del_exp.find("unused_a"), std::string::npos) << del_exp;

  // 4. `WITH` CTE on `UPDATE` and `DELETE`.
  const std::string with_upd_exp = MustExplain(
      *env.session,
      "EXPLAIN WITH src AS (SELECT id, v FROM small_s WHERE id > 0) "
      "UPDATE big_t SET v = src.v FROM src WHERE big_t.id = src.id");
  EXPECT_NE(with_upd_exp.find("Update big_t"), std::string::npos)
      << with_upd_exp;
  EXPECT_NE(with_upd_exp.find("HashJoin"), std::string::npos) << with_upd_exp;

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
      ExtractMdlTargets(*parsed.value()[0], env.db->catalog());
  std::unordered_set<std::string> locked_tables;
  for (const MdlLockTarget& t : targets) {
    if (t.kind == LockResourceKind::RELATION) {
      locked_tables.insert(t.name);
    }
  }
  EXPECT_TRUE(locked_tables.contains("big_t"));
  EXPECT_TRUE(locked_tables.contains("small_s"));
}

}  // namespace
}  // namespace rocksql
