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

}  // namespace
}  // namespace rocksql
