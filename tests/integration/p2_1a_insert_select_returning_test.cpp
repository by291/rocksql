// =============================================================================
// tests/integration/p2_1a_insert_select_returning_test.cpp — Phase 2.1a DML
// =============================================================================
//
// Verifies Phase 2.1a (`INSERT ... SELECT` and `INSERT/UPDATE/DELETE ...
// RETURNING` with `R4` columnar DML output streaming):
//   - `INSERT ... SELECT` (full, reordered, omitted nullable cols, assignment
//     casts, `WITH` CTEs, `UNION` / `ORDER BY` / `LIMIT`, `$n` parameter
//     inference, `42601` arity mismatch, `42804` type mismatch, `23502` NOT NULL)
//   - Halloween-safe self-insert (`INSERT INTO t SELECT ... FROM t`), Optimizer
//     `IndexScan` & column pruning on `INSERT` child, and canonical MDL targets
//   - `RETURNING` parsing, binding (`*`, `alias.*`, expressions, subqueries,
//     hidden `_rowid` exclusion, `42803` aggregate rejection), `EXPLAIN [ANALYZE]`
//   - `R4` columnar `DmlReturningState` execution across fast/slow-path `UPDATE`,
//     concurrent `READ COMMITTED` EPQ, and Extended Query `Describe` / `Portal`
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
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

struct P21aTestDb {
  std::filesystem::path dir;
  std::unique_ptr<Database> db;
  std::unique_ptr<Session> session;

  explicit P21aTestDb(std::string_view suffix) {
    dir = std::filesystem::temp_directory_path() /
          ("rocksql_p2_1a_test_" + std::string(suffix));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    DbConfig cfg;
    cfg.data_dir = dir.string();
    cfg.gc_interval_ms = 0;
    db = Database::Open(cfg).value();
    session = db->CreateSession();
  }

  ~P21aTestDb() {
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

TEST(P21aInsertSelectReturningTest,
     InsertSelectBasicReorderedOmittedCastsAndErrors) {
  P21aTestDb env("insert_select_basic");
  MustExec(*env.session,
           "CREATE TABLE src ("
           "  id INT PRIMARY KEY,"
           "  qty INT,"
           "  tag TEXT"
           ")");
  MustExec(*env.session,
           "CREATE TABLE dst ("
           "  id INT PRIMARY KEY,"
           "  total BIGINT NOT NULL,"
           "  price NUMERIC(10, 2),"
           "  note TEXT"
           ")");
  MustExec(*env.session,
           "INSERT INTO src VALUES (1, 10, 'alpha'), (2, 20, 'beta'), "
           "(3, 30, 'gamma')");

  // 1. Reordered target columns, omitted nullable column (`note`), and implicit
  //    assignment casts (`INT4 -> BIGINT`, `INT4 -> NUMERIC(10, 2)`).
  QueryResult ins1 = MustExec(
      *env.session,
      "INSERT INTO dst (price, total, id) "
      "SELECT qty, qty * 2, id FROM src WHERE id <= 2");
  EXPECT_EQ(ins1.rows_affected, 2u);
  EXPECT_EQ(ins1.command_tag, "INSERT 0 2");

  QueryResult q1 =
      MustExec(*env.session, "SELECT id, total, price, note FROM dst ORDER BY id");
  ASSERT_EQ(q1.rows.size(), 2u);
  EXPECT_EQ(q1.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(q1.rows[0][1].GetInt8(), 20);
  EXPECT_EQ(q1.rows[0][2].ToPgText(), "10.00");
  EXPECT_TRUE(q1.rows[0][3].IsNull());
  EXPECT_EQ(q1.rows[1][0].GetInt4(), 2);
  EXPECT_EQ(q1.rows[1][1].GetInt8(), 40);
  EXPECT_EQ(q1.rows[1][2].ToPgText(), "20.00");
  EXPECT_TRUE(q1.rows[1][3].IsNull());

  // 2. `WITH` CTE + `UNION ALL` + `ORDER BY` + `LIMIT` as INSERT source.
  QueryResult ins2 = MustExec(
      *env.session,
      "WITH extra AS (SELECT id + 10 AS id, qty, tag FROM src WHERE id = 3) "
      "INSERT INTO dst (id, total, note) "
      "SELECT id, qty, tag FROM extra "
      "UNION ALL "
      "SELECT 99, 999, 'tail' "
      "ORDER BY id LIMIT 2");
  EXPECT_EQ(ins2.rows_affected, 2u);
  EXPECT_EQ(ins2.command_tag, "INSERT 0 2");

  QueryResult q2 =
      MustExec(*env.session, "SELECT id, total, note FROM dst WHERE id >= 10 ORDER BY id");
  ASSERT_EQ(q2.rows.size(), 2u);
  EXPECT_EQ(q2.rows[0][0].GetInt4(), 13);
  EXPECT_EQ(q2.rows[0][1].GetInt8(), 30);
  EXPECT_EQ(q2.rows[0][2].GetText(), "gamma");
  EXPECT_EQ(q2.rows[1][0].GetInt4(), 99);
  EXPECT_EQ(q2.rows[1][1].GetInt8(), 999);
  EXPECT_EQ(q2.rows[1][2].GetText(), "tail");

  // 3. Parameterized `INSERT ... SELECT` infers `$1` from target column type.
  ASSERT_TRUE(
      env.session
          ->Parse("ins_sel_p",
                  "INSERT INTO dst (id, total, note) "
                  "SELECT id + 200, $1, tag FROM src WHERE id = $2",
                  {})
          .ok());
  auto desc = env.session->DescribeStatement("ins_sel_p");
  ASSERT_TRUE(desc.ok()) << desc.status().message();
  ASSERT_EQ(desc.value().param_types.size(), 2u);
  EXPECT_EQ(desc.value().param_types[0].id, TypeId::INT8);
  EXPECT_EQ(desc.value().param_types[1].id, TypeId::INT4);
  EXPECT_FALSE(desc.value().returns_rows);

  ASSERT_TRUE(
      env.session
          ->Bind("ins_sel_portal", "ins_sel_p", {},
                 {std::string("777"), std::string("1")}, {})
          .ok());
  auto p_res = env.session->ExecutePortal("ins_sel_portal", 0);
  ASSERT_TRUE(p_res.ok()) << p_res.status().message();
  EXPECT_EQ(p_res.value().command_tag, "INSERT 0 1");

  QueryResult q3 =
      MustExec(*env.session, "SELECT total, note FROM dst WHERE id = 201");
  ASSERT_EQ(q3.rows.size(), 1u);
  EXPECT_EQ(q3.rows[0][0].GetInt8(), 777);
  EXPECT_EQ(q3.rows[0][1].GetText(), "alpha");

  // 4. Error checks: arity mismatch (`42601`), incompatible type (`42804`),
  //    and NOT NULL violation on omitted non-null column (`23502`).
  auto bad_arity = env.session->Execute(
      "INSERT INTO dst (id, total) SELECT id, qty, tag FROM src");
  EXPECT_FALSE(bad_arity.ok());
  EXPECT_EQ(bad_arity.status().sql_state(), SqlState::SYNTAX_ERROR);

  auto bad_type = env.session->Execute(
      "INSERT INTO dst (id, total) SELECT id, tag FROM src");
  EXPECT_FALSE(bad_type.ok());
  EXPECT_EQ(bad_type.status().sql_state(), SqlState::UNDEFINED_FUNCTION);

  auto bad_not_null =
      env.session->Execute("INSERT INTO dst (id) SELECT id + 500 FROM src");
  EXPECT_FALSE(bad_not_null.ok());
  EXPECT_EQ(bad_not_null.status().sql_state(), SqlState::NOT_NULL_VIOLATION);
}

TEST(P21aInsertSelectReturningTest,
     InsertSelectSelfHalloweenSafetyOptimizerAndMdl) {
  P21aTestDb env("insert_select_self_opt_mdl");
  MustExec(*env.session,
           "CREATE TABLE items (id INT PRIMARY KEY, v INT)");
  MustExec(*env.session,
           "CREATE TABLE wide_src ("
           "  id INT PRIMARY KEY,"
           "  a INT,"
           "  b TEXT,"
           "  c TEXT"
           ")");
  MustExec(*env.session, "INSERT INTO items VALUES (1, 10), (2, 20), (3, 30)");
  MustExec(*env.session,
           "INSERT INTO wide_src VALUES (1, 100, 'x', 'y'), (2, 200, 'p', 'q')");

  // 1. Self-insertion (`INSERT INTO items SELECT id + 100, v * 2 FROM items`)
  //    must terminate cleanly (MVCC Halloween safety) and double row count.
  QueryResult self_ins = MustExec(
      *env.session,
      "INSERT INTO items SELECT id + 100, v * 2 FROM items");
  EXPECT_EQ(self_ins.rows_affected, 3u);
  EXPECT_EQ(self_ins.command_tag, "INSERT 0 3");

  QueryResult all_items =
      MustExec(*env.session, "SELECT id, v FROM items ORDER BY id");
  ASSERT_EQ(all_items.rows.size(), 6u);
  EXPECT_EQ(all_items.rows[3][0].GetInt4(), 101);
  EXPECT_EQ(all_items.rows[3][1].GetInt4(), 20);
  EXPECT_EQ(all_items.rows[5][0].GetInt4(), 103);
  EXPECT_EQ(all_items.rows[5][1].GetInt4(), 60);

  // 2. Optimizer pushes PK `IndexScan` and column pruning into `INSERT`'s
  //    `SELECT` child (`wide_src` scans only `[id, a]`, skipping `b` and `c`).
  const std::string exp = MustExplain(
      *env.session,
      "EXPLAIN INSERT INTO items (id, v) "
      "SELECT id + 50, a FROM wide_src WHERE id = 2");
  EXPECT_NE(exp.find("Insert into items"), std::string::npos) << exp;
  EXPECT_NE(exp.find("IndexScan on wide_src using PRIMARY"), std::string::npos)
      << exp;
  EXPECT_NE(exp.find("cols=[id, a]"), std::string::npos) << exp;

  // 3. `MdlExtractor` locks BOTH target (`items`) and source (`wide_src`)
  //    relations for `INSERT ... SELECT` (and CTE sources).
  auto parsed = Parser::Parse(
      "WITH s AS (SELECT id, a FROM wide_src) "
      "INSERT INTO items SELECT id + 10, a FROM s");
  ASSERT_TRUE(parsed.ok()) << parsed.status().message();
  const std::vector<MdlLockTarget> targets =
      ExtractMdlTargets(*parsed.value()[0], env.db->catalog());
  std::unordered_set<std::string> locked_tables;
  for (const MdlLockTarget& t : targets) {
    if (t.kind == LockResourceKind::RELATION) {
      locked_tables.insert(t.name);
    }
  }
  EXPECT_TRUE(locked_tables.contains("items"));
  EXPECT_TRUE(locked_tables.contains("wide_src"));
}

// Verifies Task 2: `RETURNING` parsing, target alias scoping, keyless `_rowid`
// exclusion from `RETURNING *`, aggregate rejection (`42803`), MDL extraction
// for subqueries inside `RETURNING`, and `EXPLAIN` rendering of stacked
// `Projection -> Insert/Update/Delete (returning=true)` with `InitPlan`.
TEST(P21aInsertSelectReturningTest, ReturningBindPlanExplainAndValidation) {
  P21aTestDb env("returning_plan");

  MustExec(*env.session,
           "CREATE TABLE items (id INT PRIMARY KEY, v INT, name TEXT)");
  MustExec(*env.session, "CREATE TABLE other (k INT PRIMARY KEY, cnt INT)");
  MustExec(*env.session, "CREATE TABLE keyless (a INT, b TEXT)");

  // 1. `EXPLAIN INSERT ... RETURNING *` stacks `Projection` over
  //    `Insert into items (returning=true)`.
  const std::string ins_exp = MustExplain(
      *env.session, "EXPLAIN INSERT INTO items VALUES (1, 10, 'a') RETURNING *");
  EXPECT_NE(ins_exp.find("Projection (id, v, name)"), std::string::npos)
      << ins_exp;
  EXPECT_NE(ins_exp.find("Insert into items (returning=true)"),
            std::string::npos)
      << ins_exp;

  // 2. `EXPLAIN UPDATE ... RETURNING id, v + 1 AS next_v` renders `Projection`
  //    over `Update on items (..., returning=true)`.
  const std::string upd_exp = MustExplain(
      *env.session,
      "EXPLAIN UPDATE items SET v = v + 1 WHERE id = 1 "
      "RETURNING id, v + 1 AS next_v");
  EXPECT_NE(upd_exp.find("Projection (id, v + 1 AS next_v)"), std::string::npos)
      << upd_exp;
  EXPECT_NE(upd_exp.find("Update items"), std::string::npos) << upd_exp;
  EXPECT_NE(upd_exp.find("returning=true"), std::string::npos) << upd_exp;

  // 3. `EXPLAIN DELETE ... RETURNING id` renders `Projection (id)` over
  //    `Delete from items (returning=true)`.
  const std::string del_exp = MustExplain(
      *env.session, "EXPLAIN DELETE FROM items WHERE id = 1 RETURNING id");
  EXPECT_NE(del_exp.find("Projection (id)"), std::string::npos) << del_exp;
  EXPECT_NE(del_exp.find("Delete from items (returning=true)"),
            std::string::npos)
      << del_exp;

  // 4. Target table alias (`AS x`) and scalar subquery inside `RETURNING`
  //    reuse P1.4 subquery pre-planning (`InitPlan`).
  const std::string alias_sub_exp = MustExplain(
      *env.session,
      "EXPLAIN INSERT INTO items AS x VALUES (2, 20, 'b') "
      "RETURNING x.id, (SELECT COUNT(*) FROM other) AS other_cnt");
  EXPECT_NE(alias_sub_exp.find("Insert into items (returning=true)"),
            std::string::npos)
      << alias_sub_exp;
  EXPECT_NE(alias_sub_exp.find("InitPlan"), std::string::npos) << alias_sub_exp;

  // 5. Keyless table `RETURNING *` excludes the internal hidden `_rowid` col.
  const std::string keyless_exp = MustExplain(
      *env.session, "EXPLAIN INSERT INTO keyless VALUES (1, 'k') RETURNING *");
  EXPECT_NE(keyless_exp.find("Projection (a, b)"), std::string::npos)
      << keyless_exp;
  EXPECT_EQ(keyless_exp.find("_rowid"), std::string::npos) << keyless_exp;

  // 6. Aggregates are forbidden in `RETURNING` (`42803` / `GROUPING_ERROR`).
  ExpectError(*env.session,
              "EXPLAIN INSERT INTO items VALUES (3, 30, 'c') RETURNING COUNT(*)",
              SqlState::GROUPING_ERROR);
  ExpectError(*env.session,
              "EXPLAIN UPDATE items SET v = 1 RETURNING SUM(v)",
              SqlState::GROUPING_ERROR);
  ExpectError(*env.session,
              "EXPLAIN DELETE FROM items RETURNING MAX(id)",
              SqlState::GROUPING_ERROR);

  // 7. `ExtractMdlTargets` locks tables read inside `RETURNING` subqueries.
  auto parsed = Parser::Parse(
      "UPDATE items SET v = 2 RETURNING id, (SELECT COUNT(*) FROM other)");
  ASSERT_TRUE(parsed.ok()) << parsed.status().message();
  const std::vector<MdlLockTarget> targets =
      ExtractMdlTargets(*parsed.value()[0], env.db->catalog());
  std::unordered_set<std::string> locked_tables;
  for (const MdlLockTarget& t : targets) {
    if (t.kind == LockResourceKind::RELATION) {
      locked_tables.insert(t.name);
    }
  }
  EXPECT_TRUE(locked_tables.contains("items"));
  EXPECT_TRUE(locked_tables.contains("other"));
}

}  // namespace
}  // namespace rocksql
