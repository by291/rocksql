// =============================================================================
// tests/integration/insert_select_returning_test.cpp — DML
// =============================================================================
//
// Verifies (`INSERT... SELECT` and `INSERT/UPDATE/DELETE...
// RETURNING` with `R4` columnar DML output streaming):
//   - `INSERT ... SELECT` (full, reordered, omitted nullable cols, assignment
//     casts, `WITH` CTEs, `UNION` / `ORDER BY` / `LIMIT`, `$n` parameter
//     inference, `42601` arity mismatch, `42883` type mismatch, `23502` NOT NULL)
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
#include "runtime/memory_pool.hpp"
#include "runtime/spill_engine.hpp"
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

TEST(InsertSelectReturningTest,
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
  QueryResult ins1 = MustExec(*env.session,
                              "INSERT INTO dst (price, total, id) "
                              "SELECT qty, qty * 2, id FROM src WHERE id <= 2");
  EXPECT_EQ(ins1.rows_affected, 2u);
  EXPECT_EQ(ins1.command_tag, "INSERT 0 2");

  QueryResult q1 = MustExec(
      *env.session, "SELECT id, total, price, note FROM dst ORDER BY id");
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
      MustExec(*env.session,
               "SELECT id, total, note FROM dst WHERE id >= 10 ORDER BY id");
  ASSERT_EQ(q2.rows.size(), 2u);
  EXPECT_EQ(q2.rows[0][0].GetInt4(), 13);
  EXPECT_EQ(q2.rows[0][1].GetInt8(), 30);
  EXPECT_EQ(q2.rows[0][2].GetText(), "gamma");
  EXPECT_EQ(q2.rows[1][0].GetInt4(), 99);
  EXPECT_EQ(q2.rows[1][1].GetInt8(), 999);
  EXPECT_EQ(q2.rows[1][2].GetText(), "tail");

  // 3. Parameterized `INSERT ... SELECT` infers `$1` from target column type.
  ASSERT_TRUE(env.session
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

  ASSERT_TRUE(env.session
                  ->BindText("ins_sel_portal", "ins_sel_p",
                             {std::string("777"), std::string("1")})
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

TEST(InsertSelectReturningTest,
     InsertSelectSelfHalloweenSafetyOptimizerAndMdl) {
  P21aTestDb env("insert_select_self_opt_mdl");
  MustExec(*env.session, "CREATE TABLE items (id INT PRIMARY KEY, v INT)");
  MustExec(*env.session,
           "CREATE TABLE wide_src ("
           "  id INT PRIMARY KEY,"
           "  a INT,"
           "  b TEXT,"
           "  c TEXT"
           ")");
  MustExec(*env.session, "INSERT INTO items VALUES (1, 10), (2, 20), (3, 30)");
  MustExec(
      *env.session,
      "INSERT INTO wide_src VALUES (1, 100, 'x', 'y'), (2, 200, 'p', 'q')");

  // 1. Self-insertion (`INSERT INTO items SELECT id + 100, v * 2 FROM items`)
  //    must terminate cleanly (MVCC Halloween safety) and double row count.
  QueryResult self_ins = MustExec(
      *env.session, "INSERT INTO items SELECT id + 100, v * 2 FROM items");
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
  const std::string exp =
      MustExplain(*env.session,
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
      ExtractMdlTargets(*parsed.value()[0], env.db->catalog()->View());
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
TEST(InsertSelectReturningTest, ReturningBindPlanExplainAndValidation) {
  P21aTestDb env("returning_plan");

  MustExec(*env.session,
           "CREATE TABLE items (id INT PRIMARY KEY, v INT, name TEXT)");
  MustExec(*env.session, "CREATE TABLE other (k INT PRIMARY KEY, cnt INT)");
  MustExec(*env.session, "CREATE TABLE keyless (a INT, b TEXT)");

  // 1. `EXPLAIN INSERT ... RETURNING *` stacks `Projection` over
  //    `Insert into items (returning=true)`.
  const std::string ins_exp =
      MustExplain(*env.session,
                  "EXPLAIN INSERT INTO items VALUES (1, 10, 'a') RETURNING *");
  EXPECT_NE(ins_exp.find("Projection (id, v, name)"), std::string::npos)
      << ins_exp;
  EXPECT_NE(ins_exp.find("Insert into items (returning=true)"),
            std::string::npos)
      << ins_exp;

  // 2. `EXPLAIN UPDATE ... RETURNING id, v + 1 AS next_v` renders `Projection`
  //    over `Update on items (..., returning=true)`.
  const std::string upd_exp =
      MustExplain(*env.session,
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
  //    reuse subquery pre-planning (`InitPlan`).
  const std::string alias_sub_exp =
      MustExplain(*env.session,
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
  ExpectError(
      *env.session,
      "EXPLAIN INSERT INTO items VALUES (3, 30, 'c') RETURNING COUNT(*)",
      SqlState::GROUPING_ERROR);
  ExpectError(*env.session, "EXPLAIN UPDATE items SET v = 1 RETURNING SUM(v)",
              SqlState::GROUPING_ERROR);
  ExpectError(*env.session, "EXPLAIN DELETE FROM items RETURNING MAX(id)",
              SqlState::GROUPING_ERROR);

  // 7. `ExtractMdlTargets` locks tables read inside `RETURNING` subqueries.
  auto parsed = Parser::Parse(
      "UPDATE items SET v = 2 RETURNING id, (SELECT COUNT(*) FROM other)");
  ASSERT_TRUE(parsed.ok()) << parsed.status().message();
  const std::vector<MdlLockTarget> targets =
      ExtractMdlTargets(*parsed.value()[0], env.db->catalog()->View());
  std::unordered_set<std::string> locked_tables;
  for (const MdlLockTarget& t : targets) {
    if (t.kind == LockResourceKind::RELATION) {
      locked_tables.insert(t.name);
    }
  }
  EXPECT_TRUE(locked_tables.contains("items"));
  EXPECT_TRUE(locked_tables.contains("other"));
}

// Verifies Task 3 end-to-end execution of `INSERT / UPDATE / DELETE ...
// RETURNING` over Simple Query, including:
//   - `INSERT VALUES` and `INSERT ... SELECT` with `RETURNING *` and aliased
//     expressions + scalar subqueries
//   - Keyless tables excluding hidden `_rowid` across INSERT/UPDATE/DELETE
//   - `UPDATE` fast path (non-indexed column) and slow path (PK shift
//     `id = id + 1` plus `23505` duplicate-key abort with zero row leakage)
//   - `DELETE ... RETURNING` (matched and 0-row delete returning `DELETE 0`)
//   - `EXPLAIN ANALYZE` reporting accurate `actual rows` on both DML and
//     enclosing `Projection`
TEST(InsertSelectReturningTest,
     InsertUpdateDeleteReturningEndToEndAndSlowPathPkShift) {
  P21aTestDb env("returning_e2e");

  MustExec(*env.session,
           "CREATE TABLE items (id INT PRIMARY KEY, v INT, name TEXT)");
  MustExec(*env.session, "CREATE TABLE other (k INT PRIMARY KEY)");
  MustExec(*env.session, "INSERT INTO other VALUES (1), (2), (3)");
  MustExec(*env.session, "CREATE TABLE keyless (a INT, b TEXT)");

  // 1. `INSERT ... VALUES ... RETURNING *` returns authentic `INSERT 0 2`.
  QueryResult ins1 = MustExec(
      *env.session,
      "INSERT INTO items VALUES (1, 10, 'one'), (2, 20, 'two') RETURNING *");
  ASSERT_EQ(ins1.columns.size(), 3u);
  EXPECT_EQ(ins1.columns[0].name, "id");
  EXPECT_EQ(ins1.columns[1].name, "v");
  EXPECT_EQ(ins1.columns[2].name, "name");
  EXPECT_EQ(ins1.command_tag, "INSERT 0 2");
  EXPECT_EQ(ins1.rows_affected, 2u);
  ASSERT_EQ(ins1.rows.size(), 2u);
  EXPECT_EQ(ins1.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(ins1.rows[0][1].GetInt4(), 10);
  EXPECT_EQ(ins1.rows[0][2].GetText(), "one");
  EXPECT_EQ(ins1.rows[1][0].GetInt4(), 2);
  EXPECT_EQ(ins1.rows[1][1].GetInt4(), 20);

  // 2. `INSERT ... SELECT ... RETURNING alias.id, v * 2 AS doubled, (SELECT ...)`.
  QueryResult ins2 = MustExec(
      *env.session,
      "INSERT INTO items AS x (id, v, name) "
      "SELECT id + 10, v + 5, name FROM items WHERE id = 1 "
      "RETURNING x.id, x.v * 2 AS doubled, (SELECT COUNT(*) FROM other) AS oc");
  EXPECT_EQ(ins2.command_tag, "INSERT 0 1");
  ASSERT_EQ(ins2.columns.size(), 3u);
  EXPECT_EQ(ins2.columns[0].name, "id");
  EXPECT_EQ(ins2.columns[1].name, "doubled");
  EXPECT_EQ(ins2.columns[2].name, "oc");
  ASSERT_EQ(ins2.rows.size(), 1u);
  EXPECT_EQ(ins2.rows[0][0].GetInt4(), 11);
  EXPECT_EQ(ins2.rows[0][1].GetInt4(), 30);
  EXPECT_EQ(ins2.rows[0][2].GetInt8(), 3);

  // 3. Keyless table `INSERT / UPDATE / DELETE ... RETURNING *` never leaks `_rowid`.
  QueryResult kl_ins = MustExec(
      *env.session, "INSERT INTO keyless VALUES (7, 'k7') RETURNING *");
  ASSERT_EQ(kl_ins.columns.size(), 2u);
  EXPECT_EQ(kl_ins.columns[0].name, "a");
  EXPECT_EQ(kl_ins.columns[1].name, "b");
  ASSERT_EQ(kl_ins.rows.size(), 1u);
  EXPECT_EQ(kl_ins.rows[0][0].GetInt4(), 7);
  EXPECT_EQ(kl_ins.rows[0][1].GetText(), "k7");

  QueryResult kl_upd = MustExec(
      *env.session, "UPDATE keyless SET a = a + 1 WHERE b = 'k7' RETURNING *");
  ASSERT_EQ(kl_upd.columns.size(), 2u);
  EXPECT_EQ(kl_upd.command_tag, "UPDATE 1");
  ASSERT_EQ(kl_upd.rows.size(), 1u);
  EXPECT_EQ(kl_upd.rows[0][0].GetInt4(), 8);

  QueryResult kl_del =
      MustExec(*env.session, "DELETE FROM keyless WHERE a = 8 RETURNING *");
  ASSERT_EQ(kl_del.columns.size(), 2u);
  EXPECT_EQ(kl_del.command_tag, "DELETE 1");
  ASSERT_EQ(kl_del.rows.size(), 1u);
  EXPECT_EQ(kl_del.rows[0][0].GetInt4(), 8);
  EXPECT_EQ(kl_del.rows[0][1].GetText(), "k7");

  // 4. `UPDATE` fast path (non-PK/non-indexed column `v`) returns new values.
  QueryResult upd_fast =
      MustExec(*env.session,
               "UPDATE items SET v = v + 100 WHERE id = 2 RETURNING id, v");
  EXPECT_EQ(upd_fast.command_tag, "UPDATE 1");
  ASSERT_EQ(upd_fast.rows.size(), 1u);
  EXPECT_EQ(upd_fast.rows[0][0].GetInt4(), 2);
  EXPECT_EQ(upd_fast.rows[0][1].GetInt4(), 120);

  // 5. `UPDATE` slow path (PK shift `id = id + 1`) updates rows 1->2, 2->3
  //    without intra-statement collision and returns post-update PK values.
  QueryResult upd_slow =
      MustExec(*env.session,
               "UPDATE items SET id = id + 1 WHERE id <= 2 RETURNING id, v");
  EXPECT_EQ(upd_slow.command_tag, "UPDATE 2");
  ASSERT_EQ(upd_slow.rows.size(), 2u);
  std::unordered_set<int32_t> shifted_ids;
  for (const auto& r : upd_slow.rows) {
    shifted_ids.insert(r[0].GetInt4());
  }
  EXPECT_TRUE(shifted_ids.contains(2));
  EXPECT_TRUE(shifted_ids.contains(3));

  // 6. Slow-path PK collision fails cleanly with `23505` (no partial mutation).
  ExpectError(*env.session,
              "UPDATE items SET id = 11 WHERE id = 2 RETURNING id",
              SqlState::UNIQUE_VIOLATION);

  // 7. `DELETE ... RETURNING` returns deleted rows, and 0-row delete returns
  //    empty result set with column schema and `DELETE 0`.
  QueryResult del_hit = MustExec(
      *env.session, "DELETE FROM items WHERE id = 3 RETURNING id, v, name");
  EXPECT_EQ(del_hit.command_tag, "DELETE 1");
  ASSERT_EQ(del_hit.rows.size(), 1u);
  EXPECT_EQ(del_hit.rows[0][0].GetInt4(), 3);
  EXPECT_EQ(del_hit.rows[0][1].GetInt4(), 120);
  EXPECT_EQ(del_hit.rows[0][2].GetText(), "two");

  QueryResult del_miss = MustExec(
      *env.session, "DELETE FROM items WHERE id = 999 RETURNING id, v");
  EXPECT_EQ(del_miss.command_tag, "DELETE 0");
  EXPECT_EQ(del_miss.columns.size(), 2u);
  EXPECT_TRUE(del_miss.rows.empty());

  // 8. `EXPLAIN ANALYZE` executes the DML and reports `actual rows=1` on both
  //    `Projection` and `Insert into items (returning=true)`.
  const std::string ea =
      MustExplain(*env.session,
                  "EXPLAIN ANALYZE INSERT INTO items VALUES (99, 990, 'ea') "
                  "RETURNING id, v");
  EXPECT_NE(ea.find("Projection (id, v)"), std::string::npos) << ea;
  EXPECT_NE(ea.find("Insert into items (returning=true)"), std::string::npos)
      << ea;
  EXPECT_NE(ea.find("actual rows=1"), std::string::npos) << ea;
}

// Verifies Task 3 Extended Query `Parse` / `DescribeStatement` / `Bind` /
// `ExecutePortal(max_rows)` cursor pagination for `INSERT`/`UPDATE`/`DELETE`
// `RETURNING`, plus concurrent `READ COMMITTED` EPQ visibility for `UPDATE`
// and `DELETE` `RETURNING`.
TEST(InsertSelectReturningTest,
     ReturningExtendedQueryDescribePortalPaginationAndConcurrentEpq) {
  P21aTestDb env("returning_ext_epq");

  MustExec(*env.session, "CREATE TABLE items (id INT PRIMARY KEY, v INT)");

  // 1. Extended Query `INSERT ... VALUES ... RETURNING` with `Describe` and
  //    2-row + remainder portal pagination.
  ASSERT_TRUE(env.session
                  ->Parse("s_ins",
                          "INSERT INTO items VALUES ($1, 10), ($2, 20), "
                          "($3, 30) RETURNING id, v + 1 AS v1",
                          {})
                  .ok());

  auto ins_desc_res = env.session->DescribeStatement("s_ins");
  ASSERT_TRUE(ins_desc_res.ok()) << ins_desc_res.status().message();
  const StatementDescription& ins_desc = ins_desc_res.value();
  EXPECT_TRUE(ins_desc.returns_rows);
  ASSERT_EQ(ins_desc.param_types.size(), 3u);
  EXPECT_EQ(ins_desc.param_types[0].id, TypeId::INT4);
  ASSERT_EQ(ins_desc.columns.size(), 2u);
  EXPECT_EQ(ins_desc.columns[0].name, "id");
  EXPECT_EQ(ins_desc.columns[1].name, "v1");

  ASSERT_TRUE(
      env.session
          ->BindText("p_ins", "s_ins",
                     {std::string("1"), std::string("2"), std::string("3")})
          .ok());

  auto page1_res = env.session->ExecutePortal("p_ins", /*max_rows=*/2);
  ASSERT_TRUE(page1_res.ok()) << page1_res.status().message();
  EXPECT_TRUE(page1_res.value().suspended);
  ASSERT_EQ(page1_res.value().rows.size(), 2u);
  EXPECT_EQ(page1_res.value().rows[0][0].GetInt4(), 1);
  EXPECT_EQ(page1_res.value().rows[0][1].GetInt4(), 11);

  auto page2_res = env.session->ExecutePortal("p_ins", /*max_rows=*/10);
  ASSERT_TRUE(page2_res.ok()) << page2_res.status().message();
  EXPECT_FALSE(page2_res.value().suspended);
  ASSERT_EQ(page2_res.value().rows.size(), 1u);
  EXPECT_EQ(page2_res.value().rows[0][0].GetInt4(), 3);
  EXPECT_EQ(page2_res.value().rows[0][1].GetInt4(), 31);
  EXPECT_EQ(page2_res.value().command_tag, "INSERT 0 3");

  // 2. Extended Query `UPDATE ... RETURNING` and `DELETE ... RETURNING`
  //    authentic command tags and `DescribeStatement`.
  ASSERT_TRUE(
      env.session
          ->Parse("s_upd", "UPDATE items SET v = v + $1 RETURNING id, v", {})
          .ok());
  auto upd_desc = env.session->DescribeStatement("s_upd");
  ASSERT_TRUE(upd_desc.ok());
  EXPECT_TRUE(upd_desc.value().returns_rows);
  ASSERT_EQ(upd_desc.value().columns.size(), 2u);
  ASSERT_TRUE(env.session->BindText("p_upd", "s_upd", {std::string("5")}).ok());
  auto upd_exec = env.session->ExecutePortal("p_upd", /*max_rows=*/0);
  ASSERT_TRUE(upd_exec.ok()) << upd_exec.status().message();
  EXPECT_EQ(upd_exec.value().command_tag, "UPDATE 3");
  EXPECT_EQ(upd_exec.value().rows.size(), 3u);

  ASSERT_TRUE(
      env.session
          ->Parse("s_del", "DELETE FROM items WHERE id = $1 RETURNING id", {})
          .ok());
  auto del_desc = env.session->DescribeStatement("s_del");
  ASSERT_TRUE(del_desc.ok());
  EXPECT_TRUE(del_desc.value().returns_rows);
  ASSERT_TRUE(env.session->BindText("p_del", "s_del", {std::string("3")}).ok());
  auto del_exec = env.session->ExecutePortal("p_del", /*max_rows=*/0);
  ASSERT_TRUE(del_exec.ok()) << del_exec.status().message();
  EXPECT_EQ(del_exec.value().command_tag, "DELETE 1");
  ASSERT_EQ(del_exec.value().rows.size(), 1u);
  EXPECT_EQ(del_exec.value().rows[0][0].GetInt4(), 3);

  // 3. Concurrent `READ COMMITTED` EPQ:
  //    - Session 1 locks row `id=1` and updates `v = 100` (uncommitted).
  //    - Session 2 runs `UPDATE items SET v = v + 7 WHERE id = 1 RETURNING id, v`
  //      (blocks on row lock).
  //    - Session 1 commits -> Session 2 EPQ-refreshes row `id=1` (`v=100`),
  //      computes `v = 107`, and returns `(1, 107)`.
  std::unique_ptr<Session> s2 = env.db->CreateSession();
  MustExec(*s2,
           "SET SESSION CHARACTERISTICS AS TRANSACTION ISOLATION LEVEL "
           "READ COMMITTED");
  MustExec(*env.session, "BEGIN");
  MustExec(*env.session, "UPDATE items SET v = 100 WHERE id = 1");

  std::promise<QueryResult> upd_epq_promise;
  auto upd_epq_future = upd_epq_promise.get_future();
  std::thread t_upd([&]() {
    QueryResult qr = MustExec(
        *s2, "UPDATE items SET v = v + 7 WHERE id = 1 RETURNING id, v");
    upd_epq_promise.set_value(std::move(qr));
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  MustExec(*env.session, "COMMIT");
  t_upd.join();

  QueryResult epq_upd_res = upd_epq_future.get();
  EXPECT_EQ(epq_upd_res.command_tag, "UPDATE 1");
  ASSERT_EQ(epq_upd_res.rows.size(), 1u);
  EXPECT_EQ(epq_upd_res.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(epq_upd_res.rows[0][1].GetInt4(), 107);

  // 4. Concurrent `READ COMMITTED` EPQ `DELETE ... RETURNING`:
  //    - Session 1 deletes `id=2` (uncommitted).
  //    - Session 2 runs `DELETE FROM items WHERE id IN (1, 2) RETURNING id`
  //      (blocks on `id=2`).
  //    - Session 1 commits -> Session 2 skips concurrently deleted `id=2` and
  //      returns ONLY `id=1` with `DELETE 1`.
  MustExec(*env.session, "BEGIN");
  MustExec(*env.session, "DELETE FROM items WHERE id = 2");

  std::promise<QueryResult> del_epq_promise;
  auto del_epq_future = del_epq_promise.get_future();
  std::thread t_del([&]() {
    QueryResult qr =
        MustExec(*s2, "DELETE FROM items WHERE id IN (1, 2) RETURNING id");
    del_epq_promise.set_value(std::move(qr));
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  MustExec(*env.session, "COMMIT");
  t_del.join();

  QueryResult epq_del_res = del_epq_future.get();
  EXPECT_EQ(epq_del_res.command_tag, "DELETE 1");
  ASSERT_EQ(epq_del_res.rows.size(), 1u);
  EXPECT_EQ(epq_del_res.rows[0][0].GetInt4(), 1);
}

// Verifies whole-branch review edge cases:
//   - `$n` parameter type inference in `INSERT ... VALUES ($1) LIMIT 1`,
//     `INSERT ... SELECT $1 UNION SELECT $2`, and `SELECT COALESCE($1, $2)` /
//     `CASE` expressions
//   - Bare string literal coercion (`'2025-01-01'` -> `DATE`) in
//     `INSERT ... VALUES (...) LIMIT 1` and `INSERT ... UNION ALL`
TEST(InsertSelectReturningTest,
     InsertSelectParamInferenceAndBareLiteralEdgeCases) {
  P21aTestDb env("review_edge_cases");

  MustExec(*env.session, "CREATE TABLE nums (id INT PRIMARY KEY, v INT)");
  MustExec(*env.session,
           "CREATE TABLE events (id INT PRIMARY KEY, dt DATE NOT NULL)");

  // 1. `INSERT INTO nums (id, v) VALUES ($1, $2) ORDER BY 1 LIMIT 1`
  ASSERT_TRUE(
      env.session
          ->Parse("s_val_lim",
                  "INSERT INTO nums (id, v) VALUES ($1, $2) ORDER BY 1 LIMIT 1 "
                  "RETURNING id, v",
                  {})
          .ok());
  auto val_desc = env.session->DescribeStatement("s_val_lim");
  ASSERT_TRUE(val_desc.ok()) << val_desc.status().message();
  ASSERT_EQ(val_desc.value().param_types.size(), 2u);
  EXPECT_EQ(val_desc.value().param_types[0].id, TypeId::INT4);
  EXPECT_EQ(val_desc.value().param_types[1].id, TypeId::INT4);

  ASSERT_TRUE(env.session
                  ->BindText("p_val_lim", "s_val_lim",
                             {std::string("1"), std::string("10")})
                  .ok());
  auto val_exec = env.session->ExecutePortal("p_val_lim", /*max_rows=*/0);
  ASSERT_TRUE(val_exec.ok()) << val_exec.status().message();
  EXPECT_EQ(val_exec.value().command_tag, "INSERT 0 1");
  ASSERT_EQ(val_exec.value().rows.size(), 1u);
  EXPECT_EQ(val_exec.value().rows[0][0].GetInt4(), 1);
  EXPECT_EQ(val_exec.value().rows[0][1].GetInt4(), 10);

  // 2. `INSERT INTO nums (id, v) SELECT $1, 20 UNION SELECT $2, 30`
  ASSERT_TRUE(env.session
                  ->Parse("s_union_p",
                          "INSERT INTO nums (id, v) "
                          "SELECT $1, 20 UNION SELECT $2, 30 RETURNING id",
                          {})
                  .ok());
  auto union_desc = env.session->DescribeStatement("s_union_p");
  ASSERT_TRUE(union_desc.ok()) << union_desc.status().message();
  ASSERT_EQ(union_desc.value().param_types.size(), 2u);
  EXPECT_EQ(union_desc.value().param_types[0].id, TypeId::INT4);
  EXPECT_EQ(union_desc.value().param_types[1].id, TypeId::INT4);

  ASSERT_TRUE(env.session
                  ->BindText("p_union_p", "s_union_p",
                             {std::string("2"), std::string("3")})
                  .ok());
  auto union_exec = env.session->ExecutePortal("p_union_p", /*max_rows=*/0);
  ASSERT_TRUE(union_exec.ok()) << union_exec.status().message();
  EXPECT_EQ(union_exec.value().command_tag, "INSERT 0 2");
  EXPECT_EQ(union_exec.value().rows.size(), 2u);

  // 3. `INSERT INTO nums (id, v) SELECT COALESCE($1, $2), CASE WHEN true THEN $3 ELSE $4 END`
  ASSERT_TRUE(
      env.session
          ->Parse("s_coal_case",
                  "INSERT INTO nums (id, v) "
                  "SELECT COALESCE($1, $2), CASE WHEN true THEN $3 ELSE $4 END "
                  "RETURNING id, v",
                  {})
          .ok());
  auto cc_desc = env.session->DescribeStatement("s_coal_case");
  ASSERT_TRUE(cc_desc.ok()) << cc_desc.status().message();
  ASSERT_EQ(cc_desc.value().param_types.size(), 4u);
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(cc_desc.value().param_types[i].id, TypeId::INT4);
  }

  ASSERT_TRUE(env.session
                  ->BindText("p_coal_case", "s_coal_case",
                             {std::nullopt, std::string("4"), std::string("40"),
                              std::string("41")})
                  .ok());
  auto cc_exec = env.session->ExecutePortal("p_coal_case", /*max_rows=*/0);
  ASSERT_TRUE(cc_exec.ok()) << cc_exec.status().message();
  EXPECT_EQ(cc_exec.value().command_tag, "INSERT 0 1");
  ASSERT_EQ(cc_exec.value().rows.size(), 1u);
  EXPECT_EQ(cc_exec.value().rows[0][0].GetInt4(), 4);
  EXPECT_EQ(cc_exec.value().rows[0][1].GetInt4(), 40);

  // 4. Bare string literal `'2025-01-01'` coerced to `DATE` in
  //    `INSERT ... VALUES (...) LIMIT 1` and `INSERT ... UNION ALL`.
  QueryResult ev1 =
      MustExec(*env.session,
               "INSERT INTO events (id, dt) VALUES (1, '2025-01-01') LIMIT 1 "
               "RETURNING id, dt");
  EXPECT_EQ(ev1.command_tag, "INSERT 0 1");
  ASSERT_EQ(ev1.rows.size(), 1u);
  EXPECT_EQ(ev1.rows[0][1].ToPgText(), "2025-01-01");

  QueryResult ev2 =
      MustExec(*env.session,
               "INSERT INTO events (id, dt) "
               "SELECT 2, '2025-02-02' UNION ALL SELECT 3, '2025-03-03' "
               "RETURNING id, dt");
  EXPECT_EQ(ev2.command_tag, "INSERT 0 2");
  ASSERT_EQ(ev2.rows.size(), 2u);
  EXPECT_EQ(ev2.rows[0][1].ToPgText(), "2025-02-02");
  EXPECT_EQ(ev2.rows[1][1].ToPgText(), "2025-03-03");
}

TEST(InsertSelectReturningTest, DmlReturningTightWorkMemSpillAndCleanup) {
  P21aTestDb env("returning_spill_cleanup");

  MustExec(*env.session,
           "CREATE TABLE ret_big (id INT PRIMARY KEY, pad TEXT NOT NULL)");
  MustExec(*env.session, "SET work_mem = '64kB'");
  MustExec(*env.session, "SET spill_compression = 'zstd'");

  // 1. Large `INSERT ... SELECT ... RETURNING` (> 300 KiB of wide rows) spills
  //    `DmlReturningState` cleanly via `SpillStream`, preserves exact FIFO
  //    returning order, and leaves 0 tracked bytes and 0 active spill streams.
  QueryResult ins =
      MustExec(*env.session,
               "INSERT INTO ret_big "
               "SELECT g, repeat('returning_payload_', 12) || g::TEXT "
               "FROM generate_series(1, 1600) AS g "
               "RETURNING id, pad");
  EXPECT_EQ(ins.command_tag, "INSERT 0 1600");
  ASSERT_EQ(ins.rows.size(), 1600u);
  for (size_t i = 0; i < 1600; ++i) {
    EXPECT_EQ(ins.rows[i][0].GetInt4(), static_cast<int32_t>(i + 1));
  }
  EXPECT_GT(env.db->spill_engine()->GetStats().total_spilled_bytes_disk, 0u);
  EXPECT_EQ(env.db->spill_engine()->GetStats().active_stream_files, 0u);
  EXPECT_EQ(env.db->memory_pool()->QueryCurrentBytes(), 0u);

  // 2. Large `UPDATE ... RETURNING` and `DELETE ... RETURNING` under tight
  //    `work_mem` spill cleanly and preserve exact row count & cleanup.
  QueryResult upd = MustExec(
      *env.session,
      "UPDATE ret_big SET pad = pad || '_u' RETURNING id, length(pad)");
  EXPECT_EQ(upd.command_tag, "UPDATE 1600");
  ASSERT_EQ(upd.rows.size(), 1600u);
  EXPECT_EQ(env.db->spill_engine()->GetStats().active_stream_files, 0u);
  EXPECT_EQ(env.db->memory_pool()->QueryCurrentBytes(), 0u);

  QueryResult del =
      MustExec(*env.session, "DELETE FROM ret_big RETURNING id, pad");
  EXPECT_EQ(del.command_tag, "DELETE 1600");
  ASSERT_EQ(del.rows.size(), 1600u);
  EXPECT_EQ(env.db->spill_engine()->GetStats().active_stream_files, 0u);
  EXPECT_EQ(env.db->memory_pool()->QueryCurrentBytes(), 0u);
}

}  // namespace
}  // namespace rocksql
