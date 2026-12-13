// =============================================================================
// Integration tests for RockSQL CTEs and derived tables:
//   - Derived tables (`FROM (SELECT ...) AS sub [(col_aliases...)]`)
//   - Non-recursive CTEs (`WITH [c [(col_aliases...)] AS (...), ...] SELECT ...`)
//   - Lexical CTE scoping, shadowing, duplicate/forward/recursive rejections
//   - Joins (`LEFT JOIN`, `USING`, self-join of same CTE with distinct aliases)
//   - Optimizer pushdown safety (`LIMIT`/`DISTINCT`/`AGGREGATE`), index selection,
//     DP join ordering, and column pruning across `LogicalSubquery`
//   - `EXPLAIN`, `EXPLAIN ANALYZE`, and positional parameters (`$1..$n`)
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "plan/explain.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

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

std::unique_ptr<Database> OpenEmpDb(const ScopedTempDir& dir) {
  DbConfig cfg;
  cfg.data_dir = dir.path.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  EXPECT_TRUE(s->Execute("CREATE TABLE dept (id INT PRIMARY KEY, name TEXT, "
                         "title TEXT)")
                  .ok());
  EXPECT_TRUE(s->Execute("CREATE TABLE emp (id INT PRIMARY KEY, name TEXT, "
                         "dept TEXT, salary INT)")
                  .ok());

  EXPECT_TRUE(s->Execute("INSERT INTO dept VALUES "
                         "(1, 'eng', 'Engineering'), (2, 'sales', 'Sales'), "
                         "(3, 'ops', 'Operations')")
                  .ok());
  EXPECT_TRUE(s->Execute("INSERT INTO emp VALUES "
                         "(1, 'alice', 'eng', 120), "
                         "(2, 'bob', 'eng', 80), "
                         "(3, 'carol', 'sales', 150), "
                         "(4, 'dave', 'sales', 90), "
                         "(5, 'eve', 'eng', 200)")
                  .ok());
  return db;
}

QueryResult MustExecOne(Session* s, std::string_view sql) {
  auto res = s->Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\nError: "
                        << (res.ok() ? "" : res.status().message());
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value()[0]);
}

SqlState ExecErrorState(Session* s, std::string_view sql) {
  auto res = s->Execute(sql);
  EXPECT_FALSE(res.ok()) << "Expected SQL failure for: " << sql;
  return res.ok() ? SqlState::OK : res.status().sql_state();
}

}  // namespace

TEST(CteDerivedTest, DerivedTablesAggregationColumnAliasesAndErrors) {
  ScopedTempDir tmp("rocksql_m4_derived_basic_test");
  auto db = OpenEmpDb(tmp);
  auto s = db->CreateSession();

  // 1. Derived table with aggregation, outer WHERE, and ORDER BY.
  //    eng total = 120 + 80 + 200 = 400; sales total = 150 + 90 = 240.
  {
    QueryResult r = MustExecOne(
        s.get(),
        "SELECT s.dept, s.total "
        "FROM (SELECT dept, SUM(salary) AS total FROM emp GROUP BY dept) s "
        "WHERE s.total > 250 ORDER BY s.dept");
    ASSERT_EQ(r.columns.size(), 2u);
    EXPECT_EQ(r.columns[0].name, "dept");
    EXPECT_EQ(r.columns[1].name, "total");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].GetText(), "eng");
    EXPECT_EQ(r.rows[0][1].GetInt8(), 400);
  }

  // 2. Derived table with full and partial column alias lists.
  {
    QueryResult r =
        MustExecOne(s.get(),
                    "SELECT x, y FROM (SELECT id, name FROM emp) AS e(x, y) "
                    "WHERE x <= 2 ORDER BY x");
    ASSERT_EQ(r.columns.size(), 2u);
    EXPECT_EQ(r.columns[0].name, "x");
    EXPECT_EQ(r.columns[1].name, "y");
    ASSERT_EQ(r.rows.size(), 2u);
    EXPECT_EQ(r.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(r.rows[0][1].GetText(), "alice");
    EXPECT_EQ(r.rows[1][0].GetInt4(), 2);
    EXPECT_EQ(r.rows[1][1].GetText(), "bob");

    QueryResult partial =
        MustExecOne(s.get(),
                    "SELECT x, name FROM (SELECT id, name FROM emp) AS e(x) "
                    "WHERE x = 3");
    ASSERT_EQ(partial.columns.size(), 2u);
    EXPECT_EQ(partial.columns[0].name, "x");
    EXPECT_EQ(partial.columns[1].name, "name");
    ASSERT_EQ(partial.rows.size(), 1u);
    EXPECT_EQ(partial.rows[0][0].GetInt4(), 3);
    EXPECT_EQ(partial.rows[0][1].GetText(), "carol");
  }

  // 3. Subquery wildcard (`sub.*`) and unqualified `*` expansion.
  {
    QueryResult r = MustExecOne(
        s.get(),
        "SELECT sub.* FROM (SELECT id, name FROM emp WHERE id = 5) sub");
    ASSERT_EQ(r.columns.size(), 2u);
    EXPECT_EQ(r.columns[0].name, "id");
    EXPECT_EQ(r.columns[1].name, "name");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].GetInt4(), 5);
    EXPECT_EQ(r.rows[0][1].GetText(), "eve");
  }

  // 4. Error checks: missing alias -> 42601, too many col aliases -> 42601,
  //    schema-qualified alias -> 42P01, duplicate col -> 42702.
  EXPECT_EQ(ExecErrorState(s.get(), "SELECT * FROM (SELECT 1)"),
            SqlState::SYNTAX_ERROR);
  EXPECT_EQ(ExecErrorState(
                s.get(), "SELECT * FROM (SELECT id, name FROM emp) e(a, b, c)"),
            SqlState::SYNTAX_ERROR);
  EXPECT_EQ(
      ExecErrorState(s.get(), "SELECT public.sub.a FROM (SELECT 1 AS a) sub"),
      SqlState::UNDEFINED_TABLE);
  EXPECT_EQ(
      ExecErrorState(s.get(), "SELECT a FROM (SELECT 1 AS a, 2 AS a) sub"),
      SqlState::AMBIGUOUS_COLUMN);
  EXPECT_EQ(
      ExecErrorState(s.get(), "SELECT sub.a FROM (SELECT 1 AS a, 2 AS a) sub"),
      SqlState::AMBIGUOUS_COLUMN);
}

TEST(CteDerivedTest, NonRecursiveCtesChainedSelfJoinScopingAndRejections) {
  ScopedTempDir tmp("rocksql_m4_cte_basic_test");
  auto db = OpenEmpDb(tmp);
  auto s = db->CreateSession();

  // 1. Single CTE with outer GROUP BY.
  {
    QueryResult r = MustExecOne(
        s.get(),
        "WITH hi AS (SELECT id, dept, salary FROM emp WHERE salary >= 100) "
        "SELECT dept, COUNT(*) AS cnt FROM hi GROUP BY dept ORDER BY dept");
    ASSERT_EQ(r.rows.size(), 2u);
    EXPECT_EQ(r.rows[0][0].GetText(), "eng");
    EXPECT_EQ(r.rows[0][1].GetInt8(), 2);
    EXPECT_EQ(r.rows[1][0].GetText(), "sales");
    EXPECT_EQ(r.rows[1][1].GetInt8(), 1);
  }

  // 2. Chained CTEs.
  {
    QueryResult r = MustExecOne(
        s.get(),
        "WITH a AS (SELECT id, dept, salary FROM emp WHERE salary >= 100), "
        "     b AS (SELECT dept, SUM(salary) AS total FROM a GROUP BY dept) "
        "SELECT dept, total FROM b WHERE total > 200 ORDER BY dept");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].GetText(), "eng");
    EXPECT_EQ(r.rows[0][1].GetInt8(), 320);
  }

  // 3. Same CTE referenced twice with distinct aliases AND unused column
  //    (`salary`) pruned by RBO — verifies exact output & no col_idx drift.
  {
    QueryResult r = MustExecOne(s.get(),
                                "WITH c AS (SELECT id, dept, salary FROM emp) "
                                "SELECT x.id, y.id FROM c x JOIN c y "
                                "ON x.dept = y.dept AND x.id < y.id "
                                "ORDER BY x.id, y.id");
    // eng ids: (1, 2, 5) -> (1,2), (1,5), (2,5); sales ids: (3, 4) -> (3,4).
    ASSERT_EQ(r.rows.size(), 4u);
    EXPECT_EQ(r.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(r.rows[0][1].GetInt4(), 2);
    EXPECT_EQ(r.rows[1][0].GetInt4(), 1);
    EXPECT_EQ(r.rows[1][1].GetInt4(), 5);
    EXPECT_EQ(r.rows[2][0].GetInt4(), 2);
    EXPECT_EQ(r.rows[2][1].GetInt4(), 5);
    EXPECT_EQ(r.rows[3][0].GetInt4(), 3);
    EXPECT_EQ(r.rows[3][1].GetInt4(), 4);
  }

  // 4. CTE column alias list (full & partial) + too many aliases -> 42601.
  {
    QueryResult r =
        MustExecOne(s.get(),
                    "WITH c(a, b) AS (SELECT id, name FROM emp WHERE id <= 2) "
                    "SELECT a, b FROM c ORDER BY a");
    ASSERT_EQ(r.columns.size(), 2u);
    EXPECT_EQ(r.columns[0].name, "a");
    EXPECT_EQ(r.columns[1].name, "b");
    ASSERT_EQ(r.rows.size(), 2u);
    EXPECT_EQ(r.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(r.rows[0][1].GetText(), "alice");

    QueryResult partial =
        MustExecOne(s.get(),
                    "WITH c(a) AS (SELECT id, name FROM emp WHERE id = 4) "
                    "SELECT a, name FROM c");
    ASSERT_EQ(partial.columns.size(), 2u);
    EXPECT_EQ(partial.columns[0].name, "a");
    EXPECT_EQ(partial.columns[1].name, "name");
    ASSERT_EQ(partial.rows.size(), 1u);
    EXPECT_EQ(partial.rows[0][0].GetInt4(), 4);
    EXPECT_EQ(partial.rows[0][1].GetText(), "dave");

    EXPECT_EQ(
        ExecErrorState(s.get(),
                       "WITH c(a, b, extra) AS (SELECT id, name FROM emp) "
                       "SELECT * FROM c"),
        SqlState::SYNTAX_ERROR);
  }

  // 5. CTE shadowing base table vs schema-qualified `public.emp` vs
  //    non-recursive CTE reading base table of the same name.
  {
    QueryResult shadowed = MustExecOne(
        s.get(),
        "WITH emp AS (SELECT 999 AS id, 'shadow' AS name) "
        "SELECT e.id, e.name, p.id FROM emp e JOIN public.emp p ON p.id = 1");
    ASSERT_EQ(shadowed.rows.size(), 1u);
    EXPECT_EQ(shadowed.rows[0][0].GetInt4(), 999);
    EXPECT_EQ(shadowed.rows[0][1].GetText(), "shadow");
    EXPECT_EQ(shadowed.rows[0][2].GetInt4(), 1);

    QueryResult self_base =
        MustExecOne(s.get(),
                    "WITH emp AS (SELECT id + 10 AS id FROM emp WHERE id = 1) "
                    "SELECT id FROM emp");
    ASSERT_EQ(self_base.rows.size(), 1u);
    EXPECT_EQ(self_base.rows[0][0].GetInt4(), 11);
  }

  // 6. Lexical scoping across nested WITH inside derived table.
  {
    QueryResult lex = MustExecOne(
        s.get(),
        "WITH a AS (SELECT 1 AS x), "
        "     b AS (SELECT x FROM a) "
        "SELECT sub.x, inner_a.x "
        "FROM (WITH a AS (SELECT 2 AS x) SELECT x FROM b) sub "
        "JOIN (WITH a AS (SELECT 2 AS x) SELECT x FROM a) inner_a ON true");
    ASSERT_EQ(lex.rows.size(), 1u);
    EXPECT_EQ(lex.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(lex.rows[0][1].GetInt4(), 2);
  }

  // 7. Rejections: duplicate CTE name (42712), duplicate unaliased ref (42712),
  //    WITH RECURSIVE (0A000), DML CTEs (0A000), forward/self refs (42P01),
  //    unreferenced invalid CTE body (42703), schema-qualified CTE ref (42P01).
  EXPECT_EQ(
      ExecErrorState(s.get(),
                     "WITH a AS (SELECT 1), a AS (SELECT 2) SELECT * FROM a"),
      SqlState::DUPLICATE_ALIAS);
  EXPECT_EQ(ExecErrorState(s.get(),
                           "WITH c AS (SELECT id FROM emp) "
                           "SELECT * FROM c JOIN c ON true"),
            SqlState::DUPLICATE_ALIAS);
  EXPECT_EQ(ExecErrorState(s.get(),
                           "WITH RECURSIVE r AS (SELECT 1 AS x) "
                           "SEARCH BREADTH FIRST BY x SET seq SELECT * FROM r"),
            SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(ExecErrorState(s.get(),
                           "WITH d AS (INSERT INTO dept VALUES (9, 'x', 'X')) "
                           "SELECT 1"),
            SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(ExecErrorState(s.get(),
                           "WITH d AS (UPDATE dept SET name = 'x') SELECT 1"),
            SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(ExecErrorState(s.get(), "WITH d AS (DELETE FROM dept) SELECT 1"),
            SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(ExecErrorState(s.get(),
                           "WITH a AS (SELECT * FROM b), b AS (SELECT 1 AS x) "
                           "SELECT * FROM a"),
            SqlState::UNDEFINED_TABLE);
  EXPECT_EQ(ExecErrorState(s.get(),
                           "WITH no_tbl AS (SELECT * FROM no_tbl) "
                           "SELECT * FROM no_tbl"),
            SqlState::UNDEFINED_TABLE);
  EXPECT_EQ(ExecErrorState(
                s.get(), "WITH bad AS (SELECT missing_col FROM emp) SELECT 1"),
            SqlState::UNDEFINED_COLUMN);
  EXPECT_EQ(ExecErrorState(s.get(),
                           "WITH c AS (SELECT 1 AS x) SELECT * FROM public.c"),
            SqlState::UNDEFINED_TABLE);
}

TEST(CteDerivedTest, JoinsPushdownSafetyOptimizerExplainAndParams) {
  ScopedTempDir tmp("rocksql_m4_cte_opt_test");
  auto db = OpenEmpDb(tmp);
  auto s = db->CreateSession();

  // 1. Derived table joined with base table via LEFT JOIN and JOIN USING.
  {
    QueryResult lj = MustExecOne(
        s.get(),
        "SELECT d.name, sub.cnt "
        "FROM dept d "
        "LEFT JOIN (SELECT dept, COUNT(*) AS cnt FROM emp GROUP BY dept) sub "
        "ON d.name = sub.dept "
        "ORDER BY d.id");
    ASSERT_EQ(lj.rows.size(), 3u);
    EXPECT_EQ(lj.rows[0][0].GetText(), "eng");
    EXPECT_EQ(lj.rows[0][1].GetInt8(), 3);
    EXPECT_EQ(lj.rows[1][0].GetText(), "sales");
    EXPECT_EQ(lj.rows[1][1].GetInt8(), 2);
    EXPECT_EQ(lj.rows[2][0].GetText(), "ops");
    EXPECT_TRUE(lj.rows[2][1].IsNull());

    QueryResult us =
        MustExecOne(s.get(),
                    "SELECT id, title, emp_name "
                    "FROM (SELECT id, title FROM dept) d "
                    "JOIN (SELECT id, name AS emp_name FROM emp) e USING (id) "
                    "ORDER BY id");
    ASSERT_EQ(us.rows.size(), 3u);
    EXPECT_EQ(us.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(us.rows[0][1].GetText(), "Engineering");
    EXPECT_EQ(us.rows[0][2].GetText(), "alice");
  }

  // 2. Pushdown barrier safety: outer WHERE MUST NOT push below inner LIMIT!
  //    Top 2 salaries are 200 (eve) and 150 (carol). Filtering `salary < 130`
  //    outside LIMIT 2 must return 0 rows, NOT alice(120)/dave(90)/bob(80).
  {
    QueryResult lim =
        MustExecOne(s.get(),
                    "SELECT * FROM ("
                    "  SELECT id, salary FROM emp ORDER BY salary DESC LIMIT 2"
                    ") top2 WHERE top2.salary < 130");
    EXPECT_TRUE(lim.rows.empty());

    QueryResult dist =
        MustExecOne(s.get(),
                    "SELECT d.dept FROM (SELECT DISTINCT dept FROM emp) d "
                    "WHERE d.dept = 'sales'");
    ASSERT_EQ(dist.rows.size(), 1u);
    EXPECT_EQ(dist.rows[0][0].GetText(), "sales");
  }

  // 3. Predicate pushdown into CTE enables IndexScan on PK `emp.id = 2`,
  //    and EXPLAIN / EXPLAIN ANALYZE format cleanly with column alias names.
  {
    QueryResult exp =
        MustExecOne(s.get(),
                    "EXPLAIN WITH c(eid, ename) AS (SELECT id, name FROM emp) "
                    "SELECT ename FROM c WHERE eid = 2");
    std::string plan_text;
    for (const auto& row : exp.rows) {
      plan_text += row[0].GetText() + "\n";
    }
    EXPECT_NE(plan_text.find("IndexScan on emp"), std::string::npos)
        << plan_text;

    QueryResult exp_an = MustExecOne(
        s.get(),
        "EXPLAIN ANALYZE "
        "SELECT s.dept, s.total "
        "FROM (SELECT dept, SUM(salary) AS total FROM emp GROUP BY dept) s "
        "WHERE s.total > 250");
    std::string an_text;
    for (const auto& row : exp_an.rows) {
      an_text += row[0].GetText() + "\n";
    }
    EXPECT_NE(an_text.find("HashAgg"), std::string::npos) << an_text;
    EXPECT_NE(an_text.find("actual rows="), std::string::npos) << an_text;
    EXPECT_NE(an_text.find("Execution Time:"), std::string::npos) << an_text;
  }

  // 4. Positional parameters ($1..$n) shared inside CTEs & derived tables.
  {
    auto stmts = Parser::Parse(
        "WITH c AS (SELECT id, dept, salary FROM emp WHERE salary >= $1) "
        "SELECT x.id, y.id FROM c x JOIN c y "
        "ON x.dept = y.dept AND x.id < y.id "
        "WHERE x.id = $2 ORDER BY y.id");
    ASSERT_TRUE(stmts.ok()) << stmts.status().message();

    std::vector<LogicalType> param_types;
    auto bound = Binder::BindWithParams(
        *stmts.value()[0], db->catalog()->View(), {}, &param_types);
    ASSERT_TRUE(bound.ok()) << bound.status().message();
    ASSERT_EQ(param_types.size(), 2u);
    EXPECT_EQ(param_types[0], LogicalType{TypeId::INT4});
    EXPECT_EQ(param_types[1], LogicalType{TypeId::INT4});

    // Extended Query execution via Session::Parse / Bind / Execute.
    ASSERT_TRUE(
        s->Parse(
             "cte_q",
             "WITH c AS (SELECT id, dept, salary FROM emp WHERE salary >= $1) "
             "SELECT x.id, y.id FROM c x JOIN c y "
             "ON x.dept = y.dept AND x.id < y.id "
             "WHERE x.id = $2 ORDER BY y.id",
             {})
            .ok());
    ASSERT_TRUE(
        s->BindText("cte_p", "cte_q", {std::string("100"), std::string("1")})
            .ok());
    auto exec_res = s->ExecutePortal("cte_p", 0);
    ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();
    // salary >= 100: (1, eng, 120), (3, sales, 150), (5, eng, 200); x.id = 1 -> (1, 5)
    ASSERT_EQ(exec_res.value().rows.size(), 1u);
    EXPECT_EQ(exec_res.value().rows[0][0].GetInt4(), 1);
    EXPECT_EQ(exec_res.value().rows[0][1].GetInt4(), 5);
  }

  // 5. Column pruning dropping leading columns, 0-column pruning (`COUNT(*)`),
  //    ORDER BY unprojected column inside subquery, and 3-way join with ANALYZE.
  {
    QueryResult drop_lead =
        MustExecOne(s.get(),
                    "SELECT s.salary FROM (SELECT id, name, salary FROM emp) s "
                    "ORDER BY s.salary");
    ASSERT_EQ(drop_lead.columns.size(), 1u);
    EXPECT_EQ(drop_lead.columns[0].name, "salary");
    ASSERT_EQ(drop_lead.rows.size(), 5u);
    EXPECT_EQ(drop_lead.rows[0][0].GetInt4(), 80);
    EXPECT_EQ(drop_lead.rows[4][0].GetInt4(), 200);

    QueryResult zero_proj = MustExecOne(
        s.get(), "SELECT COUNT(*) FROM (SELECT id, dept FROM emp) s");
    ASSERT_EQ(zero_proj.rows.size(), 1u);
    EXPECT_EQ(zero_proj.rows[0][0].GetInt8(), 5);

    QueryResult zero_dist = MustExecOne(
        s.get(), "SELECT COUNT(*) FROM (SELECT DISTINCT dept FROM emp) s");
    ASSERT_EQ(zero_dist.rows.size(), 1u);
    EXPECT_EQ(zero_dist.rows[0][0].GetInt8(), 2);

    QueryResult ob_hidden = MustExecOne(
        s.get(),
        "SELECT s.name FROM (SELECT id, name FROM emp ORDER BY salary DESC) s");
    ASSERT_EQ(ob_hidden.columns.size(), 1u);
    EXPECT_EQ(ob_hidden.columns[0].name, "name");
    ASSERT_EQ(ob_hidden.rows.size(), 5u);
    EXPECT_EQ(ob_hidden.rows[0][0].GetText(), "eve");
    EXPECT_EQ(ob_hidden.rows[4][0].GetText(), "bob");

    ASSERT_TRUE(s->Execute("ANALYZE").ok());
    QueryResult three_way = MustExecOne(
        s.get(),
        "WITH d AS (SELECT id, name FROM dept) "
        "SELECT e.id, d.name, s.total "
        "FROM emp e "
        "JOIN d ON e.dept = d.name "
        "JOIN (SELECT dept, SUM(salary) AS total FROM emp GROUP BY dept) s "
        "ON s.dept = d.name "
        "ORDER BY e.id");
    ASSERT_EQ(three_way.rows.size(), 5u);
    EXPECT_EQ(three_way.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(three_way.rows[0][1].GetText(), "eng");
    EXPECT_EQ(three_way.rows[0][2].GetInt8(), 400);
    EXPECT_EQ(three_way.rows[2][0].GetInt4(), 3);
    EXPECT_EQ(three_way.rows[2][1].GetText(), "sales");
    EXPECT_EQ(three_way.rows[2][2].GetInt8(), 240);
  }
}
