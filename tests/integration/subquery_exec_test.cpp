// =============================================================================
// Integration tests for RockSQL subquery execution:
//   - Expression Subqueries: EXISTS / NOT EXISTS, IN / NOT IN / = ANY, Scalar
//   - 3-valued NULL logic for IN / NOT IN (empty RHS, NULL in RHS, NULL on LHS)
//   - Cardinality violation (SQLSTATE 21000) for multi-row scalar subqueries
//   - Single-column validation (42601), type mismatch (42883), unsupported
//     SubLink kinds (ALL / > ANY / row IN -> 0A000)
//   - Correlated subqueries (1-level & 2-level nesting, 0-match aggregates)
//   - Subqueries in CASE, GROUP BY/HAVING, ORDER BY, UPDATE, DELETE, and CTEs
//   - RBO column pruning, join pushdown, EXPLAIN formatting, and $1 parameters
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "parser/parser.hpp"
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

std::unique_ptr<Database> OpenSubqueryDb(const ScopedTempDir& dir) {
  DbConfig cfg;
  cfg.data_dir = dir.path.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  EXPECT_TRUE(
      s->Execute("CREATE TABLE customers (id INT PRIMARY KEY, name TEXT, "
                 "tier TEXT, bonus INT)")
          .ok());
  EXPECT_TRUE(
      s->Execute("CREATE TABLE orders (id INT PRIMARY KEY, cust_id INT, "
                 "amount INT, status TEXT)")
          .ok());
  EXPECT_TRUE(
      s->Execute("CREATE TABLE items (id INT PRIMARY KEY, order_id INT, "
                 "tag TEXT)")
          .ok());
  EXPECT_TRUE(s->Execute("CREATE TABLE empty_tbl (v INT)").ok());

  EXPECT_TRUE(s->Execute("INSERT INTO customers VALUES "
                         "(1, 'alice', 'gold', 50), "
                         "(2, 'bob', 'silver', 20), "
                         "(3, 'carol', 'bronze', 10), "
                         "(4, 'dave', 'gold', 30)")
                  .ok());
  EXPECT_TRUE(s->Execute("INSERT INTO orders VALUES "
                         "(10, 1, 150, 'paid'), "
                         "(11, 1, 80, 'paid'), "
                         "(12, 2, 200, 'pending'), "
                         "(13, 4, 40, 'paid')")
                  .ok());
  // Customer 3 ('carol') intentionally has 0 orders!
  EXPECT_TRUE(s->Execute("INSERT INTO items VALUES "
                         "(100, 10, 'gold'), "
                         "(101, 11, 'silver'), "
                         "(102, 12, 'silver'), "
                         "(103, 13, 'gold')")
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

TEST(SubqueryExecTest, UncorrelatedScalarInAndExistsSemantics) {
  ScopedTempDir tmp("rocksql_m4_subquery_uncorr_test");
  auto db = OpenSubqueryDb(tmp);
  auto s = db->CreateSession();

  // 1. Uncorrelated scalar subqueries: SELECT list, WHERE, empty -> NULL,
  //    > 1 row -> 21000 (CARDINALITY_VIOLATION).
  {
    QueryResult r1 =
        MustExecOne(s.get(), "SELECT (SELECT MAX(amount) FROM orders)");
    ASSERT_EQ(r1.rows.size(), 1u);
    EXPECT_EQ(r1.rows[0][0].GetInt4(), 200);

    // AVG(amount) = (150 + 80 + 200 + 40) / 4 = 117.5 -> orders > 117.5: 10(150), 12(200)
    QueryResult r2 = MustExecOne(
        s.get(),
        "SELECT id FROM orders WHERE amount > (SELECT AVG(amount) FROM orders) "
        "ORDER BY id");
    ASSERT_EQ(r2.rows.size(), 2u);
    EXPECT_EQ(r2.rows[0][0].GetInt4(), 10);
    EXPECT_EQ(r2.rows[1][0].GetInt4(), 12);

    QueryResult empty_scalar =
        MustExecOne(s.get(), "SELECT (SELECT v FROM empty_tbl)");
    ASSERT_EQ(empty_scalar.rows.size(), 1u);
    EXPECT_TRUE(empty_scalar.rows[0][0].IsNull());

    EXPECT_EQ(ExecErrorState(s.get(), "SELECT (SELECT amount FROM orders)"),
              SqlState::CARDINALITY_VIOLATION);
    EXPECT_EQ(
        ExecErrorState(
            s.get(),
            "SELECT id FROM customers WHERE id = (SELECT cust_id FROM orders)"),
        SqlState::CARDINALITY_VIOLATION);
  }

  // 2. Uncorrelated EXISTS / NOT EXISTS, including SELECT NULL inside EXISTS!
  {
    QueryResult ex_true =
        MustExecOne(s.get(),
                    "SELECT EXISTS (SELECT 1 FROM orders WHERE amount > 190), "
                    "       EXISTS (SELECT NULL FROM orders WHERE id = 10), "
                    "       EXISTS (SELECT v FROM empty_tbl), "
                    "       NOT EXISTS (SELECT v FROM empty_tbl)");
    ASSERT_EQ(ex_true.rows.size(), 1u);
    EXPECT_TRUE(ex_true.rows[0][0].GetBool());
    EXPECT_TRUE(ex_true.rows[0][1].GetBool());
    EXPECT_FALSE(ex_true.rows[0][2].GetBool());
    EXPECT_TRUE(ex_true.rows[0][3].GetBool());

    QueryResult empty_exists = MustExecOne(
        s.get(),
        "SELECT id FROM customers WHERE EXISTS (SELECT NULL FROM empty_tbl)");
    EXPECT_TRUE(empty_exists.rows.empty());
  }

  // 3. Uncorrelated IN / NOT IN with full SQL 3-valued NULL logic!
  ASSERT_TRUE(s->Execute("CREATE TABLE lhs_in (x INT)").ok());
  ASSERT_TRUE(s->Execute("INSERT INTO lhs_in VALUES (10), (20), (NULL)").ok());
  ASSERT_TRUE(s->Execute("CREATE TABLE rhs_with_null (y INT)").ok());
  ASSERT_TRUE(s->Execute("INSERT INTO rhs_with_null VALUES (10), (NULL)").ok());
  ASSERT_TRUE(s->Execute("CREATE TABLE rhs_no_null (y INT)").ok());
  ASSERT_TRUE(s->Execute("INSERT INTO rhs_no_null VALUES (10)").ok());

  {
    // Scalar 3-valued checks in SELECT list:
    //   - NULL IN (empty) -> FALSE
    //   - NULL NOT IN (empty) -> TRUE
    //   - NULL IN (10) -> NULL
    //   - 10 IN (10, NULL) -> TRUE
    //   - 20 IN (10, NULL) -> NULL
    //   - 20 NOT IN (10, NULL) -> NULL
    QueryResult tvl = MustExecOne(
        s.get(),
        "SELECT CAST(NULL AS INT) IN (SELECT v FROM empty_tbl), "
        "       CAST(NULL AS INT) NOT IN (SELECT v FROM empty_tbl), "
        "       CAST(NULL AS INT) IN (SELECT y FROM rhs_no_null), "
        "       10 IN (SELECT y FROM rhs_with_null), "
        "       20 IN (SELECT y FROM rhs_with_null), "
        "       20 NOT IN (SELECT y FROM rhs_with_null)");
    ASSERT_EQ(tvl.rows.size(), 1u);
    EXPECT_FALSE(tvl.rows[0][0].IsNull());
    EXPECT_FALSE(tvl.rows[0][0].GetBool());
    EXPECT_FALSE(tvl.rows[0][1].IsNull());
    EXPECT_TRUE(tvl.rows[0][1].GetBool());
    EXPECT_TRUE(tvl.rows[0][2].IsNull());
    EXPECT_FALSE(tvl.rows[0][3].IsNull());
    EXPECT_TRUE(tvl.rows[0][3].GetBool());
    EXPECT_TRUE(tvl.rows[0][4].IsNull());
    EXPECT_TRUE(tvl.rows[0][5].IsNull());

    // x IN (10, NULL) -> matches ONLY 10.
    QueryResult in_null = MustExecOne(
        s.get(),
        "SELECT x FROM lhs_in WHERE x IN (SELECT y FROM rhs_with_null)");
    ASSERT_EQ(in_null.rows.size(), 1u);
    EXPECT_EQ(in_null.rows[0][0].GetInt4(), 10);

    // x NOT IN (10, NULL) -> MUST return 0 rows!
    QueryResult not_in_null = MustExecOne(
        s.get(),
        "SELECT x FROM lhs_in WHERE x NOT IN (SELECT y FROM rhs_with_null)");
    EXPECT_TRUE(not_in_null.rows.empty());

    // x NOT IN (empty) -> MUST return ALL rows including NULL!
    QueryResult not_in_empty = MustExecOne(
        s.get(),
        "SELECT x FROM lhs_in WHERE x NOT IN (SELECT v FROM empty_tbl) "
        "ORDER BY x NULLS LAST");
    ASSERT_EQ(not_in_empty.rows.size(), 3u);
    EXPECT_EQ(not_in_empty.rows[0][0].GetInt4(), 10);
    EXPECT_EQ(not_in_empty.rows[1][0].GetInt4(), 20);
    EXPECT_TRUE(not_in_empty.rows[2][0].IsNull());

    // x NOT IN (10) -> returns ONLY 20 (NULL excluded because NULL NOT IN (10) -> NULL).
    QueryResult not_in_10 = MustExecOne(
        s.get(),
        "SELECT x FROM lhs_in WHERE x NOT IN (SELECT y FROM rhs_no_null)");
    ASSERT_EQ(not_in_10.rows.size(), 1u);
    EXPECT_EQ(not_in_10.rows[0][0].GetInt4(), 20);

    // `= ANY (SELECT ...)` and cross-type numeric promotion (INT4 IN INT8).
    QueryResult any_eq = MustExecOne(
        s.get(),
        "SELECT x FROM lhs_in "
        "WHERE x = ANY (SELECT CAST(y AS BIGINT) * 2 FROM rhs_no_null)");
    ASSERT_EQ(any_eq.rows.size(), 1u);
    EXPECT_EQ(any_eq.rows[0][0].GetInt4(), 20);
  }

  // 4. Semantic & unsupported rejections: 42601, 42883, 0A000.
  EXPECT_EQ(ExecErrorState(s.get(), "SELECT (SELECT 1, 2)"),
            SqlState::SYNTAX_ERROR);
  EXPECT_EQ(ExecErrorState(s.get(), "SELECT 1 IN (SELECT 1, 2)"),
            SqlState::SYNTAX_ERROR);
  EXPECT_EQ(ExecErrorState(s.get(), "SELECT 1 IN (SELECT 'abc')"),
            SqlState::UNDEFINED_FUNCTION);
  EXPECT_EQ(ExecErrorState(s.get(), "SELECT (1, 2) IN (SELECT 1, 2)"),
            SqlState::FEATURE_NOT_SUPPORTED);
}

TEST(SubqueryExecTest, CorrelatedScalarExistsInAndNestedSubqueries) {
  ScopedTempDir tmp("rocksql_m4_subquery_corr_test");
  auto db = OpenSubqueryDb(tmp);
  auto s = db->CreateSession();

  // 1. Correlated COUNT(*) and MAX(...) per customer (0 orders -> 0 and NULL).
  {
    QueryResult r = MustExecOne(
        s.get(),
        "SELECT c.name, "
        "       (SELECT COUNT(*) FROM orders o WHERE o.cust_id = c.id) AS cnt, "
        "       (SELECT MAX(o.amount) FROM orders o WHERE o.cust_id = c.id) AS "
        "mx "
        "FROM customers c ORDER BY c.id");
    ASSERT_EQ(r.rows.size(), 4u);

    // alice: orders 150, 80 -> cnt=2, mx=150
    EXPECT_EQ(r.rows[0][0].GetText(), "alice");
    EXPECT_EQ(r.rows[0][1].GetInt8(), 2);
    EXPECT_EQ(r.rows[0][2].GetInt4(), 150);

    // bob: order 200 -> cnt=1, mx=200
    EXPECT_EQ(r.rows[1][0].GetText(), "bob");
    EXPECT_EQ(r.rows[1][1].GetInt8(), 1);
    EXPECT_EQ(r.rows[1][2].GetInt4(), 200);

    // carol: 0 orders -> cnt=0, mx=NULL
    EXPECT_EQ(r.rows[2][0].GetText(), "carol");
    EXPECT_EQ(r.rows[2][1].GetInt8(), 0);
    EXPECT_TRUE(r.rows[2][2].IsNull());

    // dave: order 40 -> cnt=1, mx=40
    EXPECT_EQ(r.rows[3][0].GetText(), "dave");
    EXPECT_EQ(r.rows[3][1].GetInt8(), 1);
    EXPECT_EQ(r.rows[3][2].GetInt4(), 40);
  }

  // 2. Correlated EXISTS and NOT EXISTS.
  {
    QueryResult ex =
        MustExecOne(s.get(),
                    "SELECT c.name FROM customers c "
                    "WHERE EXISTS (SELECT 1 FROM orders o "
                    "              WHERE o.cust_id = c.id AND o.amount > 100) "
                    "ORDER BY c.id");
    ASSERT_EQ(ex.rows.size(), 2u);
    EXPECT_EQ(ex.rows[0][0].GetText(), "alice");
    EXPECT_EQ(ex.rows[1][0].GetText(), "bob");

    QueryResult nex = MustExecOne(
        s.get(),
        "SELECT c.name FROM customers c "
        "WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.cust_id = c.id) "
        "ORDER BY c.id");
    ASSERT_EQ(nex.rows.size(), 1u);
    EXPECT_EQ(nex.rows[0][0].GetText(), "carol");
  }

  // 3. Correlated IN subquery.
  {
    QueryResult corr_in = MustExecOne(
        s.get(),
        "SELECT c.name FROM customers c "
        "WHERE c.tier IN ("
        "  SELECT i.tag FROM orders o JOIN items i ON i.order_id = o.id "
        "  WHERE o.cust_id = c.id"
        ") ORDER BY c.id");
    // alice ('gold') has item 100 ('gold'); dave ('gold') has item 103 ('gold').
    // bob ('silver') also has item 102 ('silver')!
    ASSERT_EQ(corr_in.rows.size(), 3u);
    EXPECT_EQ(corr_in.rows[0][0].GetText(), "alice");
    EXPECT_EQ(corr_in.rows[1][0].GetText(), "bob");
    EXPECT_EQ(corr_in.rows[2][0].GetText(), "dave");
  }

  // 4. Correlated scalar subquery raising 21000 when > 1 row matches an outer row.
  EXPECT_EQ(ExecErrorState(
                s.get(),
                "SELECT c.name, "
                "       (SELECT o.amount FROM orders o WHERE o.cust_id = c.id) "
                "FROM customers c"),
            SqlState::CARDINALITY_VIOLATION);

  // 5. 2-level nested correlation (referencing both parent `o` and grandparent `c`,
  //    plus grandparent-only inner correlation that must NOT be cached globally).
  {
    QueryResult nested = MustExecOne(
        s.get(),
        "SELECT c.name FROM customers c "
        "WHERE EXISTS ("
        "  SELECT 1 FROM orders o "
        "  WHERE o.cust_id = c.id "
        "    AND EXISTS (SELECT 1 FROM items i "
        "                WHERE i.order_id = o.id AND i.tag = c.tier)"
        ") ORDER BY c.id");
    ASSERT_EQ(nested.rows.size(), 3u);
    EXPECT_EQ(nested.rows[0][0].GetText(), "alice");
    EXPECT_EQ(nested.rows[1][0].GetText(), "bob");
    EXPECT_EQ(nested.rows[2][0].GetText(), "dave");

    // Grandparent-only inner EXISTS: inner subquery has no depth-1 ref to `o`,
    // only a depth-2 ref to `c.tier`, so it must still re-evaluate per `c`.
    QueryResult gp_only = MustExecOne(
        s.get(),
        "SELECT c.name FROM customers c "
        "WHERE EXISTS ("
        "  SELECT 1 FROM orders o "
        "  WHERE o.cust_id = c.id "
        "    AND EXISTS (SELECT 1 FROM items i WHERE i.tag = c.tier)"
        ") ORDER BY c.id");
    ASSERT_EQ(gp_only.rows.size(), 3u);
    EXPECT_EQ(gp_only.rows[0][0].GetText(), "alice");
    EXPECT_EQ(gp_only.rows[1][0].GetText(), "bob");
    EXPECT_EQ(gp_only.rows[2][0].GetText(), "dave");
  }
}

TEST(SubqueryExecTest, ClausesDmlPruningPushdownExplainAndParams) {
  ScopedTempDir tmp("rocksql_m4_subquery_clauses_test");
  auto db = OpenSubqueryDb(tmp);
  auto s = db->CreateSession();

  // 1. Subquery in CASE WHEN EXISTS (...) THEN ..., and HAVING COUNT(*) > (SELECT ...).
  {
    QueryResult cs =
        MustExecOne(s.get(),
                    "SELECT c.name, "
                    "       CASE WHEN EXISTS (SELECT 1 FROM orders o WHERE "
                    "o.cust_id = c.id) "
                    "            THEN 'active' ELSE 'inactive' END AS state "
                    "FROM customers c ORDER BY c.id");
    ASSERT_EQ(cs.rows.size(), 4u);
    EXPECT_EQ(cs.rows[0][1].GetText(), "active");
    EXPECT_EQ(cs.rows[2][1].GetText(), "inactive");

    // Orders count per cust_id: 1 -> 2, 2 -> 1, 4 -> 1.
    // Avg per-customer count threshold via scalar subquery: (SELECT 1) -> > 1 -> cust_id 1.
    QueryResult hv =
        MustExecOne(s.get(),
                    "SELECT o.cust_id, COUNT(*) AS cnt FROM orders o "
                    "GROUP BY o.cust_id "
                    "HAVING COUNT(*) > (SELECT COUNT(*) FROM customers WHERE "
                    "tier = 'silver')");
    ASSERT_EQ(hv.rows.size(), 1u);
    EXPECT_EQ(hv.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(hv.rows[0][1].GetInt8(), 2);

    // Correlated subquery inside SELECT and HAVING of a GROUP BY query.
    QueryResult grp_corr = MustExecOne(
        s.get(),
        "SELECT c.id, (SELECT COUNT(*) FROM orders o WHERE o.cust_id = c.id) "
        "FROM customers c "
        "GROUP BY c.id "
        "HAVING (SELECT COUNT(*) FROM orders o WHERE o.cust_id = c.id) >= 1 "
        "ORDER BY c.id");
    ASSERT_EQ(grp_corr.rows.size(), 3u);
    EXPECT_EQ(grp_corr.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(grp_corr.rows[0][1].GetInt8(), 2);
    EXPECT_EQ(grp_corr.rows[1][0].GetInt4(), 2);
    EXPECT_EQ(grp_corr.rows[1][1].GetInt8(), 1);
    EXPECT_EQ(grp_corr.rows[2][0].GetInt4(), 4);
    EXPECT_EQ(grp_corr.rows[2][1].GetInt8(), 1);
  }

  // 2. Column pruning safety: `c.id` is NOT in outer SELECT list, AND `c.bonus`
  //    + `c.tier` are pruned before `c.id` in table schema!
  {
    QueryResult pruned = MustExecOne(
        s.get(),
        "SELECT c.name FROM customers c "
        "WHERE EXISTS (SELECT 1 FROM orders o WHERE o.cust_id = c.id) "
        "ORDER BY c.name");
    ASSERT_EQ(pruned.columns.size(), 1u);
    EXPECT_EQ(pruned.columns[0].name, "name");
    ASSERT_EQ(pruned.rows.size(), 3u);
    EXPECT_EQ(pruned.rows[0][0].GetText(), "alice");
    EXPECT_EQ(pruned.rows[1][0].GetText(), "bob");
    EXPECT_EQ(pruned.rows[2][0].GetText(), "dave");

    // Outer join where correlated EXISTS depends ONLY on the right-side table
    // (`orders`), exercising predicate pushdown + `ShiftColumnIndices`!
    QueryResult join_push =
        MustExecOne(s.get(),
                    "SELECT c.name, o.id FROM customers c "
                    "JOIN orders o ON c.id = o.cust_id "
                    "WHERE EXISTS (SELECT 1 FROM items i "
                    "              WHERE i.order_id = o.id AND i.tag = 'gold') "
                    "ORDER BY o.id");
    ASSERT_EQ(join_push.rows.size(), 2u);
    EXPECT_EQ(join_push.rows[0][0].GetText(), "alice");
    EXPECT_EQ(join_push.rows[0][1].GetInt4(), 10);
    EXPECT_EQ(join_push.rows[1][0].GetText(), "dave");
    EXPECT_EQ(join_push.rows[1][1].GetInt4(), 13);

    // Join filter referencing BOTH outer tables (`c.tier` and `o.id`),
    // exercising `join_order.cpp` `RewriteExprColRefs` on `BoundSubqueryExpr`
    // and join residual `exec_ctx_` propagation.
    QueryResult join_both =
        MustExecOne(s.get(),
                    "SELECT c.name, o.id FROM customers c "
                    "JOIN orders o ON c.id = o.cust_id "
                    "WHERE EXISTS (SELECT 1 FROM items i "
                    "              WHERE i.order_id = o.id AND i.tag = c.tier) "
                    "ORDER BY o.id");
    ASSERT_EQ(join_both.rows.size(), 3u);
    EXPECT_EQ(join_both.rows[0][0].GetText(), "alice");
    EXPECT_EQ(join_both.rows[0][1].GetInt4(), 10);
    EXPECT_EQ(join_both.rows[1][0].GetText(), "bob");
    EXPECT_EQ(join_both.rows[1][1].GetInt4(), 12);
    EXPECT_EQ(join_both.rows[2][0].GetText(), "dave");
    EXPECT_EQ(join_both.rows[2][1].GetInt4(), 13);

    // Derived table outer correlation with `s.cid` pruned from SELECT list,
    // plus `ORDER BY` correlated scalar subquery.
    QueryResult derived_pruned = MustExecOne(
        s.get(),
        "SELECT s.cname FROM (SELECT id AS cid, name AS cname FROM customers) "
        "s "
        "WHERE EXISTS (SELECT 1 FROM orders o WHERE o.cust_id = s.cid) "
        "ORDER BY (SELECT COUNT(*) FROM orders o WHERE o.cust_id = s.cid) "
        "DESC, "
        "         s.cid ASC");
    ASSERT_EQ(derived_pruned.rows.size(), 3u);
    EXPECT_EQ(derived_pruned.rows[0][0].GetText(), "alice");  // 2 orders
    EXPECT_EQ(derived_pruned.rows[1][0].GetText(), "bob");    // 1 order, id=2
    EXPECT_EQ(derived_pruned.rows[2][0].GetText(), "dave");   // 1 order, id=4
  }

  // 3. CTE + EXPLAIN formatting (`EXISTS(`, `IN(`, `SCALAR(`, `outer#`).
  {
    QueryResult with_sub =
        MustExecOne(s.get(),
                    "WITH paid AS (SELECT cust_id, amount FROM orders WHERE "
                    "status = 'paid') "
                    "SELECT c.name FROM customers c "
                    "WHERE c.id IN (SELECT cust_id FROM paid) ORDER BY c.id");
    ASSERT_EQ(with_sub.rows.size(), 2u);
    EXPECT_EQ(with_sub.rows[0][0].GetText(), "alice");
    EXPECT_EQ(with_sub.rows[1][0].GetText(), "dave");

    QueryResult exp = MustExecOne(
        s.get(),
        "EXPLAIN SELECT c.name, "
        "  (SELECT COUNT(*) FROM orders o WHERE o.cust_id = c.id OFFSET 0) AS "
        "cnt "
        "FROM customers c "
        "WHERE EXISTS (SELECT 1 FROM orders o WHERE o.cust_id = c.id OFFSET 0) "
        "   OR 1 IN (SELECT cust_id FROM orders)");
    std::string plan_text;
    for (const auto& row : exp.rows) {
      plan_text += row[0].GetText() + "\n";
    }
    EXPECT_NE(plan_text.find("EXISTS("), std::string::npos) << plan_text;
    EXPECT_NE(plan_text.find("IN("), std::string::npos) << plan_text;
    EXPECT_NE(plan_text.find("SCALAR("), std::string::npos) << plan_text;
    EXPECT_NE(plan_text.find("outer#id"), std::string::npos) << plan_text;
  }

  // 4. Positional parameters (`$1`, `$2`) inside correlated & uncorrelated subqueries.
  {
    ASSERT_TRUE(
        s->Parse("sub_q",
                 "SELECT c.name FROM customers c "
                 "WHERE EXISTS (SELECT 1 FROM orders o "
                 "              WHERE o.cust_id = c.id AND o.amount >= $1) "
                 "  AND c.tier = $2 ORDER BY c.id",
                 {})
            .ok());
    ASSERT_TRUE(
        s->BindText("sub_p", "sub_q", {std::string("100"), std::string("gold")})
            .ok());
    auto res = s->ExecutePortal("sub_p", 0);
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().rows.size(), 1u);
    EXPECT_EQ(res.value().rows[0][0].GetText(), "alice");
  }

  // 5. INSERT VALUES scalar subquery, UPDATE ... SET / WHERE IN, DELETE WHERE EXISTS.
  {
    QueryResult ins = MustExecOne(
        s.get(),
        "INSERT INTO customers VALUES "
        "((SELECT MAX(id) + 1 FROM customers), 'eve', 'bronze', 5)");
    EXPECT_EQ(ins.rows_affected, 1u);

    QueryResult upd =
        MustExecOne(s.get(),
                    "UPDATE customers SET bonus = "
                    "  COALESCE((SELECT SUM(o.amount) FROM orders o "
                    "            WHERE o.cust_id = customers.id), 0) "
                    "WHERE id IN (SELECT cust_id FROM orders)");
    EXPECT_EQ(upd.rows_affected, 3u);

    QueryResult check_upd =
        MustExecOne(s.get(), "SELECT id, bonus FROM customers ORDER BY id");
    ASSERT_EQ(check_upd.rows.size(), 5u);
    EXPECT_EQ(check_upd.rows[0][1].GetInt4(), 230);  // alice: 150 + 80
    EXPECT_EQ(check_upd.rows[1][1].GetInt4(), 200);  // bob: 200
    EXPECT_EQ(check_upd.rows[2][1].GetInt4(), 10);   // carol: untouched
    EXPECT_EQ(check_upd.rows[3][1].GetInt4(), 40);   // dave: 40
    EXPECT_EQ(check_upd.rows[4][1].GetInt4(), 5);    // eve: untouched

    QueryResult del = MustExecOne(s.get(),
                                  "DELETE FROM customers "
                                  "WHERE NOT EXISTS (SELECT 1 FROM orders o "
                                  "WHERE o.cust_id = customers.id)");
    EXPECT_EQ(del.rows_affected, 2u);

    QueryResult remaining =
        MustExecOne(s.get(), "SELECT name FROM customers ORDER BY id");
    ASSERT_EQ(remaining.rows.size(), 3u);
    EXPECT_EQ(remaining.rows[0][0].GetText(), "alice");
    EXPECT_EQ(remaining.rows[1][0].GetText(), "bob");
    EXPECT_EQ(remaining.rows[2][0].GetText(), "dave");
  }
}
