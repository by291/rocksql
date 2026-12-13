// =============================================================================
// tests/unit/inlj_test.cpp — Index Nested Loop Join (INLJ) Tests
// =============================================================================
//
// Verifies (CBO-costed streaming `IndexNestedLoopJoin`):
//   - CBO crossover: selective outer -> INLJ; broad/unfiltered outer -> HashJoin
//   - All supported join types: `INNER`, `LEFT`, `RIGHT` (flipped to `LEFT`
//     with `outer_first=false`), `SEMI` (`EXISTS`), `ANTI` (`NOT EXISTS`)
//   - Multi-way 3-table OLTP join chains (Pass 4 DP INLJ-aware join ordering)
//   - Composite & covering inner secondary indexes (including 0-col covering
//     `SEMI`/`ANTI` probes with zero base-table `Get`s)
//   - Inner local residual filters, join residual filters (including 0-binding
//     conjuncts), and NULL outer join keys
//   - Streaming early `LIMIT` termination (verifying `PhysicalOperator::Close()`
//     releases `TxnIterator` strictly before `CommitStatement()`)
//   - `SELECT ... FOR UPDATE` and `UPDATE ... FROM` through INLJ
//   - `EXPLAIN ANALYZE` live `loops=N` and `(never executed)` telemetry
//   - MVCC `created_commit_ts` index snapshot gating under `REPEATABLE READ`
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

class P23InljDb {
 public:
  explicit P23InljDb(std::string_view tag) {
    const auto ts = std::chrono::steady_clock::now().time_since_epoch().count();
    dir_ = std::filesystem::temp_directory_path() /
           ("rocksql_p23_inlj_" + std::string(tag) + "_" + std::to_string(ts));
    std::filesystem::remove_all(dir_);

    DbConfig cfg;
    cfg.data_dir = dir_.string();
    auto open_res = Database::Open(cfg);
    EXPECT_TRUE(open_res.ok()) << open_res.status().message();
    db_ = std::move(open_res).value();
    sess_ = db_->CreateSession();
  }

  ~P23InljDb() {
    sess_.reset();
    db_.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  QueryResult MustExec(std::string_view sql, Session* s = nullptr) {
    Session* target = (s != nullptr) ? s : sess_.get();
    auto res = target->Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n"
                          << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return {};
    }
    return std::move(res.value().back());
  }

  std::string MustExplain(std::string_view sql, bool analyze = false,
                          Session* s = nullptr) {
    const std::string prefix = analyze ? "EXPLAIN ANALYZE " : "EXPLAIN ";
    QueryResult res = MustExec(prefix + std::string(sql), s);
    std::string out;
    for (const auto& row : res.rows) {
      if (!row.empty()) {
        out += row[0].GetText();
        out.push_back('\n');
      }
    }
    return out;
  }

  std::filesystem::path dir_;
  std::unique_ptr<Database> db_;
  std::unique_ptr<Session> sess_;
};

TEST(InljTest, CboCrossoverInnerLeftRightSemiAntiAndTelemetry) {
  P23InljDb env("cbo_join_types");
  env.MustExec(
      "CREATE TABLE users (id INT PRIMARY KEY, name TEXT, ref_id INT)");
  env.MustExec(
      "CREATE TABLE orders ("
      "id INT PRIMARY KEY, user_id INT, status TEXT, amount INT)");
  env.MustExec("CREATE INDEX idx_orders_user ON orders (user_id)");
  env.MustExec(
      "CREATE INDEX idx_orders_user_status ON orders (user_id, status)");

  // Populate 100 users and 400 orders (user 1..80 have 5 orders each;
  // users 81..100 have 0 orders; user 99 has NULL ref_id).
  {
    std::string ins_u = "INSERT INTO users VALUES ";
    for (int u = 1; u <= 100; ++u) {
      if (u > 1)
        ins_u += ", ";
      const std::string ref = (u == 99) ? "NULL" : std::to_string(u);
      ins_u += "(" + std::to_string(u) + ", 'u" + std::to_string(u) + "', " +
               ref + ")";
    }
    env.MustExec(ins_u);

    std::string ins_o = "INSERT INTO orders VALUES ";
    int oid = 1;
    for (int u = 1; u <= 80; ++u) {
      for (int k = 1; k <= 5; ++k) {
        if (oid > 1)
          ins_o += ", ";
        const char* st = (k % 2 == 0) ? "open" : "closed";
        ins_o += "(" + std::to_string(oid) + ", " + std::to_string(u) + ", '" +
                 st + "', " + std::to_string(k * 10) + ")";
        ++oid;
      }
    }
    env.MustExec(ins_o);
    env.MustExec("ANALYZE users");
    env.MustExec("ANALYZE orders");
  }

  // 1. Selective INNER JOIN on a non-join outer column (`u.name = 'u5'`) ->
  //    cannot push a constant onto `o.user_id`, so CBO picks
  //    IndexNestedLoopJoin with live loops=1!
  {
    const std::string sql =
        "SELECT u.name, o.id, o.amount "
        "FROM users u JOIN orders o ON o.user_id = u.id "
        "WHERE u.name = 'u5' AND o.status = 'open' ORDER BY o.id";
    const std::string plan = env.MustExplain(sql, /*analyze=*/true);
    EXPECT_NE(plan.find("IndexNestedLoopJoin [INNER]"), std::string::npos)
        << plan;
    EXPECT_NE(plan.find("idx_orders_user_status"), std::string::npos) << plan;
    EXPECT_NE(plan.find("loops=1"), std::string::npos) << plan;

    QueryResult res = env.MustExec(sql);
    ASSERT_EQ(res.rows.size(), 2u);
    EXPECT_EQ(res.rows[0][0].GetText(), "u5");
    EXPECT_EQ(res.rows[0][2].GetInt4(), 20);
    EXPECT_EQ(res.rows[1][2].GetInt4(), 40);
  }

  // 2. Unfiltered broad INNER JOIN (100 outer x 400 inner) -> CBO prefers
  //    HashJoin over INLJ!
  {
    const std::string sql =
        "SELECT u.name, o.amount FROM users u JOIN orders o ON o.user_id = "
        "u.id";
    const std::string plan = env.MustExplain(sql);
    EXPECT_NE(plan.find("HashJoin"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("IndexNestedLoopJoin"), std::string::npos) << plan;
  }

  // 3. LEFT JOIN with unmatched outer row AND NULL outer lookup key ->
  //    preserves both outer rows with NULL-padded inner columns.
  {
    const std::string sql =
        "SELECT u.id, o.id "
        "FROM users u LEFT JOIN orders o ON o.user_id = u.ref_id "
        "WHERE u.id IN (1, 85, 99) ORDER BY u.id, o.id";
    const std::string plan = env.MustExplain(sql, /*analyze=*/true);
    EXPECT_NE(plan.find("IndexNestedLoopJoin [LEFT]"), std::string::npos)
        << plan;
    EXPECT_NE(plan.find("loops=3"), std::string::npos) << plan;

    QueryResult res = env.MustExec(sql);
    // user 1 -> 5 matched orders; user 85 -> 1 NULL row; user 99 (NULL ref_id)
    // -> 1 NULL row. Total = 7 rows.
    ASSERT_EQ(res.rows.size(), 7u);
    EXPECT_EQ(res.rows[5][0].GetInt4(), 85);
    EXPECT_TRUE(res.rows[5][1].IsNull());
    EXPECT_EQ(res.rows[6][0].GetInt4(), 99);
    EXPECT_TRUE(res.rows[6][1].IsNull());
  }

  // 4. RIGHT JOIN flipped to LEFT INLJ (`outer_first=false`) -> preserves
  //    exact `left || right` output column order (`orders` cols then `users`).
  {
    const std::string sql =
        "SELECT o.id, u.id "
        "FROM orders o RIGHT JOIN users u ON o.user_id = u.id "
        "WHERE u.id IN (2, 90) ORDER BY u.id, o.id";
    const std::string plan = env.MustExplain(sql);
    EXPECT_NE(plan.find("IndexNestedLoopJoin [LEFT]"), std::string::npos)
        << plan;
    EXPECT_NE(plan.find("outer_first=false"), std::string::npos) << plan;

    QueryResult res = env.MustExec(sql);
    ASSERT_EQ(res.rows.size(), 6u);  // 5 for user 2 + 1 NULL-padded for user 90
    EXPECT_EQ(res.rows[0][1].GetInt4(), 2);
    EXPECT_FALSE(res.rows[0][0].IsNull());
    EXPECT_TRUE(res.rows[5][0].IsNull());
    EXPECT_EQ(res.rows[5][1].GetInt4(), 90);
  }

  // 5. SEMI (`EXISTS`) and ANTI (`NOT EXISTS`) -> 0-column covering inner
  //    IndexScan (`covering=true`) with short-circuit execution!
  {
    const std::string semi_sql =
        "SELECT u.id FROM users u "
        "WHERE u.id IN (1, 85, 99) AND "
        "EXISTS (SELECT 1 FROM orders o WHERE o.user_id = u.ref_id) "
        "ORDER BY u.id";
    const std::string semi_plan = env.MustExplain(semi_sql, /*analyze=*/true);
    EXPECT_NE(semi_plan.find("IndexNestedLoopJoin [SEMI]"), std::string::npos)
        << semi_plan;
    EXPECT_NE(semi_plan.find("covering=true"), std::string::npos) << semi_plan;
    EXPECT_NE(semi_plan.find("loops=3"), std::string::npos) << semi_plan;

    QueryResult semi_res = env.MustExec(semi_sql);
    ASSERT_EQ(semi_res.rows.size(), 1u);
    EXPECT_EQ(semi_res.rows[0][0].GetInt4(), 1);

    const std::string anti_sql =
        "SELECT u.id FROM users u "
        "WHERE u.id IN (1, 85, 99) AND "
        "NOT EXISTS (SELECT 1 FROM orders o WHERE o.user_id = u.ref_id) "
        "ORDER BY u.id";
    const std::string anti_plan = env.MustExplain(anti_sql, /*analyze=*/true);
    EXPECT_NE(anti_plan.find("IndexNestedLoopJoin [ANTI]"), std::string::npos)
        << anti_plan;
    EXPECT_NE(anti_plan.find("covering=true"), std::string::npos) << anti_plan;

    QueryResult anti_res = env.MustExec(anti_sql);
    ASSERT_EQ(anti_res.rows.size(), 2u);
    EXPECT_EQ(anti_res.rows[0][0].GetInt4(), 85);
    EXPECT_EQ(anti_res.rows[1][0].GetInt4(), 99);
  }

  // 6. Empty outer -> `EXPLAIN ANALYZE` prints `(never executed)` on inner scan.
  {
    const std::string sql =
        "SELECT u.name, o.id "
        "FROM users u JOIN orders o ON o.user_id = u.id "
        "WHERE u.id = 9999";
    const std::string plan = env.MustExplain(sql, /*analyze=*/true);
    EXPECT_NE(plan.find("IndexNestedLoopJoin [INNER]"), std::string::npos)
        << plan;
    EXPECT_NE(plan.find("(never executed)"), std::string::npos) << plan;
  }
}

TEST(InljTest, MultiWayChainLimitEarlyCloseForUpdateAndUpdateFrom) {
  P23InljDb env("chain_limit_dml");
  env.MustExec("CREATE TABLE users (id INT PRIMARY KEY, name TEXT)");
  env.MustExec(
      "CREATE TABLE orders (id INT PRIMARY KEY, user_id INT, note TEXT)");
  env.MustExec(
      "CREATE TABLE order_items ("
      "id INT PRIMARY KEY, order_id INT, sku TEXT, qty INT)");
  env.MustExec("CREATE INDEX idx_o_user ON orders (user_id)");
  env.MustExec("CREATE INDEX idx_oi_order ON order_items (order_id)");

  {
    std::string iu = "INSERT INTO users VALUES ";
    for (int u = 1; u <= 50; ++u) {
      if (u > 1)
        iu += ", ";
      iu += "(" + std::to_string(u) + ", 'u" + std::to_string(u) + "')";
    }
    env.MustExec(iu);

    std::string io = "INSERT INTO orders VALUES ";
    std::string ii = "INSERT INTO order_items VALUES ";
    int oid = 1;
    int iid = 1;
    for (int u = 1; u <= 50; ++u) {
      for (int k = 1; k <= 4; ++k) {
        if (oid > 1)
          io += ", ";
        io += "(" + std::to_string(oid) + ", " + std::to_string(u) + ", 'n')";
        for (int j = 1; j <= 3; ++j) {
          if (iid > 1)
            ii += ", ";
          ii += "(" + std::to_string(iid) + ", " + std::to_string(oid) +
                ", 'sku" + std::to_string(j) + "', " + std::to_string(j) + ")";
          ++iid;
        }
        ++oid;
      }
    }
    env.MustExec(io);
    env.MustExec(ii);
    env.MustExec("ANALYZE users");
    env.MustExec("ANALYZE orders");
    env.MustExec("ANALYZE order_items");
  }

  // 1. 3-table OLTP join chain -> stacked IndexNestedLoopJoins chosen by
  //    unified 5-way physical join search!
  //    - `WHERE u.name = 'u7'` prevents EC constant-pinning on `orders.user_id`,
  //      so `users -> INLJ(orders) -> INLJ(order_items)` stacks TWO INLJs.
  //    - `WHERE u.id = 7` allows EC to pin `orders.user_id = 7` and returns
  //      exact 12 rows (with `INLJ` on `order_items`).
  {
    const std::string sql_stacked =
        "SELECT u.name, o.id, i.sku "
        "FROM order_items i "
        "JOIN orders o ON i.order_id = o.id "
        "JOIN users u ON o.user_id = u.id "
        "WHERE u.name = 'u7' ORDER BY o.id, i.sku";
    const std::string plan = env.MustExplain(sql_stacked, /*analyze=*/true);
    const size_t first_inlj = plan.find("IndexNestedLoopJoin");
    ASSERT_NE(first_inlj, std::string::npos) << plan;
    EXPECT_NE(plan.find("IndexNestedLoopJoin", first_inlj + 1),
              std::string::npos)
        << plan;

    QueryResult res_stacked = env.MustExec(sql_stacked);
    EXPECT_EQ(res_stacked.rows.size(), 12u);  // 4 orders x 3 items

    const std::string sql_pk =
        "SELECT u.name, o.id, i.sku "
        "FROM order_items i "
        "JOIN orders o ON i.order_id = o.id "
        "JOIN users u ON o.user_id = u.id "
        "WHERE u.id = 7 ORDER BY o.id, i.sku";
    const std::string plan_pk = env.MustExplain(sql_pk, /*analyze=*/true);
    EXPECT_NE(plan_pk.find("IndexNestedLoopJoin"), std::string::npos)
        << plan_pk;
    QueryResult res_pk = env.MustExec(sql_pk);
    EXPECT_EQ(res_pk.rows.size(), 12u);
  }

  // 2. Streaming `LIMIT 2` inside an explicit transaction -> stops early and
  //    MUST release `IndexNestedLoopProbeOp`'s active `TxnIterator` via
  //    `PhysicalOperator::Close()` BEFORE `CommitStatement()`!
  {
    env.MustExec("BEGIN");
    const std::string sql =
        "SELECT u.id, i.id "
        "FROM users u "
        "JOIN orders o ON o.user_id = u.id "
        "JOIN order_items i ON i.order_id = o.id "
        "WHERE u.id = 3 LIMIT 2";
    QueryResult res = env.MustExec(sql);
    EXPECT_EQ(res.rows.size(), 2u);
    env.MustExec("COMMIT");
  }

  // 3. `SELECT ... FOR UPDATE` through INLJ preserves PK lock columns cleanly.
  {
    env.MustExec("BEGIN");
    QueryResult res = env.MustExec(
        "SELECT u.name, o.note "
        "FROM users u JOIN orders o ON o.user_id = u.id "
        "WHERE u.id = 4 ORDER BY o.id FOR UPDATE");
    EXPECT_EQ(res.rows.size(), 4u);
    env.MustExec("COMMIT");
  }

  // 4. `UPDATE ... FROM` through INLJ preserves all target columns cleanly.
  {
    QueryResult upd = env.MustExec(
        "UPDATE orders SET note = u.name "
        "FROM users u WHERE orders.user_id = u.id AND u.id = 6");
    EXPECT_EQ(upd.rows_affected, 4u);

    QueryResult chk = env.MustExec("SELECT note FROM orders WHERE user_id = 6");
    ASSERT_EQ(chk.rows.size(), 4u);
    for (const auto& r : chk.rows) {
      EXPECT_EQ(r[0].GetText(), "u6");
    }
  }
}

TEST(InljTest, RepeatableReadSnapshotGatesPostSnapshotInljIndex) {
  P23InljDb env("rr_snapshot_gate");
  env.MustExec("CREATE TABLE u (id INT PRIMARY KEY, name TEXT)");
  env.MustExec("CREATE TABLE o (id INT PRIMARY KEY, uid INT, val INT)");

  std::string iu = "INSERT INTO u VALUES ";
  std::string io = "INSERT INTO o VALUES ";
  for (int i = 1; i <= 50; ++i) {
    if (i > 1) {
      iu += ", ";
      io += ", ";
    }
    iu += "(" + std::to_string(i) + ", 'u" + std::to_string(i) + "')";
    io += "(" + std::to_string(i) + ", " + std::to_string(i) + ", " +
          std::to_string(i * 10) + ")";
  }
  env.MustExec(iu);
  env.MustExec(io);
  env.MustExec("ANALYZE u");
  env.MustExec("ANALYZE o");

  // Session 1 starts a `REPEATABLE READ` snapshot BEFORE `idx_o_uid` exists.
  auto s1 = env.db_->CreateSession();
  env.MustExec("BEGIN ISOLATION LEVEL REPEATABLE READ", s1.get());
  env.MustExec("SELECT count(*) FROM u", s1.get());

  // Session 2 creates `idx_o_uid` and commits.
  auto s2 = env.db_->CreateSession();
  env.MustExec("CREATE INDEX idx_o_uid ON o (uid)", s2.get());

  const std::string sql =
      "SELECT u.name, o.val FROM u JOIN o ON o.uid = u.id WHERE u.name = 'u10'";

  // Session 1's older snapshot MUST NOT probe `idx_o_uid` (falls back to
  // HashJoin + SeqScan), while Session 2's fresh snapshot picks INLJ!
  const std::string plan_s1 = env.MustExplain(sql, false, s1.get());
  EXPECT_EQ(plan_s1.find("idx_o_uid"), std::string::npos) << plan_s1;
  QueryResult r1 = env.MustExec(sql, s1.get());
  ASSERT_EQ(r1.rows.size(), 1u);
  EXPECT_EQ(r1.rows[0][1].GetInt4(), 100);
  env.MustExec("COMMIT", s1.get());

  const std::string plan_s2 = env.MustExplain(sql, false, s2.get());
  EXPECT_NE(plan_s2.find("IndexNestedLoopJoin [INNER]"), std::string::npos)
      << plan_s2;
  EXPECT_NE(plan_s2.find("idx_o_uid"), std::string::npos) << plan_s2;
  QueryResult r2 = env.MustExec(sql, s2.get());
  ASSERT_EQ(r2.rows.size(), 1u);
  EXPECT_EQ(r2.rows[0][1].GetInt4(), 100);
}

TEST(
    InljTest,
    CompositePkPrefixJoinSwitchesToHashJoinAtMediumOuterAndKeepsInljAtSmallOuter) {
  P23InljDb env("composite_pk_prefix_crossover");
  env.MustExec("CREATE TABLE orders (o_orderkey INT PRIMARY KEY, o_tag INT)");
  env.MustExec(
      "CREATE TABLE lineitem ("
      "l_orderkey INT, l_linenumber INT, l_qty INT, l_pad TEXT, "
      "PRIMARY KEY (l_orderkey, l_linenumber))");

  env.MustExec(
      "INSERT INTO orders "
      "SELECT g, g FROM generate_series(1, 6000) AS g");
  env.MustExec(
      "INSERT INTO lineitem "
      "SELECT ((g - 1) / 4) + 1, ((g - 1) % 4) + 1, ((g - 1) % 10) + 1, "
      "repeat('x', 144) "
      "FROM generate_series(1, 24000) AS g");
  env.MustExec("ANALYZE orders");
  env.MustExec("ANALYZE lineitem");

  // 1. Selective outer on non-join attribute (`WHERE o.o_tag <= 10`, preventing
  //    EC range pushdown onto `l.l_orderkey`): keeps IndexNestedLoopJoin.
  {
    const std::string sql =
        "SELECT o.o_orderkey, SUM(l.l_qty) "
        "FROM orders o JOIN lineitem l ON l.l_orderkey = o.o_orderkey "
        "WHERE o.o_tag <= 10 "
        "GROUP BY o.o_orderkey ORDER BY o.o_orderkey";
    const std::string plan = env.MustExplain(sql);
    EXPECT_NE(plan.find("IndexNestedLoopJoin"), std::string::npos) << plan;

    QueryResult res = env.MustExec(sql);
    ASSERT_EQ(res.rows.size(), 10u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[0][1].GetInt8(), 10);
  }

  // 2. Medium non-EC outer (`WHERE o.o_tag <= 2000`, ~33% of orders, 8k
  //    lineitems): 3-regime range-probe cost switches from INLJ to HashJoin.
  {
    const std::string sql =
        "SELECT COUNT(*), SUM(l.l_qty) "
        "FROM orders o JOIN lineitem l ON l.l_orderkey = o.o_orderkey "
        "WHERE o.o_tag <= 2000";
    const std::string plan = env.MustExplain(sql);
    EXPECT_NE(plan.find("HashJoin"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("IndexNestedLoopJoin"), std::string::npos) << plan;

    QueryResult res = env.MustExec(sql);
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt8(), 8000);
    EXPECT_EQ(res.rows[0][1].GetInt8(), 44000);
  }

  // 3. Broad Q18-shaped outer (`WHERE o.o_orderkey <= 3000`, ~50% of orders,
  //    12k lineitems): switches to HashJoin (NOT IndexNestedLoopJoin) and
  //    produces exact results.
  {
    const std::string sql =
        "SELECT COUNT(*), SUM(l.l_qty) "
        "FROM orders o JOIN lineitem l ON l.l_orderkey = o.o_orderkey "
        "WHERE o.o_orderkey <= 3000";
    const std::string plan = env.MustExplain(sql);
    EXPECT_NE(plan.find("HashJoin"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("IndexNestedLoopJoin"), std::string::npos) << plan;

    QueryResult res = env.MustExec(sql);
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt8(), 12000);
    // 12,000 lineitems cycle l_qty in 1..10 (avg 5.5) -> 1200 * 55 = 66,000.
    EXPECT_EQ(res.rows[0][1].GetInt8(), 66000);
  }
}

}  // namespace
}  // namespace rocksql
