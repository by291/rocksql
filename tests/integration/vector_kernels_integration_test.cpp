// =============================================================================
// tests/integration/vector_kernels_integration_test.cpp — Integration
// =============================================================================
//
// End-to-end embedded SQL integration tests for SIMD vector kernels:
//   1. Multi-batch (> 2500 rows) chained conjunctive `WHERE` `AND` filters
//      combining integer/float/numeric/date/timestamp/text comparisons,
//      `IS NOT NULL`, `IS [NOT] DISTINCT FROM`, `LIKE`/`ILIKE`, RE2 `~`, and
//      short-circuited `100 / x > 1` guards.
//   2. Heavy vectorized unboxed `CAST` pipelines across `INT4`/`INT8`/`FLOAT8`/
//      `NUMERIC(18, 4)`/`DATE`/`TIMESTAMP`/`TIMESTAMPTZ`/`TEXT` (including
//      session timezone changes), `FLOAT8` `NaN`/`Infinity`/`-0.0` PG total
//      ordering, multi-scale `NUMERIC` arithmetic, and exact SQLSTATE errors
//      (`22003`, `22012`, `22P02`, `22007`, `2201B`).
//   3. Parallel (`DOP=4`) vs sequential (`DOP=0`) exact parity, streaming
//      portals (`Parse`/`Bind`/`ExecutePortal` + early `ClosePortal`), and zero
//      `RootMemoryPool` leaks.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

class ScopedDbDir {
 public:
  explicit ScopedDbDir(std::string_view name) {
    path_ = std::filesystem::temp_directory_path() / std::string(name);
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  ~ScopedDbDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  [[nodiscard]] std::string str() const { return path_.string(); }

 private:
  std::filesystem::path path_;
};

std::unique_ptr<Database> OpenDb(const std::string& dir,
                                 uint32_t max_parallel_workers = 4) {
  DbConfig cfg;
  cfg.data_dir = dir;
  cfg.max_parallel_workers_per_gather = max_parallel_workers;
  auto res = Database::Open(cfg);
  EXPECT_TRUE(res.ok()) << res.status().message();
  return res.ok() ? std::move(res).value() : nullptr;
}

void ExecOk(Session& sess, std::string_view sql) {
  auto res = sess.Execute(sql);
  ASSERT_TRUE(res.ok()) << "SQL failed: " << sql << "\n"
                        << res.status().message();
}

QueryResult ExecQuery(Session& sess, std::string_view sql) {
  auto res = sess.Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n"
                        << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

void ExecExpectError(Session& sess, std::string_view sql,
                     SqlState expected_state) {
  auto res = sess.Execute(sql);
  ASSERT_FALSE(res.ok()) << "Expected SQL error for: " << sql;
  EXPECT_EQ(res.status().sql_state(), expected_state)
      << "SQL: " << sql << " msg: " << res.status().message();
}

std::vector<std::string> RowsToText(const std::vector<std::vector<Value>>& rows,
                                    bool sort_rows = false) {
  std::vector<std::string> out;
  out.reserve(rows.size());
  for (const auto& r : rows) {
    std::string line;
    for (size_t i = 0; i < r.size(); ++i) {
      if (i > 0) {
        line += "|";
      }
      line += r[i].IsNull() ? "NULL" : r[i].ToPgText();
    }
    out.push_back(std::move(line));
  }
  if (sort_rows) {
    std::sort(out.begin(), out.end());
  }
  return out;
}

TEST(VectorKernelsIntegrationTest,
     FusedAndShortCircuitCastPipelinesFloat8SpecialsAndErrorStates) {
  ScopedDbDir dir("rocksql_p52b_core");
  auto db = OpenDb(dir.str(), /*max_parallel_workers=*/0);
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  // Populate > 2500 rows (3 full standard vector batches) with NULLs, zeros,
  // negative numbers, FLOAT8 NaN/±Infinity/-0.0, NUMERIC, DATE, and TEXT.
  ExecOk(sess,
         "CREATE TABLE metrics ("
         "  id INT PRIMARY KEY,"
         "  grp INT NOT NULL,"
         "  denom INT,"
         "  score DOUBLE PRECISION,"
         "  amt NUMERIC(12, 2),"
         "  ev_date DATE,"
         "  tag TEXT"
         ")");

  ExecOk(sess,
         "INSERT INTO metrics "
         "SELECT g, g % 16, "
         "  CASE WHEN g % 13 = 0 THEN NULL "
         "       WHEN g % 5 = 0 THEN 0 "
         "       ELSE (g % 20) + 1 END, "
         "  CASE WHEN g % 101 = 0 THEN 'NaN'::DOUBLE PRECISION "
         "       WHEN g % 103 = 0 THEN 'Infinity'::DOUBLE PRECISION "
         "       WHEN g % 107 = 0 THEN '-Infinity'::DOUBLE PRECISION "
         "       WHEN g % 19 = 0 THEN NULL "
         "       WHEN g % 7 = 0 THEN (-0.0)::DOUBLE PRECISION "
         "       ELSE (g::DOUBLE PRECISION) * 0.5 END, "
         "  CASE WHEN g % 23 = 0 THEN NULL "
         "       ELSE ((g % 500) - 250)::NUMERIC(12, 2) / 10.00::NUMERIC(12, "
         "2) END, "
         "  DATE '2026-01-01' + (g % 365), "
         "  CASE WHEN g % 17 = 0 THEN NULL "
         "       WHEN g % 2 = 0 THEN 'Prod_' || g::TEXT || '_ok' "
         "       ELSE 'Test_' || g::TEXT || '_warn' END "
         "FROM generate_series(1, 2600) AS g");

  ExecOk(sess, "ANALYZE metrics");

  // ---------------------------------------------------------------------------
  // 1. Chained conjunctive AND filters with short-circuit division guard,
  //    IS NOT NULL, IS DISTINCT FROM, LIKE/ILIKE, RE2 `~`, and DATE/NUMERIC
  // ---------------------------------------------------------------------------
  {
    auto r = ExecQuery(
        sess,
        "SELECT COUNT(*), SUM((100 / denom) + grp), MIN(ev_date), MAX(ev_date) "
        "FROM metrics "
        "WHERE id > 100 "
        "  AND denom IS NOT NULL "
        "  AND denom <> 0 "
        "  AND (100 / denom) >= 10 "
        "  AND amt IS DISTINCT FROM 0.00::NUMERIC(12, 2) "
        "  AND ev_date >= DATE '2026-03-01' "
        "  AND tag ILIKE 'prod_%' "
        "  AND tag ~ '^Prod_[0-9]+_ok$'");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_GT(r.rows[0][0].GetInt8(), 200);
    EXPECT_FALSE(r.rows[0][1].IsNull());
  }

  // ---------------------------------------------------------------------------
  // 2. FLOAT8 PostgreSQL total ordering (`NaN = NaN`, `NaN > Infinity`,
  //    `-0.0 = 0.0`) through fused SelectNode
  // ---------------------------------------------------------------------------
  {
    auto r_nan = ExecQuery(
        sess,
        "SELECT COUNT(*) FROM metrics WHERE score = 'NaN'::DOUBLE PRECISION");
    ASSERT_EQ(r_nan.rows.size(), 1u);
    EXPECT_EQ(r_nan.rows[0][0].GetInt8(), 2600 / 101);  // 25 rows

    auto r_gt_inf = ExecQuery(sess,
                              "SELECT COUNT(*) FROM metrics WHERE score > "
                              "'Infinity'::DOUBLE PRECISION");
    ASSERT_EQ(r_gt_inf.rows.size(), 1u);
    EXPECT_EQ(r_gt_inf.rows[0][0].GetInt8(), 2600 / 101);

    auto r_zero = ExecQuery(
        sess,
        "SELECT COUNT(*) FROM metrics WHERE score = 0.0::DOUBLE PRECISION");
    ASSERT_EQ(r_zero.rows.size(), 1u);
    EXPECT_GT(r_zero.rows[0][0].GetInt8(), 300);
  }

  // ---------------------------------------------------------------------------
  // 3. Heavy vectorized unboxed CAST pipelines + timezone hoisting (`+08:00`)
  // ---------------------------------------------------------------------------
  {
    ExecOk(sess, "SET TIME ZONE '+08:00'");
    auto r = ExecQuery(sess,
                       "SELECT id, "
                       "       id::BIGINT::TEXT, "
                       "       (id::TEXT)::INT, "
                       "       amt::NUMERIC(18, 4), "
                       "       (ev_date::TIMESTAMP)::TIMESTAMPTZ::TEXT, "
                       "       (ev_date::TIMESTAMPTZ)::DATE = ev_date "
                       "FROM metrics "
                       "WHERE amt IS NOT NULL AND id <= 5 "
                       "ORDER BY id");
    ASSERT_EQ(r.rows.size(), 5u);
    EXPECT_EQ(r.rows[0][1].GetText(), "1");
    EXPECT_EQ(r.rows[0][2].GetInt4(), 1);
    EXPECT_TRUE(r.rows[0][4].GetText().find("+08") != std::string::npos);
    EXPECT_TRUE(r.rows[0][5].GetBool());
    ExecOk(sess, "SET TIME ZONE 'UTC'");
  }

  // ---------------------------------------------------------------------------
  // 4. Exact SQLSTATE error checks (`22003`, `22012`, `22P02`, `22007`, `2201B`)
  // ---------------------------------------------------------------------------
  ExecExpectError(sess, "SELECT 2147483647 + 1",
                  SqlState::NUMERIC_OUT_OF_RANGE);
  ExecExpectError(sess, "SELECT (-2147483648)::INT / -1",
                  SqlState::NUMERIC_OUT_OF_RANGE);
  ExecExpectError(sess, "SELECT 10 / 0", SqlState::DIVISION_BY_ZERO);
  ExecExpectError(sess, "SELECT 'abc'::INT",
                  SqlState::INVALID_TEXT_REPRESENTATION);
  ExecExpectError(sess, "SELECT '2026-02-30'::DATE",
                  SqlState::INVALID_DATETIME_FORMAT);
  ExecExpectError(sess, "SELECT 'hello' ~ '['",
                  SqlState::INVALID_REGULAR_EXPRESSION);

  // Confirm `INT_MIN % -1 == 0` and NULL-before-error remain clean!
  {
    auto r = ExecQuery(sess,
                       "SELECT (-2147483648)::INT % -1, NULL::INT / 0, "
                       "NULL::TEXT ~ '['");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].GetInt4(), 0);
    EXPECT_TRUE(r.rows[0][1].IsNull());
    EXPECT_TRUE(r.rows[0][2].IsNull());
  }

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

TEST(VectorKernelsIntegrationTest,
     ParallelVsSequentialParityStreamingPortalAndZeroLeaks) {
  ScopedDbDir dir("rocksql_p52b_par");
  auto db = OpenDb(dir.str(), /*max_parallel_workers=*/4);
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE orders_p52b ("
         "  id INT PRIMARY KEY,"
         "  grp INT NOT NULL,"
         "  qty INT,"
         "  price NUMERIC(10, 2),"
         "  note TEXT"
         ")");
  ExecOk(sess,
         "INSERT INTO orders_p52b "
         "SELECT g, g % 20, "
         "  CASE WHEN g % 11 = 0 THEN NULL WHEN g % 7 = 0 THEN 0 ELSE (g % 15) "
         "+ 1 END, "
         "  ((g % 100) + 1)::NUMERIC(10, 2) * 1.25::NUMERIC(10, 2), "
         "  CASE WHEN g % 2 = 0 THEN 'Order_' || g::TEXT ELSE 'Refund_' || "
         "g::TEXT END "
         "FROM generate_series(1, 2800) AS g");
  ExecOk(sess, "ANALYZE orders_p52b");

  const std::string agg_sql =
      "SELECT grp, "
      "       COUNT(*), "
      "       SUM(qty::BIGINT * 10 + (100 / qty)::BIGINT), "
      "       SUM(price), "
      "       MIN(note || '_x') "
      "FROM orders_p52b "
      "WHERE qty IS NOT NULL "
      "  AND qty <> 0 "
      "  AND (100 / qty) > 5 "
      "  AND price >= 25.00::NUMERIC(10, 2) "
      "  AND note LIKE 'Order_%' "
      "  AND note ~ '^Order_[0-9]+$' "
      "GROUP BY grp ORDER BY grp";

  ExecOk(sess, "SET max_parallel_workers_per_gather = 0");
  auto seq_res = ExecQuery(sess, agg_sql);

  ExecOk(sess, "SET max_parallel_workers_per_gather = 4");
  auto par_res = ExecQuery(sess, agg_sql);

  EXPECT_GT(seq_res.rows.size(), 0u);
  EXPECT_EQ(RowsToText(par_res.rows), RowsToText(seq_res.rows));

  // Streaming portal pagination + early `ClosePortal` (zero leaks!).
  const std::string portal_sql =
      "SELECT id, qty, (price::TEXT)::NUMERIC(12, 4), note || '_ok' "
      "FROM orders_p52b "
      "WHERE qty IS NOT NULL AND qty > 0 AND (100 / qty) >= 10 "
      "  AND note ILIKE 'order_%' "
      "ORDER BY id";

  ASSERT_TRUE(sess.Parse("p52b_stmt", portal_sql, {}).ok());
  ASSERT_TRUE(sess.BindText("p52b_portal", "p52b_stmt", {}).ok());

  auto page1 = sess.ExecutePortal("p52b_portal", /*max_rows=*/25);
  ASSERT_TRUE(page1.ok()) << page1.status().message();
  EXPECT_EQ(page1.value().rows.size(), 25u);
  EXPECT_TRUE(page1.value().suspended);

  auto page2 = sess.ExecutePortal("p52b_portal", /*max_rows=*/25);
  ASSERT_TRUE(page2.ok()) << page2.status().message();
  EXPECT_EQ(page2.value().rows.size(), 25u);
  EXPECT_TRUE(page2.value().suspended);

  // Early close before draining remaining rows.
  ASSERT_TRUE(sess.ClosePortal("p52b_portal").ok());

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

}  // namespace
}  // namespace rocksql
