// =============================================================================
// tests/unit/range_asof_join_rf_test.cpp — RangeJoin, As-Of Join & RF Unit Tests
// =============================================================================
//
// Exercises all Executor v2 capabilities:
//   - Task 1: `PhysicalRangeJoin` (`SINGLE_INEQ`, `INTERVAL` Max-Hi Segment
//             Tree, equi+band, all 6 join types, PG `FLOAT8 NaN` total order,
//             `work_mem` block-spill, and parallel probe).
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "common/config.hpp"
#include "common/value.hpp"
#include "runtime/data_chunk.hpp"
#include "execution/runtime_filter.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

class TempDbDir {
 public:
  explicit TempDbDir(std::string_view prefix) {
    const auto tag = std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count());
    path_ = std::filesystem::temp_directory_path() /
            (std::string(prefix) + "_" + tag);
    std::filesystem::remove_all(path_);
  }

  ~TempDbDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  [[nodiscard]] const std::filesystem::path& path() const noexcept {
    return path_;
  }

 private:
  std::filesystem::path path_;
};

std::vector<std::vector<Value>> ExecRows(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << " -> "
                        << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return {};
  }
  return std::move(res.value().back().rows);
}

std::string ExplainText(Session* sess, std::string_view sql,
                        bool analyze = false, bool buffers = false) {
  std::string prefix = "EXPLAIN ";
  if (analyze && buffers) {
    prefix = "EXPLAIN (ANALYZE, BUFFERS) ";
  } else if (analyze) {
    prefix = "EXPLAIN ANALYZE ";
  }

  auto rows = ExecRows(sess, prefix + std::string(sql));
  std::string out;
  for (const auto& r : rows) {
    if (!r.empty() && !r[0].IsNull()) {
      out += r[0].GetText();
      out += '\n';
    }
  }
  return out;
}

void ExpectRowsEqual(std::string_view label,
                     const std::vector<std::vector<Value>>& expected,
                     const std::vector<std::vector<Value>>& actual) {
  ASSERT_EQ(actual.size(), expected.size()) << label;
  for (size_t i = 0; i < expected.size(); ++i) {
    ASSERT_EQ(actual[i].size(), expected[i].size()) << label << " row=" << i;
    for (size_t c = 0; c < expected[i].size(); ++c) {
      if (expected[i][c].IsNull()) {
        EXPECT_TRUE(actual[i][c].IsNull())
            << label << " row=" << i << " col=" << c;
      } else if (expected[i][c].Type().id == TypeId::FLOAT8 &&
                 std::isnan(expected[i][c].GetFloat8())) {
        EXPECT_FALSE(actual[i][c].IsNull()) << label << " row=" << i;
        EXPECT_TRUE(std::isnan(actual[i][c].GetFloat8()))
            << label << " row=" << i << " col=" << c;
      } else if (expected[i][c].Type().id == TypeId::FLOAT8) {
        EXPECT_DOUBLE_EQ(actual[i][c].GetFloat8(), expected[i][c].GetFloat8())
            << label << " row=" << i << " col=" << c;
      } else {
        EXPECT_EQ(actual[i][c], expected[i][c])
            << label << " row=" << i << " col=" << c;
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Task 1: PhysicalRangeJoin — SINGLE_INEQ, INTERVAL, Equi+Band, NaN, Spill, DOP
// -----------------------------------------------------------------------------

TEST(RangeAsOfJoinRfTest, RangeJoinSingleIneqIntervalEquiBandSpillAndParallelParity) {
  TempDbDir dir("rocksql_p55b_range_join");
  DbConfig cfg;
  cfg.data_dir = dir.path().string();
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();
  auto sess = db->CreateSession();

  // Seed events (points) and windows (intervals) including NULLs, spanning
  // intervals [0, 1000000], empty intervals (lo > hi and lo == hi), and wide
  // text pads to trigger `work_mem = '64KB'` block-spill.
  ASSERT_TRUE(sess->Execute(
                      "CREATE TABLE rj_events ("
                      "  id INT PRIMARY KEY, "
                      "  sym INT, "
                      "  ts INT, "
                      "  f DOUBLE PRECISION, "
                      "  tag INT, "
                      "  pad TEXT)")
                  .ok());
  ASSERT_TRUE(sess->Execute(
                      "CREATE TABLE rj_wins ("
                      "  wid INT PRIMARY KEY, "
                      "  sym INT, "
                      "  lo INT, "
                      "  hi INT, "
                      "  flo DOUBLE PRECISION, "
                      "  fhi DOUBLE PRECISION, "
                      "  tag INT, "
                      "  pad TEXT)")
                  .ok());

  ASSERT_TRUE(
      sess->Execute(
              "INSERT INTO rj_events "
              "SELECT g, "
              "  CASE WHEN g % 31 = 0 THEN NULL ELSE (g % 4) + 1 END, "
              "  CASE WHEN g % 29 = 0 THEN NULL ELSE (g * 3) % 500 END, "
              "  CASE "
              "    WHEN g % 23 = 0 THEN NULL "
              "    WHEN g % 37 = 0 THEN 'NaN'::DOUBLE PRECISION "
              "    ELSE ((g * 3) % 500)::DOUBLE PRECISION "
              "  END, "
              "  g % 7, "
              "  repeat('E', 180) || g::TEXT "
              "FROM generate_series(1, 320) AS g")
          .ok());

  ASSERT_TRUE(
      sess->Execute(
              "INSERT INTO rj_wins "
              "SELECT g, "
              "  CASE WHEN g % 27 = 0 THEN NULL ELSE (g % 4) + 1 END, "
              "  CASE "
              "    WHEN g = 1 THEN 0 "
              "    WHEN g = 2 THEN 100 "
              "    WHEN g = 3 THEN 200 "
              "    WHEN g % 25 = 0 THEN NULL "
              "    ELSE (g * 5) % 480 "
              "  END, "
              "  CASE "
              "    WHEN g = 1 THEN 1000000 "
              "    WHEN g = 2 THEN 50 "
              "    WHEN g = 3 THEN 200 "
              "    WHEN g % 26 = 0 THEN NULL "
              "    ELSE ((g * 5) % 480) + 15 "
              "  END, "
              "  CASE WHEN g % 25 = 0 THEN NULL ELSE ((g * 5) % 480)::DOUBLE PRECISION END, "
              "  CASE "
              "    WHEN g = 1 THEN 'NaN'::DOUBLE PRECISION "
              "    WHEN g % 26 = 0 THEN NULL "
              "    ELSE (((g * 5) % 480) + 15)::DOUBLE PRECISION "
              "  END, "
              "  g % 7, "
              "  repeat('W', 180) || g::TEXT "
              "FROM generate_series(1, 220) AS g")
          .ok());

  ASSERT_TRUE(sess->Execute("ANALYZE rj_events").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE rj_wins").ok());

  // Helper verifying `EXPLAIN` selects `RangeJoin` AND produces row-for-row
  // identical results vs a scalar reference (`OR 1 = 0` defeats range
  // extraction? No, constant-folding simplifies `OR 1 = 0`, so we compare
  // against an explicit non-range-eligible wrapper `COALESCE(ts, -999999)`?
  // Even cleaner: verify both `RangeJoin` plan selection AND parity across
  // `work_mem = '64MB'`, `work_mem = '64KB'` (spilled!), and `DOP = 4`, plus
  // compare against an explicit `OR (e.id = -1 AND w.wid = -1)` reference which
  // forces `NestedLoopJoin` because `OR` is not a range conjunct!).
  auto check_range_join = [&](std::string_view label, std::string_view sql,
                              std::string_view nlj_ref_sql) {
    ASSERT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = 0").ok());
    ASSERT_TRUE(sess->Execute("SET work_mem = '64MB'").ok());

    const std::string plan = ExplainText(sess.get(), sql);
    EXPECT_NE(plan.find("RangeJoin"), std::string::npos)
        << label << " expected RangeJoin in EXPLAIN:\n"
        << plan;

    const std::string ref_plan = ExplainText(sess.get(), nlj_ref_sql);
    EXPECT_NE(ref_plan.find("NestedLoopJoin"), std::string::npos)
        << label << " reference must use NestedLoopJoin:\n"
        << ref_plan;

    auto expected = ExecRows(sess.get(), nlj_ref_sql);
    auto actual_mem = ExecRows(sess.get(), sql);
    ExpectRowsEqual(std::string(label) + "_inmem", expected, actual_mem);
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

    // Spilled (`work_mem = '64KB'`, `DOP = 0`): exercises multi-block spill!
    ASSERT_TRUE(sess->Execute("SET work_mem = '64KB'").ok());
    auto actual_spill = ExecRows(sess.get(), sql);
    ExpectRowsEqual(std::string(label) + "_spilled", expected, actual_spill);
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

    // Parallel probe (`work_mem = '64MB'`, `DOP = 4`): exercises parallel probe!
    ASSERT_TRUE(sess->Execute("SET work_mem = '64MB'").ok());
    ASSERT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = 4").ok());
    auto actual_par = ExecRows(sess.get(), sql);
    ExpectRowsEqual(std::string(label) + "_parallel", expected, actual_par);
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
    EXPECT_EQ(db->memory_pool()->ActiveSpillableGroups(), 0u);
  };

  // 1. Pure INTERVAL (inclusive BETWEEN + non-equi residual filter + spanning
  //    [0, 1e6] + empty interval [100, 50] + degenerate [200, 200]).
  check_range_join(
      "interval_inner_residual",
      "SELECT e.id, w.wid FROM rj_events e "
      "JOIN rj_wins w ON e.ts >= w.lo AND e.ts <= w.hi AND e.tag <> w.tag "
      "ORDER BY e.id, w.wid",
      "SELECT e.id, w.wid FROM rj_events e "
      "JOIN rj_wins w ON ((e.ts >= w.lo AND e.ts <= w.hi) OR (e.id = -1 AND w.wid = -1)) "
      "  AND e.tag <> w.tag "
      "ORDER BY e.id, w.wid");

  // 2. Half-open INTERVAL `[lo, hi)` with LEFT / RIGHT / FULL outer joins.
  check_range_join(
      "interval_half_open_left",
      "SELECT e.id, w.wid FROM rj_events e "
      "LEFT JOIN rj_wins w ON e.ts >= w.lo AND e.ts < w.hi "
      "ORDER BY e.id, w.wid",
      "SELECT e.id, w.wid FROM rj_events e "
      "LEFT JOIN rj_wins w ON (e.ts >= w.lo AND e.ts < w.hi) OR (e.id = -1 AND w.wid = -1) "
      "ORDER BY e.id, w.wid");

  check_range_join(
      "interval_half_open_full",
      "SELECT e.id, w.wid FROM rj_events e "
      "FULL JOIN rj_wins w ON e.ts > w.lo AND e.ts < w.hi "
      "ORDER BY e.id, w.wid",
      "SELECT e.id, w.wid FROM rj_events e "
      "FULL JOIN rj_wins w ON (e.ts > w.lo AND e.ts < w.hi) OR (e.id = -1 AND w.wid = -1) "
      "ORDER BY e.id, w.wid");

  // 3. Pure SINGLE_INEQ (`<`, `>=`) + SEMI (`EXISTS`) + ANTI (`NOT EXISTS`).
  check_range_join(
      "single_ineq_lt_right",
      "SELECT e.id, w.wid FROM rj_events e "
      "RIGHT JOIN rj_wins w ON e.ts < w.lo AND e.id <= 40 AND w.wid <= 40 "
      "ORDER BY e.id, w.wid",
      "SELECT e.id, w.wid FROM rj_events e "
      "RIGHT JOIN rj_wins w ON ((e.ts < w.lo) OR (e.id = -1 AND w.wid = -1)) "
      "  AND e.id <= 40 AND w.wid <= 40 "
      "ORDER BY e.id, w.wid");

  check_range_join(
      "interval_semi_exists",
      "SELECT e.id FROM rj_events e "
      "WHERE EXISTS (SELECT 1 FROM rj_wins w WHERE e.ts >= w.lo AND e.ts < w.hi AND w.wid > 1) "
      "ORDER BY e.id",
      "SELECT e.id FROM rj_events e "
      "WHERE EXISTS (SELECT 1 FROM rj_wins w WHERE ((e.ts >= w.lo AND e.ts < w.hi) OR (e.id = -1 AND w.wid = -1)) AND w.wid > 1) "
      "ORDER BY e.id");

  check_range_join(
      "interval_anti_not_exists",
      "SELECT e.id FROM rj_events e "
      "WHERE NOT EXISTS (SELECT 1 FROM rj_wins w WHERE e.ts >= w.lo AND e.ts < w.hi AND w.wid > 1) "
      "ORDER BY e.id",
      "SELECT e.id FROM rj_events e "
      "WHERE NOT EXISTS (SELECT 1 FROM rj_wins w WHERE ((e.ts >= w.lo AND e.ts < w.hi) OR (e.id = -1 AND w.wid = -1)) AND w.wid > 1) "
      "ORDER BY e.id");

  // 4. FLOAT8 NaN total-order parity (Critical #1: `'NaN' >= 5.0` &
  //    `'NaN' BETWEEN flo AND 'NaN'` MUST match RockSQL/PG total order!).
  check_range_join(
      "float8_nan_total_order_interval",
      "SELECT e.id, w.wid FROM rj_events e "
      "LEFT JOIN rj_wins w ON e.f >= w.flo AND e.f <= w.fhi "
      "ORDER BY e.id, w.wid",
      "SELECT e.id, w.wid FROM rj_events e "
      "LEFT JOIN rj_wins w ON (e.f >= w.flo AND e.f <= w.fhi) OR (e.id = -1 AND w.wid = -1) "
      "ORDER BY e.id, w.wid");

  // 5. Equi + Band join (low-NDV `sym` = 4 groups): RangeJoin wins on cost
  //    over HashJoin bucket collisions and matches exact output.
  check_range_join(
      "equi_plus_band_inner",
      "SELECT e.id, w.wid FROM rj_events e "
      "JOIN rj_wins w ON e.sym = w.sym AND e.ts >= w.lo AND e.ts <= w.hi "
      "ORDER BY e.id, w.wid",
      "SELECT e.id, w.wid FROM rj_events e "
      "JOIN rj_wins w ON (e.sym = w.sym AND e.ts >= w.lo AND e.ts <= w.hi) OR (e.id = -1 AND w.wid = -1) "
      "ORDER BY e.id, w.wid");

  // 6. Explicit multi-block spill verification (project `pad` so build/probe
  //    tuples exceed `work_mem = '64KB'`, proving `spill=` & `runs=` trigger
  //    with 100% row-for-row parity on FULL/SEMI/ANTI!).
  ASSERT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = 0").ok());
  ASSERT_TRUE(sess->Execute("SET work_mem = '64KB'").ok());
  const std::string spill_sql =
      "SELECT e.id, w.wid, length(e.pad), length(w.pad) FROM rj_events e "
      "FULL JOIN rj_wins w ON e.ts >= w.lo AND e.ts < w.hi "
      "ORDER BY e.id, w.wid";
  const std::string spill_ref =
      "SELECT e.id, w.wid, length(e.pad), length(w.pad) FROM rj_events e "
      "FULL JOIN rj_wins w ON (e.ts >= w.lo AND e.ts < w.hi) OR (e.id = -1 AND w.wid = -1) "
      "ORDER BY e.id, w.wid";
  const std::string spill_explain = ExplainText(sess.get(), spill_sql, true);
  EXPECT_NE(spill_explain.find("RangeJoin"), std::string::npos) << spill_explain;
  EXPECT_NE(spill_explain.find("spill="), std::string::npos) << spill_explain;
  EXPECT_NE(spill_explain.find("runs="), std::string::npos) << spill_explain;
  ExpectRowsEqual("interval_full_true_spill", ExecRows(sess.get(), spill_ref),
                  ExecRows(sess.get(), spill_sql));
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_EQ(db->memory_pool()->ActiveSpillableGroups(), 0u);
}

// -----------------------------------------------------------------------------
// Task 2: PhysicalAsOfJoin — Standard PG LATERAL ... LIMIT 1, All 4 Ops,
// Tie-Breakers, NaN Total Order, Sort Elimination & Spill Parity
// -----------------------------------------------------------------------------

TEST(RangeAsOfJoinRfTest, AsOfJoinLateralAllOpsTieBreakersSortElimAndSpillParity) {
  TempDbDir dir("rocksql_p55b_asof_join");
  DbConfig cfg;
  cfg.data_dir = dir.path().string();
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(sess->Execute(
                      "CREATE TABLE asof_trades ("
                      "  tid INT PRIMARY KEY, "
                      "  sym INT, "
                      "  ts INT, "
                      "  fts DOUBLE PRECISION, "
                      "  pad TEXT)")
                  .ok());
  ASSERT_TRUE(sess->Execute(
                      "CREATE TABLE asof_quotes ("
                      "  qid INT PRIMARY KEY, "
                      "  sym INT, "
                      "  ts INT, "
                      "  fts DOUBLE PRECISION, "
                      "  price INT, "
                      "  status INT, "
                      "  pad TEXT)")
                  .ok());
  ASSERT_TRUE(sess->Execute(
                      "CREATE TABLE asof_pk_left ("
                      "  ts INT PRIMARY KEY, "
                      "  v INT)")
                  .ok());
  ASSERT_TRUE(sess->Execute(
                      "CREATE TABLE asof_pk_right ("
                      "  ts INT PRIMARY KEY, "
                      "  p INT)")
                  .ok());

  // Seed trades & quotes with duplicate `ts` timestamps (testing tie-breaker
  // winner semantics), NULLs, FLOAT8 NaN, and wide pads for 64KB external sort
  // spill parity.
  ASSERT_TRUE(
      sess->Execute(
              "INSERT INTO asof_trades "
              "SELECT g, "
              "  CASE WHEN g % 29 = 0 THEN NULL ELSE (g % 5) + 1 END, "
              "  CASE WHEN g % 23 = 0 THEN NULL ELSE (g * 7) % 120 END, "
              "  CASE "
              "    WHEN g % 23 = 0 THEN NULL "
              "    WHEN g % 31 = 0 THEN 'NaN'::DOUBLE PRECISION "
              "    ELSE ((g * 7) % 120)::DOUBLE PRECISION "
              "  END, "
              "  repeat('T', 500) || g::TEXT "
              "FROM generate_series(1, 200) AS g")
          .ok());

  ASSERT_TRUE(
      sess->Execute(
              "INSERT INTO asof_quotes "
              "SELECT g, "
              "  CASE WHEN g % 27 = 0 THEN NULL ELSE (g % 5) + 1 END, "
              "  CASE WHEN g % 25 = 0 THEN NULL ELSE ((g * 5) % 120) / 2 * 2 END, "
              "  CASE "
              "    WHEN g % 25 = 0 THEN NULL "
              "    WHEN g % 37 = 0 THEN 'NaN'::DOUBLE PRECISION "
              "    ELSE (((g * 5) % 120) / 2 * 2)::DOUBLE PRECISION "
              "  END, "
              "  (g * 13) % 1000, "
              "  g % 3, "
              "  repeat('Q', 500) || g::TEXT "
              "FROM generate_series(1, 240) AS g")
          .ok());

  ASSERT_TRUE(
      sess->Execute("INSERT INTO asof_pk_left SELECT g * 3, g FROM generate_series(1, 40) AS g")
          .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO asof_pk_right SELECT g * 2, g * 10 FROM generate_series(1, 60) AS g")
          .ok());

  // Helper verifying `AsOfJoin` is selected in `EXPLAIN` and matches a
  // scalar-subquery / non-AsOf reference row-for-row across both `64MB` and
  // `64KB` (external sort spill!).
  auto check_asof = [&](std::string_view label, std::string_view sql,
                        std::string_view ref_sql) {
    ASSERT_TRUE(sess->Execute("SET work_mem = '64MB'").ok());
    const std::string plan = ExplainText(sess.get(), sql);
    EXPECT_NE(plan.find("AsOfJoin"), std::string::npos)
        << label << " expected AsOfJoin in EXPLAIN:\n"
        << plan;

    const std::string ref_plan = ExplainText(sess.get(), ref_sql);
    EXPECT_EQ(ref_plan.find("AsOfJoin"), std::string::npos)
        << label << " reference must not use AsOfJoin:\n"
        << ref_plan;

    auto expected = ExecRows(sess.get(), ref_sql);
    auto actual_mem = ExecRows(sess.get(), sql);
    ExpectRowsEqual(std::string(label) + "_inmem", expected, actual_mem);
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

    ASSERT_TRUE(sess->Execute("SET work_mem = '64KB'").ok());
    auto actual_spill = ExecRows(sess.get(), sql);
    ExpectRowsEqual(std::string(label) + "_spilled", expected, actual_spill);
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
    EXPECT_EQ(db->memory_pool()->ActiveSpillableGroups(), 0u);
  };

  // 1. LEFT JOIN LATERAL with `<=`, equi key `sym`, pure RHS filter `status > 0`,
  //    StripProjection (SELECT omits `ts`), and secondary tie-breaker `qid DESC`.
  check_asof(
      "asof_lte_left_equi_tiebreaker",
      "SELECT t.tid, q.qid, q.price FROM asof_trades t "
      "LEFT JOIN LATERAL ("
      "  SELECT q.qid, q.price FROM asof_quotes q "
      "  WHERE q.sym = t.sym AND q.ts <= t.ts AND q.status > 0 "
      "  ORDER BY q.ts DESC, q.qid DESC LIMIT 1"
      ") q ON true "
      "ORDER BY t.tid",
      "SELECT t.tid, q.qid, q.price FROM asof_trades t "
      "LEFT JOIN LATERAL ("
      "  SELECT q.qid, q.price FROM asof_quotes q "
      "  WHERE q.sym = t.sym AND q.ts <= t.ts AND q.status > 0 AND (q.qid > -1 OR t.tid > -1) "
      "  ORDER BY q.ts DESC, q.qid DESC LIMIT 1"
      ") q ON true "
      "ORDER BY t.tid");

  // 2. INNER JOIN LATERAL with strict `<`, equi key `sym`, tie-breaker `qid ASC`.
  check_asof(
      "asof_lt_inner_equi",
      "SELECT t.tid, q.qid, q.price FROM asof_trades t "
      "JOIN LATERAL ("
      "  SELECT q.qid, q.price FROM asof_quotes q "
      "  WHERE t.sym = q.sym AND t.ts > q.ts "
      "  ORDER BY q.ts DESC, q.qid ASC LIMIT 1"
      ") q ON true "
      "ORDER BY t.tid",
      "SELECT t.tid, q.qid, q.price FROM asof_trades t "
      "JOIN LATERAL ("
      "  SELECT q.qid, q.price FROM asof_quotes q "
      "  WHERE t.sym = q.sym AND t.ts > q.ts AND (q.qid > -1 OR t.tid > -1) "
      "  ORDER BY q.ts DESC, q.qid ASC LIMIT 1"
      ") q ON true "
      "ORDER BY t.tid");

  // 3. LEFT JOIN LATERAL with `>=` (succeeding / forward As-Of, DESC merge!).
  check_asof(
      "asof_gte_left_equi",
      "SELECT t.tid, q.qid, q.price FROM asof_trades t "
      "LEFT JOIN LATERAL ("
      "  SELECT q.qid, q.price FROM asof_quotes q "
      "  WHERE q.sym = t.sym AND q.ts >= t.ts "
      "  ORDER BY q.ts ASC, q.qid ASC LIMIT 1"
      ") q ON true "
      "ORDER BY t.tid",
      "SELECT t.tid, q.qid, q.price FROM asof_trades t "
      "LEFT JOIN LATERAL ("
      "  SELECT q.qid, q.price FROM asof_quotes q "
      "  WHERE q.sym = t.sym AND q.ts >= t.ts AND (q.qid > -1 OR t.tid > -1) "
      "  ORDER BY q.ts ASC, q.qid ASC LIMIT 1"
      ") q ON true "
      "ORDER BY t.tid");

  // 4. INNER JOIN LATERAL with strict `>` and zero equi keys + FLOAT8 NaN parity.
  check_asof(
      "asof_gt_inner_no_equi_nan",
      "SELECT t.tid, q.qid, q.price FROM asof_trades t "
      "JOIN LATERAL ("
      "  SELECT q.qid, q.price FROM asof_quotes q "
      "  WHERE q.fts > t.fts "
      "  ORDER BY q.fts ASC, q.qid DESC LIMIT 1"
      ") q ON true "
      "ORDER BY t.tid",
      "SELECT t.tid, q.qid, q.price FROM asof_trades t "
      "JOIN LATERAL ("
      "  SELECT q.qid, q.price FROM asof_quotes q "
      "  WHERE q.fts > t.fts AND (q.qid > -1 OR t.tid > -1) "
      "  ORDER BY q.fts ASC, q.qid DESC LIMIT 1"
      ") q ON true "
      "ORDER BY t.tid");

  // 5. Sort Elimination on pre-ordered PRIMARY KEY scans (both `<=` forward PK
  //    scan and `>=` backward PK scan must eliminate explicit `Sort`!).
  ASSERT_TRUE(sess->Execute("SET work_mem = '64MB'").ok());
  const std::string pk_lte_sql =
      "SELECT l.ts, r.p FROM asof_pk_left l "
      "LEFT JOIN LATERAL ("
      "  SELECT r.p FROM asof_pk_right r "
      "  WHERE r.ts <= l.ts ORDER BY r.ts DESC LIMIT 1"
      ") r ON true";
  const std::string pk_lte_plan = ExplainText(sess.get(), pk_lte_sql);
  EXPECT_NE(pk_lte_plan.find("AsOfJoin"), std::string::npos) << pk_lte_plan;
  EXPECT_EQ(pk_lte_plan.find("Sort ("), std::string::npos)
      << "PK-ordered AsOfJoin (<=) should eliminate Sort:\n"
      << pk_lte_plan;

  const std::string pk_gte_sql =
      "SELECT l.ts, r.p FROM asof_pk_left l "
      "LEFT JOIN LATERAL ("
      "  SELECT r.p FROM asof_pk_right r "
      "  WHERE r.ts >= l.ts ORDER BY r.ts ASC LIMIT 1"
      ") r ON true";
  const std::string pk_gte_plan = ExplainText(sess.get(), pk_gte_sql);
  EXPECT_NE(pk_gte_plan.find("AsOfJoin"), std::string::npos) << pk_gte_plan;
  EXPECT_EQ(pk_gte_plan.find("Sort ("), std::string::npos)
      << "PK-ordered AsOfJoin (>=) should eliminate Sort via backward scan:\n"
      << pk_gte_plan;

  // 6. Wide-payload 64KB external sort spill verification.
  ASSERT_TRUE(sess->Execute("SET work_mem = '64KB'").ok());
  const std::string asof_spill_sql =
      "SELECT t.tid, q.qid, length(t.pad), length(q.pad) FROM asof_trades t "
      "LEFT JOIN LATERAL ("
      "  SELECT q.qid, q.pad FROM asof_quotes q "
      "  WHERE q.sym = t.sym AND q.ts <= t.ts "
      "  ORDER BY q.ts DESC, q.qid DESC LIMIT 1"
      ") q ON true "
      "ORDER BY t.tid";
  const std::string asof_spill_ref =
      "SELECT t.tid, q.qid, length(t.pad), length(q.pad) FROM asof_trades t "
      "LEFT JOIN LATERAL ("
      "  SELECT q.qid, q.pad FROM asof_quotes q "
      "  WHERE q.sym = t.sym AND q.ts <= t.ts AND (q.qid > -1 OR t.tid > -1) "
      "  ORDER BY q.ts DESC, q.qid DESC LIMIT 1"
      ") q ON true "
      "ORDER BY t.tid";
  const std::string asof_spill_explain =
      ExplainText(sess.get(), asof_spill_sql, true);
  EXPECT_NE(asof_spill_explain.find("AsOfJoin"), std::string::npos)
      << asof_spill_explain;
  EXPECT_NE(asof_spill_explain.find("spill="), std::string::npos)
      << asof_spill_explain;
  ExpectRowsEqual("asof_wide_spill", ExecRows(sess.get(), asof_spill_ref),
                  ExecRows(sess.get(), asof_spill_sql));
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_EQ(db->memory_pool()->ActiveSpillableGroups(), 0u);
}

// -----------------------------------------------------------------------------
// Task 3: Enhanced Runtime Filters — Exact IN-List, Dense Bitset, Parallel
// Overflow Bloom Synthesis, Multi-Column Composite RF & IndexScan Point Push
// -----------------------------------------------------------------------------

TEST(RangeAsOfJoinRfTest, RuntimeFilterExactInListDenseBitsetCompositeAndIndexScanPointPush) {
  RootMemoryPool mem_mgr;

  // 1. Dense integer bitset (`distinct <= 128`, `span <= 4096`): 0% FP!
  {
    RuntimeFilterState rf(0, LogicalType{TypeId::INT4}, &mem_mgr);
    rf.BeginIncrementalSpilled(kDefaultWorkMemBytes);
    RowLayout single_lay({LogicalType{TypeId::INT4}});
    Vector kv(LogicalType{TypeId::INT4}, 1);
    for (int32_t k : {10, 20, 30, 100, 200, 4000}) {
      kv.SetInt4(0, k);
      const uint64_t h = single_lay.HashVectorTuple(std::span<const Vector>(&kv, 1), 0);
      rf.AddIncrementalKey(Value::MakeInt4(k), h);
      ++rf.total_build_rows;
    }
    rf.FinalizeExactOrBitset();
    rf.published = true;

    EXPECT_TRUE(rf.exact_in_list_enabled);
    EXPECT_TRUE(rf.dense_bitset_enabled);
    EXPECT_EQ(rf.exact_values.size(), 6u);
    for (int32_t v = 0; v <= 4010; ++v) {
      const bool expected =
          (v == 10 || v == 20 || v == 30 || v == 100 || v == 200 || v == 4000);
      EXPECT_EQ(rf.MayContainValue(Value::MakeInt4(v)), expected) << "v=" << v;
    }
  }
  EXPECT_EQ(mem_mgr.QueryCurrentBytes(), 0u);

  // 2. Sparse exact IN-list (`span > 4096`, `distinct <= 128`): binary search
  //    exact mode with 0% FP and `dense_bitset_enabled == false`.
  {
    RuntimeFilterState rf(1, LogicalType{TypeId::INT4}, &mem_mgr);
    rf.BeginIncrementalSpilled(kDefaultWorkMemBytes);
    RowLayout single_lay({LogicalType{TypeId::INT4}});
    Vector kv(LogicalType{TypeId::INT4}, 1);
    for (int32_t k : {5, 100000, 500000}) {
      kv.SetInt4(0, k);
      const uint64_t h = single_lay.HashVectorTuple(std::span<const Vector>(&kv, 1), 0);
      rf.AddIncrementalKey(Value::MakeInt4(k), h);
      ++rf.total_build_rows;
    }
    rf.FinalizeExactOrBitset();
    rf.published = true;

    EXPECT_TRUE(rf.exact_in_list_enabled);
    EXPECT_FALSE(rf.dense_bitset_enabled);
    EXPECT_TRUE(rf.MayContainValue(Value::MakeInt4(5)));
    EXPECT_TRUE(rf.MayContainValue(Value::MakeInt4(100000)));
    EXPECT_FALSE(rf.MayContainValue(Value::MakeInt4(50000)));
    EXPECT_FALSE(rf.MayContainValue(Value::MakeInt4(99999)));
  }
  EXPECT_EQ(mem_mgr.QueryCurrentBytes(), 0u);

  // 3. Parallel `MergeFrom()` overflow past `128` keys when neither worker
  //    initialized Bloom yet: MUST synthesize `BlockedBloomFilter` from union!
  {
    RuntimeFilterState a(2, LogicalType{TypeId::INT4}, &mem_mgr);
    RuntimeFilterState b(2, LogicalType{TypeId::INT4}, &mem_mgr);
    std::vector<LogicalType> single_t{LogicalType{TypeId::INT4}};
    RowLayout lay(single_t);
    TupleDataCollection ta(lay), tb(lay);
    DataChunk ca, cb;
    ca.Initialize(single_t, 80);
    cb.Initialize(single_t, 80);
    for (int32_t i = 0; i < 80; ++i) {
      ca.data(0).SetInt4(i, i * 10);
      cb.data(0).SetInt4(i, 10000 + i * 10);
    }
    ca.SetCardinality(80);
    cb.SetCardinality(80);
    ta.AppendChunk(ca);
    tb.AppendChunk(cb);

    a.BuildFromInMemoryBuild(lay, ta, 0, 80, 80, {false}, 1, kDefaultWorkMemBytes);
    b.BuildFromInMemoryBuild(lay, tb, 0, 80, 80, {false}, 1, kDefaultWorkMemBytes);
    EXPECT_TRUE(a.exact_in_list_enabled);
    EXPECT_TRUE(b.exact_in_list_enabled);

    a.MergeFrom(b);
    a.published = true;
    EXPECT_FALSE(a.exact_in_list_enabled);
    EXPECT_TRUE(a.bloom.enabled());
    for (int32_t i = 0; i < 80; ++i) {
      EXPECT_TRUE(a.MayContainValue(Value::MakeInt4(i * 10)));
      EXPECT_TRUE(a.MayContainValue(Value::MakeInt4(10000 + i * 10)));
    }
  }
  EXPECT_EQ(mem_mgr.QueryCurrentBytes(), 0u);

  // 4. Multi-column composite RuntimeFilterState (exact mode <= 128 pairs):
  //    `(1, 10)` and `(2, 20)` present => `(1, 20)` MUST be rejected (0% FP)!
  {
    std::vector<LogicalType> c_types{LogicalType{TypeId::INT4},
                                     LogicalType{TypeId::INT4}};
    RuntimeFilterState crf(3, c_types, &mem_mgr);
    RowLayout lay(c_types);
    TupleDataCollection tc(lay);
    DataChunk build_chunk;
    build_chunk.Initialize(c_types, 2);
    build_chunk.data(0).SetInt4(0, 1);
    build_chunk.data(1).SetInt4(0, 10);
    build_chunk.data(0).SetInt4(1, 2);
    build_chunk.data(1).SetInt4(1, 20);
    build_chunk.SetCardinality(2);
    tc.AppendChunk(build_chunk);

    const std::vector<size_t> comp_bcols{0u, 1u};
    crf.BuildCompositeFromInMemoryBuild(lay, tc, comp_bcols, 2, 2,
                                        {false, false}, 2,
                                        kDefaultWorkMemBytes);
    EXPECT_TRUE(crf.is_composite);
    EXPECT_TRUE(crf.exact_in_list_enabled);

    DataChunk probe_chunk;
    probe_chunk.Initialize(c_types, 4);
    probe_chunk.data(0).SetInt4(0, 1);
    probe_chunk.data(1).SetInt4(0, 10);  // hit
    probe_chunk.data(0).SetInt4(1, 1);
    probe_chunk.data(1).SetInt4(1, 20);  // cross-pair miss!
    probe_chunk.data(0).SetInt4(2, 2);
    probe_chunk.data(1).SetInt4(2, 10);  // cross-pair miss!
    probe_chunk.data(0).SetInt4(3, 2);
    probe_chunk.data(1).SetInt4(3, 20);  // hit
    probe_chunk.SetCardinality(4);

    SelectionVector out_sel;
    std::string scratch;
    const std::vector<uint32_t> comp_pcols{0u, 1u};
    const size_t n = crf.FilterChunkComposite(probe_chunk, comp_pcols, nullptr,
                                              4, &out_sel, &scratch);
    ASSERT_EQ(n, 2u);
    EXPECT_EQ(out_sel.indices[0], 0u);
    EXPECT_EQ(out_sel.indices[1], 3u);
  }
  EXPECT_EQ(mem_mgr.QueryCurrentBytes(), 0u);

  // 5. SQL `PhysicalIndexScan` exact IN-list point-lookup tightening on PK /
  //    UNIQUE index vs safe range-only tightening on non-unique secondary index.
  TempDbDir dir("rocksql_p55b_rf_idx");
  DbConfig cfg;
  cfg.data_dir = dir.path().string();
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(sess->Execute("CREATE TABLE rf_dim (k INT PRIMARY KEY, tag INT)").ok());
  ASSERT_TRUE(sess->Execute(
                      "CREATE TABLE rf_fact_pk (k INT PRIMARY KEY, v INT, nu INT)")
                  .ok());
  ASSERT_TRUE(sess->Execute("CREATE INDEX idx_rf_nu ON rf_fact_pk (nu)").ok());
  ASSERT_TRUE(
      sess->Execute(
              "INSERT INTO rf_dim VALUES (10,1),(100,1),(500,1),(1500,1),(3500,1)")
          .ok());
  ASSERT_TRUE(
      sess->Execute(
              "INSERT INTO rf_fact_pk "
              "SELECT g, g * 2, g % 500 FROM generate_series(1, 4000) AS g")
          .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE rf_dim").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE rf_fact_pk").ok());

  ASSERT_TRUE(sess->Execute("SET enable_seqscan = off").ok());
  ASSERT_TRUE(sess->Execute("SET enable_nestloop = off").ok());
  ASSERT_TRUE(sess->Execute("SET enable_mergejoin = off").ok());

  // 5a. PK IndexScan range tightened into exact IN-list point lookups!
  const std::string pk_sql =
      "SELECT f.k, f.v FROM rf_fact_pk f JOIN rf_dim d ON f.k = d.k "
      "WHERE f.k >= 0 ORDER BY f.k";
  const std::string pk_explain = ExplainText(sess.get(), pk_sql, true);
  EXPECT_NE(pk_explain.find("HashJoin"), std::string::npos) << pk_explain;
  EXPECT_NE(pk_explain.find("IndexScan"), std::string::npos) << pk_explain;
  EXPECT_NE(pk_explain.find("rf#"), std::string::npos) << pk_explain;
  // Exact IN-list point-lookup tightening reads ONLY the 5 matching PK rows
  // (actual rows=5, zero false positives / zero range scan over 3995 misses!).
  EXPECT_NE(pk_explain.find("actual rows=5"), std::string::npos) << pk_explain;
  auto pk_rows = ExecRows(sess.get(), pk_sql);
  ASSERT_EQ(pk_rows.size(), 5u);
  EXPECT_EQ(pk_rows[0][0].GetInt4(), 10);
  EXPECT_EQ(pk_rows[4][0].GetInt4(), 3500);

  // 5b. Non-unique secondary index (`idx_rf_nu`): MUST NOT throw INTERNAL_ERROR
  //     (stays range-tightened + exact FilterChunk, never `is_point_lookup=true`!).
  const std::string nu_sql =
      "SELECT COUNT(*) FROM rf_fact_pk f JOIN rf_dim d ON f.nu = d.k "
      "WHERE f.nu >= 0";
  auto nu_rows = ExecRows(sess.get(), nu_sql);
  ASSERT_EQ(nu_rows.size(), 1u);
  // `rf_dim` has `k in {10, 100}` inside `[0, 499]`, each appearing 8 times in `g % 500` -> 16 rows.
  EXPECT_EQ(nu_rows[0][0].GetInt8(), 16);
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

// -----------------------------------------------------------------------------
// Task 4: Transitive Runtime Filter Pushdown Across Joins, Aggregates, Windows,
// Breakers + Automatic SQL Composite RF & Materialized-Build DAG Ordering Guard
// -----------------------------------------------------------------------------

TEST(RangeAsOfJoinRfTest, TransitiveRuntimeFilterPushdownJoinsAggsWindowAndCompositeSql) {
  TempDbDir dir("rocksql_p55b_transitive_rf");
  DbConfig cfg;
  cfg.data_dir = dir.path().string();
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(sess->Execute("CREATE TABLE trf_dim (k INT PRIMARY KEY, tag INT)").ok());
  ASSERT_TRUE(sess->Execute("CREATE TABLE trf_a (id INT PRIMARY KEY, k INT, v INT)").ok());
  ASSERT_TRUE(sess->Execute("CREATE TABLE trf_b (id INT PRIMARY KEY, k INT, w INT)").ok());
  ASSERT_TRUE(sess->Execute("CREATE TABLE trf_comp_dim (k1 INT, k2 INT, tag INT)").ok());
  ASSERT_TRUE(sess->Execute("CREATE TABLE trf_comp_fact (id INT PRIMARY KEY, k1 INT, k2 INT, v INT)").ok());

  ASSERT_TRUE(sess->Execute("INSERT INTO trf_dim VALUES (5, 1), (10, 1), (15, 1)").ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO trf_a SELECT g, (g % 200) + 1, g * 2 FROM generate_series(1, 2000) AS g")
          .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO trf_b SELECT g, (g % 200) + 1, g * 3 FROM generate_series(1, 1500) AS g")
          .ok());

  // Composite RF adversarial dataset: `trf_comp_dim` has ONLY `(1, 10)` and
  // `(2, 20)`, while `trf_comp_fact` has 2000 cross-pair rows `(1, 20)` /
  // `(2, 10)` plus 2 matching rows! Single-column RFs pass all 2002 rows, while
  // the composite RF `rf#N(k1, k2)` prunes ALL 2000 cross-pair rows inside SeqScan!
  ASSERT_TRUE(sess->Execute("INSERT INTO trf_comp_dim VALUES (1, 10, 1), (2, 20, 2)").ok());
  ASSERT_TRUE(
      sess->Execute(
              "INSERT INTO trf_comp_fact "
              "SELECT g, CASE WHEN g % 2 = 0 THEN 1 ELSE 2 END, "
              "          CASE WHEN g % 2 = 0 THEN 20 ELSE 10 END, g "
              "FROM generate_series(1, 2000) AS g")
          .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO trf_comp_fact VALUES (2001, 1, 10, 99), (2002, 2, 20, 88)")
          .ok());

  ASSERT_TRUE(sess->Execute("ANALYZE trf_dim").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE trf_a").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE trf_b").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE trf_comp_dim").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE trf_comp_fact").ok());

  ASSERT_TRUE(sess->Execute("SET enable_nestloop = off").ok());
  ASSERT_TRUE(sess->Execute("SET enable_mergejoin = off").ok());

  // 1. Pushdown through `HashAgg` (`GROUP BY k`).
  {
    const std::string sql =
        "SELECT g.k, g.sv FROM "
        "  (SELECT k, SUM(v) AS sv FROM trf_a GROUP BY k) g "
        "JOIN trf_dim d ON g.k = d.k ORDER BY g.k";
    const std::string exp = ExplainText(sess.get(), sql, true);
    EXPECT_NE(exp.find("HashAgg"), std::string::npos) << exp;
    EXPECT_NE(exp.find("rf_filtered="), std::string::npos) << exp;

    ASSERT_TRUE(sess->Execute("SET enable_runtime_filter = off").ok());
    auto ref = ExecRows(sess.get(), sql);
    ASSERT_TRUE(sess->Execute("SET enable_runtime_filter = on").ok());
    auto act = ExecRows(sess.get(), sql);
    ExpectRowsEqual("trf_hashagg", ref, act);
    ASSERT_EQ(act.size(), 3u);
  }

  // 2. Pushdown through `Window` (`PARTITION BY k`).
  {
    const std::string sql =
        "SELECT w.id, w.k, w.rn FROM "
        "  (SELECT id, k, ROW_NUMBER() OVER (PARTITION BY k ORDER BY id) AS rn FROM trf_a) w "
        "JOIN trf_dim d ON w.k = d.k "
        "WHERE w.rn = 1 ORDER BY w.k";
    const std::string exp = ExplainText(sess.get(), sql, true);
    EXPECT_NE(exp.find("rf_filtered="), std::string::npos) << exp;

    ASSERT_TRUE(sess->Execute("SET enable_runtime_filter = off").ok());
    auto ref = ExecRows(sess.get(), sql);
    ASSERT_TRUE(sess->Execute("SET enable_runtime_filter = on").ok());
    auto act = ExecRows(sess.get(), sql);
    ExpectRowsEqual("trf_window", ref, act);
    ASSERT_EQ(act.size(), 3u);
  }

  // 3. Downward transitive cross-side pushdown across an INNER join chain
  //    (`trf_a JOIN trf_b ON a.k = b.k` joined with `trf_dim`): BOTH `trf_a`
  //    AND `trf_b` receive `trf_dim`'s RF!
  {
    const std::string sql =
        "SELECT COUNT(*) FROM trf_a a "
        "JOIN trf_b b ON a.k = b.k "
        "JOIN trf_dim d ON a.k = d.k";
    const std::string exp = ExplainText(sess.get(), sql, true);
    const size_t first_rf = exp.find("rf_filtered=");
    EXPECT_NE(first_rf, std::string::npos) << exp;
    if (first_rf != std::string::npos) {
      EXPECT_NE(exp.find("rf_filtered=", first_rf + 1), std::string::npos)
          << "Expected BOTH trf_a and trf_b to show rf_filtered=:\n"
          << exp;
    }

    ASSERT_TRUE(sess->Execute("SET enable_runtime_filter = off").ok());
    auto ref = ExecRows(sess.get(), sql);
    ASSERT_TRUE(sess->Execute("SET enable_runtime_filter = on").ok());
    auto act = ExecRows(sess.get(), sql);
    ExpectRowsEqual("trf_cross_join", ref, act);
  }

  // 4. Automatic SQL multi-column composite RF (`rf#N(k1, k2)`): prunes all
  //    2000 adversarial cross-pair rows inside `SeqScan`!
  {
    const std::string sql =
        "SELECT f.id, d.tag FROM trf_comp_fact f "
        "JOIN trf_comp_dim d ON f.k1 = d.k1 AND f.k2 = d.k2 "
        "ORDER BY f.id";
    const std::string exp = ExplainText(sess.get(), sql, true);
    EXPECT_NE(exp.find("(k1, k2)"), std::string::npos) << exp;
    EXPECT_NE(exp.find("rf_filtered=2000"), std::string::npos) << exp;

    auto rows = ExecRows(sess.get(), sql);
    ASSERT_EQ(rows.size(), 2u);
    EXPECT_EQ(rows[0][0].GetInt4(), 2001);
    EXPECT_EQ(rows[1][0].GetInt4(), 2002);
  }

  // 5. Materialized-build DAG ordering guard: materialized CTE build side
  //    producing a transitive RF under `enable_aqe = on` and `DOP = 4`.
  {
    ASSERT_TRUE(sess->Execute("SET enable_aqe = on").ok());
    ASSERT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = 4").ok());
    const std::string sql =
        "WITH d AS MATERIALIZED (SELECT k, tag FROM trf_dim) "
        "SELECT g.k, g.sv FROM "
        "  (SELECT k, SUM(v) AS sv FROM trf_a GROUP BY k) g "
        "JOIN d ON g.k = d.k ORDER BY g.k";
    const std::string exp = ExplainText(sess.get(), sql, true);
    EXPECT_NE(exp.find("rf_filtered="), std::string::npos) << exp;
    auto rows = ExecRows(sess.get(), sql);
    ASSERT_EQ(rows.size(), 3u);
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
    EXPECT_EQ(db->memory_pool()->ActiveSpillableGroups(), 0u);
  }
}

// ============================================================================
// Task 5: Fine-Grained EXPLAIN (ANALYZE, BUFFERS) Execution Profiling
// ============================================================================

TEST(RangeAsOfJoinRfTest, ExplainAnalyzeBuffersCpuIoLockCacheMultiGetAndSpillRatio) {
  TempDbDir dir("rocksql_p55b_explain_buffers");
  DbConfig cfg;
  cfg.data_dir = dir.path().string();
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res.value());
  auto sess = std::make_unique<Session>(db.get());

  // 1. Parser validation: `BUFFERS` without `ANALYZE` must fail, and duplicate
  //    `BUFFERS` options must fail cleanly.
  {
    auto bad_res = sess->Execute("EXPLAIN (BUFFERS) SELECT 1");
    EXPECT_FALSE(bad_res.ok());

    auto dup_res = sess->Execute("EXPLAIN (ANALYZE, BUFFERS, BUFFERS) SELECT 1");
    EXPECT_FALSE(dup_res.ok());

    auto false_res = sess->Execute("EXPLAIN (BUFFERS false) SELECT 1");
    EXPECT_TRUE(false_res.ok()) << false_res.status().message();
  }

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE prof_t ("
                    "id INT PRIMARY KEY, k INT, payload TEXT)")
          .ok());
  ASSERT_TRUE(sess->Execute("CREATE INDEX idx_prof_k ON prof_t (k)").ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE prof_probe (pid INT PRIMARY KEY, k INT)")
          .ok());

  {
    std::string ins = "INSERT INTO prof_t VALUES ";
    for (int i = 1; i <= 2000; ++i) {
      if (i > 1) {
        ins += ", ";
      }
      ins += "(" + std::to_string(i) + ", " + std::to_string(i % 200) +
             ", 'payload_compressible_block_aaaaaaaaaaaa_" +
             std::to_string(i % 10) + "')";
    }
    ASSERT_TRUE(sess->Execute(ins).ok());
  }
  {
    std::string ins = "INSERT INTO prof_probe VALUES ";
    for (int i = 1; i <= 10; ++i) {
      if (i > 1) {
        ins += ", ";
      }
      ins += "(" + std::to_string(i) + ", " + std::to_string(i * 10) + ")";
    }
    ASSERT_TRUE(sess->Execute(ins).ok());
  }
  ASSERT_TRUE(sess->Execute("ANALYZE prof_t").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE prof_probe").ok());

  // Helper to execute `EXPLAIN (ANALYZE, BUFFERS) <sql>` and join plan lines.
  auto explain_buffers = [&](const std::string& sql) -> std::string {
    return ExplainText(sess.get(), sql, /*analyze=*/true, /*buffers=*/true);
  };

  // 2. SeqScan + early LIMIT 5: `ScopedRocksPerfGuard` must flush storage
  //    counters on early `Close()` as well as normal EOF, emitting `(cpu=...`
  //    and `(storage: cache_hit=... cache_miss=... read=...)`.
  {
    const std::string exp_full =
        explain_buffers("SELECT COUNT(*) FROM prof_t WHERE k < 50");
    EXPECT_NE(exp_full.find("(cpu="), std::string::npos) << exp_full;
    EXPECT_NE(exp_full.find("io="), std::string::npos) << exp_full;
    EXPECT_NE(exp_full.find("lock="), std::string::npos) << exp_full;
    EXPECT_NE(exp_full.find("(storage: cache_hit="), std::string::npos)
        << exp_full;
    EXPECT_NE(exp_full.find("cache_miss="), std::string::npos) << exp_full;
    EXPECT_NE(exp_full.find("read="), std::string::npos) << exp_full;

    const std::string exp_lim =
        explain_buffers("SELECT id, payload FROM prof_t LIMIT 5");
    EXPECT_NE(exp_lim.find("(cpu="), std::string::npos) << exp_lim;
    EXPECT_NE(exp_lim.find("(storage: cache_hit="), std::string::npos)
        << exp_lim;
    // Early LIMIT still reads at least one KV row before Close() flushes stats.
    EXPECT_EQ(exp_lim.find("read=0B"), std::string::npos) << exp_lim;
  }

  // 3. Point-lookup IndexScan (`IN (...)`) & IndexNestedLoopJoin BKA: must
  //    report `multiget=X/Y` telemetry!
  {
    const std::string exp_idx = explain_buffers(
        "SELECT id, payload FROM prof_t WHERE id IN (1, 10, 20, 50, 100)");
    EXPECT_NE(exp_idx.find("IndexScan"), std::string::npos) << exp_idx;
    EXPECT_NE(exp_idx.find("multiget="), std::string::npos) << exp_idx;

    ASSERT_TRUE(sess->Execute("SET enable_hashjoin = off").ok());
    ASSERT_TRUE(sess->Execute("SET enable_mergejoin = off").ok());
    const std::string exp_inlj = explain_buffers(
        "SELECT p.pid, t.payload FROM prof_probe p JOIN prof_t t "
        "ON p.k = t.id ORDER BY p.pid");
    EXPECT_NE(exp_inlj.find("IndexNestedLoopJoin"), std::string::npos)
        << exp_inlj;
    EXPECT_NE(exp_inlj.find("multiget="), std::string::npos) << exp_inlj;
    ASSERT_TRUE(sess->Execute("RESET enable_hashjoin").ok());
    ASSERT_TRUE(sess->Execute("RESET enable_mergejoin").ok());
  }

  // 4. Spill compression ratio: `EXPLAIN ANALYZE` on a spilled sort with
  //    compressible payloads must preserve `raw=` AND append ` (ratio=X.Xx)`.
  {
    ASSERT_TRUE(sess->Execute("SET work_mem = '64KB'").ok());
    ASSERT_TRUE(sess->Execute("SET enable_spill_compression = on").ok());
    const std::string exp_spill = ExplainText(
        sess.get(), "SELECT id, payload FROM prof_t ORDER BY payload DESC, id",
        /*analyze=*/true);
    EXPECT_NE(exp_spill.find("spill="), std::string::npos) << exp_spill;
    EXPECT_NE(exp_spill.find("raw="), std::string::npos) << exp_spill;
    EXPECT_NE(exp_spill.find(" (ratio="), std::string::npos) << exp_spill;
    ASSERT_TRUE(sess->Execute("RESET work_mem").ok());
  }

  // 5. Row-lock wait profiling on `PhysicalLockRows` (`SELECT ... FOR UPDATE`):
  //    session A holds a row lock for ~30ms while session B runs
  //    `EXPLAIN (ANALYZE, BUFFERS) SELECT ... FOR UPDATE`.
  {
    auto sess_holder = std::make_unique<Session>(db.get());
    auto sess_waiter = std::make_unique<Session>(db.get());
    ASSERT_TRUE(sess_holder->Execute("BEGIN").ok());
    ASSERT_TRUE(
        sess_holder->Execute("SELECT id FROM prof_t WHERE id = 1 FOR UPDATE")
            .ok());

    std::string waiter_plan;
    Status waiter_st = Status::Ok();
    std::thread waiter_thr([&]() {
      auto res = sess_waiter->Execute(
          "EXPLAIN (ANALYZE, BUFFERS) "
          "SELECT id FROM prof_t WHERE id = 1 FOR UPDATE");
      if (!res.ok()) {
        waiter_st = res.status();
        return;
      }
      if (!res.value().empty()) {
        for (const auto& r : res.value().back().rows) {
          if (!r.empty() && !r[0].IsNull()) {
            waiter_plan += r[0].GetText();
            waiter_plan += '\n';
          }
        }
      }
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    ASSERT_TRUE(sess_holder->Execute("COMMIT").ok());
    waiter_thr.join();

    ASSERT_TRUE(waiter_st.ok()) << waiter_st.message();
    EXPECT_NE(waiter_plan.find("LockRows"), std::string::npos) << waiter_plan;
    EXPECT_NE(waiter_plan.find("lock="), std::string::npos) << waiter_plan;
    // Waiter slept ~30ms waiting on holder's row lock, so `lock=0.00ms` must
    // not appear on the LockRows line.
    const size_t lr_pos = waiter_plan.find("LockRows");
    ASSERT_NE(lr_pos, std::string::npos);
    const size_t lr_end = waiter_plan.find('\n', lr_pos);
    const std::string lr_line = waiter_plan.substr(
        lr_pos, lr_end == std::string::npos ? std::string::npos
                                            : lr_end - lr_pos);
    EXPECT_EQ(lr_line.find("lock=0.00ms"), std::string::npos) << lr_line;
  }

  // 6. Clean memory accounting after all profiling runs.
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_EQ(db->memory_pool()->ActiveSpillableGroups(), 0u);
}

// ============================================================================
// Whole-Branch Code Review Regressions (Critical #1/#2, Important #1/#2/#3)
// ============================================================================

TEST(RangeAsOfJoinRfTest, WholeBranchReviewFindingsRegressions) {
  TempDbDir dir("rocksql_p55b_review_regressions");
  DbConfig cfg;
  cfg.data_dir = dir.path().string();
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res.value());
  auto sess = std::make_unique<Session>(db.get());

  // 1. Critical #1: Spilled Equi+Band `PhysicalRangeJoin` with BOOLEAN, JSONB,
  //    and ARRAY equi-join keys must match in-memory results identically.
  {
    ASSERT_TRUE(
        sess->Execute("CREATE TABLE rj_types_a ("
                      "id INT PRIMARY KEY, flag BOOLEAN, jb JSONB, "
                      "arr INT[], ts INT, pad TEXT)")
            .ok());
    ASSERT_TRUE(
        sess->Execute("CREATE TABLE rj_types_b ("
                      "wid INT PRIMARY KEY, flag BOOLEAN, jb JSONB, "
                      "arr INT[], lo INT, hi INT, pad TEXT)")
            .ok());
    ASSERT_TRUE(
        sess->Execute(
                "INSERT INTO rj_types_a "
                "SELECT g, (g % 2 = 0), "
                "       ('{\"k\":' || (g % 3)::TEXT || '}')::JSONB, "
                "       ARRAY[g % 3, (g % 3) + 1], "
                "       (g * 5) % 200, repeat('A', 220) || g::TEXT "
                "FROM generate_series(1, 260) AS g")
            .ok());
    ASSERT_TRUE(
        sess->Execute(
                "INSERT INTO rj_types_b "
                "SELECT g, (g % 2 = 0), "
                "       ('{\"k\":' || (g % 3)::TEXT || '}')::JSONB, "
                "       ARRAY[g % 3, (g % 3) + 1], "
                "       (g * 3) % 180, ((g * 3) % 180) + 12, "
                "       repeat('B', 220) || g::TEXT "
                "FROM generate_series(1, 220) AS g")
            .ok());
    ASSERT_TRUE(sess->Execute("ANALYZE rj_types_a").ok());
    ASSERT_TRUE(sess->Execute("ANALYZE rj_types_b").ok());

    // Reference `length(b.pad)` so projection pushdown retains the 220-byte
    // `pad` payload on the build side, ensuring spill pressure under `64KB`
    // `work_mem` even with shrunk power-of-2 `TupleDataCollection` blocks.
    const std::vector<std::string> queries = {
        "SELECT COUNT(*), COALESCE(SUM(a.id + b.wid + length(b.pad)), 0) "
        "FROM rj_types_a a JOIN rj_types_b b "
        "  ON a.flag = b.flag AND a.ts BETWEEN b.lo AND b.hi",
        "SELECT COUNT(*), COALESCE(SUM(a.id + b.wid + length(b.pad)), 0) "
        "FROM rj_types_a a JOIN rj_types_b b "
        "  ON a.jb = b.jb AND a.ts BETWEEN b.lo AND b.hi",
        "SELECT COUNT(*), COALESCE(SUM(a.id + b.wid + length(b.pad)), 0) "
        "FROM rj_types_a a JOIN rj_types_b b "
        "  ON a.arr = b.arr AND a.ts BETWEEN b.lo AND b.hi",
    };

    for (const std::string& q : queries) {
      ASSERT_TRUE(sess->Execute("SET work_mem = '64MB'").ok());
      const auto ref = ExecRows(sess.get(), q);

      ASSERT_TRUE(sess->Execute("SET work_mem = '64KB'").ok());
      const std::string plan = ExplainText(sess.get(), q, /*analyze=*/true);
      EXPECT_NE(plan.find("RangeJoin"), std::string::npos) << plan;
      EXPECT_NE(plan.find("spill="), std::string::npos) << plan;
      const auto spilled = ExecRows(sess.get(), q);
      ExpectRowsEqual(q, ref, spilled);
    }
    ASSERT_TRUE(sess->Execute("RESET work_mem").ok());
  }

  // 2. Critical #2: `LEFT JOIN LATERAL` with non-null-preserving RHS
  //    projections (`1 AS c`, `COALESCE(q.px, -1)`, `q.px IS NULL`, and
  //    `10 / COALESCE(q.px, 0)`) must emit NULLs (and never fault) on
  //    unmatched left rows.
  {
    ASSERT_TRUE(
        sess->Execute("CREATE TABLE asof_c2_l (id INT PRIMARY KEY, k INT, ts INT)")
            .ok());
    ASSERT_TRUE(
        sess->Execute("CREATE TABLE asof_c2_r (id INT PRIMARY KEY, k INT, ts INT, px INT)")
            .ok());
    ASSERT_TRUE(
        sess->Execute("INSERT INTO asof_c2_l VALUES (1, 1, 10), (2, 1, 50), (3, 99, 100)")
            .ok());
    ASSERT_TRUE(
        sess->Execute("INSERT INTO asof_c2_r VALUES (1, 1, 20, 5)").ok());

    const auto rows = ExecRows(
        sess.get(),
        "SELECT l.id, r.c, r.p, r.isn, r.div_val "
        "FROM asof_c2_l l LEFT JOIN LATERAL ("
        "  SELECT 1 AS c, COALESCE(q.px, -1) AS p, (q.px IS NULL) AS isn, "
        "         (10 / COALESCE(q.px, 0)) AS div_val "
        "  FROM asof_c2_r q "
        "  WHERE q.k = l.k AND q.ts <= l.ts "
        "  ORDER BY q.ts DESC LIMIT 1"
        ") r ON true ORDER BY l.id");
    ASSERT_EQ(rows.size(), 3u);
    // Row 1 (ts=10 < 20): unmatched -> ALL 4 RHS columns must be NULL.
    EXPECT_TRUE(rows[0][1].IsNull());
    EXPECT_TRUE(rows[0][2].IsNull());
    EXPECT_TRUE(rows[0][3].IsNull());
    EXPECT_TRUE(rows[0][4].IsNull());
    // Row 2 (ts=50 >= 20): matched px=5 -> (1, 5, false, 2).
    EXPECT_EQ(rows[1][1].GetInt4(), 1);
    EXPECT_EQ(rows[1][2].GetInt4(), 5);
    EXPECT_EQ(rows[1][3].GetBool(), false);
    EXPECT_EQ(rows[1][4].GetInt4(), 2);
    // Row 3 (k=99): unmatched -> ALL 4 RHS columns must be NULL.
    EXPECT_TRUE(rows[2][1].IsNull());
    EXPECT_TRUE(rows[2][2].IsNull());
    EXPECT_TRUE(rows[2][3].IsNull());
    EXPECT_TRUE(rows[2][4].IsNull());
  }

  // 3. Important #1: Empty left input must NOT evaluate RHS filters (e.g.
  //    `1 / 0 = 1`), and nested depth-2 correlated outer refs inside `base_rhs`
  //    must resolve cleanly without crashing or mis-indexing `outer_slot_stack`.
  {
    ASSERT_TRUE(
        sess->Execute("CREATE TABLE asof_i1_empty (k INT, ts INT)").ok());
    ASSERT_TRUE(
        sess->Execute("CREATE TABLE asof_i1_outer (g INT PRIMARY KEY, min_px INT)")
            .ok());
    ASSERT_TRUE(
        sess->Execute("INSERT INTO asof_i1_outer VALUES (1, 4), (2, 10)").ok());

    // 3a. Empty left with division-by-zero pure RHS filter.
    const auto empty_rows = ExecRows(
        sess.get(),
        "SELECT l.k, r.px FROM asof_i1_empty l LEFT JOIN LATERAL ("
        "  SELECT q.px FROM asof_c2_r q "
        "  WHERE q.k = l.k AND q.ts <= l.ts AND (1 / 0 = 1) "
        "  ORDER BY q.ts DESC LIMIT 1"
        ") r ON true");
    EXPECT_TRUE(empty_rows.empty());

    // 3b. Depth-2 correlated reference (`o.min_px`) inside `base_rhs` of an
    //     As-Of `LATERAL` subquery.
    const auto nested_rows = ExecRows(
        sess.get(),
        "SELECT o.g, ("
        "  SELECT COUNT(*) FROM asof_c2_l l JOIN LATERAL ("
        "    SELECT q.px FROM asof_c2_r q "
        "    WHERE q.k = l.k AND q.ts <= l.ts AND q.px >= o.min_px "
        "    ORDER BY q.ts DESC LIMIT 1"
        "  ) r ON true"
        ") AS cnt FROM asof_i1_outer o ORDER BY o.g");
    ASSERT_EQ(nested_rows.size(), 2u);
    EXPECT_EQ(nested_rows[0][1].GetInt8(), 1);
    EXPECT_EQ(nested_rows[1][1].GetInt8(), 0);
  }

  // 4. Materialized-build `HashJoin` with a probe subtree reading a `CTE_SCAN`
  //    under `enable_aqe = on` and `DOP = 4`.
  {
    ASSERT_TRUE(sess->Execute("SET enable_aqe = on").ok());
    ASSERT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = 4").ok());
    const auto cte_rows = ExecRows(
        sess.get(),
        "WITH c1 AS MATERIALIZED (SELECT id, k FROM asof_c2_l), "
        "     c2 AS MATERIALIZED (SELECT id, k, px FROM asof_c2_r) "
        "SELECT c1.id, c2.px FROM c1 JOIN c2 ON c1.k = c2.k ORDER BY c1.id");
    ASSERT_EQ(cte_rows.size(), 2u);
    EXPECT_EQ(cte_rows[0][0].GetInt4(), 1);
    EXPECT_EQ(cte_rows[1][0].GetInt4(), 2);
  }

  // 5. Important #3: `PhysicalIndexScan` with a scalar `InitPlan` bound must
  //    NOT double-count the `InitPlan` table scan's RocksDB `storage_bytes_read`
  //    into the outer `IndexScan` line.
  {
    ASSERT_TRUE(
        sess->Execute("CREATE TABLE prof_big (id INT PRIMARY KEY, body TEXT)")
            .ok());
    ASSERT_TRUE(
        sess->Execute("INSERT INTO prof_big "
                      "SELECT g, repeat('X', 300) || g::TEXT "
                      "FROM generate_series(1, 1000) AS g")
            .ok());
    ASSERT_TRUE(sess->Execute("ANALYZE prof_big").ok());

    const std::string exp = ExplainText(
        sess.get(),
        "SELECT id FROM prof_big WHERE id = (SELECT MAX(id) FROM prof_big)",
        /*analyze=*/true, /*buffers=*/true);
    // Find the outer `IndexScan on prof_big` line (first occurrence before
    // `InitPlan`). Its `read=` must be tiny (< 10kB), whereas the InitPlan
    // full-table scan reads > 300kB.
    const size_t idx_pos = exp.find("IndexScan on prof_big");
    ASSERT_NE(idx_pos, std::string::npos) << exp;
    const size_t idx_end = exp.find('\n', idx_pos);
    const std::string idx_line = exp.substr(
        idx_pos, idx_end == std::string::npos ? std::string::npos
                                              : idx_end - idx_pos);
    EXPECT_NE(idx_line.find("(storage:"), std::string::npos) << idx_line;
    EXPECT_EQ(idx_line.find("kB"), std::string::npos)
        << "Outer point IndexScan should not include InitPlan scan KB: "
        << idx_line << "\nFull plan:\n"
        << exp;
  }

  // Whole-branch cleanup verification:
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_EQ(db->memory_pool()->ActiveSpillableGroups(), 0u);
}

TEST(RangeAsOfJoinRfTest, ZeroAllocCompositeRuntimeFilterAndInljEndToEnd) {
  // 1. Zero-allocation `FilterChunkComposite()` across BOTH the stack-allocated
  //    `<= 16` column path and the `> 16` fallback path, covering exact IN-list
  //    mode, Bloom mode (> kMaxExactRfKeys), non-contiguous `probe_col_indices`,
  //    input `SelectionVector`, and NULL cells.
  {
    RootMemoryPool mem_mgr;

    // 1a. Stack path (3 non-contiguous probe columns out of 5, Bloom mode with
    //     200 distinct tuples + input SelectionVector + NULL cells).
    const std::vector<LogicalType> k3_types{LogicalType{TypeId::INT4},
                                            LogicalType{TypeId::INT4},
                                            LogicalType{TypeId::TEXT}};
    RuntimeFilterState bloom_rf(21, k3_types, &mem_mgr);
    RowLayout k3_lay(k3_types);
    TupleDataCollection k3_tc(k3_lay);
    DataChunk bchunk;
    bchunk.Initialize(k3_types, 200);
    for (int32_t i = 0; i < 200; ++i) {
      bchunk.data(0).SetInt4(i, i);
      bchunk.data(1).SetInt4(i, i * 10);
      bchunk.data(2).SetValue(i, Value::MakeText("k_" + std::to_string(i)));
    }
    bchunk.SetCardinality(200);
    k3_tc.AppendChunk(bchunk);

    const std::vector<size_t> bcols{0u, 1u, 2u};
    bloom_rf.BuildCompositeFromInMemoryBuild(k3_lay, k3_tc, bcols, 200, 200,
                                             {false, false, false}, 3,
                                             kDefaultWorkMemBytes);
    EXPECT_FALSE(bloom_rf.exact_in_list_enabled);
    EXPECT_TRUE(bloom_rf.bloom.enabled());

    // Probe chunk has 5 columns; composite key sits at non-contiguous [4, 1, 3].
    const std::vector<LogicalType> p5_types{
        LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4},
        LogicalType{TypeId::INT4}, LogicalType{TypeId::TEXT},
        LogicalType{TypeId::INT4}};
    DataChunk pchunk;
    pchunk.Initialize(p5_types, 6);
    // Row 0: (42, 420, "k_42") -> HIT
    pchunk.data(4).SetInt4(0, 42);
    pchunk.data(1).SetInt4(0, 420);
    pchunk.data(3).SetValue(0, Value::MakeText("k_42"));
    // Row 1: (42, 430, "k_42") -> cross-pair MISS
    pchunk.data(4).SetInt4(1, 42);
    pchunk.data(1).SetInt4(1, 430);
    pchunk.data(3).SetValue(1, Value::MakeText("k_42"));
    // Row 2: (NULL, 100, "k_10") -> NULL MISS
    pchunk.data(4).SetNull(2);
    pchunk.data(1).SetInt4(2, 100);
    pchunk.data(3).SetValue(2, Value::MakeText("k_10"));
    // Row 3: (199, 1990, "k_199") -> HIT (excluded by in_sel below)
    pchunk.data(4).SetInt4(3, 199);
    pchunk.data(1).SetInt4(3, 1990);
    pchunk.data(3).SetValue(3, Value::MakeText("k_199"));
    // Row 4: (7, 70, "k_7") -> HIT
    pchunk.data(4).SetInt4(4, 7);
    pchunk.data(1).SetInt4(4, 70);
    pchunk.data(3).SetValue(4, Value::MakeText("k_7"));
    // Row 5: (7, 70, NULL) -> NULL MISS
    pchunk.data(4).SetInt4(5, 7);
    pchunk.data(1).SetInt4(5, 70);
    pchunk.data(3).SetNull(5);
    pchunk.SetCardinality(6);

    SelectionVector in_sel;
    in_sel.indices = {0u, 1u, 2u, 4u, 5u};
    SelectionVector out_sel;
    std::string scratch;
    const std::vector<uint32_t> pcols{4u, 1u, 3u};
    const size_t hits = bloom_rf.FilterChunkComposite(pchunk, pcols, &in_sel,
                                                      in_sel.size(), &out_sel,
                                                      &scratch);
    ASSERT_GE(hits, 2u);
    EXPECT_TRUE(std::find(out_sel.indices.begin(), out_sel.indices.end(), 0u) !=
                out_sel.indices.end());
    EXPECT_TRUE(std::find(out_sel.indices.begin(), out_sel.indices.end(), 4u) !=
                out_sel.indices.end());
    // NULL rows (2, 5) and excluded row (3) MUST never pass.
    EXPECT_TRUE(std::find(out_sel.indices.begin(), out_sel.indices.end(), 2u) ==
                out_sel.indices.end());
    EXPECT_TRUE(std::find(out_sel.indices.begin(), out_sel.indices.end(), 3u) ==
                out_sel.indices.end());
    EXPECT_TRUE(std::find(out_sel.indices.begin(), out_sel.indices.end(), 5u) ==
                out_sel.indices.end());

    // 1b. Wide key path (`k = 18 > 16`, heap pointer-vector fallback) in exact
    //     IN-list mode with zero cross-pair false positives.
    constexpr size_t kWideCols = 18;
    std::vector<LogicalType> wide_types(kWideCols, LogicalType{TypeId::INT4});
    RuntimeFilterState wide_rf(22, wide_types, &mem_mgr);
    RowLayout wide_lay(wide_types);
    TupleDataCollection wide_tc(wide_lay);
    DataChunk wide_build;
    wide_build.Initialize(wide_types, 2);
    for (size_t c = 0; c < kWideCols; ++c) {
      wide_build.data(c).SetInt4(0, static_cast<int32_t>(c + 1));
      wide_build.data(c).SetInt4(1, static_cast<int32_t>(c + 101));
    }
    wide_build.SetCardinality(2);
    wide_tc.AppendChunk(wide_build);

    std::vector<size_t> wide_bcols(kWideCols);
    std::vector<uint32_t> wide_pcols(kWideCols);
    std::vector<bool> wide_ns(kWideCols, false);
    for (size_t c = 0; c < kWideCols; ++c) {
      wide_bcols[c] = c;
      wide_pcols[c] = static_cast<uint32_t>(c);
    }
    wide_rf.BuildCompositeFromInMemoryBuild(wide_lay, wide_tc, wide_bcols, 2, 2,
                                            wide_ns, kWideCols,
                                            kDefaultWorkMemBytes);
    EXPECT_TRUE(wide_rf.exact_in_list_enabled);

    DataChunk wide_probe;
    wide_probe.Initialize(wide_types, 3);
    for (size_t c = 0; c < kWideCols; ++c) {
      wide_probe.data(c).SetInt4(0, static_cast<int32_t>(c + 1));    // hit
      wide_probe.data(c).SetInt4(1, static_cast<int32_t>(c + 1));    // miss at c=17
      wide_probe.data(c).SetInt4(2, static_cast<int32_t>(c + 101));  // hit
    }
    wide_probe.data(kWideCols - 1).SetInt4(1, 999);
    wide_probe.SetCardinality(3);

    out_sel.clear();
    const size_t wide_hits = wide_rf.FilterChunkComposite(
        wide_probe, wide_pcols, nullptr, 3, &out_sel, &scratch);
    ASSERT_EQ(wide_hits, 2u);
    EXPECT_EQ(out_sel.indices[0], 0u);
    EXPECT_EQ(out_sel.indices[1], 2u);
  }

  // 2. End-to-end SQL verification of RuntimeFilter pushdown through
  //    `PhysicalIndexNestedLoopJoin` across `INNER`, `LEFT`, `SEMI`, and `ANTI`
  //    joins (checking exact result parity between RF enabled and disabled).
  TempDbDir dir("rocksql_inlj_rf_e2e");
  DbConfig cfg;
  cfg.data_dir = dir.path().string();
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE rf_o (id INT PRIMARY KEY, k INT, grp INT)")
          .ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE rf_i (k INT PRIMARY KEY, tag INT, val INT)")
          .ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE rf_dim (tag INT PRIMARY KEY, lbl TEXT)")
          .ok());

  ASSERT_TRUE(
      sess->Execute("INSERT INTO rf_o "
                    "SELECT g, g, g % 10 FROM generate_series(1, 400) AS g")
          .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO rf_i "
                    "SELECT g, g % 20, g * 3 FROM generate_series(1, 300) AS g")
          .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO rf_dim VALUES (3, 'a'), (7, 'b')").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE rf_o").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE rf_i").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE rf_dim").ok());

  const std::vector<std::string> queries{
      // INNER INLJ probe below HashJoin on inner column `i.tag`:
      "SELECT o.id, i.val, d.lbl "
      "FROM rf_o o INNER JOIN rf_i i ON o.k = i.k "
      "INNER JOIN rf_dim d ON i.tag = d.tag "
      "ORDER BY o.id",
      // LEFT INLJ below HashJoin on outer column `o.grp` (must preserve
      // unmatched outer rows with NULL inner columns!):
      "SELECT o.id, i.val "
      "FROM rf_o o LEFT JOIN rf_i i ON o.k = i.k "
      "INNER JOIN rf_dim d ON o.grp = d.tag "
      "ORDER BY o.id",
      // SEMI INLJ below HashJoin on outer column:
      "SELECT o.id "
      "FROM rf_o o INNER JOIN rf_dim d ON o.grp = d.tag "
      "WHERE EXISTS (SELECT 1 FROM rf_i i WHERE i.k = o.k) "
      "ORDER BY o.id",
      // ANTI INLJ below HashJoin on outer column:
      "SELECT o.id "
      "FROM rf_o o INNER JOIN rf_dim d ON o.grp = d.tag "
      "WHERE NOT EXISTS (SELECT 1 FROM rf_i i WHERE i.k = o.k) "
      "ORDER BY o.id",
  };

  for (const std::string& sql : queries) {
    ASSERT_TRUE(sess->Execute("SET enable_runtime_filter = off").ok());
    const auto baseline = ExecRows(sess.get(), sql);

    ASSERT_TRUE(sess->Execute("SET enable_runtime_filter = on").ok());
    const auto with_rf = ExecRows(sess.get(), sql);

    EXPECT_EQ(with_rf, baseline) << "Mismatch on SQL: " << sql;
    EXPECT_FALSE(with_rf.empty()) << "Expected non-empty rows for: " << sql;
  }
}

}  // namespace
}  // namespace rocksql
