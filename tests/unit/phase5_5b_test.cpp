// =============================================================================
// tests/unit/phase5_5b_test.cpp — Phase 5.5b Unit Tests
// =============================================================================
//
// Exercises all Phase 5.5b Executor v2 capabilities:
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
#include <vector>

#include "common/config.hpp"
#include "common/value.hpp"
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

TEST(Phase55bTest, RangeJoinSingleIneqIntervalEquiBandSpillAndParallelParity) {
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
    EXPECT_EQ(db->memory_manager()->CurrentBytes(), 0u);

    // Spilled (`work_mem = '64KB'`, `DOP = 0`): exercises multi-block spill!
    ASSERT_TRUE(sess->Execute("SET work_mem = '64KB'").ok());
    auto actual_spill = ExecRows(sess.get(), sql);
    ExpectRowsEqual(std::string(label) + "_spilled", expected, actual_spill);
    EXPECT_EQ(db->memory_manager()->CurrentBytes(), 0u);

    // Parallel probe (`work_mem = '64MB'`, `DOP = 4`): exercises parallel probe!
    ASSERT_TRUE(sess->Execute("SET work_mem = '64MB'").ok());
    ASSERT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = 4").ok());
    auto actual_par = ExecRows(sess.get(), sql);
    ExpectRowsEqual(std::string(label) + "_parallel", expected, actual_par);
    EXPECT_EQ(db->memory_manager()->CurrentBytes(), 0u);
    EXPECT_EQ(db->memory_manager()->ActiveSpillableTrackers(), 0u);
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
  EXPECT_EQ(db->memory_manager()->CurrentBytes(), 0u);
  EXPECT_EQ(db->memory_manager()->ActiveSpillableTrackers(), 0u);
}

}  // namespace
}  // namespace rocksql
