// =============================================================================
// tests/integration/window_paged_spill_integration_test.cpp — Integration Tests
// =============================================================================
//
// End-to-end embedded SQL integration tests for paged window spill:
//   1. `ConcurrentSessionsCooperativeMemoryArbitration`:
//      4 concurrent `Session`s running heavy `Sort`, `HashAgg`, and `HashJoin`
//      under tight `DbConfig::max_query_memory_bytes = 12 MiB` (below the
//      14 MiB aggregate `4 x 3.5 MiB` session `work_mem`, leaving headroom under
//      unified `OlapCapBytes() = 9 MiB` for concurrent 16-way `SpillStream`
//      scratch buffers and `QueryResultSink`), verifying exact results,
//      cooperative spilling without starvation, and `QueryCurrentBytes() == 0`
//      + `ActiveSpillableGroups() == 0`.
//   2. `SuspendedPortalChunkMaterializationWireAndEofCleanup`:
//      In-txn streaming portal suspended -> materialized via interleaved DML
//      and GUC change (`MaterializeSuspendedInTxnPortals()`) -> streamed via
//      `ExecutePortalBatch()` (including non-UTC `TIMESTAMPTZ`) -> immediate
//      `QueryCurrentBytes() == 0` at EOF before `ClosePortal()`, and PG re-execute
//      returns 0 rows + `SELECT <N>`.
//   3. `OutOfCoreBlockPagedWindowSqlParityAndParallelSpill`:
//      Full SQL parity (`work_mem = '64KB'` vs `'64MB'`, both `DOP = 0` and
//      `DOP = 4` parallel `CloneForWorker()`) across partitioned sliding
//      `ROWS`, `GROUPS`, `RANGE` (`FLOAT8` with `NaN`/`Inf`/`NULL` + temporal
//      `DATE`), `EXCLUDE` (`CURRENT ROW`/`GROUP`/`TIES`), `LAG`/`LEAD`/
//      `FIRST_VALUE`/`LAST_VALUE`/`NTH_VALUE`, `STRING_AGG`/`MAX(wide_text)`,
//      plus `EXPLAIN ANALYZE` `spill=` verification and zero leaks.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "common/base/config.hpp"
#include "common/types/value.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/spill_engine.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "server/wire/wire_codec.hpp"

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

std::string ExplainAnalyzeText(Session* sess, std::string_view sql) {
  auto rows = ExecRows(sess, "EXPLAIN ANALYZE " + std::string(sql));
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
// 1. Concurrent Multi-Session Cooperative Memory Arbitration
// -----------------------------------------------------------------------------

TEST(WindowPagedSpillIntegrationTest,
     ConcurrentSessionsCooperativeMemoryArbitration) {
  TempDbDir dir("rocksql_p55a_int_arb");

  DbConfig cfg;
  cfg.data_dir = dir.path().string();
  // Tight 12 MiB unified global ceiling (`< 4 x 3.5 MiB = 14 MiB` aggregate
  // requested `work_mem`; `OlapCapBytes() = 9 MiB`), leaving room under unified
  // `total_tracked_bytes_` enforcement for concurrent 16-way `SpillStream`
  // scratch buffers (`<= 1 MiB` per active spilling sink) plus
  // non-spillable `QueryResultSink` output.
  cfg.max_query_memory_bytes = 12ULL * 1024ULL * 1024ULL;
  cfg.max_parallel_workers_per_gather = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();

  {
    auto seed = db->CreateSession();
    ASSERT_TRUE(seed->Execute("CREATE TABLE arb_a ("
                              "  id INT PRIMARY KEY, "
                              "  k INT NOT NULL, "
                              "  v INT NOT NULL, "
                              "  pad TEXT NOT NULL)")
                    .ok());
    ASSERT_TRUE(seed->Execute("CREATE TABLE arb_b ("
                              "  id INT PRIMARY KEY, "
                              "  k INT NOT NULL, "
                              "  v INT NOT NULL, "
                              "  pad TEXT NOT NULL)")
                    .ok());
    ASSERT_TRUE(
        seed->Execute(
                "INSERT INTO arb_a "
                "SELECT g, g % 1800, (g * 7) % 97, repeat('A', 600) || g::TEXT "
                "FROM generate_series(1, 4500) AS g")
            .ok());
    ASSERT_TRUE(seed->Execute("INSERT INTO arb_b "
                              "SELECT g, g % 1800, (g * 13) % 89, repeat('B', "
                              "600) || g::TEXT "
                              "FROM generate_series(1, 2500) AS g")
                    .ok());
    ASSERT_TRUE(seed->Execute("ANALYZE arb_a").ok());
    ASSERT_TRUE(seed->Execute("ANALYZE arb_b").ok());
  }

  // Capture exact single-session reference outputs for 4 distinct heavy queries.
  // Keep projected result sets compact (`<= ~43 KiB`) while operator working sets
  // exceed fair-share `work_mem` so cooperative spilling + 16-way `SpillStream`
  // scratch arbitration is exercised on every workload.
  const std::string q_sort =
      "SELECT id, k, v FROM arb_a ORDER BY pad DESC, id ASC LIMIT 1200";
  const std::string q_agg =
      "SELECT k, COUNT(*), SUM(v), LENGTH(MAX(pad)) "
      "FROM arb_a GROUP BY k ORDER BY k";
  const std::string q_join =
      "SELECT a.k, COUNT(*), SUM(a.v + b.v), LENGTH(MAX(a.pad || b.pad)) "
      "FROM arb_a a JOIN arb_b b ON a.k = b.k "
      "GROUP BY a.k ORDER BY a.k";
  const std::string q_dist =
      "SELECT COUNT(*) FROM (SELECT DISTINCT k, pad FROM arb_a) d";

  std::vector<std::vector<Value>> exp_sort;
  std::vector<std::vector<Value>> exp_agg;
  std::vector<std::vector<Value>> exp_join;
  std::vector<std::vector<Value>> exp_dist;
  {
    auto ref = db->CreateSession();
    ASSERT_TRUE(ref->Execute("SET work_mem = '3584KB'").ok());
    exp_sort = ExecRows(ref.get(), q_sort);
    exp_agg = ExecRows(ref.get(), q_agg);
    exp_join = ExecRows(ref.get(), q_join);
    exp_dist = ExecRows(ref.get(), q_dist);
  }
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_EQ(db->memory_pool()->ActiveSpillableGroups(), 0u);
  const uint64_t spill_before =
      db->spill_engine()->GetStats().total_spilled_bytes_raw;

  // Launch 4 concurrent sessions executing heavy Sort / HashAgg / HashJoin /
  // Distinct concurrently under the shared 12 MiB ceiling.
  const std::vector<
      std::pair<std::string, const std::vector<std::vector<Value>>*>>
      workloads = {
          {q_sort, &exp_sort},
          {q_agg, &exp_agg},
          {q_join, &exp_join},
          {q_dist, &exp_dist},
  };

  std::atomic<int> failures{0};
  std::mutex err_mu;
  std::string first_error;
  std::vector<std::thread> workers;
  workers.reserve(4);
  for (size_t tid = 0; tid < 4; ++tid) {
    workers.emplace_back([&, tid]() {
      auto record_err = [&](std::string msg) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (first_error.empty()) {
          first_error = std::move(msg);
        }
      };
      auto sess = db->CreateSession();
      auto set_res = sess->Execute("SET work_mem = '3584KB'");
      if (!set_res.ok()) {
        record_err("SET work_mem failed: " + set_res.status().message());
        ++failures;
        return;
      }

      for (int iter = 0; iter < 3; ++iter) {
        const auto& [sql, expected] =
            workloads[(tid + iter) % workloads.size()];
        auto res = sess->Execute(sql);
        if (!res.ok() || res.value().empty()) {
          std::string tier_diag;
          for (const auto& ts : db->memory_pool()->SnapshotTiers()) {
            tier_diag += " ";
            tier_diag += ts.name;
            tier_diag += "=" + std::to_string(ts.used_bytes) +
                         "(peak=" + std::to_string(ts.peak_bytes) +
                         ",lim=" + std::to_string(ts.limit_bytes) + ")";
          }
          record_err(
              "SQL failed (" + sql + "): " +
              (res.ok() ? std::string("empty result")
                        : res.status().message()) +
              " [" + tier_diag + " groups=" +
              std::to_string(db->memory_pool()->ActiveSpillableGroups()) + "]");
          ++failures;
          return;
        }
        if (res.value().back().rows != *expected) {
          record_err("Row mismatch (" + sql + "): got " +
                     std::to_string(res.value().back().rows.size()) +
                     " vs expected " + std::to_string(expected->size()));
          ++failures;
          return;
        }
      }
    });
  }

  for (std::thread& th : workers) {
    th.join();
  }

  EXPECT_EQ(failures.load(), 0) << first_error;
  EXPECT_GT(db->spill_engine()->GetStats().total_spilled_bytes_raw,
            spill_before);
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_EQ(db->memory_pool()->ActiveSpillableGroups(), 0u);
}

// -----------------------------------------------------------------------------
// 2. Suspended Portal Chunk Materialization, Wire TZ & Immediate EOF Cleanup
// -----------------------------------------------------------------------------

TEST(WindowPagedSpillIntegrationTest,
     SuspendedPortalChunkMaterializationWireAndEofCleanup) {
  TempDbDir dir("rocksql_p55a_int_portal");

  DbConfig cfg;
  cfg.data_dir = dir.path().string();
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();

  auto sess = db->CreateSession();
  ASSERT_TRUE(sess->Execute("CREATE TABLE p_items ("
                            "  id INT PRIMARY KEY, "
                            "  ts TIMESTAMPTZ NOT NULL, "
                            "  note TEXT NOT NULL)")
                  .ok());
  ASSERT_TRUE(
      sess->Execute(
              "INSERT INTO p_items "
              "SELECT g, TIMESTAMP WITH TIME ZONE '2025-06-15 00:00:00+00', "
              "       repeat('N', 300) || g::TEXT "
              "FROM generate_series(1, 60) AS g")
          .ok());

  ASSERT_TRUE(sess->Execute("SET TIME ZONE '+08:00'").ok());
  ASSERT_TRUE(sess->Execute("BEGIN").ok());

  ASSERT_TRUE(
      sess->Parse("ps1", "SELECT id, ts, note FROM p_items ORDER BY id", {})
          .ok());
  ASSERT_TRUE(sess->BindText("portal_tz", "ps1", {}).ok());

  // Fetch initial 10 rows -> live streaming portal suspends.
  uint64_t f1 = 0;
  wire_detail::PgWireBatchSink sink1;
  auto b1 = sess->ExecutePortalBatch("portal_tz", /*max_rows=*/10,
                                     /*is_first_batch=*/true, &f1, sink1);
  ASSERT_TRUE(b1.ok()) << b1.status().message();
  EXPECT_TRUE(b1.value().finished);
  EXPECT_TRUE(b1.value().suspended);
  EXPECT_EQ(f1, 10u);

  // Interleaved DML triggers `MaterializeSuspendedInTxnPortals()`.
  ASSERT_TRUE(sess->Execute("INSERT INTO p_items VALUES "
                            "(999, TIMESTAMP WITH TIME ZONE '2025-06-15 "
                            "00:00:00+00', 'extra')")
                  .ok());
  EXPECT_GT(db->memory_pool()->QueryCurrentBytes(), 0u);

  // Fetch remaining 50 rows directly from tracked chunks into PG Wire frames.
  uint64_t f2 = 0;
  bool first = true;
  std::string wire_tail;
  for (;;) {
    wire_detail::PgWireBatchSink sink2;
    auto b = sess->ExecutePortalBatch("portal_tz", /*max_rows=*/0, first, &f2,
                                      sink2);
    ASSERT_TRUE(b.ok()) << b.status().message();
    first = false;
    wire_tail.append(sink2.TakeWireBytes());
    if (b.value().finished) {
      EXPECT_FALSE(b.value().suspended);
      break;
    }
  }
  EXPECT_EQ(f2, 50u);
  // Verify `+08` timezone formatting (00:00:00+00 -> 08:00:00+08) and exact tag.
  EXPECT_NE(wire_tail.find("2025-06-15 08:00:00+08"), std::string::npos);
  EXPECT_NE(wire_tail.find("SELECT 60"), std::string::npos);

  // Immediately upon EOF (BEFORE `ClosePortal()`), RAM MUST drop to 0!
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

  // Re-executing the exhausted portal yields 0 rows + `SELECT 60`.
  uint64_t f3 = 0;
  wire_detail::PgWireBatchSink re_sink;
  auto re = sess->ExecutePortalBatch("portal_tz", /*max_rows=*/0,
                                     /*is_first_batch=*/true, &f3, re_sink);
  ASSERT_TRUE(re.ok()) << re.status().message();
  EXPECT_TRUE(re.value().finished);
  EXPECT_FALSE(re.value().suspended);
  EXPECT_EQ(f3, 0u);
  EXPECT_NE(re_sink.TakeWireBytes().find("SELECT 60"), std::string::npos);

  ASSERT_TRUE(sess->ClosePortal("portal_tz").ok());
  ASSERT_TRUE(sess->Execute("COMMIT").ok());
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

// -----------------------------------------------------------------------------
// 3. Out-of-Core Block-Paged Window SQL Parity (DOP=0 & DOP=4 Parallel Spill)
// -----------------------------------------------------------------------------

TEST(WindowPagedSpillIntegrationTest,
     OutOfCoreBlockPagedWindowSqlParityAndParallelSpill) {
  TempDbDir dir("rocksql_p55a_int_win");

  DbConfig cfg;
  cfg.data_dir = dir.path().string();
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();

  auto sess = db->CreateSession();
  ASSERT_TRUE(sess->Execute("CREATE TABLE p55a_win ("
                            "  id INT PRIMARY KEY, "
                            "  part_id INT NOT NULL, "
                            "  grp INT NOT NULL, "
                            "  f DOUBLE PRECISION, "
                            "  d DATE, "
                            "  val INT NOT NULL, "
                            "  tag TEXT NOT NULL, "
                            "  pad TEXT NOT NULL)")
                  .ok());

  // 4 partitions x 1,500 rows = 6,000 rows (~1.8 MiB total, ~450 KiB per
  // partition -> every partition spills under `work_mem = '64KB'` AND triggers
  // parallel partition-sharded `CloneForWorker()` under `DOP = 4`!).
  ASSERT_TRUE(
      sess->Execute("INSERT INTO p55a_win "
                    "SELECT g, (g % 4) + 1, (g / 4) % 300, "
                    "  CASE "
                    "    WHEN g % 23 = 0 THEN NULL "
                    "    WHEN g % 37 = 0 THEN 'NaN'::DOUBLE PRECISION "
                    "    WHEN g % 41 = 0 THEN 'Infinity'::DOUBLE PRECISION "
                    "    ELSE ((g / 4) % 300)::DOUBLE PRECISION * 0.5 "
                    "  END, "
                    "  CASE WHEN g % 19 = 0 THEN NULL ELSE DATE '2024-03-01' + "
                    "((g / 4) % 60) END, "
                    "  (g % 29) - 10, "
                    "  'k' || (g % 17)::TEXT, "
                    "  repeat(substr('ABCDEFGHIJKLMNOPQRSTUVWXYZ', (g % 26) + "
                    "1, 1), 240) || g::TEXT "
                    "FROM generate_series(1, 6000) AS g")
          .ok());

  // Window Group 1: deterministic unique `(part_id, grp, id)` ordering for
  // order-sensitive `ROWS`, `LAG`/`LEAD`, `FIRST/LAST/NTH_VALUE`, `STRING_AGG`,
  // and `MAX(wide_text)` across `DOP = 0` and `DOP = 4` parallel spill.
  const std::string q_sliding_rows =
      "SELECT id, "
      "  SUM(val) OVER (PARTITION BY part_id ORDER BY grp, id "
      "    ROWS BETWEEN 120 PRECEDING AND 120 FOLLOWING EXCLUDE CURRENT ROW), "
      "  MAX(pad) OVER (PARTITION BY part_id ORDER BY grp, id "
      "    ROWS BETWEEN 60 PRECEDING AND 60 FOLLOWING), "
      "  STRING_AGG(tag, '-') OVER (PARTITION BY part_id ORDER BY grp, id "
      "    ROWS BETWEEN 2 PRECEDING AND 2 FOLLOWING EXCLUDE CURRENT ROW), "
      "  LAG(val, 110, -5) OVER (PARTITION BY part_id ORDER BY grp, id), "
      "  LEAD(val, 110, -6) OVER (PARTITION BY part_id ORDER BY grp, id), "
      "  FIRST_VALUE(id) OVER (PARTITION BY part_id ORDER BY grp, id "
      "    ROWS BETWEEN 50 PRECEDING AND 50 FOLLOWING EXCLUDE CURRENT ROW), "
      "  LAST_VALUE(id) OVER (PARTITION BY part_id ORDER BY grp, id "
      "    ROWS BETWEEN 50 PRECEDING AND 50 FOLLOWING EXCLUDE NO OTHERS), "
      "  NTH_VALUE(id, 3) OVER (PARTITION BY part_id ORDER BY grp, id "
      "    ROWS BETWEEN 50 PRECEDING AND 50 FOLLOWING EXCLUDE CURRENT ROW) "
      "FROM p55a_win ORDER BY id";

  // Window Group 2: tie-rich `GROUPS` & `RANGE` (`NaN`/`Inf`/`NULL` + `DATE`)
  // with peer-order-invariant aggregates (`SUM`, `COUNT`, `MIN`, `MAX`) across
  // `EXCLUDE GROUP` / `EXCLUDE TIES` / `EXCLUDE CURRENT ROW`.
  const std::string q_groups_range =
      "SELECT id, "
      "  SUM(val) OVER (PARTITION BY part_id ORDER BY grp "
      "    GROUPS BETWEEN 2 PRECEDING AND 2 FOLLOWING EXCLUDE GROUP), "
      "  SUM(val) OVER (PARTITION BY part_id ORDER BY grp "
      "    GROUPS BETWEEN 2 PRECEDING AND 2 FOLLOWING EXCLUDE TIES), "
      "  MIN(id) OVER (PARTITION BY part_id ORDER BY grp "
      "    GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE CURRENT ROW), "
      "  SUM(val) OVER (PARTITION BY part_id ORDER BY f ASC NULLS FIRST "
      "    RANGE BETWEEN 4.0 PRECEDING AND 4.0 FOLLOWING), "
      "  COUNT(*) OVER (PARTITION BY part_id ORDER BY f DESC NULLS LAST "
      "    RANGE BETWEEN 4.0 PRECEDING AND 4.0 FOLLOWING EXCLUDE CURRENT ROW), "
      "  SUM(val) OVER (PARTITION BY part_id ORDER BY d ASC NULLS LAST "
      "    RANGE BETWEEN 3 PRECEDING AND 3 FOLLOWING) "
      "FROM p55a_win ORDER BY id";

  for (const auto& [label, sql] :
       std::vector<std::pair<std::string, std::string>>{
           {"sliding_rows_partitioned", q_sliding_rows},
           {"groups_range_partitioned", q_groups_range}}) {
    // Baseline: in-memory (`work_mem = '64MB'`, `DOP = 0`).
    ASSERT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = 0").ok());
    ASSERT_TRUE(sess->Execute("SET work_mem = '64MB'").ok());
    auto expected = ExecRows(sess.get(), sql);
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

    // Spilled sequential (`work_mem = '64KB'`, `DOP = 0`).
    ASSERT_TRUE(sess->Execute("SET work_mem = '64KB'").ok());
    auto spilled_seq = ExecRows(sess.get(), sql);
    ExpectRowsEqual(label + "_dop0_spilled", expected, spilled_seq);
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

    // Spilled parallel (`work_mem = '64KB'`, `DOP = 4` exercising
    // `PhysicalWindowOperator::CloneForWorker()` collision-free spill files!).
    ASSERT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = 4").ok());
    auto spilled_par = ExecRows(sess.get(), sql);
    ExpectRowsEqual(label + "_dop4_spilled", expected, spilled_par);
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

    // Verify `EXPLAIN ANALYZE` reports `spill=` on the spilled window query.
    const std::string plan = ExplainAnalyzeText(sess.get(), sql);
    EXPECT_NE(plan.find("spill="), std::string::npos) << label << "\n" << plan;
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  }
}

}  // namespace
}  // namespace rocksql
