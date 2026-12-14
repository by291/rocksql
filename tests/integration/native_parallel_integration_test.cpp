// =============================================================================
// tests/integration/native_parallel_integration_test.cpp — Integration
// =============================================================================
//
// End-to-end embedded SQL integration tests for native parallel execution:
// Native `GlobalSourceState` / `PhysicalSource` / `PhysicalOperator` /
// `PhysicalSink` Parallel Interfaces, Full-Operator Parallelism & OLTP
// Protection Guardrails G1/G2):
//   1. Parallel `PhysicalIndexScan` (large `IN >= 256`, coalesced multi-range,
//      wide multi-SST PK & secondary-index range via `CollectRangeSplitKeys`),
//      full `preserve_order` closure (`Sort` elision, `StreamAgg`,
//      `SortedDistinct`, `MergeJoin`, `Index-Only MIN/MAX`), and G1 OLTP
//      sequential guardrails (single PK lookup, small `IN`, narrow range).
//   2. Parallel post-breaker sources (`HashAggSource` in-memory & spilled,
//      `DistinctSource`, exact-order `SortSource`, `UnionSink`/`UnionSource`,
//      `CteMaterializeSink`, and partition-sharded `PhysicalWindowOperator`
//      vs 1-giant-partition collapse & unpartitioned window), plus unified
//      AQE-4 / G1 & G2 `< min_parallel_rows` sequential gating.
//   3. Spilled Grace-Hash `HashJoin` partition-parallel probe & concurrent
//      partition-pair drain across all join types (`INNER`, `LEFT`, `RIGHT`,
//      `FULL`, `SEMI`, `ANTI`, `MARK`, `SINGLE`), streaming portal early close,
//      and `db->memory_pool()->QueryCurrentBytes() == 0`.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <rocksdb/options.h>

#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/rocks_engine_test_access.hpp"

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

std::string ExplainText(Session& sess, std::string_view sql) {
  QueryResult qr = ExecQuery(sess, sql);
  std::string out;
  for (const auto& row : qr.rows) {
    if (!row.empty() && !row[0].IsNull()) {
      out += row[0].ToPgText();
      out.push_back('\n');
    }
  }
  return out;
}

std::vector<std::string> RowsToText(const std::vector<std::vector<Value>>& rows,
                                    bool sort_rows = false) {
  std::vector<std::string> out;
  out.reserve(rows.size());
  for (const auto& r : rows) {
    std::string line;
    for (size_t i = 0; i < r.size(); ++i) {
      if (i > 0) {
        line.push_back('|');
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

void ExpectParallelEqualsSequential(Session& sess, std::string_view sql,
                                    bool ordered = false) {
  ExecOk(sess, "SET max_parallel_workers_per_gather = 0");
  auto seq_rows = RowsToText(ExecQuery(sess, sql).rows, !ordered);

  ExecOk(sess, "SET max_parallel_workers_per_gather = 4");
  auto par_rows = RowsToText(ExecQuery(sess, sql).rows, !ordered);

  EXPECT_EQ(par_rows, seq_rows) << "Mismatch for SQL:\n" << sql;
}

// =============================================================================
// 1. Parallel `PhysicalIndexScan`, `preserve_order` Closure & G1 OLTP Guards
// =============================================================================

TEST(NativeParallelIntegrationTest,
     ParallelIndexScanLargeInMultiRangeOrderPreservationAndG1Guards) {
  ScopedDbDir dir("rocksql_p5_4a_int_idx");
  auto db = OpenDb(dir.str(), /*max_parallel_workers=*/4);
  ASSERT_NE(db, nullptr);

  Session sess(db.get());
  ExecOk(sess,
         "CREATE TABLE idx_t ("
         "  id INT PRIMARY KEY,"
         "  grp INT NOT NULL,"
         "  val INT NOT NULL"
         ")");

  // Disable auto-compaction during bulk batch inserts so flushed L0 SSTs stay
  // distinct across PK keyspace boundaries (testing `CollectRangeSplitKeys`).
  ASSERT_TRUE(RocksEngineTestAccess::Db(db->engine())
                  ->SetOptions(RocksEngineTestAccess::CfData(db->engine()),
                               {{"disable_auto_compactions", "true"}})
                  .ok());

  for (int batch = 0; batch < 4; ++batch) {
    const int lo = batch * 1500 + 1;
    const int hi = (batch + 1) * 1500;
    ExecOk(sess, "INSERT INTO idx_t SELECT g, g, g * 5 FROM generate_series(" +
                     std::to_string(lo) + ", " + std::to_string(hi) + ") AS g");
    rocksdb::FlushOptions fopts;
    fopts.wait = true;
    ASSERT_TRUE(RocksEngineTestAccess::Db(db->engine())
                    ->Flush(fopts, RocksEngineTestAccess::CfData(db->engine()))
                    .ok());
  }

  ExecOk(sess, "CREATE INDEX idx_t_grp ON idx_t(grp)");
  ExecOk(sess, "ANALYZE idx_t");

  // 1a. OLTP Protection Guardrail G1: single PK point lookup and small `IN`
  //     list MUST remain strictly sequential (zero `workers=` telemetry).
  {
    const std::string ex_pt = ExplainText(
        sess, "EXPLAIN ANALYZE SELECT id, val FROM idx_t WHERE id = 42");
    EXPECT_EQ(ex_pt.find("workers="), std::string::npos) << ex_pt;

    const std::string ex_small_in =
        ExplainText(sess,
                    "EXPLAIN ANALYZE SELECT id, val FROM idx_t WHERE id IN (1, "
                    "10, 100, 1000)");
    EXPECT_EQ(ex_small_in.find("workers="), std::string::npos) << ex_small_in;
  }

  // 1b. Large `IN` (`>= 256` keys) point lookup parallelizes and matches seq.
  {
    std::string in_list;
    for (int i = 1; i <= 320; ++i) {
      if (i > 1) {
        in_list += ", ";
      }
      in_list += std::to_string(i * 15);
    }
    const std::string sql =
        "SELECT SUM(val), COUNT(*) FROM idx_t WHERE id IN (" + in_list + ")";
    ExecOk(sess, "SET enable_seqscan = off");
    const std::string ex = ExplainText(sess, "EXPLAIN ANALYZE " + sql);
    EXPECT_NE(ex.find("IndexScan"), std::string::npos) << ex;
    EXPECT_NE(ex.find("workers="), std::string::npos) << ex;
    ExpectParallelEqualsSequential(sess, sql, /*ordered=*/false);
    ExecOk(sess, "SET enable_seqscan = on");
  }

  // 1c. Wide multi-SST PK range scan + coalesced multi-range `OR` scan.
  {
    ExecOk(sess, "SET enable_seqscan = off");
    const std::string wide_pk_sql =
        "SELECT SUM(val), COUNT(*) FROM idx_t WHERE id BETWEEN 200 AND 5800";
    const std::string ex_wide =
        ExplainText(sess, "EXPLAIN ANALYZE " + wide_pk_sql);
    EXPECT_NE(ex_wide.find("IndexScan"), std::string::npos) << ex_wide;
    EXPECT_NE(ex_wide.find("workers="), std::string::npos) << ex_wide;
    ExpectParallelEqualsSequential(sess, wide_pk_sql, /*ordered=*/false);

    const std::string multi_or_sql =
        "SELECT SUM(val), COUNT(*) FROM idx_t "
        "WHERE (grp BETWEEN 100 AND 400) "
        "   OR (grp BETWEEN 2000 AND 2300) "
        "   OR (grp BETWEEN 4500 AND 4800)";
    const std::string ex_or =
        ExplainText(sess, "EXPLAIN ANALYZE " + multi_or_sql);
    EXPECT_NE(ex_or.find("IndexScan"), std::string::npos) << ex_or;
    EXPECT_NE(ex_or.find("workers="), std::string::npos) << ex_or;
    ExpectParallelEqualsSequential(sess, multi_or_sql, /*ordered=*/false);
    ExecOk(sess, "SET enable_seqscan = on");
  }

  // 1d. `preserve_order` closure: `ORDER BY` elision, `StreamAgg`,
  //     `SortedDistinct`, and `Index-Only MIN/MAX` stay exact under DOP=4.
  {
    ExecOk(sess, "SET enable_seqscan = off");
    ExpectParallelEqualsSequential(
        sess,
        "SELECT grp, val FROM idx_t WHERE grp BETWEEN 500 AND 5500 "
        "ORDER BY grp DESC",
        /*ordered=*/true);
    ExpectParallelEqualsSequential(
        sess,
        "SELECT grp, SUM(val) FROM idx_t WHERE grp BETWEEN 500 AND 2500 "
        "GROUP BY grp ORDER BY grp",
        /*ordered=*/true);
    ExpectParallelEqualsSequential(
        sess,
        "SELECT DISTINCT grp FROM idx_t WHERE grp BETWEEN 500 AND 2500 "
        "ORDER BY grp",
        /*ordered=*/true);
    ExpectParallelEqualsSequential(sess, "SELECT MIN(grp), MAX(grp) FROM idx_t",
                                   /*ordered=*/true);
    ExecOk(sess, "SET enable_seqscan = on");
  }

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

// =============================================================================
// 2. Parallel Post-Breaker Sources, Union, CTE, Window & G1/G2 AQE-4 Gating
// =============================================================================

TEST(NativeParallelIntegrationTest,
     ParallelPostBreakerSourcesUnionCteWindowAndAqe4Threshold) {
  ScopedDbDir dir("rocksql_p5_4a_int_post");
  auto db = OpenDb(dir.str(), /*max_parallel_workers=*/4);
  ASSERT_NE(db, nullptr);

  Session sess(db.get());
  ExecOk(sess,
         "CREATE TABLE big_t ("
         "  id INT PRIMARY KEY,"
         "  grp INT NOT NULL,"
         "  const_grp INT NOT NULL,"
         "  val INT NOT NULL"
         ")");
  // 8192 rows (> default `min_parallel_rows = 4096.0`) across 128 groups.
  ExecOk(sess,
         "INSERT INTO big_t "
         "SELECT g, (g - 1) % 128, 1, (g % 97) - 40 "
         "FROM generate_series(1, 8192) AS g");
  ExecOk(sess, "ANALYZE big_t");

  // 2a. Large `HashAggSource` (8192 groups >= 4096) parallelizes consumer stage
  //     (in-memory AND spilled under `work_mem = '64KB'`), while small 64-group
  //     `HashAggSource` triggers AQE-4 / G1 sequential gating (`dop-adjusted`).
  //     Use `GROUP BY id + 0` so CBO chooses `HashAgg` rather than PK `StreamAgg`.
  {
    const std::string big_agg_sql =
        "SELECT SUM(s), COUNT(*) FROM ("
        "  SELECT id + 0 AS k, SUM(val) AS s FROM big_t GROUP BY id + 0"
        ") sub";
    const std::string ex_big =
        ExplainText(sess, "EXPLAIN ANALYZE " + big_agg_sql);
    EXPECT_NE(ex_big.find("HashAgg"), std::string::npos) << ex_big;
    EXPECT_NE(ex_big.find("workers="), std::string::npos) << ex_big;
    ExpectParallelEqualsSequential(sess, big_agg_sql, /*ordered=*/false);

    ExecOk(sess, "SET work_mem = '64KB'");
    ExpectParallelEqualsSequential(sess, big_agg_sql, /*ordered=*/false);
    ExecOk(sess, "RESET work_mem");

    const std::string small_agg_sql =
        "SELECT SUM(s), COUNT(*) FROM ("
        "  SELECT grp, SUM(val) AS s FROM big_t WHERE grp < 64 GROUP BY grp"
        ") sub";
    const std::string ex_small =
        ExplainText(sess, "EXPLAIN ANALYZE " + small_agg_sql);
    EXPECT_NE(ex_small.find("dop-adjusted"), std::string::npos) << ex_small;
    ExpectParallelEqualsSequential(sess, small_agg_sql, /*ordered=*/false);
  }

  // 2b. Large `DistinctSource` (8192 rows >= 4096) -> outer aggregate.
  {
    const std::string dist_sql =
        "SELECT COUNT(*), SUM(val) FROM ("
        "  SELECT DISTINCT id, val FROM big_t"
        ") d";
    ExpectParallelEqualsSequential(sess, dist_sql, /*ordered=*/false);
  }

  // 2c. Exact-order parallel `SortSource` (`ORDER BY grp, id`).
  {
    const std::string sort_sql =
        "SELECT grp, id, val FROM big_t ORDER BY grp ASC, id DESC";
    const std::string ex_sort =
        ExplainText(sess, "EXPLAIN ANALYZE " + sort_sql);
    EXPECT_NE(ex_sort.find("workers="), std::string::npos) << ex_sort;
    ExpectParallelEqualsSequential(sess, sort_sql, /*ordered=*/true);
  }

  // 2d. Partition-sharded parallel `PhysicalWindowOperator` (128 partitions),
  //     1-giant-partition collapse (`PARTITION BY const_grp`), and unpartitioned
  //     `OVER (ORDER BY id)`.
  {
    const std::string par_win_sql =
        "SELECT id, grp, "
        "       ROW_NUMBER() OVER (PARTITION BY grp ORDER BY id), "
        "       SUM(val) OVER (PARTITION BY grp ORDER BY id) "
        "FROM big_t "
        "ORDER BY id";
    const std::string ex_win =
        ExplainText(sess, "EXPLAIN ANALYZE " + par_win_sql);
    EXPECT_NE(ex_win.find("Window"), std::string::npos) << ex_win;
    EXPECT_NE(ex_win.find("workers="), std::string::npos) << ex_win;
    ExpectParallelEqualsSequential(sess, par_win_sql, /*ordered=*/true);

    // Single giant partition collapses cleanly to sequential.
    const std::string one_part_sql =
        "SELECT id, ROW_NUMBER() OVER (PARTITION BY const_grp ORDER BY id) "
        "FROM big_t ORDER BY id";
    ExpectParallelEqualsSequential(sess, one_part_sql, /*ordered=*/true);

    // Unpartitioned window stays strictly sequential and exact.
    const std::string unpart_sql =
        "SELECT id, SUM(val) OVER (ORDER BY id) FROM big_t ORDER BY id";
    ExpectParallelEqualsSequential(sess, unpart_sql, /*ordered=*/true);
  }

  // 2e. Parallel `UnionSink`/`UnionSource` and `CteMaterializeSink`.
  {
    const std::string union_sql =
        "SELECT SUM(val), COUNT(*) FROM ("
        "  SELECT id, val FROM big_t "
        "  UNION ALL "
        "  SELECT id + 10000, val FROM big_t"
        ") u";
    ExpectParallelEqualsSequential(sess, union_sql, /*ordered=*/false);

    const std::string cte_sql =
        "WITH c AS MATERIALIZED ("
        "  SELECT id, grp, val FROM big_t"
        ") "
        "SELECT COUNT(*), SUM(a.val + b.val) "
        "FROM c a JOIN c b ON a.id = b.id";
    ExpectParallelEqualsSequential(sess, cte_sql, /*ordered=*/false);
  }

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

// =============================================================================
// 3. Spilled Grace-Hash `HashJoin` Parallel Probe/Drain Parity & Zero Leaks
// =============================================================================

TEST(NativeParallelIntegrationTest,
     SpilledHashJoinAllJoinTypesParallelParityAndZeroLeaks) {
  ScopedDbDir dir("rocksql_p5_4a_int_hj");
  auto db = OpenDb(dir.str(), /*max_parallel_workers=*/4);
  ASSERT_NE(db, nullptr);

  Session sess(db.get());
  ExecOk(sess,
         "CREATE TABLE hj_l ("
         "  id INT PRIMARY KEY,"
         "  k INT,"
         "  pad TEXT NOT NULL"
         ")");
  ExecOk(sess,
         "CREATE TABLE hj_r ("
         "  id INT PRIMARY KEY,"
         "  k INT,"
         "  pad TEXT NOT NULL"
         ")");

  ExecOk(sess,
         "INSERT INTO hj_l "
         "SELECT g, CASE WHEN g % 37 = 0 THEN NULL ELSE g % 2500 END, "
         "       repeat('L', 40) || g::TEXT "
         "FROM generate_series(1, 4500) AS g");
  ExecOk(sess,
         "INSERT INTO hj_r "
         "SELECT g, CASE WHEN g % 41 = 0 THEN NULL ELSE (g + 300) % 2700 END, "
         "       repeat('R', 40) || g::TEXT "
         "FROM generate_series(1, 4800) AS g");
  ExecOk(sess, "ANALYZE hj_l");
  ExecOk(sess, "ANALYZE hj_r");

  ExecOk(sess, "SET enable_mergejoin = off");
  ExecOk(sess, "SET enable_nestloop = off");
  ExecOk(sess, "SET work_mem = '64KB'");

  const std::vector<std::string> queries = {
      // INNER with residual predicate
      "SELECT COUNT(*), SUM(l.id + r.id) FROM hj_l l "
      "INNER JOIN hj_r r ON l.k = r.k AND l.id <> r.id",
      // LEFT OUTER
      "SELECT COUNT(*), SUM(COALESCE(r.id, -1)) FROM hj_l l "
      "LEFT JOIN hj_r r ON l.k = r.k",
      // RIGHT OUTER
      "SELECT COUNT(*), SUM(COALESCE(l.id, -1)) FROM hj_l l "
      "RIGHT JOIN hj_r r ON l.k = r.k",
      // FULL OUTER
      "SELECT COUNT(*), SUM(COALESCE(l.id, 0) + COALESCE(r.id, 0)) "
      "FROM hj_l l FULL JOIN hj_r r ON l.k = r.k",
      // SEMI (`EXISTS`)
      "SELECT COUNT(*), SUM(l.id) FROM hj_l l "
      "WHERE EXISTS (SELECT 1 FROM hj_r r WHERE r.k = l.k)",
      // ANTI (`NOT EXISTS`)
      "SELECT COUNT(*), SUM(l.id) FROM hj_l l "
      "WHERE NOT EXISTS (SELECT 1 FROM hj_r r WHERE r.k = l.k)",
      // MARK (disjunctive `IN` decorrelates to `HashJoin [MARK]`)
      "SELECT COUNT(*), SUM(l.id) FROM hj_l l "
      "WHERE l.k IN (SELECT r.k FROM hj_r r) OR l.id <= 10",
      // SINGLE (correlated scalar subquery in projection decorrelates to
      // `HashJoin [SINGLE]`)
      "SELECT COUNT(*), SUM(COALESCE(s, -1)) FROM ("
      "  SELECT (SELECT r.id FROM hj_r r WHERE r.id = l.k) AS s FROM hj_l l"
      ") sub",
  };

  for (const std::string& sql : queries) {
    ExecOk(sess, "SET max_parallel_workers_per_gather = 4");
    const std::string ex = ExplainText(sess, "EXPLAIN ANALYZE " + sql);
    EXPECT_NE(ex.find("HashJoin"), std::string::npos) << ex;
    EXPECT_NE(ex.find("spill="), std::string::npos) << ex;
    EXPECT_NE(ex.find("workers="), std::string::npos) << ex;
    ExpectParallelEqualsSequential(sess, sql, /*ordered=*/false);
  }

  // Streaming portal with early close over spilled HashJoin leaks 0 bytes.
  {
    ExecOk(sess, "SET max_parallel_workers_per_gather = 4");
    ASSERT_TRUE(
        sess.Parse(
                "p54a_hj_stmt",
                "SELECT l.id, r.id FROM hj_l l FULL JOIN hj_r r ON l.k = r.k",
                {})
            .ok());
    ASSERT_TRUE(sess.BindText("p54a_hj_portal", "p54a_hj_stmt", {}).ok());
    auto fetch_res = sess.ExecutePortal("p54a_hj_portal", /*max_rows=*/50);
    ASSERT_TRUE(fetch_res.ok()) << fetch_res.status().message();
    EXPECT_EQ(fetch_res.value().rows.size(), 50u);
    EXPECT_TRUE(fetch_res.value().suspended);
    ASSERT_TRUE(sess.ClosePortal("p54a_hj_portal").ok());
    ASSERT_TRUE(sess.CloseStatement("p54a_hj_stmt").ok());
  }

  ExecOk(sess, "RESET work_mem");
  ExecOk(sess, "RESET enable_mergejoin");
  ExecOk(sess, "RESET enable_nestloop");
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

}  // namespace
}  // namespace rocksql
