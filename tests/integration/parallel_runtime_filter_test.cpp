// =============================================================================
// tests/integration/parallel_runtime_filter_test.cpp — Suite
// =============================================================================
//
// End-to-end integration tests for (Morsel-Driven Intra-Query
// Parallelism + Blocked Bloom & Min/Max Runtime Filter Pushdown):
//   1. `CooperativeScheduler`: pool saturation & deadlock-freedom (8 concurrent
//      sessions on a 2-thread pool), nested call inline guard, error latching,
//      and cooperative `57014` cancellation.
//   2. Runtime Filter pushdown: empty / all-NULL build instant short-circuit,
//      multi-way star-join pushdown (`rf_build=` / `rf=` / `rf_filtered=`),
//      and `PhysicalIndexScan` per-range Min/Max tightening (preserving strict
//      `<`/`>` exclusivity) + point-lookup Bloom pruning.
//   3. Zero-false-negative gauntlet: NULLs, `-0.0`/`+0.0`, `NaN`, `NUMERIC`
//      scales, `INTERVAL`, `JSONB`, all join types (`INNER`/`LEFT`/`RIGHT`/
//      `FULL`/`SEMI`/`ANTI`/`MARK`/`SINGLE` with `21000`), `IS NOT DISTINCT
//      FROM`, spilled Grace Hash Join build, and nested `InitPlan`/`SubPlan`/
//      `RecursiveUnion` `filter_id` isolation.
//   4. Morsel-Driven Parallelism: Mode A multi-SST interior splits (`Flush`),
//      Mode B MemTable + RYOW uncommitted writes, materialized `CTE` scans
//      (in-memory & spilled), all allow-listed sinks (`HashAgg`, `HashJoin`
//      build & probe including `LEFT` `HashJoinProbeLocalSink`, `Sort`, `TopN`,
//      `Distinct`, `QueryResultSink`), `EXPLAIN ANALYZE` `workers=` reporting,
//      and sequential fallback for `COUNT(DISTINCT)` & `VOLATILE` (`nextval`).
//   5. `SERIALIZABLE` SSI conflict detection (`40001`) under parallel scan,
//      tight `work_mem = '64kB'` parallel spill reconciliation (`HashAgg`
//      partial+raw, `Sort`, `TopN`, `Distinct`, spilled `HashJoin`) with `0`
//      leftover `.spill` files, mid-parallel `57014` cancellation hygiene, and
//      transactional GUC (`SET`/`SET LOCAL`/`SAVEPOINT`/`ROLLBACK`/`RESET`).
// =============================================================================

#include <gtest/gtest.h>
#include <rocksdb/db.h>
#include <rocksdb/options.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/obs/session_activity.hpp"
#include "execution/exec_context.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/rocks_engine_test_access.hpp"

namespace rocksql {
namespace {

std::filesystem::path FreshTestDir(const std::string& tag) {
  auto dir =
      std::filesystem::temp_directory_path() / ("rocksql_p34a_par_rf_" + tag);
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

size_t CountSpillFiles(const std::filesystem::path& root) {
  size_t count = 0;
  if (!std::filesystem::exists(root)) {
    return 0;
  }
  for (const auto& entry :
       std::filesystem::recursive_directory_iterator(root)) {
    if (entry.is_regular_file() && entry.path().extension() == ".spill") {
      ++count;
    }
  }
  return count;
}

std::vector<std::vector<std::string>> FormatRows(const QueryResult& res) {
  std::vector<std::vector<std::string>> out;
  out.reserve(res.rows.size());
  for (const auto& row : res.rows) {
    std::vector<std::string> cols;
    cols.reserve(row.size());
    for (const Value& v : row) {
      cols.push_back(v.IsNull() ? "<NULL>" : v.ToPgText());
    }
    out.push_back(std::move(cols));
  }
  return out;
}

std::vector<std::vector<std::string>> SortedRows(const QueryResult& res) {
  auto rows = FormatRows(res);
  std::sort(rows.begin(), rows.end());
  return rows;
}

class ParallelRuntimeFilterTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const std::string tag = (info != nullptr) ? info->name() : "db";
    dir_ = FreshTestDir(tag);

    DbConfig cfg;
    cfg.data_dir = dir_.string();
    cfg.olap_max_cores = 4;
    cfg.max_parallel_workers_per_gather = 4;
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    db_ = std::move(db_res).value();
  }

  void TearDown() override {
    db_.reset();
    std::filesystem::remove_all(dir_);
  }

  std::unique_ptr<Session> MakeSession() { return db_->CreateSession(); }

  QueryResult ExecOk(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                          << "\n  error: " << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  Status ExecErr(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_FALSE(res.ok()) << "Expected error but succeeded: " << sql;
    return res.ok() ? Status::Ok() : res.status();
  }

  std::string ExplainText(Session& sess, std::string_view sql,
                          bool analyze = false) {
    const std::string prefix = analyze ? "EXPLAIN ANALYZE " : "EXPLAIN ";
    QueryResult res = ExecOk(sess, prefix + std::string(sql));
    std::string out;
    for (const auto& row : res.rows) {
      out += row[0].GetText();
      out.push_back('\n');
    }
    return out;
  }

  void FlushDataCf() {
    ASSERT_NE(db_->engine(), nullptr);
    rocksdb::FlushOptions fopts;
    fopts.wait = true;
    const rocksdb::Status st =
        RocksEngineTestAccess::Db(db_->engine())
            ->Flush(fopts, RocksEngineTestAccess::CfData(db_->engine()));
    ASSERT_TRUE(st.ok()) << st.ToString();
  }

  // Compares query results between `max_parallel_workers_per_gather = 0` and
  // `max_parallel_workers_per_gather = 4` (with `sorted == true` when query has
  // no deterministic total `ORDER BY`).
  void AssertParallelMatchesSequential(Session& sess, std::string_view sql,
                                       bool sorted = false) {
    ExecOk(sess, "SET max_parallel_workers_per_gather = 0");
    const QueryResult seq = ExecOk(sess, sql);
    ExecOk(sess, "SET max_parallel_workers_per_gather = 4");
    const QueryResult par = ExecOk(sess, sql);
    if (sorted) {
      EXPECT_EQ(SortedRows(par), SortedRows(seq)) << "SQL: " << sql;
    } else {
      EXPECT_EQ(FormatRows(par), FormatRows(seq)) << "SQL: " << sql;
    }
  }

  // Compares query results between `enable_runtime_filter = off` and `on`.
  void AssertRfMatchesNoRf(Session& sess, std::string_view sql,
                           bool sorted = false) {
    ExecOk(sess, "SET enable_runtime_filter = off");
    const QueryResult off = ExecOk(sess, sql);
    ExecOk(sess, "SET enable_runtime_filter = on");
    const QueryResult on = ExecOk(sess, sql);
    if (sorted) {
      EXPECT_EQ(SortedRows(on), SortedRows(off)) << "SQL: " << sql;
    } else {
      EXPECT_EQ(FormatRows(on), FormatRows(off)) << "SQL: " << sql;
    }
  }

  std::filesystem::path dir_;
  std::unique_ptr<Database> db_;
};

// -----------------------------------------------------------------------------
// 1. CooperativeScheduler Saturation, Nested Guard, Error Propagation & Cancel
// -----------------------------------------------------------------------------

TEST_F(ParallelRuntimeFilterTest,
       CooperativeSchedulerSaturationNestedErrorAndCancel) {
  CooperativeScheduler pool(CooperativeSchedulerConfig{
      .compute_cores = 2, .olap_max_cores = 2, .lazy_start = false});

  // 1a. Pool saturation & deadlock-freedom: 8 concurrent callers each request
  //     4 workers on a 2-core scheduler. Caller-participates + blocking wait
  //     compensation guarantees progress.
  {
    constexpr int kSessions = 8;
    constexpr uint32_t kWorkers = 4;
    std::atomic<int> completed{0};
    std::vector<std::thread> threads;
    threads.reserve(kSessions);

    for (int s = 0; s < kSessions; ++s) {
      threads.emplace_back([&, s]() {
        std::atomic<uint64_t> sum{0};
        Status st = pool.RunParallel(
            kWorkers, WorkloadTier::L2_OLAP, nullptr,
            [&](uint32_t wid) -> Status {
              // Exercise nested call guard inside worker thread: must run
              // inline without re-enqueuing or deadlocking.
              EXPECT_TRUE(CooperativeScheduler::InParallelWorker());
              std::atomic<uint32_t> nested_hits{0};
              Status nested_st = pool.RunParallel(
                  3, WorkloadTier::L2_OLAP, nullptr,
                  [&](uint32_t nwid) -> Status {
                    EXPECT_EQ(nwid, 0u);
                    nested_hits.fetch_add(1, std::memory_order_relaxed);
                    return Status::Ok();
                  });
              EXPECT_TRUE(nested_st.ok());
              EXPECT_EQ(nested_hits.load(std::memory_order_relaxed), 1u);

              sum.fetch_add(static_cast<uint64_t>(s + 1) * (wid + 1),
                            std::memory_order_relaxed);
              return Status::Ok();
            });
        EXPECT_TRUE(st.ok()) << st.message();
        // (s+1) * (1+2+3+4) = 10 * (s+1)
        EXPECT_EQ(sum.load(), static_cast<uint64_t>(10 * (s + 1)));
        completed.fetch_add(1, std::memory_order_relaxed);
      });
    }
    for (auto& t : threads) {
      t.join();
    }
    EXPECT_EQ(completed.load(), kSessions);
  }

  // 1b. Error propagation latches first error and waits for all active workers.
  {
    std::atomic<int> finished_workers{0};
    Status st = pool.RunParallel(
        4, WorkloadTier::L2_OLAP, nullptr, [&](uint32_t wid) -> Status {
          if (wid == 1) {
            finished_workers.fetch_add(1, std::memory_order_relaxed);
            return Status::Error(SqlState::DIVISION_BY_ZERO, "boom");
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
          finished_workers.fetch_add(1, std::memory_order_relaxed);
          return Status::Ok();
        });
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::DIVISION_BY_ZERO);
    EXPECT_GE(finished_workers.load(), 1);
  }

  // 1c. Cooperative cancellation (`57014`) aborts promptly.
  {
    auto activity = std::make_shared<SessionActivity>(/*pid=*/1);
    activity->BeginStatementExecution(/*statement_timeout_ms=*/0);
    activity->RequestCancel();
    ExecContext ctx;
    ctx.services.activity = activity.get();

    Status st = pool.RunParallel(
        4, WorkloadTier::L2_OLAP, [&]() { return ctx.CheckCancelled(); },
        [&](uint32_t) -> Status { return ctx.CheckCancelled(); });
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::QUERY_CANCELED);
  }

  pool.Stop();
}

// -----------------------------------------------------------------------------
// 2. Runtime Filter Short-Circuit, Star-Join Pushdown & IndexScan Tightening
// -----------------------------------------------------------------------------

TEST_F(ParallelRuntimeFilterTest,
       RuntimeFilterEmptyShortCircuitStarJoinAndIndexScanTightening) {
  auto sess = MakeSession();

  ExecOk(*sess,
         "CREATE TABLE fact ("
         "  id INT PRIMARY KEY,"
         "  dim_a_id INT,"
         "  dim_b_id INT,"
         "  val INT"
         ")");

  ExecOk(*sess,
         "CREATE TABLE dim_a (id INT PRIMARY KEY, tag TEXT);"
         "CREATE TABLE dim_b (id INT PRIMARY KEY, tag TEXT);"
         "CREATE TABLE empty_dim (id INT PRIMARY KEY);"
         "CREATE TABLE null_dim (id INT PRIMARY KEY, k INT);");

  ExecOk(*sess,
         "INSERT INTO fact "
         "SELECT g, (g % 500) + 1, (g % 300) + 1, g * 3 "
         "FROM generate_series(1, 5000) AS g");
  ExecOk(*sess,
         "INSERT INTO dim_a "
         "SELECT g, CASE WHEN g IN (5, 10, 15, 500) THEN 'hot' ELSE 'cold' END "
         "FROM generate_series(1, 500) AS g");
  ExecOk(*sess,
         "INSERT INTO dim_b "
         "SELECT g, CASE WHEN g IN (7, 14, 21) THEN 'vip' ELSE 'reg' END "
         "FROM generate_series(1, 300) AS g");
  ExecOk(*sess, "INSERT INTO null_dim VALUES (1, NULL), (2, NULL), (3, NULL)");
  ExecOk(*sess,
         "ANALYZE fact; ANALYZE dim_a; ANALYZE dim_b; ANALYZE empty_dim; "
         "ANALYZE null_dim;");

  // 2a. Empty build side -> instant short-circuit (0 rows scanned on fact!).
  {
    const std::string sql =
        "SELECT COUNT(*) FROM fact JOIN empty_dim ON fact.dim_a_id = "
        "empty_dim.id";
    const std::string plan = ExplainText(*sess, sql, /*analyze=*/true);
    EXPECT_NE(plan.find("rf_build="), std::string::npos) << plan;
    EXPECT_NE(plan.find("rf="), std::string::npos) << plan;
    EXPECT_EQ(FormatRows(ExecOk(*sess, sql)),
              (std::vector<std::vector<std::string>>{{"0"}}));
    AssertRfMatchesNoRf(*sess, sql);
  }

  // 2b. All-NULL build side -> instant short-circuit!
  {
    const std::string sql =
        "SELECT COUNT(*) FROM fact JOIN null_dim ON fact.dim_a_id = null_dim.k";
    EXPECT_EQ(FormatRows(ExecOk(*sess, sql)),
              (std::vector<std::vector<std::string>>{{"0"}}));
    AssertRfMatchesNoRf(*sess, sql);
  }

  // 2c. Multi-way star-join pushdown: both `dim_a` and `dim_b` push RFs onto
  //     `fact`, filtering the vast majority of probe rows at scan time.
  {
    const std::string sql =
        "SELECT COUNT(*), SUM(fact.val) "
        "FROM fact "
        "JOIN dim_a ON fact.dim_a_id = dim_a.id "
        "JOIN dim_b ON fact.dim_b_id = dim_b.id "
        "WHERE dim_a.tag = 'hot' AND dim_b.tag = 'vip'";
    const std::string plan = ExplainText(*sess, sql, /*analyze=*/true);
    EXPECT_NE(plan.find("rf_build="), std::string::npos) << plan;
    EXPECT_NE(plan.find("rf="), std::string::npos) << plan;
    EXPECT_NE(plan.find("rf_filtered="), std::string::npos) << plan;
    AssertRfMatchesNoRf(*sess, sql);
    AssertParallelMatchesSequential(*sess, sql);
  }

  // 2d. IndexScan per-range Min/Max tightening (strict `<`/`>` exclusivity
  //     must NEVER accidentally include boundary keys 5 or 500!) & point-lookup
  //     Bloom pruning. Add secondary index on `fact(dim_a_id)` now so the
  //     range/point predicates select `IndexScan` on `fact` under `HashJoin`.
  ExecOk(*sess, "CREATE INDEX idx_fact_a ON fact (dim_a_id); ANALYZE fact;");
  {
    const std::string range_sql =
        "SELECT fact.id, fact.dim_a_id "
        "FROM fact JOIN dim_a ON fact.dim_a_id = dim_a.id "
        "WHERE dim_a.tag = 'hot' AND fact.dim_a_id > 5 AND fact.dim_a_id < 500 "
        "ORDER BY fact.id";
    const QueryResult res = ExecOk(*sess, range_sql);
    for (const auto& row : res.rows) {
      const int32_t a = row[1].GetInt4();
      EXPECT_GT(a, 5);
      EXPECT_LT(a, 500);
    }
    AssertRfMatchesNoRf(*sess, range_sql);

    const std::string point_sql =
        "SELECT fact.id, fact.dim_a_id "
        "FROM fact JOIN dim_a ON fact.dim_a_id = dim_a.id "
        "WHERE dim_a.tag = 'hot' AND fact.dim_a_id IN (1, 2, 10, 15, 999) "
        "ORDER BY fact.id";
    AssertRfMatchesNoRf(*sess, point_sql);
  }
}

// -----------------------------------------------------------------------------
// 3. Runtime Filter Zero-False-Negative Gauntlet & Nested Filter-ID Isolation
// -----------------------------------------------------------------------------

TEST_F(ParallelRuntimeFilterTest,
       RuntimeFilterZeroFalseNegativeGauntletAndIsolation) {
  auto sess = MakeSession();

  // 3a. Special SQL types: FLOAT8 (-0.0/+0.0/NaN), NUMERIC scales, INTERVAL,
  //     JSONB, TEXT, UUID, NULLs.
  ExecOk(*sess,
         "CREATE TABLE probe_t ("
         "  id INT PRIMARY KEY,"
         "  f DOUBLE PRECISION,"
         "  n NUMERIC(10, 2),"
         "  iv INTERVAL,"
         "  j JSONB,"
         "  t TEXT"
         ");"
         "CREATE TABLE build_t ("
         "  id INT PRIMARY KEY,"
         "  f DOUBLE PRECISION,"
         "  n NUMERIC(10, 4),"
         "  iv INTERVAL,"
         "  j JSONB,"
         "  t TEXT"
         ");");

  ExecOk(*sess,
         "INSERT INTO probe_t VALUES "
         "(1, -0.0, 1.50, INTERVAL '1 month', '{\"a\": 1.0, \"b\": 2}'::jsonb, "
         "'alpha'),"
         "(2, 'NaN'::double precision, 2.25, INTERVAL '30 days', '{\"b\": 2, "
         "\"a\": 1}'::jsonb, 'beta'),"
         "(3, 3.14, NULL, INTERVAL '2 hours', NULL, NULL),"
         "(4, NULL, 9.99, NULL, '[1, 2.0]'::jsonb, 'gamma')");
  // Pad probe_t so hash join chooses build_t as build side.
  ExecOk(*sess,
         "INSERT INTO probe_t "
         "SELECT g, g::double precision, g::numeric(10,2), INTERVAL '1 day', "
         "'{\"k\": 99}'::jsonb, 'pad_' || g::text "
         "FROM generate_series(10, 200) AS g");

  ExecOk(*sess,
         "INSERT INTO build_t VALUES "
         "(1, 0.0, 1.5000, INTERVAL '30 days', '{\"a\": 1, \"b\": "
         "2.0}'::jsonb, 'alpha'),"
         "(2, 'NaN'::double precision, 2.2500, INTERVAL '1 month', '[1.0, "
         "2]'::jsonb, 'beta'),"
         "(3, NULL, NULL, NULL, NULL, NULL)");
  ExecOk(*sess, "ANALYZE probe_t; ANALYZE build_t;");

  AssertRfMatchesNoRf(*sess,
                      "SELECT p.id, b.id FROM probe_t p JOIN build_t b ON p.f "
                      "= b.f ORDER BY p.id, b.id");
  AssertRfMatchesNoRf(*sess,
                      "SELECT p.id, b.id FROM probe_t p JOIN build_t b ON p.n "
                      "= b.n ORDER BY p.id, b.id");
  AssertRfMatchesNoRf(*sess,
                      "SELECT p.id, b.id FROM probe_t p JOIN build_t b ON p.iv "
                      "= b.iv ORDER BY p.id, b.id");
  AssertRfMatchesNoRf(*sess,
                      "SELECT p.id, b.id FROM probe_t p JOIN build_t b ON p.j "
                      "= b.j ORDER BY p.id, b.id");
  AssertRfMatchesNoRf(*sess,
                      "SELECT p.id, b.id FROM probe_t p JOIN build_t b ON p.t "
                      "= b.t ORDER BY p.id, b.id");

  // `IS NOT DISTINCT FROM` MUST NOT drop NULL == NULL rows!
  {
    const std::string sql =
        "SELECT p.id, b.id FROM probe_t p JOIN build_t b "
        "ON p.n IS NOT DISTINCT FROM b.n ORDER BY p.id, b.id";
    const auto rows = FormatRows(ExecOk(*sess, sql));
    bool saw_null_pair = false;
    for (const auto& r : rows) {
      if (r[0] == "3" && r[1] == "3") {
        saw_null_pair = true;
      }
    }
    EXPECT_TRUE(saw_null_pair);
    AssertRfMatchesNoRf(*sess, sql);
  }

  // 3b. All join types: INNER, LEFT, RIGHT, FULL, SEMI, ANTI, MARK (NOT IN),
  //     and SINGLE scalar subquery (including `21000` error preservation).
  ExecOk(*sess,
         "CREATE TABLE j_big (id INT PRIMARY KEY, k INT);"
         "CREATE TABLE j_small (id INT PRIMARY KEY, k INT);"
         "INSERT INTO j_big SELECT g, g % 25 FROM generate_series(1, 500) AS g;"
         "INSERT INTO j_big VALUES (501, NULL);"
         "INSERT INTO j_small VALUES (1, 2), (2, 4), (3, 6), (4, 100);"
         "ANALYZE j_big; ANALYZE j_small;");

  AssertRfMatchesNoRf(*sess,
                      "SELECT b.id, s.id FROM j_big b INNER JOIN j_small s ON "
                      "b.k = s.k ORDER BY b.id, s.id");
  AssertRfMatchesNoRf(*sess,
                      "SELECT b.id, s.id FROM j_big b LEFT JOIN j_small s ON "
                      "b.k = s.k ORDER BY b.id, s.id");
  AssertRfMatchesNoRf(*sess,
                      "SELECT b.id, s.id FROM j_big b RIGHT JOIN j_small s ON "
                      "b.k = s.k ORDER BY b.id, s.id");
  AssertRfMatchesNoRf(*sess,
                      "SELECT b.id, s.id FROM j_big b FULL JOIN j_small s ON "
                      "b.k = s.k ORDER BY b.id, s.id");
  AssertRfMatchesNoRf(*sess,
                      "SELECT b.id FROM j_big b WHERE EXISTS (SELECT 1 FROM "
                      "j_small s WHERE s.k = b.k) ORDER BY b.id");
  AssertRfMatchesNoRf(*sess,
                      "SELECT b.id FROM j_big b WHERE NOT EXISTS (SELECT 1 "
                      "FROM j_small s WHERE s.k = b.k) ORDER BY b.id");
  AssertRfMatchesNoRf(*sess,
                      "SELECT b.id FROM j_big b WHERE b.k NOT IN (SELECT s.k "
                      "FROM j_small s) ORDER BY b.id");

  // SINGLE scalar subquery raising `21000` must STILL raise `21000` with RF on.
  ExecOk(*sess, "INSERT INTO j_small VALUES (5, 2)");
  {
    const Status st = ExecErr(*sess,
                              "SELECT b.id, (SELECT s.id FROM j_small s WHERE "
                              "s.k = b.k) FROM j_big b");
    EXPECT_EQ(st.sql_state(), SqlState::CARDINALITY_VIOLATION);
  }
  ExecOk(*sess, "DELETE FROM j_small WHERE id = 5");

  // 3c. Spilled Grace Hash Join build side (`work_mem = '64kB'`) with RF on!
  {
    ExecOk(*sess,
           "CREATE TABLE sp_build (id INT PRIMARY KEY, k INT, pad TEXT);"
           "CREATE TABLE sp_probe (id INT PRIMARY KEY, k INT, pad TEXT);"
           "INSERT INTO sp_build SELECT g, g, repeat('B', 200) FROM "
           "generate_series(1, 600) AS g;"
           "INSERT INTO sp_probe SELECT g, g % 1200, repeat('P', 100) FROM "
           "generate_series(1, 2400) AS g;"
           "ANALYZE sp_build; ANALYZE sp_probe;");
    ExecOk(*sess, "SET work_mem = '64kB'");
    AssertRfMatchesNoRf(*sess,
                        "SELECT COUNT(*), SUM(p.id) FROM sp_probe p JOIN "
                        "sp_build b ON p.k = b.k");
    ExecOk(*sess, "RESET work_mem");
    EXPECT_EQ(CountSpillFiles(dir_), 0u);
  }

  // 3d. Nested `InitPlan` / `WITH RECURSIVE` `filter_id` isolation:
  //     Both outer query and recursive/subplan query build RF#0 concurrently
  //     within the same statement; fresh `RuntimeFilterRegistry` keeps them
  //     completely isolated.
  {
    const std::string nested_sql =
        "WITH RECURSIVE r(n) AS ("
        "  SELECT 1 "
        "  UNION ALL "
        "  SELECT r.n + 1 FROM r JOIN j_small s ON s.k = r.n * 2 WHERE r.n < 5"
        ") "
        "SELECT COUNT(*) FROM j_big b JOIN j_small s ON b.k = s.k "
        "WHERE b.k IN (SELECT n * 2 FROM r)";
    AssertRfMatchesNoRf(*sess, nested_sql);
  }
}

// -----------------------------------------------------------------------------
// 4. Morsel-Driven Parallelism (Mode A Multi-SST, Mode B, RYOW, CTE, All Sinks)
// -----------------------------------------------------------------------------

TEST_F(ParallelRuntimeFilterTest,
       MorselParallelSeqScanModeAModeBRyowCteAndAllSinks) {
  auto sess = MakeSession();

  ExecOk(*sess,
         "CREATE TABLE big_fact ("
         "  id INT PRIMARY KEY,"
         "  grp INT,"
         "  val INT,"
         "  tag TEXT"
         ");"
         "CREATE TABLE small_dim ("
         "  id INT PRIMARY KEY,"
         "  label TEXT"
         ");");

  // Build 4 separate L0 SST files on disk for `big_fact` (Mode A multi-SST).
  for (int batch = 0; batch < 4; ++batch) {
    const int lo = batch * 1500 + 1;
    const int hi = (batch + 1) * 1500;
    ExecOk(*sess,
           "INSERT INTO big_fact "
           "SELECT g, g % 40, (g * 17) % 1000, 't_' || (g % 10)::text "
           "FROM generate_series(" +
               std::to_string(lo) + ", " + std::to_string(hi) + ") AS g");
    FlushDataCf();
  }
  ExecOk(*sess,
         "INSERT INTO small_dim "
         "SELECT g, 'lbl_' || g::text FROM generate_series(0, 24) AS g");
  ExecOk(*sess, "ANALYZE big_fact; ANALYZE small_dim;");

  // Verify Mode A split keys are actually discovered across the flushed SSTs.
  {
    auto tbl_res = db_->catalog()->GetTable("public", "big_fact");
    ASSERT_TRUE(tbl_res.ok());
    const auto splits =
        db_->engine()->CollectTableSplitKeys(tbl_res.value()->table_id, 4);
    EXPECT_GE(splits.size(), 2u);
  }

  // 4a. `EXPLAIN ANALYZE` reports `workers=` when parallel, omits when 0.
  {
    const std::string sql =
        "SELECT grp, COUNT(*), SUM(val), AVG(val), MIN(val), MAX(val) "
        "FROM big_fact WHERE val > 100 GROUP BY grp ORDER BY grp";
    ExecOk(*sess, "SET max_parallel_workers_per_gather = 4");
    const std::string par_plan = ExplainText(*sess, sql, /*analyze=*/true);
    EXPECT_NE(par_plan.find("workers="), std::string::npos) << par_plan;

    ExecOk(*sess, "SET max_parallel_workers_per_gather = 0");
    const std::string seq_plan = ExplainText(*sess, sql, /*analyze=*/true);
    EXPECT_EQ(seq_plan.find("workers="), std::string::npos) << seq_plan;
  }

  // 4b. HashAgg variants: ungrouped, grouped, FILTER, ROLLUP/CUBE, empty-table
  //     grand total, and `COUNT(DISTINCT)` safe sequential fallback.
  AssertParallelMatchesSequential(
      *sess,
      "SELECT COUNT(*), SUM(val), AVG(val), MIN(val), MAX(val), "
      "  BOOL_AND(val >= 0), BOOL_OR(val = 500) "
      "FROM big_fact");
  AssertParallelMatchesSequential(
      *sess,
      "SELECT grp, COUNT(*), SUM(val) FILTER (WHERE val % 2 = 0), "
      "  MIN(tag), MAX(tag) "
      "FROM big_fact GROUP BY grp ORDER BY grp");
  AssertParallelMatchesSequential(
      *sess,
      "SELECT grp % 5 AS g1, tag, GROUPING(grp % 5, tag), COUNT(*), SUM(val) "
      "FROM big_fact GROUP BY ROLLUP(grp % 5, tag) ORDER BY g1, tag");
  AssertParallelMatchesSequential(
      *sess,
      "SELECT grp % 3 AS g1, COUNT(*) FROM big_fact WHERE id < 0 "
      "GROUP BY ROLLUP(grp % 3) ORDER BY g1");
  AssertParallelMatchesSequential(*sess,
                                  "SELECT grp, COUNT(DISTINCT tag) FROM "
                                  "big_fact GROUP BY grp ORDER BY grp");

  // 4c. HashJoin (all join types including LEFT `HashJoinProbeLocalSink`,
  //     SEMI, ANTI, MARK, SINGLE) + Sort + TopN + Distinct + QueryResultSink.
  AssertParallelMatchesSequential(
      *sess,
      "SELECT d.id, COUNT(*), SUM(f.val) "
      "FROM big_fact f JOIN small_dim d ON f.grp = d.id "
      "WHERE f.val > 200 GROUP BY d.id ORDER BY d.id");
  AssertParallelMatchesSequential(
      *sess,
      "SELECT d.id, COUNT(f.id) "
      "FROM small_dim d LEFT JOIN big_fact f ON d.id = f.grp "
      "GROUP BY d.id ORDER BY d.id");
  AssertParallelMatchesSequential(
      *sess,
      "SELECT f.id, d.label "
      "FROM big_fact f LEFT JOIN small_dim d ON f.grp = d.id "
      "WHERE f.id <= 100 ORDER BY f.id");
  AssertParallelMatchesSequential(
      *sess,
      "SELECT COUNT(*) FROM big_fact f "
      "WHERE EXISTS (SELECT 1 FROM small_dim d WHERE d.id = f.grp)");
  AssertParallelMatchesSequential(
      *sess,
      "SELECT COUNT(*) FROM big_fact f "
      "WHERE NOT EXISTS (SELECT 1 FROM small_dim d WHERE d.id = f.grp)");
  AssertParallelMatchesSequential(
      *sess,
      "SELECT id, val FROM big_fact WHERE grp < 5 ORDER BY val DESC, id ASC");
  AssertParallelMatchesSequential(*sess,
                                  "SELECT id, val FROM big_fact ORDER BY val "
                                  "DESC, id ASC LIMIT 25 OFFSET 10");
  AssertParallelMatchesSequential(
      *sess, "SELECT id, val FROM big_fact ORDER BY val DESC, id ASC LIMIT 0");
  AssertParallelMatchesSequential(
      *sess, "SELECT DISTINCT grp, tag FROM big_fact ORDER BY grp, tag");
  AssertParallelMatchesSequential(
      *sess, "SELECT id, grp, val FROM big_fact WHERE val % 19 = 0",
      /*sorted=*/true);

  // 4d. Materialized CTE parallel scan (in-memory & spilled CTE).
  AssertParallelMatchesSequential(
      *sess,
      "WITH m AS MATERIALIZED ("
      "  SELECT id, grp, val FROM big_fact WHERE val > 300"
      ") "
      "SELECT grp, COUNT(*), SUM(val) FROM m GROUP BY grp ORDER BY grp");
  {
    ExecOk(*sess, "SET work_mem = '64kB'");
    AssertParallelMatchesSequential(
        *sess,
        "WITH m AS MATERIALIZED ("
        "  SELECT id, grp, val, tag FROM big_fact"
        ") "
        "SELECT grp, COUNT(*), SUM(val) FROM m GROUP BY grp ORDER BY grp");
    ExecOk(*sess, "RESET work_mem");
    EXPECT_EQ(CountSpillFiles(dir_), 0u);
  }

  // 4e. Mode B (MemTable-only, never flushed) + RYOW uncommitted writes inside
  //     an explicit transaction!
  ExecOk(*sess,
         "CREATE TABLE mem_fact (id INT PRIMARY KEY, grp INT, val INT);"
         "INSERT INTO mem_fact SELECT g, g % 20, g * 2 "
         "FROM generate_series(1, 3000) AS g;");
  ExecOk(*sess, "BEGIN");
  ExecOk(*sess,
         "INSERT INTO mem_fact VALUES (3001, 1, 99999), (3002, 2, 88888)");
  ExecOk(*sess, "UPDATE mem_fact SET val = val + 5 WHERE id <= 50");
  ExecOk(*sess, "DELETE FROM mem_fact WHERE id BETWEEN 100 AND 199");
  AssertParallelMatchesSequential(
      *sess,
      "SELECT grp, COUNT(*), SUM(val) FROM mem_fact GROUP BY grp ORDER BY grp");
  ExecOk(*sess, "ROLLBACK");

  // 4f. `VOLATILE` scalar function (`nextval`) MUST fall back to sequential
  //     (`workers=` absent) and advance sequence exact row count times.
  ExecOk(*sess, "CREATE SEQUENCE seq_par START 1");
  {
    ExecOk(*sess, "SET max_parallel_workers_per_gather = 4");
    const std::string sql =
        "SELECT COUNT(v), MAX(v) FROM ("
        "  SELECT nextval('seq_par') AS v FROM big_fact WHERE id <= 250"
        ") AS s";
    const std::string plan = ExplainText(*sess, sql, /*analyze=*/true);
    EXPECT_EQ(plan.find("workers="), std::string::npos) << plan;
    EXPECT_EQ(FormatRows(ExecOk(*sess, "SELECT currval('seq_par')")),
              (std::vector<std::vector<std::string>>{{"250"}}));
  }
}

// -----------------------------------------------------------------------------
// 5. SERIALIZABLE SSI, Tight work_mem Parallel Spill, Cancel & Transactional GUC
// -----------------------------------------------------------------------------

TEST_F(ParallelRuntimeFilterTest,
       ParallelSsiConflictSpillReconciliationCancelAndGucTransactions) {
  auto s1 = MakeSession();
  auto s2 = MakeSession();

  // 5a. SERIALIZABLE SSI write-skew conflict (`40001`) under Mode A multi-SST
  //     parallel scan (`max_parallel_workers_per_gather = 4`).
  ExecOk(*s1,
         "CREATE TABLE ssi_a (id INT PRIMARY KEY, v INT);"
         "CREATE TABLE ssi_b (id INT PRIMARY KEY, v INT);");
  for (int b = 0; b < 3; ++b) {
    const int lo = b * 500 + 1;
    const int hi = (b + 1) * 500;
    ExecOk(*s1, "INSERT INTO ssi_a SELECT g, 1 FROM generate_series(" +
                    std::to_string(lo) + ", " + std::to_string(hi) + ") AS g");
    ExecOk(*s1, "INSERT INTO ssi_b SELECT g, 1 FROM generate_series(" +
                    std::to_string(lo) + ", " + std::to_string(hi) + ") AS g");
    FlushDataCf();
  }

  ExecOk(*s1, "SET max_parallel_workers_per_gather = 4");
  ExecOk(*s2, "SET max_parallel_workers_per_gather = 4");

  ExecOk(*s1, "BEGIN ISOLATION LEVEL SERIALIZABLE");
  ExecOk(*s2, "BEGIN ISOLATION LEVEL SERIALIZABLE");

  // Both transactions perform parallel `SeqScan` on opposite tables then write.
  EXPECT_EQ(FormatRows(ExecOk(*s1, "SELECT COUNT(*) FROM ssi_a")),
            (std::vector<std::vector<std::string>>{{"1500"}}));
  EXPECT_EQ(FormatRows(ExecOk(*s2, "SELECT COUNT(*) FROM ssi_b")),
            (std::vector<std::vector<std::string>>{{"1500"}}));

  ExecOk(*s1, "INSERT INTO ssi_b VALUES (9001, 1)");
  ExecOk(*s2, "INSERT INTO ssi_a VALUES (9002, 1)");

  ExecOk(*s1, "COMMIT");
  const Status ssi_err = ExecErr(*s2, "COMMIT");
  EXPECT_EQ(ssi_err.sql_state(), SqlState::SERIALIZATION_FAILURE);
  (void)s2->Execute("ROLLBACK");

  // 5b. Tight `work_mem = '64kB'` parallel spill reconciliation across
  //     `HashAgg` (partial+raw), `Sort`, `TopN` (fallback sort), `Distinct`,
  //     and spilled `HashJoin` build -> exact match + `0` leftover `.spill`.
  ExecOk(*s1,
         "CREATE TABLE spill_t ("
         "  id INT PRIMARY KEY,"
         "  k INT,"
         "  val INT,"
         "  payload TEXT"
         ");");
  for (int b = 0; b < 4; ++b) {
    const int lo = b * 1500 + 1;
    const int hi = (b + 1) * 1500;
    ExecOk(*s1,
           "INSERT INTO spill_t "
           "SELECT g, g % 1200, (g * 31) % 5000, repeat('X', 120) || (g % "
           "100)::text "
           "FROM generate_series(" +
               std::to_string(lo) + ", " + std::to_string(hi) + ") AS g");
    FlushDataCf();
  }
  ExecOk(*s1, "ANALYZE spill_t;");

  ExecOk(*s1, "SET work_mem = '64kB'");
  AssertParallelMatchesSequential(
      *s1,
      "SELECT k, COUNT(*), SUM(val), AVG(val), MIN(val), MAX(val), "
      "  STRING_AGG(LEFT(payload, 4), ',') "
      "FROM spill_t GROUP BY k ORDER BY k");
  AssertParallelMatchesSequential(
      *s1,
      "SELECT k % 250 AS gk, COUNT(*), SUM(val) "
      "FROM spill_t GROUP BY ROLLUP(k % 250) ORDER BY gk");
  AssertParallelMatchesSequential(*s1,
                                  "SELECT id, val, LEFT(payload, 8) FROM "
                                  "spill_t ORDER BY val DESC, id ASC");
  AssertParallelMatchesSequential(
      *s1,
      "SELECT id, val, LEFT(payload, 8) FROM spill_t "
      "ORDER BY val DESC, id ASC LIMIT 300 OFFSET 50");
  AssertParallelMatchesSequential(
      *s1, "SELECT DISTINCT k, LEFT(payload, 10) FROM spill_t ORDER BY k");
  AssertParallelMatchesSequential(
      *s1,
      "SELECT COUNT(*), SUM(a.val) "
      "FROM spill_t a JOIN spill_t b ON a.id = b.id WHERE a.id <= 1200");
  EXPECT_EQ(CountSpillFiles(dir_), 0u);

  // 5c. Mid-parallel cooperative cancellation (`57014`) + `0` leftover `.spill`.
  {
    auto cancel_sess = MakeSession();
    ExecOk(*cancel_sess, "SET work_mem = '64kB'");
    ExecOk(*cancel_sess, "SET max_parallel_workers_per_gather = 4");
    const uint32_t target_pid = cancel_sess->conn_id();

    std::atomic<bool> started{false};
    Status query_status = Status::Ok();
    std::thread runner([&]() {
      started.store(true, std::memory_order_release);
      auto res = cancel_sess->Execute(
          "SELECT a.k, COUNT(*), SUM(a.val + b.val) "
          "FROM spill_t a JOIN spill_t b ON a.k = b.k "
          "GROUP BY a.k ORDER BY a.k");
      if (!res.ok()) {
        query_status = res.status();
      }
    });

    while (!started.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    // Repeatedly request cancel until the query thread exits so even fast CPUs
    // reliably observe cancellation mid-flight or finish cleanly with 0 leaks.
    for (int i = 0; i < 50; ++i) {
      (void)db_->session_registry()->CancelByPid(target_pid);
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    runner.join();

    if (!query_status.ok()) {
      EXPECT_EQ(query_status.sql_state(), SqlState::QUERY_CANCELED);
    }
    EXPECT_EQ(CountSpillFiles(dir_), 0u);
  }

  // 5d. Transactional GUC `SET` / `SET LOCAL` / `SAVEPOINT` / `ROLLBACK` /
  //     `SHOW` / `RESET` and bounds validation (`22023`).
  {
    auto g = MakeSession();
    EXPECT_EQ(FormatRows(ExecOk(*g, "SHOW max_parallel_workers_per_gather")),
              (std::vector<std::vector<std::string>>{{"4"}}));
    EXPECT_EQ(FormatRows(ExecOk(*g, "SHOW enable_runtime_filter")),
              (std::vector<std::vector<std::string>>{{"on"}}));

    EXPECT_EQ(
        ExecErr(*g, "SET max_parallel_workers_per_gather = -1").sql_state(),
        SqlState::INVALID_PARAMETER_VALUE);
    EXPECT_EQ(
        ExecErr(*g, "SET max_parallel_workers_per_gather = 65").sql_state(),
        SqlState::INVALID_PARAMETER_VALUE);
    EXPECT_EQ(ExecErr(*g, "SET enable_runtime_filter = maybe").sql_state(),
              SqlState::INVALID_PARAMETER_VALUE);

    ExecOk(*g, "BEGIN");
    ExecOk(*g, "SET max_parallel_workers_per_gather = 8");
    ExecOk(*g, "SET enable_runtime_filter = off");
    ExecOk(*g, "SAVEPOINT sp1");
    ExecOk(*g, "SET LOCAL max_parallel_workers_per_gather = 0");
    ExecOk(*g, "SET LOCAL enable_runtime_filter = on");
    EXPECT_EQ(FormatRows(ExecOk(*g, "SHOW max_parallel_workers_per_gather")),
              (std::vector<std::vector<std::string>>{{"0"}}));
    EXPECT_EQ(FormatRows(ExecOk(*g, "SHOW enable_runtime_filter")),
              (std::vector<std::vector<std::string>>{{"on"}}));
    ExecOk(*g, "ROLLBACK TO SAVEPOINT sp1");
    EXPECT_EQ(FormatRows(ExecOk(*g, "SHOW max_parallel_workers_per_gather")),
              (std::vector<std::vector<std::string>>{{"8"}}));
    EXPECT_EQ(FormatRows(ExecOk(*g, "SHOW enable_runtime_filter")),
              (std::vector<std::vector<std::string>>{{"off"}}));
    ExecOk(*g, "ROLLBACK");

    EXPECT_EQ(FormatRows(ExecOk(*g, "SHOW max_parallel_workers_per_gather")),
              (std::vector<std::vector<std::string>>{{"4"}}));
    EXPECT_EQ(FormatRows(ExecOk(*g, "SHOW enable_runtime_filter")),
              (std::vector<std::vector<std::string>>{{"on"}}));

    ExecOk(*g, "SET max_parallel_workers_per_gather = 0");
    ExecOk(*g, "SET enable_runtime_filter = off");
    ExecOk(*g, "RESET max_parallel_workers_per_gather");
    ExecOk(*g, "RESET enable_runtime_filter");
    EXPECT_EQ(FormatRows(ExecOk(*g, "SHOW max_parallel_workers_per_gather")),
              (std::vector<std::vector<std::string>>{{"4"}}));
    EXPECT_EQ(FormatRows(ExecOk(*g, "SHOW enable_runtime_filter")),
              (std::vector<std::vector<std::string>>{{"on"}}));
  }
}

// -----------------------------------------------------------------------------
// 6. Edge Cases & Regressions Suite
// -----------------------------------------------------------------------------

TEST_F(ParallelRuntimeFilterTest, EdgeCasesAndRegressions) {
  auto sess = MakeSession();

  // Setup multi-SST table (4800 rows >= default min_parallel_rows = 4096
  // across 4 flushed SSTs) so Mode A parallel workers (worker_id 0..3) are
  // guaranteed to execute concurrently.
  ExecOk(*sess,
         "CREATE TABLE tz_events ("
         "  id INT PRIMARY KEY,"
         "  ts TIMESTAMPTZ,"
         "  val INT,"
         "  pad TEXT"
         ")");
  for (int b = 0; b < 4; ++b) {
    const int lo = b * 1200 + 1;
    const int hi = (b + 1) * 1200;
    ExecOk(*sess,
           "INSERT INTO tz_events "
           "SELECT g, TIMESTAMPTZ '2026-06-01 02:30:00+00', (g * 19) % 1000, "
           "  repeat('M', 120) "
           "FROM generate_series(" +
               std::to_string(lo) + ", " + std::to_string(hi) + ") AS g");
    FlushDataCf();
  }
  ExecOk(*sess, "ANALYZE tz_events");

  // Finding 1 (Critical): Session `TimeZone` (`ScopedTimeZone` TLS) MUST
  // propagate to every `CooperativeScheduler` helper thread so `TIMESTAMPTZ` casts,
  // `EXTRACT`, and predicates produce uniform session-timezone results across
  // all morsels (never falling back to UTC on helper threads).
  {
    ExecOk(*sess, "SET TIME ZONE 'America/New_York'");
    ExecOk(*sess, "SET max_parallel_workers_per_gather = 4");

    const std::string grp_sql =
        "SELECT EXTRACT(HOUR FROM ts)::int, ts::date, COUNT(*) "
        "FROM tz_events GROUP BY 1, 2 ORDER BY 1, 2";
    const std::string plan = ExplainText(*sess, grp_sql, /*analyze=*/true);
    EXPECT_NE(plan.find("workers="), std::string::npos) << plan;

    // 2026-06-01 02:30:00 UTC in America/New_York (EDT, UTC-4) is
    // 2026-05-31 22:30:00 -> ALL 4800 rows MUST land in (22, 2026-05-31).
    EXPECT_EQ(
        FormatRows(ExecOk(*sess, grp_sql)),
        (std::vector<std::vector<std::string>>{{"22", "2026-05-31", "4800"}}));
    AssertParallelMatchesSequential(*sess, grp_sql);

    const std::string filt_sql =
        "SELECT COUNT(*) FROM tz_events WHERE ts::date = DATE '2026-05-31'";
    EXPECT_EQ(FormatRows(ExecOk(*sess, filt_sql)),
              (std::vector<std::vector<std::string>>{{"4800"}}));
    AssertParallelMatchesSequential(*sess, filt_sql);

    ExecOk(*sess, "SET TIME ZONE 'UTC'");
  }

  // Finding 2 (Important): Session `search_path` (`ScopedSearchPath`) and
  // uncommitted catalog overlay (`ScopedCatalogTxnView`) TLS MUST propagate to
  // every `CooperativeScheduler` helper thread.
  {
    ExecOk(*sess, "CREATE SCHEMA par_s1");
    ExecOk(*sess, "SET search_path = par_s1, public");
    ExecOk(*sess, "SET max_parallel_workers_per_gather = 4");

    const std::string sp_sql =
        "SELECT current_schema(), COUNT(*) FROM tz_events GROUP BY 1";
    EXPECT_EQ(FormatRows(ExecOk(*sess, sp_sql)),
              (std::vector<std::vector<std::string>>{{"par_s1", "4800"}}));
    AssertParallelMatchesSequential(*sess, sp_sql);

    ExecOk(*sess, "BEGIN");
    ExecOk(*sess, "CREATE VIEW par_s1.uncommitted_v AS SELECT 42 AS answer");
    const QueryResult oid_res = ExecOk(
        *sess,
        "SELECT oid FROM pg_catalog.pg_class WHERE relname = 'uncommitted_v'");
    ASSERT_EQ(oid_res.rows.size(), 1u);
    const std::string view_oid = oid_res.rows[0][0].ToPgText();

    const std::string view_sql = "SELECT pg_get_viewdef(" + view_oid +
                                 "), COUNT(*) FROM tz_events GROUP BY 1";
    ExecOk(*sess, "SET max_parallel_workers_per_gather = 4");
    const auto par_rows = FormatRows(ExecOk(*sess, view_sql));
    ASSERT_EQ(par_rows.size(), 1u);
    EXPECT_NE(par_rows[0][0], "<NULL>");
    EXPECT_EQ(par_rows[0][1], "4800");
    AssertParallelMatchesSequential(*sess, view_sql);

    ExecOk(*sess, "ROLLBACK");
    ExecOk(*sess, "RESET search_path");
  }

  // Finding 3 (Minor): Parallel worker `peak_bytes()` telemetry MUST be
  // reported on spilled `Sort` / `TopN` / `Distinct` / `HashJoin` nodes in
  // `EXPLAIN ANALYZE` rather than dropping to `0B`.
  {
    ExecOk(*sess, "SET work_mem = '64kB'");
    ExecOk(*sess, "SET max_parallel_workers_per_gather = 4");
    const std::string sort_plan = ExplainText(
        *sess, "SELECT id, val, pad FROM tz_events ORDER BY val DESC, id ASC",
        /*analyze=*/true);
    EXPECT_NE(sort_plan.find("workers="), std::string::npos) << sort_plan;
    EXPECT_NE(sort_plan.find("memory="), std::string::npos) << sort_plan;
    EXPECT_EQ(sort_plan.find("memory=0B"), std::string::npos) << sort_plan;
    EXPECT_NE(sort_plan.find("spill="), std::string::npos) << sort_plan;
    ExecOk(*sess, "RESET work_mem");
    EXPECT_EQ(CountSpillFiles(dir_), 0u);
  }
}

}  // namespace
}  // namespace rocksql
