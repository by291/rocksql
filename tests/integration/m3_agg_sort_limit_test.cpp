// =============================================================================
// Integration tests for RockSQL Milestone 3 Task 6:
//   - Multi-pipeline DAG execution (`PipelineExecutor` + `OperatorTelemetry`)
//   - `OperatorResult::HAVE_MORE_OUTPUT` fan-out streaming in `Pipeline::Execute`
//   - `PhysicalHashAgg` (empty table ungrouped vs grouped, NULL == NULL,
//     -0.0 == +0.0, NaN == NaN, COUNT*/COUNT/SUM/AVG/MIN/MAX, 22003 overflow)
//   - `PhysicalSort` (ASC NULLS LAST, DESC NULLS FIRST, explicit overrides,
//     multi-key stability, FLOAT8 NaN/-0.0, multi-batch > 1024)
//   - `PhysicalDistinct` (PG equality across NULL/-0.0/NaN, multi-batch > 1024)
//   - `PhysicalLimit` (LIMIT 0 early stop, OFFSET-only, LIMIT+OFFSET across
//     batches, OFFSET > row count)
// =============================================================================

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/operator.hpp"
#include "execution/pipeline.hpp"
#include "parser/parser.hpp"
#include "planner/explain.hpp"
#include "planner/planner.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/txn_manager.hpp"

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

struct ExecutedQuery {
  std::vector<std::vector<Value>> rows;
  std::vector<OperatorTelemetry> telemetry;
  std::string explain_analyze;
};

Result<ExecutedQuery> RunSqlViaExecutor(Database* db, const char* sql,
                                        bool collect_telemetry = true) {
  auto stmts = Parser::Parse(sql);
  if (!stmts.ok()) return stmts.status();
  if (stmts.value().empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR, "expected one statement");
  }

  auto bound = Binder::Bind(*stmts.value()[0], *db->catalog());
  if (!bound.ok()) return bound.status();

  auto log = Planner::OptimizeLogicalPlan(
      Planner::CreateLogicalPlan(*bound.value()).value(), db->catalog());
  auto phys = Planner::CreatePhysicalPlan(*log, db->catalog());
  if (!phys.ok()) return phys.status();

  auto txn = db->txn_manager()->Begin();
  auto exec = PipelineBuilder::BuildExecutor(*phys.value(), txn.get(),
                                             db->catalog(), collect_telemetry);
  if (!exec.ok()) {
    db->txn_manager()->Abort(txn.get());
    return exec.status();
  }

  Status st = exec.value()->Execute();
  if (!st.ok()) {
    db->txn_manager()->Abort(txn.get());
    return st;
  }

  ExecutedQuery out;
  out.rows = exec.value()->TakeResultRows();
  out.telemetry = exec.value()->telemetry();
  if (collect_telemetry) {
    out.explain_analyze =
        Planner::FormatExplain(*phys.value(), &out.telemetry);
  }

  if (exec.value()->root_kind() == PhysicalPlanKind::INSERT ||
      exec.value()->root_kind() == PhysicalPlanKind::UPDATE ||
      exec.value()->root_kind() == PhysicalPlanKind::DELETE) {
    Status stmt_st = txn->CommitStatement();
    if (!stmt_st.ok()) {
      txn->RollbackStatement();
      db->txn_manager()->Abort(txn.get());
      return stmt_st;
    }
    Status cst = db->txn_manager()->Commit(txn.get());
    if (!cst.ok()) {
      db->txn_manager()->Abort(txn.get());
      return cst;
    }
  } else {
    db->txn_manager()->Abort(txn.get());
  }

  return out;
}

// Mock source emitting one chunk of N INT4 rows [0 .. N-1].
class SingleBatchInt4Source final : public PhysicalSource {
 public:
  explicit SingleBatchInt4Source(int32_t count)
      : count_(count), types_{LogicalType{TypeId::INT4}} {}

  const std::vector<LogicalType>& OutputTypes() const noexcept override {
    return types_;
  }

  Result<SourceResult> GetData(DataChunk* chunk) override {
    chunk->Reset();
    if (emitted_) {
      return SourceResult::FINISHED;
    }
    emitted_ = true;
    for (int32_t i = 0; i < count_; ++i) {
      chunk->data(0).SetInt4(static_cast<size_t>(i), i);
    }
    chunk->SetCardinality(static_cast<size_t>(count_));
    return SourceResult::HAVE_MORE_OUTPUT;
  }

 private:
  int32_t count_ = 0;
  bool emitted_ = false;
  std::vector<LogicalType> types_;
};

// Mock fan-out streaming operator that emits 3 output chunks per input row-set
// using `OperatorResult::HAVE_MORE_OUTPUT` before returning `NEED_MORE_INPUT`.
// Verifies that `Pipeline::Execute()` preserves the input chunk across all
// `HAVE_MORE_OUTPUT` rounds and pushes every emitted chunk downstream.
class FanOutDuplicateOp final : public PhysicalOperator {
 public:
  explicit FanOutDuplicateOp(int32_t copies_per_input)
      : copies_(copies_per_input), types_{LogicalType{TypeId::INT4}} {}

  const std::vector<LogicalType>& OutputTypes() const noexcept override {
    return types_;
  }

  Result<OperatorResult> Execute(const DataChunk& input,
                                 DataChunk* output) override {
    output->Reset();
    if (input.size() == 0) {
      return OperatorResult::NEED_MORE_INPUT;
    }

    const size_t n = input.size();
    for (size_t i = 0; i < n; ++i) {
      output->data(0).SetInt4(i, input.data(0).GetInt4(i) + emit_round_ * 100);
    }
    output->SetCardinality(n);

    ++emit_round_;
    if (emit_round_ < copies_) {
      return OperatorResult::HAVE_MORE_OUTPUT;
    }

    emit_round_ = 0;
    return OperatorResult::NEED_MORE_INPUT;
  }

 private:
  int32_t copies_ = 1;
  int32_t emit_round_ = 0;
  std::vector<LogicalType> types_;
};

}  // namespace

TEST(M3AggSortLimitTest, EmptyTableAggNullGroupingHavingSortLimitAndMultiBatch) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_m3_agg_test";
  std::filesystem::remove_all(tmp);
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  ASSERT_TRUE(
      s->Execute("CREATE TABLE sales (id INT PRIMARY KEY, region TEXT, amt INT)")
          .ok());

  auto run_query = [&](const char* sql) {
    auto stmts = Parser::Parse(sql).value();
    auto bound = Binder::Bind(*stmts[0], *db->catalog()).value();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound).value(), db->catalog());
    auto phys = Planner::CreatePhysicalPlan(*log, db->catalog()).value();
    auto txn = db->txn_manager()->Begin();
    auto exec =
        PipelineBuilder::BuildExecutor(*phys, txn.get(), db->catalog(), true)
            .value();
    EXPECT_TRUE(exec->Execute().ok());
    auto rows = exec->TakeResultRows();
    db->txn_manager()->Abort(txn.get());
    return rows;
  };

  // Review Focus #3: Ungrouped agg on empty table returns 1 row (0, NULL, NULL,
  // NULL, NULL)
  auto empty_ungrouped = run_query(
      "SELECT COUNT(*), SUM(amt), AVG(amt), MIN(amt), MAX(amt) FROM sales");
  ASSERT_EQ(empty_ungrouped.size(), 1u);
  EXPECT_EQ(empty_ungrouped[0][0].GetInt8(), 0);
  EXPECT_TRUE(empty_ungrouped[0][1].IsNull());
  EXPECT_TRUE(empty_ungrouped[0][2].IsNull());
  EXPECT_TRUE(empty_ungrouped[0][3].IsNull());
  EXPECT_TRUE(empty_ungrouped[0][4].IsNull());

  // Grouped agg on empty table returns 0 rows
  EXPECT_TRUE(
      run_query("SELECT region, COUNT(*) FROM sales GROUP BY region").empty());

  // Populate 1,200 rows (> STANDARD_VECTOR_SIZE) including NULL region group
  for (int base = 0; base < 1200; base += 100) {
    std::string sql = "INSERT INTO sales VALUES ";
    for (int i = 0; i < 100; ++i) {
      int id = base + i;
      if (i > 0) sql += ",";
      std::string reg =
          (id % 3 == 0) ? "NULL" : ((id % 3 == 1) ? "'east'" : "'west'");
      sql += "(" + std::to_string(id) + "," + reg + "," +
             std::to_string(id % 10) + ")";
    }
    ASSERT_TRUE(s->Execute(sql).ok());
  }

  // GROUP BY collapses all NULLs into one group; HAVING + ORDER BY DESC NULLS
  // LAST + LIMIT/OFFSET
  auto grouped = run_query(
      "SELECT region, COUNT(*), SUM(amt) FROM sales "
      "GROUP BY region HAVING COUNT(*) = 400 ORDER BY region DESC NULLS LAST "
      "LIMIT 2 OFFSET 1");
  ASSERT_EQ(grouped.size(), 2u);
  EXPECT_EQ(grouped[0][0].GetText(), "east");
  EXPECT_EQ(grouped[0][1].GetInt8(), 400);
  EXPECT_TRUE(grouped[1][0].IsNull());
  EXPECT_EQ(grouped[1][1].GetInt8(), 400);

  // DISTINCT + OFFSET exceeding total rows -> 0 rows
  auto dist = run_query(
      "SELECT DISTINCT region FROM sales ORDER BY region ASC NULLS FIRST");
  ASSERT_EQ(dist.size(), 3u);
  EXPECT_TRUE(dist[0][0].IsNull());
  EXPECT_EQ(dist[1][0].GetText(), "east");
  EXPECT_EQ(dist[2][0].GetText(), "west");
  EXPECT_TRUE(run_query("SELECT id FROM sales LIMIT 5 OFFSET 5000").empty());

  db.reset();
  std::filesystem::remove_all(tmp);
}

TEST(M3AggSortLimitTest, FloatCanonicalGroupingNumericAvgAndOverflowChecks) {
  ScopedTempDir tmp("rocksql_m3_agg_types_overflow");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  ASSERT_TRUE(
      s->Execute(
           "CREATE TABLE metrics ("
           "id INT PRIMARY KEY, "
           "f DOUBLE PRECISION, "
           "n NUMERIC(12, 2), "
           "big BIGINT, "
           "d DATE, "
           "ts TIMESTAMP, "
           "flag BOOLEAN)")
          .ok());

  ASSERT_TRUE(
      s->Execute(
           "INSERT INTO metrics VALUES "
           "(1, 0.0, 10.00, 100, '2024-01-01', '2024-01-01 10:00:00', true), "
           "(2, -0.0, 20.00, 200, '2024-01-02', '2024-01-01 10:00:01', false), "
           "(3, 'NaN'::DOUBLE PRECISION, NULL, NULL, NULL, NULL, NULL), "
           "(4, '-NaN'::DOUBLE PRECISION, 30.00, 300, '2023-12-31', "
           "'2024-01-01 09:59:59', true), "
           "(5, NULL, 1.00, 50, NULL, NULL, NULL), "
           "(6, NULL, 2.00, 50, NULL, NULL, NULL), "
           "(7, NULL, NULL, NULL, NULL, NULL, NULL)")
          .ok());

  // FLOAT8 GROUP BY collapses -0.0 == +0.0, all NaNs == NaN, and NULL == NULL.
  auto f_groups = RunSqlViaExecutor(
      db.get(),
      "SELECT f, COUNT(*) FROM metrics GROUP BY f ORDER BY f ASC NULLS LAST");
  ASSERT_TRUE(f_groups.ok()) << f_groups.status().message();
  ASSERT_EQ(f_groups.value().rows.size(), 3u);
  EXPECT_DOUBLE_EQ(f_groups.value().rows[0][0].GetFloat8(), 0.0);
  EXPECT_EQ(f_groups.value().rows[0][1].GetInt8(), 2);
  EXPECT_TRUE(std::isnan(f_groups.value().rows[1][0].GetFloat8()));
  EXPECT_EQ(f_groups.value().rows[1][1].GetInt8(), 2);
  EXPECT_TRUE(f_groups.value().rows[2][0].IsNull());
  EXPECT_EQ(f_groups.value().rows[2][1].GetInt8(), 3);

  // DISTINCT over FLOAT8 collapses -0.0 / +0.0, NaN / -NaN, and NULLs too.
  auto f_dist = RunSqlViaExecutor(
      db.get(), "SELECT DISTINCT f FROM metrics ORDER BY f DESC NULLS FIRST");
  ASSERT_TRUE(f_dist.ok()) << f_dist.status().message();
  ASSERT_EQ(f_dist.value().rows.size(), 3u);
  EXPECT_TRUE(f_dist.value().rows[0][0].IsNull());
  EXPECT_TRUE(std::isnan(f_dist.value().rows[1][0].GetFloat8()));
  EXPECT_DOUBLE_EQ(f_dist.value().rows[2][0].GetFloat8(), 0.0);

  // NUMERIC SUM & AVG (round-half-away-from-zero into NUMERIC(38, 6)),
  // DATE/TIMESTAMP/BOOLEAN MIN/MAX, and COUNT(col) vs COUNT(*).
  auto aggs = RunSqlViaExecutor(
      db.get(),
      "SELECT COUNT(*), COUNT(n), SUM(n), AVG(n), MIN(d), MAX(d), MIN(ts), "
      "MAX(ts), MIN(flag), MAX(flag), MIN(f), MAX(f) FROM metrics");
  ASSERT_TRUE(aggs.ok()) << aggs.status().message();
  ASSERT_EQ(aggs.value().rows.size(), 1u);
  const auto& r = aggs.value().rows[0];
  EXPECT_EQ(r[0].GetInt8(), 7);
  EXPECT_EQ(r[1].GetInt8(), 5);
  EXPECT_EQ(r[2].ToPgText(), "63.00");
  // 63.00 / 5 = 12.600000
  EXPECT_EQ(r[3].Type(), LogicalType::Numeric(38, 6));
  EXPECT_EQ(r[3].ToPgText(), "12.600000");
  EXPECT_EQ(r[4].ToPgText(), "2023-12-31");
  EXPECT_EQ(r[5].ToPgText(), "2024-01-02");
  EXPECT_EQ(r[6].ToPgText(), "2024-01-01 09:59:59");
  EXPECT_EQ(r[7].ToPgText(), "2024-01-01 10:00:01");
  EXPECT_FALSE(r[8].GetBool());
  EXPECT_TRUE(r[9].GetBool());
  EXPECT_DOUBLE_EQ(r[10].GetFloat8(), 0.0);
  EXPECT_TRUE(std::isnan(r[11].GetFloat8()));

  // AVG(NUMERIC) on repeating fraction rounds half away from zero:
  // (10.00 + 1.00 + 2.00) / 3 = 13/3 -> 4.333333; (10 + 1 + 1? let's test
  // (20.00 + 1.00 + 2.00) -> 23 / 3 = 7.666667!)
  auto repeating = RunSqlViaExecutor(
      db.get(), "SELECT AVG(n) FROM metrics WHERE id IN (2, 5, 6)");
  ASSERT_TRUE(repeating.ok());
  EXPECT_EQ(repeating.value().rows[0][0].ToPgText(), "7.666667");

  // All-NULL group AVG/SUM/MIN/MAX return NULL, COUNT returns 0.
  auto all_null = RunSqlViaExecutor(
      db.get(),
      "SELECT COUNT(*), COUNT(n), SUM(n), AVG(n), SUM(big), AVG(big), "
      "SUM(f), AVG(f) FROM metrics WHERE id = 7");
  ASSERT_TRUE(all_null.ok());
  ASSERT_EQ(all_null.value().rows.size(), 1u);
  EXPECT_EQ(all_null.value().rows[0][0].GetInt8(), 1);
  EXPECT_EQ(all_null.value().rows[0][1].GetInt8(), 0);
  for (size_t c = 2; c < 8; ++c) {
    EXPECT_TRUE(all_null.value().rows[0][c].IsNull()) << "col " << c;
  }

  // INT8 / FLOAT8 / NUMERIC SUM overflow -> 22003
  ASSERT_TRUE(
      s->Execute("CREATE TABLE ovf (id INT PRIMARY KEY, bi BIGINT, "
                 "fp DOUBLE PRECISION, num NUMERIC(38, 6))")
          .ok());
  ASSERT_TRUE(
      s->Execute("INSERT INTO ovf VALUES "
                 "(1, 9223372036854775800, 1e308, "
                 "'90000000000000000000000000000000.000000'), "
                 "(2, 100, 1e308, "
                 "'90000000000000000000000000000000.000000')")
          .ok());

  auto int_ovf = RunSqlViaExecutor(db.get(), "SELECT SUM(bi) FROM ovf");
  EXPECT_FALSE(int_ovf.ok());
  EXPECT_EQ(int_ovf.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

  auto fp_ovf = RunSqlViaExecutor(db.get(), "SELECT SUM(fp) FROM ovf");
  EXPECT_FALSE(fp_ovf.ok());
  EXPECT_EQ(fp_ovf.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

  auto num_ovf = RunSqlViaExecutor(db.get(), "SELECT SUM(num) FROM ovf");
  EXPECT_FALSE(num_ovf.ok());
  EXPECT_EQ(num_ovf.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

  // AVG(NUMERIC) succeeds even when intermediate SUM exceeds 10^38 if average fits!
  auto num_avg_ok = RunSqlViaExecutor(db.get(), "SELECT AVG(num) FROM ovf");
  ASSERT_TRUE(num_avg_ok.ok()) << num_avg_ok.status().message();
  EXPECT_EQ(num_avg_ok.value().rows[0][0].ToPgText(),
            "90000000000000000000000000000000.000000");

  // AVG(INT8) uses Int128 sum so averaging huge INT8s never overflows int64_t!
  auto int_avg_ok = RunSqlViaExecutor(db.get(), "SELECT AVG(bi) FROM ovf");
  ASSERT_TRUE(int_avg_ok.ok()) << int_avg_ok.status().message();
  EXPECT_GT(int_avg_ok.value().rows[0][0].GetFloat8(), 4e18);
}

TEST(M3AggSortLimitTest, MultiBatchSortDistinctLimitAndTelemetry) {
  ScopedTempDir tmp("rocksql_m3_multi_batch_tel");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  ASSERT_TRUE(
      s->Execute("CREATE TABLE items (id INT PRIMARY KEY, grp INT, v INT)")
          .ok());

  // Insert 2,500 rows (> 2x kStandardVectorSize) to verify multi-batch emission
  // across SortSource, DistinctSource, HashAggSource, and PhysicalLimit.
  for (int base = 0; base < 2500; base += 250) {
    std::string sql = "INSERT INTO items VALUES ";
    for (int i = 0; i < 250; ++i) {
      int id = base + i;
      if (i > 0) sql += ",";
      sql += "(" + std::to_string(id) + "," + std::to_string(id % 1200) + "," +
             std::to_string(2500 - id) + ")";
    }
    ASSERT_TRUE(s->Execute(sql).ok());
  }

  // Multi-batch DistinctSource (> 1024 unique groups) + SortSource (> 1024)
  // + Limit spanning batch boundary (OFFSET 1020 LIMIT 10 -> [1020..1029]).
  auto res = RunSqlViaExecutor(
      db.get(),
      "SELECT DISTINCT grp FROM items ORDER BY grp ASC LIMIT 10 OFFSET 1020");
  ASSERT_TRUE(res.ok()) << res.status().message();
  ASSERT_EQ(res.value().rows.size(), 10u);
  for (int i = 0; i < 10; ++i) {
    EXPECT_EQ(res.value().rows[i][0].GetInt4(), 1020 + i);
  }

  // Verify EXPLAIN ANALYZE telemetry includes actual rows across breakers!
  EXPECT_NE(res.value().explain_analyze.find("Limit"), std::string::npos);
  EXPECT_NE(res.value().explain_analyze.find("Sort"), std::string::npos);
  EXPECT_NE(res.value().explain_analyze.find("Distinct"), std::string::npos);
  EXPECT_NE(res.value().explain_analyze.find("actual rows=10 "),
            std::string::npos);
  EXPECT_NE(res.value().explain_analyze.find("actual rows=1200 "),
            std::string::npos);
  EXPECT_NE(res.value().explain_analyze.find("actual rows=2500 "),
            std::string::npos);

  // LIMIT 0 returns 0 rows immediately without scanning all batches
  auto lim0 = RunSqlViaExecutor(db.get(), "SELECT id FROM items LIMIT 0");
  ASSERT_TRUE(lim0.ok()) << lim0.status().message();
  EXPECT_TRUE(lim0.value().rows.empty());
  EXPECT_NE(lim0.value().explain_analyze.find("actual rows=0 "),
            std::string::npos);

  // Multi-key stable sort with mixed directions & NULLS FIRST / NULLS LAST
  ASSERT_TRUE(
      s->Execute("CREATE TABLE pairs (id INT PRIMARY KEY, a INT, b INT)")
          .ok());
  ASSERT_TRUE(
      s->Execute("INSERT INTO pairs VALUES "
                 "(1, 1, 10), (2, 1, 20), (3, NULL, 5), (4, 2, NULL), (5, 2, 1)")
          .ok());
  auto sorted = RunSqlViaExecutor(
      db.get(),
      "SELECT id, a, b FROM pairs ORDER BY a ASC NULLS FIRST, b DESC NULLS LAST");
  ASSERT_TRUE(sorted.ok());
  ASSERT_EQ(sorted.value().rows.size(), 5u);
  EXPECT_EQ(sorted.value().rows[0][0].GetInt4(), 3);
  EXPECT_EQ(sorted.value().rows[1][0].GetInt4(), 2);
  EXPECT_EQ(sorted.value().rows[2][0].GetInt4(), 1);
  EXPECT_EQ(sorted.value().rows[3][0].GetInt4(), 5);
  EXPECT_EQ(sorted.value().rows[4][0].GetInt4(), 4);

  // Multi-batch HashAggSource (> 1024 groups)
  auto agg_mb = RunSqlViaExecutor(
      db.get(),
      "SELECT grp, COUNT(*) FROM items GROUP BY grp ORDER BY grp DESC LIMIT 3");
  ASSERT_TRUE(agg_mb.ok());
  ASSERT_EQ(agg_mb.value().rows.size(), 3u);
  EXPECT_EQ(agg_mb.value().rows[0][0].GetInt4(), 1199);
  EXPECT_EQ(agg_mb.value().rows[0][1].GetInt8(), 2);
}

TEST(M3AggSortLimitTest, PipelineHaveMoreOutputAndJoinUnsupportedError) {
  // Directly exercise `OperatorResult::HAVE_MORE_OUTPUT` followed by
  // `PhysicalLimit` inside `Pipeline::Execute()`.
  {
    auto src = std::make_unique<SingleBatchInt4Source>(3);
    std::vector<std::unique_ptr<PhysicalOperator>> ops;
    ops.push_back(std::make_unique<FanOutDuplicateOp>(3));
    ops.push_back(std::make_unique<PhysicalLimit>(
        /*limit=*/5, /*offset=*/2,
        std::vector<LogicalType>{LogicalType{TypeId::INT4}}));
    auto sink = std::make_unique<QueryResultSink>();
    QueryResultSink* sink_ptr = sink.get();

    Pipeline pipe(std::move(src), std::move(ops), std::move(sink));
    ASSERT_TRUE(pipe.Execute().ok());

    // Fan-out emits: [0, 1, 2], [100, 101, 102], [200, 201, 202]
    // OFFSET 2 LIMIT 5 -> [2, 100, 101, 102, 200]
    ASSERT_EQ(sink_ptr->rows().size(), 5u);
    EXPECT_EQ(sink_ptr->rows()[0][0].GetInt4(), 2);
    EXPECT_EQ(sink_ptr->rows()[1][0].GetInt4(), 100);
    EXPECT_EQ(sink_ptr->rows()[2][0].GetInt4(), 101);
    EXPECT_EQ(sink_ptr->rows()[3][0].GetInt4(), 102);
    EXPECT_EQ(sink_ptr->rows()[4][0].GetInt4(), 200);
  }

  // Regression: upstream `PhysicalLimit` returning `OperatorResult::FINISHED`
  // with its final non-empty slice MUST still allow a downstream fan-out
  // operator (`FanOutDuplicateOp`) to complete all `HAVE_MORE_OUTPUT` rounds.
  {
    auto src = std::make_unique<SingleBatchInt4Source>(5);
    std::vector<std::unique_ptr<PhysicalOperator>> ops;
    ops.push_back(std::make_unique<PhysicalLimit>(
        /*limit=*/2, /*offset=*/0,
        std::vector<LogicalType>{LogicalType{TypeId::INT4}}));
    ops.push_back(std::make_unique<FanOutDuplicateOp>(3));
    auto sink = std::make_unique<QueryResultSink>();
    QueryResultSink* sink_ptr = sink.get();

    Pipeline pipe(std::move(src), std::move(ops), std::move(sink));
    ASSERT_TRUE(pipe.Execute().ok());

    // Limit slices [0, 1] and returns FINISHED; FanOutDuplicateOp(3) emits
    // [0, 1], [100, 101], [200, 201].
    ASSERT_EQ(sink_ptr->rows().size(), 6u);
    EXPECT_EQ(sink_ptr->rows()[0][0].GetInt4(), 0);
    EXPECT_EQ(sink_ptr->rows()[1][0].GetInt4(), 1);
    EXPECT_EQ(sink_ptr->rows()[2][0].GetInt4(), 100);
    EXPECT_EQ(sink_ptr->rows()[3][0].GetInt4(), 101);
    EXPECT_EQ(sink_ptr->rows()[4][0].GetInt4(), 200);
    EXPECT_EQ(sink_ptr->rows()[5][0].GetInt4(), 201);
  }

  // M1/M2 single-pipeline `PipelineBuilder::Build` rejects joins with 0A000,
  // while M3 `PipelineBuilder::BuildExecutor` executes them cleanly.
  ScopedTempDir tmp("rocksql_m3_join_stub");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();
  ASSERT_TRUE(s->Execute("CREATE TABLE a (id INT PRIMARY KEY)").ok());
  ASSERT_TRUE(s->Execute("CREATE TABLE b (id INT PRIMARY KEY)").ok());

  {
    auto stmts = Parser::Parse("SELECT a.id FROM a JOIN b ON a.id = b.id").value();
    auto bound = Binder::Bind(*stmts[0], *db->catalog()).value();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound).value(), db->catalog());
    auto phys = Planner::CreatePhysicalPlan(*log, db->catalog()).value();
    auto txn = db->txn_manager()->Begin();
    auto single_pipe =
        PipelineBuilder::Build(*phys, txn.get(), db->catalog());
    EXPECT_FALSE(single_pipe.ok());
    EXPECT_EQ(single_pipe.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);
    db->txn_manager()->Abort(txn.get());
  }

  auto join_res = RunSqlViaExecutor(
      db.get(), "SELECT a.id FROM a JOIN b ON a.id = b.id");
  ASSERT_TRUE(join_res.ok()) << join_res.status().message();
  EXPECT_TRUE(join_res.value().rows.empty());

  // Verify DML via BuildExecutor records rows_affected() & telemetry accurately.
  {
    auto stmts = Parser::Parse("INSERT INTO a VALUES (1), (2), (3)").value();
    auto bound = Binder::Bind(*stmts[0], *db->catalog()).value();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound).value(), db->catalog());
    auto phys = Planner::CreatePhysicalPlan(*log, db->catalog()).value();
    auto txn = db->txn_manager()->Begin();
    auto exec =
        PipelineBuilder::BuildExecutor(*phys, txn.get(), db->catalog(), true)
            .value();
    ASSERT_TRUE(exec->Execute().ok());
    EXPECT_EQ(exec->rows_affected(), 3u);
    std::string ex = Planner::FormatExplain(*phys, &exec->telemetry());
    EXPECT_NE(ex.find("Insert into a"), std::string::npos);
    EXPECT_NE(ex.find("actual rows=3 "), std::string::npos);
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
  }
}
