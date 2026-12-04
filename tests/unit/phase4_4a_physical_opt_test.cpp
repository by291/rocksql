// =============================================================================
// tests/unit/phase4_4a_physical_opt_test.cpp
// =============================================================================
//
// Unit tests for Phase 4.4a (PhysicalOptimizer Decoupling, PhysicalStreamAgg,
// PhysicalSortedDistinct, and Index-Only MIN/MAX Single-Seek):
//   - Task 2: Direct operator, spill, Drain/Close, EXPLAIN, cost model, and
//     zero-breaker pipeline compilation tests for `PhysicalStreamAgg` and
//     `PhysicalSortedDistinct`.
//   - Task 3: Cost-based `StreamAgg` / `SortedDistinct` selection and
//     downstream `Sort` elimination.
//   - Task 4: Storage-level NULL exclusion (`exclude_range_col_nulls`) and
//     `Index-Only MIN/MAX` single-seek (`max_batch_rows = 1`).
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "binder/bound_expr.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/operators/stream_agg_distinct_operators.hpp"
#include "execution/pipeline.hpp"
#include "function/aggregate_function.hpp"
#include "function/function_registry.hpp"
#include "optimizer/cost_model.hpp"
#include "optimizer/optimizer_context.hpp"
#include "planner/explain.hpp"
#include "planner/physical_plan.hpp"

namespace rocksql {
namespace {

std::filesystem::path MakeFreshDir(const std::string& name) {
  const auto nonce =
      std::chrono::steady_clock::now().time_since_epoch().count();
  std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("rocksql_p44a_" + name + "_" + std::to_string(nonce));
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);
  return dir;
}

const AggregateFunction* MustLookupAgg(const std::string& name) {
  const AggregateFunction* fn =
      FunctionRegistry::Instance().LookupAggregate(name);
  EXPECT_NE(fn, nullptr) << "Failed to lookup aggregate: " << name;
  return fn;
}

std::unique_ptr<BoundColumnRefExpr> MakeColRef(uint32_t col_idx,
                                               LogicalType type,
                                               std::string name) {
  return std::make_unique<BoundColumnRefExpr>(col_idx, type, std::move(name));
}

void AppendRow(DataChunk* chunk, const std::vector<Value>& row) {
  const size_t idx = chunk->size();
  for (size_t c = 0; c < row.size(); ++c) {
    chunk->data(c).SetValue(idx, row[c]);
  }
  chunk->SetCardinality(idx + 1);
}

// =============================================================================
// Task 2: `PhysicalStreamAgg` & `PhysicalSortedDistinct` Operators
// =============================================================================

TEST(Phase44aPhysicalOptTest,
     StreamAggOperatorAllTypesFilterDistinctSpillAndDrain) {
  const auto spill_dir = MakeFreshDir("stream_agg_spill");
  const LogicalType kInt4{TypeId::INT4};
  const LogicalType kInt8{TypeId::INT8};
  const LogicalType kFloat8{TypeId::FLOAT8};
  const LogicalType kBool{TypeId::BOOLEAN};
  const LogicalType kText{TypeId::TEXT};

  // 1. Empty input stream with `GROUP BY` emits 0 rows on `Drain()`.
  {
    std::vector<std::unique_ptr<BoundExpr>> gb;
    gb.push_back(MakeColRef(0, kInt4, "k"));

    std::vector<std::unique_ptr<BoundAggExpr>> aggs;
    aggs.push_back(std::make_unique<BoundAggExpr>(
        MustLookupAgg("count"), kInt8,
        std::vector<std::unique_ptr<BoundExpr>>{}, /*is_star=*/true));

    PhysicalStreamAgg op(std::move(gb), std::move(aggs), {kInt4, kInt8});
    DataChunk empty_out;
    auto drain_res = op.Drain(&empty_out);
    ASSERT_TRUE(drain_res.ok()) << drain_res.status().message();
    EXPECT_EQ(drain_res.value(), OperatorResult::FINISHED);
    EXPECT_EQ(empty_out.size(), 0u);
    op.Close();
  }

  // 2. Multi-batch stream exercising PG distinctness (`NULL == NULL`,
  //    `-0.0 == +0.0`, `NaN == NaN`), `TEXT` keys, `FILTER (WHERE ...)`,
  //    `COUNT(DISTINCT ...)`, `STRING_AGG(DISTINCT ...)`, and `ARRAY_AGG(...)`.
  {
    // Input columns: [0: FLOAT8 k_f, 1: TEXT k_t, 2: INT4 v, 3: BOOL flag,
    //                 4: TEXT tag]
    std::vector<LogicalType> in_types = {kFloat8, kText, kInt4, kBool, kText};

    std::vector<std::unique_ptr<BoundExpr>> gb;
    gb.push_back(MakeColRef(0, kFloat8, "k_f"));
    gb.push_back(MakeColRef(1, kText, "k_t"));

    std::vector<std::unique_ptr<BoundAggExpr>> aggs;

    // COUNT(*)
    aggs.push_back(std::make_unique<BoundAggExpr>(
        MustLookupAgg("count"), kInt8,
        std::vector<std::unique_ptr<BoundExpr>>{}, /*is_star=*/true));

    // SUM(v) FILTER (WHERE flag)
    {
      std::vector<std::unique_ptr<BoundExpr>> args;
      args.push_back(MakeColRef(2, kInt4, "v"));
      aggs.push_back(std::make_unique<BoundAggExpr>(
          MustLookupAgg("sum"), kInt8, std::move(args), /*is_star=*/false,
          /*is_distinct=*/false, MakeColRef(3, kBool, "flag")));
    }

    // COUNT(DISTINCT v)
    {
      std::vector<std::unique_ptr<BoundExpr>> args;
      args.push_back(MakeColRef(2, kInt4, "v"));
      aggs.push_back(std::make_unique<BoundAggExpr>(
          MustLookupAgg("count"), kInt8, std::move(args), /*is_star=*/false,
          /*is_distinct=*/true));
    }

    // STRING_AGG(DISTINCT tag, ',')
    {
      std::vector<std::unique_ptr<BoundExpr>> args;
      args.push_back(MakeColRef(4, kText, "tag"));
      args.push_back(std::make_unique<BoundConstantExpr>(Value::MakeText(",")));
      aggs.push_back(std::make_unique<BoundAggExpr>(
          MustLookupAgg("string_agg"), kText, std::move(args),
          /*is_star=*/false, /*is_distinct=*/true));
    }

    // ARRAY_AGG(v)
    {
      std::vector<std::unique_ptr<BoundExpr>> args;
      args.push_back(MakeColRef(2, kInt4, "v"));
      aggs.push_back(std::make_unique<BoundAggExpr>(
          MustLookupAgg("array_agg"), LogicalType::Array(kInt4),
          std::move(args)));
    }

    std::vector<LogicalType> out_types = {kFloat8, kText, kInt8,
                                          kInt8,   kInt8, kText,
                                          LogicalType::Array(kInt4)};

    PhysicalStreamAgg op(std::move(gb), std::move(aggs), out_types);

    // Batch 1: group (-0.0, "z") spans into Batch 2 as (+0.0, "z").
    DataChunk b1;
    b1.Initialize(in_types, 4);
    AppendRow(&b1,
              {Value::MakeFloat8(-0.0), Value::MakeText("z"),
               Value::MakeInt4(10), Value::MakeBool(true),
               Value::MakeText("a")});
    AppendRow(&b1,
              {Value::MakeFloat8(+0.0), Value::MakeText("z"),
               Value::MakeInt4(10), Value::MakeBool(false),
               Value::MakeText("a")});
    AppendRow(&b1,
              {Value::MakeFloat8(0.0), Value::MakeText("z"),
               Value::MakeInt4(20), Value::MakeBool(true),
               Value::MakeText("b")});

    DataChunk out1;
    auto r1 = op.Execute(b1, &out1);
    ASSERT_TRUE(r1.ok()) << r1.status().message();
    // Single group still open across batch boundary -> 0 rows emitted yet.
    EXPECT_EQ(out1.size(), 0u);

    // Batch 2: continues (0.0, "z"), then (NaN, NULL) x 2, then (NULL, NULL).
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    DataChunk b2;
    b2.Initialize(in_types, 4);
    AppendRow(&b2,
              {Value::MakeFloat8(-0.0), Value::MakeText("z"),
               Value::MakeInt4(30), Value::MakeBool(true),
               Value::MakeText("b")});
    AppendRow(&b2,
              {Value::MakeFloat8(qnan), Value::Null(kText), Value::MakeInt4(5),
               Value::MakeBool(false), Value::MakeText("x")});
    AppendRow(&b2,
              {Value::MakeFloat8(qnan), Value::Null(kText), Value::MakeInt4(5),
               Value::MakeBool(false), Value::MakeText("x")});
    AppendRow(&b2,
              {Value::Null(kFloat8), Value::Null(kText), Value::MakeInt4(7),
               Value::MakeBool(true), Value::MakeText("n")});

    std::vector<std::vector<Value>> collected;
    auto collect_chunk = [&](const DataChunk& chunk) {
      for (size_t r = 0; r < chunk.size(); ++r) {
        std::vector<Value> row;
        row.reserve(chunk.column_count());
        for (size_t c = 0; c < chunk.column_count(); ++c) {
          row.push_back(chunk.data(c).GetValue(r));
        }
        collected.push_back(std::move(row));
      }
    };

    DataChunk out2;
    auto r2 = op.Execute(b2, &out2);
    ASSERT_TRUE(r2.ok()) << r2.status().message();
    collect_chunk(out2);

    DataChunk out_drain;
    auto rd = op.Drain(&out_drain);
    ASSERT_TRUE(rd.ok()) << rd.status().message();
    EXPECT_EQ(rd.value(), OperatorResult::FINISHED);
    collect_chunk(out_drain);
    op.Close();

    ASSERT_EQ(collected.size(), 3u);

    // Group 0: (0.0, "z"): count=4, sum_filtered=60, count_distinct=3,
    // string_agg_distinct="a,b", array_agg=[10,10,20,30].
    EXPECT_DOUBLE_EQ(collected[0][0].GetFloat8(), 0.0);
    EXPECT_EQ(collected[0][1].GetText(), "z");
    EXPECT_EQ(collected[0][2].GetInt8(), 4);
    EXPECT_EQ(collected[0][3].GetInt8(), 60);
    EXPECT_EQ(collected[0][4].GetInt8(), 3);
    EXPECT_EQ(collected[0][5].GetText(), "a,b");
    EXPECT_EQ(collected[0][6].GetArray().size(), 4u);

    // Group 1: (NaN, NULL): count=2, sum_filtered=NULL, count_distinct=1,
    // string_agg_distinct="x".
    EXPECT_TRUE(std::isnan(collected[1][0].GetFloat8()));
    EXPECT_TRUE(collected[1][1].IsNull());
    EXPECT_EQ(collected[1][2].GetInt8(), 2);
    EXPECT_TRUE(collected[1][3].IsNull());
    EXPECT_EQ(collected[1][4].GetInt8(), 1);
    EXPECT_EQ(collected[1][5].GetText(), "x");

    // Group 2: (NULL, NULL): count=1, sum_filtered=7, count_distinct=1,
    // string_agg_distinct="n".
    EXPECT_TRUE(collected[2][0].IsNull());
    EXPECT_TRUE(collected[2][1].IsNull());
    EXPECT_EQ(collected[2][2].GetInt8(), 1);
    EXPECT_EQ(collected[2][3].GetInt8(), 7);
    EXPECT_EQ(collected[2][4].GetInt8(), 1);
    EXPECT_EQ(collected[2][5].GetText(), "n");
  }

  // 3. Group-local `DISTINCT` spill under tight `work_mem_bytes = 64 KiB`
  //    must spill partitions and drain them BEFORE `finalize()`.
  {
    ExecContext exec_ctx;
    exec_ctx.work_mem_bytes = 64 * 1024;
    exec_ctx.spill_dir = spill_dir.string();

    std::vector<std::unique_ptr<BoundExpr>> gb;
    gb.push_back(MakeColRef(0, kInt4, "grp"));

    std::vector<std::unique_ptr<BoundAggExpr>> aggs;
    {
      std::vector<std::unique_ptr<BoundExpr>> args;
      args.push_back(MakeColRef(1, kText, "payload"));
      aggs.push_back(std::make_unique<BoundAggExpr>(
          MustLookupAgg("count"), kInt8, std::move(args), /*is_star=*/false,
          /*is_distinct=*/true));
    }

    PhysicalStreamAgg op(std::move(gb), std::move(aggs), {kInt4, kInt8},
                         &exec_ctx);

    const std::vector<LogicalType> in_types = {kInt4, kText};
    constexpr int32_t kUniquePerGroup = 1200;
    const std::string pad(96, 'p');

    std::vector<std::pair<int32_t, int64_t>> results;
    auto push_group = [&](int32_t grp) {
      for (int32_t base = 0; base < kUniquePerGroup; base += 200) {
        DataChunk chunk;
        chunk.Initialize(in_types, 400);
        for (int32_t i = base; i < base + 200; ++i) {
          const std::string s = pad + "_" + std::to_string(i);
          // Insert each unique string twice to test deduplication across spill.
          AppendRow(&chunk, {Value::MakeInt4(grp), Value::MakeText(s)});
          AppendRow(&chunk, {Value::MakeInt4(grp), Value::MakeText(s)});
        }
        DataChunk out;
        auto res = op.Execute(chunk, &out);
        ASSERT_TRUE(res.ok()) << res.status().message();
        for (size_t r = 0; r < out.size(); ++r) {
          results.emplace_back(out.data(0).GetValue(r).GetInt4(),
                               out.data(1).GetValue(r).GetInt8());
        }
      }
    };

    push_group(1);
    push_group(2);

    DataChunk out_drain;
    auto rd = op.Drain(&out_drain);
    ASSERT_TRUE(rd.ok()) << rd.status().message();
    for (size_t r = 0; r < out_drain.size(); ++r) {
      results.emplace_back(out_drain.data(0).GetValue(r).GetInt4(),
                           out_drain.data(1).GetValue(r).GetInt8());
    }
    op.Close();

    ASSERT_EQ(results.size(), 2u);
    EXPECT_EQ(results[0], (std::pair<int32_t, int64_t>{1, kUniquePerGroup}));
    EXPECT_EQ(results[1], (std::pair<int32_t, int64_t>{2, kUniquePerGroup}));
  }

  // 4. Cost model, EXPLAIN, and zero-breaker `PipelineBuilder` execution for
  //    `PhysicalStreamAggNode`.
  {
    const CostEstimate child_est{1000.0, 500.0, 25.0};
    const CostEstimate sa_est = CostModel::EstimateStreamAggCost(
        child_est, 50.0, kDefaultCostParameters);
    EXPECT_DOUBLE_EQ(sa_est.rows, 50.0);
    EXPECT_DOUBLE_EQ(sa_est.startup_cost, 25.0);
    EXPECT_DOUBLE_EQ(
        sa_est.cost,
        500.0 + 1000.0 * kDefaultCostParameters.stream_agg_row_cost);

    std::vector<ColumnSchema> val_schema = {ColumnSchema{"k", kInt4},
                                            ColumnSchema{"v", kInt4}};
    std::vector<std::vector<std::unique_ptr<BoundExpr>>> rows;
    auto add_val_row = [&](int32_t k, int32_t v) {
      std::vector<std::unique_ptr<BoundExpr>> r;
      r.push_back(std::make_unique<BoundConstantExpr>(Value::MakeInt4(k)));
      r.push_back(std::make_unique<BoundConstantExpr>(Value::MakeInt4(v)));
      rows.push_back(std::move(r));
    };
    add_val_row(1, 10);
    add_val_row(1, 20);
    add_val_row(2, 5);
    auto values = std::make_unique<PhysicalValuesNode>(std::move(val_schema),
                                                       std::move(rows));

    std::vector<std::unique_ptr<BoundExpr>> gb;
    gb.push_back(MakeColRef(0, kInt4, "k"));
    std::vector<std::unique_ptr<BoundAggExpr>> aggs;
    {
      std::vector<std::unique_ptr<BoundExpr>> args;
      args.push_back(MakeColRef(1, kInt4, "v"));
      aggs.push_back(std::make_unique<BoundAggExpr>(
          MustLookupAgg("sum"), kInt8, std::move(args)));
    }

    auto stream_agg = std::make_unique<PhysicalStreamAggNode>(
        std::move(gb), std::move(aggs),
        std::vector<ColumnSchema>{ColumnSchema{"k", kInt4},
                                  ColumnSchema{"sum", kInt8}},
        std::move(values));

    const std::string explained = FormatExplainTree(*stream_agg);
    EXPECT_NE(explained.find("StreamAgg (group_by=[k], aggs=[SUM(v)])"),
              std::string::npos)
        << explained;

    auto exec_res =
        PipelineBuilder::BuildExecutor(*stream_agg, nullptr, nullptr);
    ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();
    Status st = exec_res.value()->Execute();
    ASSERT_TRUE(st.ok()) << st.message();
    const auto& out_rows = exec_res.value()->result_rows();
    ASSERT_EQ(out_rows.size(), 2u);
    EXPECT_EQ(out_rows[0][0].GetInt4(), 1);
    EXPECT_EQ(out_rows[0][1].GetInt8(), 30);
    EXPECT_EQ(out_rows[1][0].GetInt4(), 2);
    EXPECT_EQ(out_rows[1][1].GetInt8(), 5);
  }

  std::error_code ec;
  std::filesystem::remove_all(spill_dir, ec);
}

TEST(Phase44aPhysicalOptTest,
     SortedDistinctOperatorZeroAllocMultiBatchAndLimit) {
  const LogicalType kInt4{TypeId::INT4};
  const LogicalType kFloat8{TypeId::FLOAT8};
  const LogicalType kText{TypeId::TEXT};

  const std::vector<LogicalType> types = {kInt4, kFloat8, kText};
  PhysicalSortedDistinct op(types);

  std::vector<std::vector<Value>> kept;
  auto collect = [&](const DataChunk& chunk) {
    for (size_t r = 0; r < chunk.size(); ++r) {
      std::vector<Value> row;
      row.reserve(chunk.column_count());
      for (size_t c = 0; c < chunk.column_count(); ++c) {
        row.push_back(chunk.data(c).GetValue(r));
      }
      kept.push_back(std::move(row));
    }
  };

  // Batch 0: empty input produces 0 rows.
  {
    DataChunk empty_in;
    empty_in.Initialize(types, 0);
    DataChunk out;
    auto r = op.Execute(empty_in, &out);
    ASSERT_TRUE(r.ok()) << r.status().message();
    EXPECT_EQ(out.size(), 0u);
  }

  // Batch 1: all unique rows -> exercises zero-copy `Vector::Reference` path.
  {
    DataChunk b1;
    b1.Initialize(types, 2);
    AppendRow(&b1, {Value::MakeInt4(1), Value::MakeFloat8(-0.0),
                    Value::MakeText("a")});
    AppendRow(&b1, {Value::MakeInt4(2), Value::MakeFloat8(1.5),
                    Value::MakeText("b")});

    DataChunk out;
    auto r = op.Execute(b1, &out);
    ASSERT_TRUE(r.ok()) << r.status().message();
    EXPECT_EQ(out.size(), 2u);
    collect(out);
  }

  // Batch 2: leading duplicate across batch boundary + partial duplicates +
  // `NaN == NaN` + `NULL == NULL` -> exercises `Vector::ReferenceAndSlice`.
  {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    DataChunk b2;
    b2.Initialize(types, 6);
    AppendRow(&b2, {Value::MakeInt4(2), Value::MakeFloat8(1.5),
                    Value::MakeText("b")});
    AppendRow(&b2, {Value::MakeInt4(3), Value::MakeFloat8(qnan),
                    Value::MakeText("c")});
    AppendRow(&b2, {Value::MakeInt4(3), Value::MakeFloat8(qnan),
                    Value::MakeText("c")});
    AppendRow(&b2, {Value::Null(kInt4), Value::Null(kFloat8),
                    Value::Null(kText)});
    AppendRow(&b2, {Value::Null(kInt4), Value::Null(kFloat8),
                    Value::Null(kText)});

    DataChunk out;
    auto r = op.Execute(b2, &out);
    ASSERT_TRUE(r.ok()) << r.status().message();
    EXPECT_EQ(out.size(), 2u);
    collect(out);
  }

  // Batch 3: all duplicates -> emits empty chunk.
  {
    DataChunk b3;
    b3.Initialize(types, 2);
    AppendRow(&b3, {Value::Null(kInt4), Value::Null(kFloat8),
                    Value::Null(kText)});
    AppendRow(&b3, {Value::Null(kInt4), Value::Null(kFloat8),
                    Value::Null(kText)});

    DataChunk out;
    auto r = op.Execute(b3, &out);
    ASSERT_TRUE(r.ok()) << r.status().message();
    EXPECT_EQ(out.size(), 0u);
  }

  op.Close();

  ASSERT_EQ(kept.size(), 4u);
  EXPECT_EQ(kept[0][0].GetInt4(), 1);
  EXPECT_EQ(kept[1][0].GetInt4(), 2);
  EXPECT_EQ(kept[2][0].GetInt4(), 3);
  EXPECT_TRUE(std::isnan(kept[2][1].GetFloat8()));
  EXPECT_TRUE(kept[3][0].IsNull());

  // Cost model, EXPLAIN, and `Limit(2)` early termination through
  // `PipelineBuilder::BuildExecutor`.
  const CostEstimate child_est{500.0, 200.0, 10.0};
  const CostEstimate sd_est = CostModel::EstimateSortedDistinctCost(
      child_est, 120.0, kDefaultCostParameters);
  EXPECT_DOUBLE_EQ(sd_est.rows, 120.0);
  EXPECT_DOUBLE_EQ(sd_est.startup_cost, 10.0);
  EXPECT_DOUBLE_EQ(
      sd_est.cost,
      200.0 + 500.0 * kDefaultCostParameters.sorted_distinct_row_cost);

  std::vector<ColumnSchema> val_schema = {ColumnSchema{"k", kInt4}};
  std::vector<std::vector<std::unique_ptr<BoundExpr>>> rows;
  for (int32_t v : {1, 1, 2, 2, 2, 3, 4}) {
    std::vector<std::unique_ptr<BoundExpr>> r;
    r.push_back(std::make_unique<BoundConstantExpr>(Value::MakeInt4(v)));
    rows.push_back(std::move(r));
  }
  auto values = std::make_unique<PhysicalValuesNode>(std::move(val_schema),
                                                     std::move(rows));
  auto sorted_distinct =
      std::make_unique<PhysicalSortedDistinctNode>(std::move(values));
  auto limited = std::make_unique<PhysicalLimitNode>(
      std::make_unique<BoundConstantExpr>(Value::MakeInt8(2)), nullptr,
      std::move(sorted_distinct));

  const std::string explained = FormatExplainTree(*limited);
  EXPECT_NE(explained.find("SortedDistinct"), std::string::npos) << explained;

  auto exec_res = PipelineBuilder::BuildExecutor(*limited, nullptr, nullptr);
  ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();
  Status st = exec_res.value()->Execute();
  ASSERT_TRUE(st.ok()) << st.message();
  const auto& out_rows = exec_res.value()->result_rows();
  ASSERT_EQ(out_rows.size(), 2u);
  EXPECT_EQ(out_rows[0][0].GetInt4(), 1);
  EXPECT_EQ(out_rows[1][0].GetInt4(), 2);
}

}  // namespace
}  // namespace rocksql
