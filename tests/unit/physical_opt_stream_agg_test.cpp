// =============================================================================
// tests/unit/physical_opt_stream_agg_test.cpp
// =============================================================================
//
// Unit tests for PhysicalOptimizer, PhysicalStreamAgg,
// PhysicalSortedDistinct, and Index-Only MIN/MAX Single-Seek:
//   - Task 2: Direct operator, spill, Drain/Close, EXPLAIN, cost model, and
//     zero-breaker pipeline compilation tests for `PhysicalStreamAgg` and
//     `PhysicalSortedDistinct`.
//   - Task 3: Cost-based `StreamAgg` / `SortedDistinct` selection and
//     downstream `Sort` elimination.
//   - Task 4: Storage-level NULL exclusion (`exclude_range_col_nulls`) and
//     `Index-Only MIN/MAX` single-seek (`max_batch_rows = 1`).
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr.hpp"
#include "catalog/catalog.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/operators/stream_agg_distinct_operators.hpp"
#include "execution/pipeline.hpp"
#include "function/aggregate_function.hpp"
#include "function/function_registry.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/logical_plan.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_context.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "plan/explain.hpp"
#include "plan/physical_plan.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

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

std::unique_ptr<PhysicalColumnRefExpr> MakeColRef(uint32_t col_idx,
                                                  LogicalType type,
                                                  std::string /*name*/) {
  return std::make_unique<PhysicalColumnRefExpr>(col_idx, type);
}

PhysicalAggSpec MakeAggSpec(
    const AggregateFunction* func, LogicalType return_type,
    std::vector<std::unique_ptr<PhysicalExpr>> args, bool is_star = false,
    bool is_distinct = false,
    std::unique_ptr<PhysicalExpr> filter_expr = nullptr) {
  PhysicalAggSpec spec;
  spec.func = func;
  spec.return_type = std::move(return_type);
  spec.args = std::move(args);
  spec.is_star = is_star;
  spec.is_distinct = is_distinct;
  spec.filter_expr = std::move(filter_expr);
  return spec;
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

TEST(PhysicalOptStreamAggTest,
     StreamAggOperatorAllTypesFilterDistinctSpillAndDrain) {
  const auto spill_dir = MakeFreshDir("stream_agg_spill");
  const LogicalType kInt4{TypeId::INT4};
  const LogicalType kInt8{TypeId::INT8};
  const LogicalType kFloat8{TypeId::FLOAT8};
  const LogicalType kBool{TypeId::BOOLEAN};
  const LogicalType kText{TypeId::TEXT};

  // 1. Empty input stream with `GROUP BY` emits 0 rows on `Drain()`.
  {
    std::vector<std::unique_ptr<PhysicalExpr>> gb;
    gb.push_back(MakeColRef(0, kInt4, "k"));

    std::vector<PhysicalAggSpec> aggs;
    aggs.push_back(MakeAggSpec(MustLookupAgg("count"), kInt8, {},
                               /*is_star=*/true));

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

    std::vector<std::unique_ptr<PhysicalExpr>> gb;
    gb.push_back(MakeColRef(0, kFloat8, "k_f"));
    gb.push_back(MakeColRef(1, kText, "k_t"));

    std::vector<PhysicalAggSpec> aggs;

    // COUNT(*)
    aggs.push_back(MakeAggSpec(MustLookupAgg("count"), kInt8, {},
                               /*is_star=*/true));

    // SUM(v) FILTER (WHERE flag)
    {
      std::vector<std::unique_ptr<PhysicalExpr>> args;
      args.push_back(MakeColRef(2, kInt4, "v"));
      aggs.push_back(MakeAggSpec(MustLookupAgg("sum"), kInt8, std::move(args),
                                 /*is_star=*/false, /*is_distinct=*/false,
                                 MakeColRef(3, kBool, "flag")));
    }

    // COUNT(DISTINCT v)
    {
      std::vector<std::unique_ptr<PhysicalExpr>> args;
      args.push_back(MakeColRef(2, kInt4, "v"));
      aggs.push_back(MakeAggSpec(MustLookupAgg("count"), kInt8, std::move(args),
                                 /*is_star=*/false, /*is_distinct=*/true));
    }

    // STRING_AGG(DISTINCT tag, ',')
    {
      std::vector<std::unique_ptr<PhysicalExpr>> args;
      args.push_back(MakeColRef(4, kText, "tag"));
      args.push_back(
          std::make_unique<PhysicalConstantExpr>(Value::MakeText(",")));
      aggs.push_back(MakeAggSpec(MustLookupAgg("string_agg"), kText,
                                 std::move(args), /*is_star=*/false,
                                 /*is_distinct=*/true));
    }

    // ARRAY_AGG(v)
    {
      std::vector<std::unique_ptr<PhysicalExpr>> args;
      args.push_back(MakeColRef(2, kInt4, "v"));
      aggs.push_back(MakeAggSpec(MustLookupAgg("array_agg"),
                                 LogicalType::Array(kInt4), std::move(args)));
    }

    std::vector<LogicalType> out_types = {
        kFloat8, kText, kInt8, kInt8, kInt8, kText, LogicalType::Array(kInt4)};

    PhysicalStreamAgg op(std::move(gb), std::move(aggs), out_types);

    // Batch 1: group (-0.0, "z") spans into Batch 2 as (+0.0, "z").
    DataChunk b1;
    b1.Initialize(in_types, 4);
    AppendRow(&b1, {Value::MakeFloat8(-0.0), Value::MakeText("z"),
                    Value::MakeInt4(10), Value::MakeBool(true),
                    Value::MakeText("a")});
    AppendRow(&b1, {Value::MakeFloat8(+0.0), Value::MakeText("z"),
                    Value::MakeInt4(10), Value::MakeBool(false),
                    Value::MakeText("a")});
    AppendRow(
        &b1, {Value::MakeFloat8(0.0), Value::MakeText("z"), Value::MakeInt4(20),
              Value::MakeBool(true), Value::MakeText("b")});

    DataChunk out1;
    auto r1 = op.Execute(b1, &out1);
    ASSERT_TRUE(r1.ok()) << r1.status().message();
    // Single group still open across batch boundary -> 0 rows emitted yet.
    EXPECT_EQ(out1.size(), 0u);

    // Batch 2: continues (0.0, "z"), then (NaN, NULL) x 2, then (NULL, NULL).
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    DataChunk b2;
    b2.Initialize(in_types, 4);
    AppendRow(&b2, {Value::MakeFloat8(-0.0), Value::MakeText("z"),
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
    exec_ctx.config.work_mem_bytes = 64 * 1024;
    exec_ctx.config.spill_dir = spill_dir.string();

    std::vector<std::unique_ptr<PhysicalExpr>> gb;
    gb.push_back(MakeColRef(0, kInt4, "grp"));

    std::vector<PhysicalAggSpec> aggs;
    {
      std::vector<std::unique_ptr<PhysicalExpr>> args;
      args.push_back(MakeColRef(1, kText, "payload"));
      aggs.push_back(MakeAggSpec(MustLookupAgg("count"), kInt8, std::move(args),
                                 /*is_star=*/false, /*is_distinct=*/true));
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
    // `startup = 25 + ((500 - 25) + 1000 * 0.6) * (1 / 50) = 46.5`.
    EXPECT_DOUBLE_EQ(sa_est.startup_cost, 46.5);
    EXPECT_DOUBLE_EQ(
        sa_est.cost,
        500.0 + 1000.0 * kDefaultCostParameters.stream_agg_row_cost);

    std::vector<ColumnSchema> val_schema = {ColumnSchema{"k", kInt4},
                                            ColumnSchema{"v", kInt4}};
    std::vector<std::vector<std::unique_ptr<PhysicalExpr>>> rows;
    auto add_val_row = [&](int32_t k, int32_t v) {
      std::vector<std::unique_ptr<PhysicalExpr>> r;
      r.push_back(std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(k)));
      r.push_back(std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(v)));
      rows.push_back(std::move(r));
    };
    add_val_row(1, 10);
    add_val_row(1, 20);
    add_val_row(2, 5);
    auto values = std::make_unique<PhysicalValuesNode>(std::move(val_schema),
                                                       std::move(rows));

    std::vector<std::unique_ptr<PhysicalExpr>> gb;
    gb.push_back(MakeColRef(0, kInt4, "k"));
    std::vector<PhysicalAggSpec> aggs;
    {
      std::vector<std::unique_ptr<PhysicalExpr>> args;
      args.push_back(MakeColRef(1, kInt4, "v"));
      aggs.push_back(MakeAggSpec(MustLookupAgg("sum"), kInt8, std::move(args)));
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
    const auto out_rows = exec_res.value()->TakeResultRows();
    ASSERT_EQ(out_rows.size(), 2u);
    EXPECT_EQ(out_rows[0][0].GetInt4(), 1);
    EXPECT_EQ(out_rows[0][1].GetInt8(), 30);
    EXPECT_EQ(out_rows[1][0].GetInt4(), 2);
    EXPECT_EQ(out_rows[1][1].GetInt8(), 5);
  }

  std::error_code ec;
  std::filesystem::remove_all(spill_dir, ec);
}

TEST(PhysicalOptStreamAggTest,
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
    AppendRow(&b2,
              {Value::Null(kInt4), Value::Null(kFloat8), Value::Null(kText)});
    AppendRow(&b2,
              {Value::Null(kInt4), Value::Null(kFloat8), Value::Null(kText)});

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
    AppendRow(&b3,
              {Value::Null(kInt4), Value::Null(kFloat8), Value::Null(kText)});
    AppendRow(&b3,
              {Value::Null(kInt4), Value::Null(kFloat8), Value::Null(kText)});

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
  std::vector<std::vector<std::unique_ptr<PhysicalExpr>>> rows;
  for (int32_t v : {1, 1, 2, 2, 2, 3, 4}) {
    std::vector<std::unique_ptr<PhysicalExpr>> r;
    r.push_back(std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(v)));
    rows.push_back(std::move(r));
  }
  auto values = std::make_unique<PhysicalValuesNode>(std::move(val_schema),
                                                     std::move(rows));
  auto sorted_distinct =
      std::make_unique<PhysicalSortedDistinctNode>(std::move(values));
  auto limited = std::make_unique<PhysicalLimitNode>(
      std::make_unique<PhysicalConstantExpr>(Value::MakeInt8(2)), nullptr,
      std::move(sorted_distinct));

  const std::string explained = FormatExplainTree(*limited);
  EXPECT_NE(explained.find("SortedDistinct"), std::string::npos) << explained;

  auto exec_res = PipelineBuilder::BuildExecutor(*limited, nullptr, nullptr);
  ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();
  Status st = exec_res.value()->Execute();
  ASSERT_TRUE(st.ok()) << st.message();
  const auto out_rows = exec_res.value()->TakeResultRows();
  ASSERT_EQ(out_rows.size(), 2u);
  EXPECT_EQ(out_rows[0][0].GetInt4(), 1);
  EXPECT_EQ(out_rows[1][0].GetInt4(), 2);
}

// =============================================================================
// Task 3: Cost-Based `StreamAgg` & `SortedDistinct` Selection
// =============================================================================

namespace {

QueryResult ExecOk(Session& sess, const std::string& sql) {
  auto res = sess.Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                        << "\n  Error: " << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

std::string ExplainText(Session& sess, const std::string& sql) {
  QueryResult qr = ExecOk(sess, "EXPLAIN " + sql);
  std::string out;
  for (const auto& r : qr.rows) {
    if (!r.empty() && !r[0].IsNull()) {
      out += r[0].GetText();
      out += '\n';
    }
  }
  return out;
}

std::vector<std::string> SortedRowText(const QueryResult& qr) {
  std::vector<std::string> lines;
  lines.reserve(qr.rows.size());
  for (const auto& row : qr.rows) {
    std::string line;
    for (size_t c = 0; c < row.size(); ++c) {
      if (c > 0) {
        line += '|';
      }
      line += row[c].IsNull() ? "<NULL>" : row[c].ToPgText();
    }
    lines.push_back(std::move(line));
  }
  std::sort(lines.begin(), lines.end());
  return lines;
}

}  // namespace

TEST(PhysicalOptStreamAggTest,
     StreamAggAndSortedDistinctCostBasedSelectionAndOrderElimination) {
  const auto dir = MakeFreshDir("task3_stream_agg_selection");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE orders ("
         "  id INT PRIMARY KEY,"
         "  acct INT,"
         "  region INT,"
         "  amount INT,"
         "  flag BOOLEAN"
         ")");
  ExecOk(*sess, "CREATE INDEX idx_acct_region ON orders (acct, region)");
  ExecOk(*sess, "CREATE INDEX idx_region ON orders (region)");
  ExecOk(*sess,
         "INSERT INTO orders "
         "SELECT g, g % 40, g % 10, (g * 7) % 100, (g % 2 = 0) "
         "FROM generate_series(1, 1200) g");
  ExecOk(*sess, "ANALYZE orders");

  auto verify_equiv = [&](const std::string& sql) {
    ExecOk(*sess, "SET enable_indexscan = on");
    const QueryResult opt_res = ExecOk(*sess, sql);
    ExecOk(*sess, "SET enable_indexscan = off");
    const QueryResult base_res = ExecOk(*sess, sql);
    ExecOk(*sess, "SET enable_indexscan = on");
    EXPECT_EQ(SortedRowText(opt_res), SortedRowText(base_res)) << sql;
  };

  // 1. Covering index `GROUP BY acct` -> `StreamAgg` over covering `IndexScan`,
  //    zero `Sort`. Non-covering full-table `GROUP BY acct` stays `HashAgg`
  //    (cheaper than 1200 random base-table lookups), while adding `ORDER BY
  //    acct LIMIT 3` switches to streaming `Limit -> StreamAgg -> IndexScan`!
  {
    const std::string cov_sql =
        "SELECT acct, COUNT(*), SUM(region) FROM orders GROUP BY acct";
    const std::string cov_plan = ExplainText(*sess, cov_sql);
    EXPECT_NE(cov_plan.find("StreamAgg"), std::string::npos) << cov_plan;
    EXPECT_EQ(cov_plan.find("Sort ("), std::string::npos) << cov_plan;
    verify_equiv(cov_sql);

    const std::string non_cov_full =
        "SELECT acct, COUNT(*), SUM(amount) FILTER (WHERE flag) "
        "FROM orders GROUP BY acct";
    const std::string non_cov_plan = ExplainText(*sess, non_cov_full);
    EXPECT_NE(non_cov_plan.find("HashAgg"), std::string::npos) << non_cov_plan;
    verify_equiv(non_cov_full);

    const std::string non_cov_lim =
        "SELECT acct, COUNT(*), SUM(amount) FILTER (WHERE flag) "
        "FROM orders GROUP BY acct ORDER BY acct LIMIT 3";
    const std::string non_cov_lim_plan = ExplainText(*sess, non_cov_lim);
    EXPECT_NE(non_cov_lim_plan.find("StreamAgg"), std::string::npos)
        << non_cov_lim_plan;
    EXPECT_EQ(non_cov_lim_plan.find("Sort ("), std::string::npos)
        << non_cov_lim_plan;
    verify_equiv(non_cov_lim);
  }

  // 2. Ordered `GROUP BY acct ORDER BY acct DESC` over covering index ->
  //    `StreamAgg` over `IndexScan (BACKWARD)`, zero `Sort`!
  {
    const std::string sql =
        "SELECT acct, SUM(region) FROM orders GROUP BY acct ORDER BY acct DESC";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_NE(plan.find("StreamAgg"), std::string::npos) << plan;
    EXPECT_NE(plan.find("backward"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("Sort ("), std::string::npos) << plan;
    verify_equiv(sql);
  }

  // 3. Reversed permutation `GROUP BY region, acct` matches composite index
  //    `(acct, region)` via `GroupByOrderSatisfied` permutation matching!
  {
    const std::string sql =
        "SELECT region, acct, COUNT(*) FROM orders GROUP BY region, acct";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_NE(plan.find("StreamAgg"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("Sort ("), std::string::npos) << plan;
    verify_equiv(sql);
  }

  // 4. Constant-binding skip: `WHERE acct = 5 GROUP BY acct, region` satisfied
  //    by `idx_acct_region` (with `acct` constant) OR `idx_region`!
  {
    const std::string sql =
        "SELECT acct, region, COUNT(*) FROM orders "
        "WHERE acct = 5 GROUP BY acct, region ORDER BY region";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_NE(plan.find("StreamAgg"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("Sort ("), std::string::npos) << plan;
    verify_equiv(sql);
  }

  // 5. `GROUP BY acct ORDER BY acct LIMIT 5` -> streaming `Limit -> StreamAgg
  //    -> IndexScan`, zero `Sort` / `TopN`!
  {
    const std::string sql =
        "SELECT acct, COUNT(*) FROM orders "
        "GROUP BY acct ORDER BY acct LIMIT 5";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_NE(plan.find("Limit"), std::string::npos) << plan;
    EXPECT_NE(plan.find("StreamAgg"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("Sort ("), std::string::npos) << plan;
    EXPECT_EQ(plan.find("TopN"), std::string::npos) << plan;
    verify_equiv(sql);
  }

  // 6. `SELECT DISTINCT acct FROM orders ORDER BY acct LIMIT 5` -> streaming
  //    `Limit -> SortedDistinct -> IndexScan`, zero `Sort` / `TopN`!
  {
    const std::string sql =
        "SELECT DISTINCT acct FROM orders ORDER BY acct LIMIT 5";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_NE(plan.find("SortedDistinct"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("Sort ("), std::string::npos) << plan;
    EXPECT_EQ(plan.find("TopN"), std::string::npos) << plan;
    verify_equiv(sql);
  }

  // 7. Unordered `SELECT DISTINCT acct FROM orders` over covering index ->
  //    `SortedDistinct` beats `Hash Distinct`!
  {
    const std::string sql = "SELECT DISTINCT acct FROM orders";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_NE(plan.find("SortedDistinct"), std::string::npos) << plan;
    verify_equiv(sql);
  }

  // 8. Unindexed table with no `ORDER BY`: `HashAgg` and `Distinct` remain
  //    cheaper than `StreamAgg(Sort)` / `SortedDistinct(Sort)` when fitting in
  //    `work_mem`.
  {
    ExecOk(*sess,
           "CREATE TABLE unindexed_t (id INT PRIMARY KEY, grp INT, v INT)");
    ExecOk(*sess,
           "INSERT INTO unindexed_t "
           "SELECT g, g % 25, g FROM generate_series(1, 2000) g");
    ExecOk(*sess, "ANALYZE unindexed_t");

    const std::string agg_plan =
        ExplainText(*sess, "SELECT grp, SUM(v) FROM unindexed_t GROUP BY grp");
    EXPECT_NE(agg_plan.find("HashAgg"), std::string::npos) << agg_plan;

    const std::string dist_plan =
        ExplainText(*sess, "SELECT DISTINCT grp FROM unindexed_t");
    EXPECT_NE(dist_plan.find("Distinct"), std::string::npos) << dist_plan;
    EXPECT_EQ(dist_plan.find("SortedDistinct"), std::string::npos) << dist_plan;
  }

  // 9. `GROUP BY` with `ORDER BY` on unindexed column under tight `work_mem`:
  //    `StreamAgg(Sort)` beats `Sort(HashAgg)` and preserves exact results!
  {
    ExecOk(*sess, "SET work_mem = '64kB'");
    const std::string sql =
        "SELECT v, COUNT(*) FROM unindexed_t GROUP BY v ORDER BY v";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_NE(plan.find("StreamAgg"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("HashAgg"), std::string::npos) << plan;
    ExecOk(*sess, "SET work_mem = '64MB'");
  }

  // 10. Pro-review hardening regressions:
  //     (a) `PhysicalStreamAgg::Execute()` MUST evaluate `FILTER (WHERE ...)`
  //         BEFORE `agg.args` so `1 / v` never divides by zero on excluded rows.
  //     (b) `SET enable_seqscan = off` applies `disable_cost` to baseline
  //         `SeqScan` so non-covering `IndexScan + StreamAgg` / `SortedDistinct`
  //         and tiny-table `Index-Only MIN/MAX` beat `SeqScan`.
  //     (c) Leading constant `GROUP BY` output in `ORDER BY` (`ORDER BY 1,
  //         acct DESC`) still aligns `acct DESC` with `backward` `IndexScan`!
  {
    ExecOk(*sess, "CREATE TABLE filter_div (id INT PRIMARY KEY, k INT, v INT)");
    ExecOk(*sess, "CREATE INDEX idx_fd_kv ON filter_div (k, v)");
    ExecOk(*sess,
           "INSERT INTO filter_div "
           "SELECT g, g % 5, CASE WHEN g % 2 = 0 THEN 0 ELSE g END "
           "FROM generate_series(1, 200) g");
    ExecOk(*sess, "ANALYZE filter_div");

    const std::string f_sql =
        "SELECT k, COUNT(1 / v) FILTER (WHERE v <> 0), "
        "       SUM(1000 / v) FILTER (WHERE v <> 0) "
        "FROM filter_div GROUP BY k ORDER BY k";
    const std::string f_plan = ExplainText(*sess, f_sql);
    EXPECT_NE(f_plan.find("StreamAgg"), std::string::npos) << f_plan;
    const QueryResult f_res = ExecOk(*sess, f_sql);
    ASSERT_EQ(f_res.rows.size(), 5u);
    for (size_t i = 0; i < 5; ++i) {
      EXPECT_EQ(f_res.rows[i][1].GetInt8(), 20);
    }

    // `enable_seqscan = off` on non-covering `orders` (`idx_acct_region` does
    // not cover `amount`) forces `StreamAgg -> IndexScan` over `HashAgg -> SeqScan`.
    ExecOk(*sess, "SET enable_seqscan = off");
    const std::string no_seq_agg = ExplainText(
        *sess, "SELECT acct, SUM(amount) FROM orders GROUP BY acct");
    EXPECT_NE(no_seq_agg.find("StreamAgg"), std::string::npos) << no_seq_agg;
    EXPECT_EQ(no_seq_agg.find("SeqScan"), std::string::npos) << no_seq_agg;

    const std::string no_seq_dist =
        ExplainText(*sess, "SELECT DISTINCT acct FROM orders");
    EXPECT_NE(no_seq_dist.find("SortedDistinct"), std::string::npos)
        << no_seq_dist;
    EXPECT_EQ(no_seq_dist.find("SeqScan"), std::string::npos) << no_seq_dist;
    ExecOk(*sess, "SET enable_seqscan = on");

    // Leading constant `GROUP BY` output in `ORDER BY 1, acct DESC` aligns
    // `acct DESC` with `backward` `IndexScan` and eliminates `Sort`!
    const std::string const_ord_sql =
        "SELECT 'x' AS c, acct, COUNT(*) FROM orders "
        "GROUP BY 1, acct ORDER BY 1, acct DESC";
    const std::string const_ord_plan = ExplainText(*sess, const_ord_sql);
    EXPECT_NE(const_ord_plan.find("StreamAgg"), std::string::npos)
        << const_ord_plan;
    EXPECT_NE(const_ord_plan.find("backward"), std::string::npos)
        << const_ord_plan;
    EXPECT_EQ(const_ord_plan.find("Sort ("), std::string::npos)
        << const_ord_plan;
    verify_equiv(const_ord_sql);
  }

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

// =============================================================================
// Task 4: Storage-Level NULL Exclusion & `Index-Only MIN/MAX` Single-Seek
// =============================================================================

namespace {

std::string ExplainAnalyzeText(Session& sess, const std::string& sql) {
  QueryResult qr = ExecOk(sess, "EXPLAIN ANALYZE " + sql);
  std::string out;
  for (const auto& r : qr.rows) {
    if (!r.empty() && !r[0].IsNull()) {
      out += r[0].GetText();
      out += '\n';
    }
  }
  return out;
}

}  // namespace

TEST(PhysicalOptStreamAggTest,
     IndexOnlyMinMaxSingleSeekNullExclusionCompositeAndSafety) {
  const auto dir = MakeFreshDir("task4_index_minmax");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE metrics ("
         "  id INT PRIMARY KEY,"
         "  v_asc INT,"
         "  v_desc INT,"
         "  u_single INT UNIQUE,"
         "  u_a INT,"
         "  u_b_null INT,"
         "  u_b_nn INT NOT NULL,"
         "  grp INT,"
         "  score INT,"
         "  UNIQUE (u_a, u_b_null),"
         "  UNIQUE (u_a, u_b_nn)"
         ")");
  ExecOk(*sess, "CREATE INDEX idx_v_asc ON metrics (v_asc)");
  ExecOk(*sess, "CREATE INDEX idx_v_desc ON metrics (v_desc DESC)");
  ExecOk(*sess, "CREATE INDEX idx_grp ON metrics (grp)");
  ExecOk(*sess, "CREATE INDEX idx_grp_score ON metrics (grp, score)");

  // Insert 2,500 rows: 2,000 NULLs + 500 non-NULLs on `v_asc`/`v_desc`/
  // `u_single` so any scan that fails to exclude NULLs at storage level will
  // read thousands of rows instead of `actual rows=1`.
  ExecOk(*sess,
         "INSERT INTO metrics "
         "SELECT g,"
         "  CASE WHEN g <= 2000 THEN NULL ELSE (g - 2000) * 3 END,"
         "  CASE WHEN g <= 2000 THEN NULL ELSE (g - 2000) * 5 END,"
         "  CASE WHEN g <= 2000 THEN NULL ELSE g END,"
         "  g,"
         "  CASE WHEN g = 1 THEN NULL ELSE g END,"
         "  g,"
         "  g % 20,"
         "  CASE WHEN g % 3 = 0 THEN NULL ELSE (g * 11) % 1000 END "
         "FROM generate_series(1, 2500) g");
  // Row with `u_a = -999, u_b_null = NULL` lives in `0x00` of
  // `UNIQUE(u_a, u_b_null)` and MUST NOT be skipped by `MIN(u_a)`.
  ExecOk(*sess,
         "INSERT INTO metrics VALUES "
         "(9999, NULL, NULL, NULL, -999, NULL, 9999, 7, NULL)");
  ExecOk(*sess, "ANALYZE metrics");

  auto verify_equiv_scalar = [&](const std::string& sql) -> Value {
    ExecOk(*sess, "SET enable_indexscan = on");
    const QueryResult opt_res = ExecOk(*sess, sql);
    ExecOk(*sess, "SET enable_indexscan = off");
    const QueryResult base_res = ExecOk(*sess, sql);
    ExecOk(*sess, "SET enable_indexscan = on");
    EXPECT_EQ(opt_res.rows.size(), 1u) << sql;
    EXPECT_EQ(base_res.rows.size(), 1u) << sql;
    EXPECT_EQ(SortedRowText(opt_res), SortedRowText(base_res)) << sql;
    return opt_res.rows[0][0];
  };

  // 1. Primary Key `MIN(id)` & `MAX(id)` -> `Limit(1) -> IndexScan` with
  //    exact `actual rows=1`.
  {
    const std::string min_sql = "SELECT MIN(id) FROM metrics";
    const std::string min_ea = ExplainAnalyzeText(*sess, min_sql);
    EXPECT_NE(min_ea.find("Limit (limit=1)"), std::string::npos) << min_ea;
    EXPECT_NE(min_ea.find("IndexScan on metrics using PRIMARY"),
              std::string::npos)
        << min_ea;
    EXPECT_NE(min_ea.find("actual rows=1 "), std::string::npos) << min_ea;
    EXPECT_EQ(verify_equiv_scalar(min_sql).GetInt4(), 1);

    const std::string max_sql = "SELECT MAX(id) FROM metrics";
    const std::string max_ea = ExplainAnalyzeText(*sess, max_sql);
    EXPECT_NE(max_ea.find("Limit (limit=1)"), std::string::npos) << max_ea;
    EXPECT_NE(max_ea.find("backward"), std::string::npos) << max_ea;
    EXPECT_NE(max_ea.find("actual rows=1 "), std::string::npos) << max_ea;
    EXPECT_EQ(verify_equiv_scalar(max_sql).GetInt4(), 9999);
  }

  // 2. Nullable `ASC` secondary index with 2,001 NULLs -> storage NULL
  //    exclusion yields exact `actual rows=1` on `IndexScan`!
  {
    const std::string min_sql = "SELECT MIN(v_asc) FROM metrics";
    const std::string min_ea = ExplainAnalyzeText(*sess, min_sql);
    EXPECT_NE(min_ea.find("Limit (limit=1)"), std::string::npos) << min_ea;
    EXPECT_NE(min_ea.find("idx_v_asc"), std::string::npos) << min_ea;
    EXPECT_NE(min_ea.find("actual rows=1 "), std::string::npos) << min_ea;
    EXPECT_EQ(verify_equiv_scalar(min_sql).GetInt4(), 3);

    const std::string max_sql = "SELECT MAX(v_asc) FROM metrics";
    const std::string max_ea = ExplainAnalyzeText(*sess, max_sql);
    EXPECT_NE(max_ea.find("Limit (limit=1)"), std::string::npos) << max_ea;
    EXPECT_NE(max_ea.find("backward"), std::string::npos) << max_ea;
    EXPECT_NE(max_ea.find("actual rows=1 "), std::string::npos) << max_ea;
    EXPECT_EQ(verify_equiv_scalar(max_sql).GetInt4(), 1500);
  }

  // 3. Nullable `DESC` secondary index (`idx_v_desc`) with 2,001 NULLs ->
  //    `MAX` scans forward (`0xFF` skips `0xFE` NULLs), `MIN` scans backward,
  //    both with exact `actual rows=1`!
  {
    const std::string max_sql = "SELECT MAX(v_desc) FROM metrics";
    const std::string max_ea = ExplainAnalyzeText(*sess, max_sql);
    EXPECT_NE(max_ea.find("Limit (limit=1)"), std::string::npos) << max_ea;
    EXPECT_NE(max_ea.find("idx_v_desc"), std::string::npos) << max_ea;
    EXPECT_EQ(max_ea.find("backward"), std::string::npos) << max_ea;
    EXPECT_NE(max_ea.find("actual rows=1 "), std::string::npos) << max_ea;
    EXPECT_EQ(verify_equiv_scalar(max_sql).GetInt4(), 2500);

    const std::string min_sql = "SELECT MIN(v_desc) FROM metrics";
    const std::string min_ea = ExplainAnalyzeText(*sess, min_sql);
    EXPECT_NE(min_ea.find("Limit (limit=1)"), std::string::npos) << min_ea;
    EXPECT_NE(min_ea.find("idx_v_desc"), std::string::npos) << min_ea;
    EXPECT_NE(min_ea.find("backward"), std::string::npos) << min_ea;
    EXPECT_NE(min_ea.find("actual rows=1 "), std::string::npos) << min_ea;
    EXPECT_EQ(verify_equiv_scalar(min_sql).GetInt4(), 5);
  }

  // 4. Single-column nullable `UNIQUE` index -> skips `0x00` NULL partition,
  //    exact `actual rows=1`!
  {
    const std::string min_sql = "SELECT MIN(u_single) FROM metrics";
    const std::string min_ea = ExplainAnalyzeText(*sess, min_sql);
    EXPECT_NE(min_ea.find("Limit (limit=1)"), std::string::npos) << min_ea;
    EXPECT_NE(min_ea.find("actual rows=1 "), std::string::npos) << min_ea;
    EXPECT_EQ(verify_equiv_scalar(min_sql).GetInt4(), 2001);

    const std::string max_sql = "SELECT MAX(u_single) FROM metrics";
    const std::string max_ea = ExplainAnalyzeText(*sess, max_sql);
    EXPECT_NE(max_ea.find("Limit (limit=1)"), std::string::npos) << max_ea;
    EXPECT_NE(max_ea.find("actual rows=1 "), std::string::npos) << max_ea;
    EXPECT_EQ(verify_equiv_scalar(max_sql).GetInt4(), 2500);
  }

  // 5. Multi-column `UNIQUE` safety: `UNIQUE(u_a, u_b_nn)` (where trailing
  //    `u_b_nn` is `NOT NULL`) IS safe and finds `-999` cleanly with `Limit(1)`;
  //    meanwhile a table having ONLY `UNIQUE(u_a, u_b_null)` (trailing nullable)
  //    MUST NOT skip `0x00` and MUST still return `-999`!
  {
    EXPECT_EQ(verify_equiv_scalar("SELECT MIN(u_a) FROM metrics").GetInt4(),
              -999);

    ExecOk(*sess,
           "CREATE TABLE nullable_comp_u ("
           "  id INT PRIMARY KEY, a INT, b INT, UNIQUE (a, b)"
           ")");
    ExecOk(*sess,
           "INSERT INTO nullable_comp_u "
           "SELECT g, g, g FROM generate_series(1, 500) g");
    ExecOk(*sess, "INSERT INTO nullable_comp_u VALUES (999, -42, NULL)");
    ExecOk(*sess, "ANALYZE nullable_comp_u");

    const std::string sql = "SELECT MIN(a) FROM nullable_comp_u";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_EQ(plan.find("Limit (limit=1)"), std::string::npos) << plan;
    EXPECT_EQ(verify_equiv_scalar(sql).GetInt4(), -42);
  }

  // 6. Composite prefix `WHERE grp = 7` lowers through `PhysicalOptimizer`
  //    and picks `idx_grp_score` with `Limit(1)` and `actual rows=1`!
  {
    const std::string max_sql = "SELECT MAX(score) FROM metrics WHERE grp = 7";
    const std::string max_ea = ExplainAnalyzeText(*sess, max_sql);
    EXPECT_NE(max_ea.find("Limit (limit=1)"), std::string::npos) << max_ea;
    EXPECT_NE(max_ea.find("idx_grp_score"), std::string::npos) << max_ea;
    EXPECT_NE(max_ea.find("backward"), std::string::npos) << max_ea;
    EXPECT_NE(max_ea.find("actual rows=1 "), std::string::npos) << max_ea;
    (void)verify_equiv_scalar(max_sql);

    const std::string bounded_min_sql =
        "SELECT MIN(score) FROM metrics WHERE grp = 7 AND score > 50";
    const std::string bounded_ea = ExplainAnalyzeText(*sess, bounded_min_sql);
    EXPECT_NE(bounded_ea.find("Limit (limit=1)"), std::string::npos)
        << bounded_ea;
    EXPECT_NE(bounded_ea.find("idx_grp_score"), std::string::npos)
        << bounded_ea;
    (void)verify_equiv_scalar(bounded_min_sql);
  }

  // 7. Empty table and all-NULL column return single row `[NULL]`.
  {
    ExecOk(*sess, "CREATE TABLE empty_m (id INT PRIMARY KEY, v INT)");
    ExecOk(*sess, "CREATE INDEX idx_empty_v ON empty_m (v)");
    EXPECT_TRUE(verify_equiv_scalar("SELECT MIN(v) FROM empty_m").IsNull());
    EXPECT_TRUE(verify_equiv_scalar("SELECT MAX(id) FROM empty_m").IsNull());

    ExecOk(*sess,
           "INSERT INTO empty_m SELECT g, NULL FROM generate_series(1, 50) g");
    ExecOk(*sess, "ANALYZE empty_m");
    EXPECT_TRUE(verify_equiv_scalar("SELECT MIN(v) FROM empty_m").IsNull());
    EXPECT_TRUE(verify_equiv_scalar("SELECT MAX(v) FROM empty_m").IsNull());
  }

  // 8. Disqualification safety:
  //    - Multi-range `IN` is disqualified from `Index-Only MIN/MAX`.
  //    - Faulting filter `1 / (id - 500)` MUST still raise `22012` instead of
  //      being swallowed by `LIMIT 1`.
  //    - `enable_indexscan = off` disables `Index-Only MIN/MAX`.
  {
    const std::string in_sql =
        "SELECT MAX(score) FROM metrics WHERE grp IN (1, 2)";
    const std::string in_plan = ExplainText(*sess, in_sql);
    EXPECT_EQ(in_plan.find("Limit (limit=1)"), std::string::npos) << in_plan;
    (void)verify_equiv_scalar(in_sql);

    auto div_res = sess->Execute(
        "SELECT MIN(id) FROM metrics WHERE (1 / (id - 500)) >= 0");
    EXPECT_FALSE(div_res.ok());
    EXPECT_EQ(div_res.status().sql_state(), SqlState::DIVISION_BY_ZERO);

    ExecOk(*sess, "SET enable_indexscan = off");
    const std::string off_plan =
        ExplainText(*sess, "SELECT MIN(v_asc) FROM metrics");
    EXPECT_EQ(off_plan.find("Limit (limit=1)"), std::string::npos) << off_plan;
    ExecOk(*sess, "SET enable_indexscan = on");
  }

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

// =============================================================================
// Unified Property-Enforced PhysicalOptimizer & Pure Logical IR Regressions
// =============================================================================

namespace {

// Recursively counts `LogicalPlanKind` occurrences and validates that every
// node in an `Optimizer::Optimize` output belongs strictly to the pure logical
// IR vocabulary (exhaustive switch — any new non-logical kind triggers a
// compile-time `-Wswitch` warning).
void AssertPureLogicalIr(const LogicalPlanNode* node, int* get_count,
                         int* join_count) {
  ASSERT_NE(node, nullptr);
  switch (node->kind) {
    case LogicalPlanKind::GET:
      ++(*get_count);
      break;
    case LogicalPlanKind::JOIN:
      ++(*join_count);
      break;
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::CTE_ANCHOR:
    case LogicalPlanKind::RECURSIVE_UNION:
    case LogicalPlanKind::WORK_TABLE_SCAN:
    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::JSON_TABLE:
    case LogicalPlanKind::VALUES:
    case LogicalPlanKind::FILTER:
    case LogicalPlanKind::PROJECTION:
    case LogicalPlanKind::GAPFILL:
    case LogicalPlanKind::SORT:
    case LogicalPlanKind::LIMIT:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::AGGREGATE:
    case LogicalPlanKind::WINDOW:
    case LogicalPlanKind::PARTITIONED_TOP_N:
    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
    case LogicalPlanKind::DEPENDENT_JOIN:
    case LogicalPlanKind::SUBQUERY:
    case LogicalPlanKind::LOCK_ROWS:
    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE:
      break;
  }

  for (const auto& ch : node->children) {
    if (ch != nullptr) {
      AssertPureLogicalIr(ch.get(), get_count, join_count);
    }
  }
}

template <typename Fn>
void WalkPhysicalTree(const PhysicalPlanNode* node, const Fn& fn) {
  if (node == nullptr) {
    return;
  }
  fn(*node);
  for (const auto& ch : node->children) {
    WalkPhysicalTree(ch.get(), fn);
  }
}

std::unique_ptr<LogicalPlanNode> CompileLogicalPlan(Database& db,
                                                    const std::string& sql,
                                                    bool run_optimizer) {
  auto parsed = Parser::Parse(sql);
  EXPECT_TRUE(parsed.ok()) << sql << ": " << parsed.status().message();
  if (!parsed.ok() || parsed.value().empty()) {
    return nullptr;
  }

  auto bound = Binder::Bind(*parsed.value()[0], db.catalog()->View());
  EXPECT_TRUE(bound.ok()) << sql << ": " << bound.status().message();
  if (!bound.ok()) {
    return nullptr;
  }

  auto logical = Planner::CreateLogicalPlan(*bound.value());
  EXPECT_TRUE(logical.ok()) << sql << ": " << logical.status().message();
  if (!logical.ok()) {
    return nullptr;
  }

  if (!run_optimizer) {
    return std::move(logical).value();
  }

  OptimizerContext opt_ctx;
  opt_ctx.catalog = db.catalog()->View();
  opt_ctx.snapshot_read_ts = std::numeric_limits<uint64_t>::max();
  return Optimizer::Optimize(std::move(logical).value(), opt_ctx);
}

}  // namespace

TEST(PhysicalOptUnifiedTest, PureLogicalIrAndUnifiedLeafLowering) {
  const auto dir = MakeFreshDir("unified_leaf_ir");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  // 1. Multi-index table for pure-logical verification + 0-col COUNT(*)
  //    MultiIndexScan covering shrinking + residual-filter safety.
  ExecOk(*sess,
         "CREATE TABLE t_mi ("
         "  id INT PRIMARY KEY,"
         "  a INT NOT NULL,"
         "  b INT NOT NULL,"
         "  c INT NOT NULL,"
         "  pad TEXT"
         ")");
  ExecOk(*sess, "CREATE INDEX idx_mi_a ON t_mi (a)");
  ExecOk(*sess, "CREATE INDEX idx_mi_b ON t_mi (b)");
  ExecOk(*sess,
         "INSERT INTO t_mi "
         "SELECT g, g % 200, (g * 7) % 200, g % 10, repeat('x', 80) "
         "FROM generate_series(1, 4000) g");
  ExecOk(*sess, "ANALYZE t_mi");

  // 2. Verify `Optimizer::Optimize` emits strictly pure logical IR across
  //    single-index, multi-index, ordered, and join shapes.
  {
    const std::vector<std::string> queries = {
        "SELECT id FROM t_mi WHERE a = 5",
        "SELECT COUNT(*) FROM t_mi WHERE a = 5 AND b = 5",
        "SELECT id, a FROM t_mi ORDER BY a DESC LIMIT 10",
        "SELECT x.id, y.id FROM t_mi x JOIN t_mi y ON y.a = x.id "
        "WHERE x.id = 5",
    };

    for (const auto& q : queries) {
      auto opt = CompileLogicalPlan(*db, q, /*run_optimizer=*/true);
      ASSERT_NE(opt, nullptr) << q;
      int get_count = 0;
      int join_count = 0;
      AssertPureLogicalIr(opt.get(), &get_count, &join_count);
      EXPECT_GE(get_count, 1) << q;
    }
  }

  // 3. `SELECT COUNT(*) FROM t_mi WHERE a = 5 AND b = 5` lowers to
  //    `PhysicalMultiIndexScanNode` with 0 projected columns (zero base-table
  //    fetches), while adding a residual `AND c > 3` retains `c` and never
  //    shrinks `projected_col_indices` to empty.
  {
    const std::string count_sql =
        "SELECT COUNT(*) FROM t_mi WHERE a = 5 AND b = 5";
    auto opt = CompileLogicalPlan(*db, count_sql, /*run_optimizer=*/true);
    ASSERT_NE(opt, nullptr);

    OptimizerContext opt_ctx;
    opt_ctx.catalog = db->catalog()->View();
    opt_ctx.snapshot_read_ts = std::numeric_limits<uint64_t>::max();
    OptimizerStats stats;
    opt_ctx.stats = &stats;
    auto phys = Planner::CreatePhysicalPlan(*opt, opt_ctx);
    ASSERT_TRUE(phys.ok()) << phys.status().message();

    const PhysicalMultiIndexScanNode* mi_node = nullptr;
    WalkPhysicalTree(phys.value().get(), [&](const PhysicalPlanNode& n) {
      if (n.kind == PhysicalPlanKind::MULTI_INDEX_SCAN) {
        mi_node = static_cast<const PhysicalMultiIndexScanNode*>(&n);
      }
    });
    ASSERT_NE(mi_node, nullptr) << ExplainText(*sess, count_sql);
    EXPECT_TRUE(mi_node->projected_col_indices.empty())
        << "Zero-output COUNT(*) without residual filter must shrink "
           "MultiIndexScan to 0 projected columns";
    EXPECT_EQ(stats.multi_index_scans_selected, 1U);

    // Execute both with and without residual filter and cross-check against
    // `enable_indexscan = off`.
    const std::string resid_sql =
        "SELECT COUNT(*) FROM t_mi WHERE a = 5 AND b = 5 AND c > 3";
    auto opt_res = CompileLogicalPlan(*db, resid_sql, /*run_optimizer=*/true);
    ASSERT_NE(opt_res, nullptr);
    auto phys_res = Planner::CreatePhysicalPlan(*opt_res, opt_ctx);
    ASSERT_TRUE(phys_res.ok()) << phys_res.status().message();

    WalkPhysicalTree(phys_res.value().get(), [&](const PhysicalPlanNode& n) {
      if (n.kind == PhysicalPlanKind::MULTI_INDEX_SCAN) {
        const auto& mi = static_cast<const PhysicalMultiIndexScanNode&>(n);
        EXPECT_FALSE(mi.projected_col_indices.empty())
            << "MultiIndexScan with residual filter must retain columns "
               "required by the residual predicate";
      }
    });

    auto res_on = sess->Execute(resid_sql);
    ASSERT_TRUE(res_on.ok()) << res_on.status().message();
    ExecOk(*sess, "SET enable_indexscan = off");
    auto res_off = sess->Execute(resid_sql);
    ASSERT_TRUE(res_off.ok()) << res_off.status().message();
    ExecOk(*sess, "SET enable_indexscan = on");
    EXPECT_EQ(res_on.value()[0].rows[0][0], res_off.value()[0].rows[0][0]);
  }

  // 4. Wide `COLUMNAR_PAX` table: post-pruning `LowerGetLeaf` prices narrow
  //    1-column projection strictly cheaper than wide 15-column projection
  //    under the dual-format columnar width cost model.
  {
    ExecOk(*sess,
           "CREATE TABLE pax_wide ("
           "  id INT PRIMARY KEY,"
           "  c1 INT, c2 INT, c3 INT, c4 INT, c5 INT,"
           "  c6 INT, c7 INT, c8 INT, c9 INT, c10 INT,"
           "  t1 TEXT, t2 TEXT, t3 TEXT, t4 TEXT"
           ")");
    ExecOk(*sess,
           "INSERT INTO pax_wide "
           "SELECT g, g, g, g, g, g, g, g, g, g, g, "
           "       repeat('a', 32), repeat('b', 32), repeat('c', 32), "
           "       repeat('d', 32) "
           "FROM generate_series(1, 1000) g");
    ExecOk(*sess, "ANALYZE pax_wide");

    auto cat_view = db->catalog()->View();
    auto orig_tbl_res = cat_view.GetTable("public", "pax_wide");
    ASSERT_TRUE(orig_tbl_res.ok()) << orig_tbl_res.status().message();
    auto orig_tbl = std::move(orig_tbl_res).value();
    ASSERT_NE(orig_tbl, nullptr);

    // Clone catalog metadata with a `READY` columnar replica (same table_id so
    // `CatalogView::GetTableStats` resolves ANALYZE statistics).
    auto pax_tbl = std::make_shared<TableCatalogEntry>(*orig_tbl);
    pax_tbl->columnar_mode = ColumnarStorageMode::REPLICA;
    pax_tbl->columnar_options = ColumnarStorageOptions{};
    pax_tbl->columnar_replica = ColumnarReplicaRuntime{
        .replica_id = 1,
        .state = ColumnarReplicaState::READY,
    };

    auto make_pax_get = [&](std::vector<uint32_t> cols) {
      std::vector<ColumnSchema> schema;
      schema.reserve(cols.size());
      for (uint32_t c : cols) {
        schema.push_back(
            ColumnSchema{pax_tbl->columns[c].name, pax_tbl->columns[c].type});
      }
      return std::make_unique<LogicalGet>(pax_tbl, std::move(cols),
                                          std::move(schema), /*tbl_idx=*/1);
    };

    OptimizerContext opt_ctx;
    opt_ctx.catalog = cat_view;
    opt_ctx.snapshot_read_ts = std::numeric_limits<uint64_t>::max();

    auto narrow_log = make_pax_get({0});
    std::vector<uint32_t> all_cols;
    for (uint32_t c = 0; c < 15; ++c) {
      all_cols.push_back(c);
    }
    auto wide_log = make_pax_get(std::move(all_cols));

    auto narrow_phys = Planner::CreatePhysicalPlan(*narrow_log, opt_ctx);
    auto wide_phys = Planner::CreatePhysicalPlan(*wide_log, opt_ctx);
    ASSERT_TRUE(narrow_phys.ok()) << narrow_phys.status().message();
    ASSERT_TRUE(wide_phys.ok()) << wide_phys.status().message();

    const PhysicalSeqScanNode* narrow_scan = nullptr;
    const PhysicalSeqScanNode* wide_scan = nullptr;
    WalkPhysicalTree(narrow_phys.value().get(), [&](const PhysicalPlanNode& n) {
      if (n.kind == PhysicalPlanKind::SEQ_SCAN) {
        narrow_scan = static_cast<const PhysicalSeqScanNode*>(&n);
      }
    });
    WalkPhysicalTree(wide_phys.value().get(), [&](const PhysicalPlanNode& n) {
      if (n.kind == PhysicalPlanKind::SEQ_SCAN) {
        wide_scan = static_cast<const PhysicalSeqScanNode*>(&n);
      }
    });
    ASSERT_NE(narrow_scan, nullptr);
    ASSERT_NE(wide_scan, nullptr);
    ASSERT_NE(narrow_scan->table, nullptr);
    EXPECT_TRUE(narrow_scan->table->HasReadyColumnarReplica());
    EXPECT_EQ(narrow_scan->projected_col_indices.size(), 1U);
    EXPECT_EQ(wide_scan->projected_col_indices.size(), 15U);
    EXPECT_LT(narrow_scan->estimated_cost, wide_scan->estimated_cost);
  }

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(PhysicalOptUnifiedTest, FiveWayJoinCompetitionAndNativeRfCosting) {
  const auto dir = MakeFreshDir("unified_join_5way");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE small_u ("
         "  id INT PRIMARY KEY,"
         "  tag INT NOT NULL,"
         "  lo INT NOT NULL"
         ")");
  ExecOk(*sess,
         "CREATE TABLE big_o ("
         "  id INT PRIMARY KEY,"
         "  user_id INT NOT NULL,"
         "  score INT NOT NULL,"
         "  payload TEXT"
         ")");
  ExecOk(*sess, "CREATE INDEX idx_o_user ON big_o (user_id)");
  ExecOk(*sess, "CREATE INDEX idx_o_score ON big_o (score)");

  ExecOk(*sess,
         "INSERT INTO small_u "
         "SELECT g, g % 50, g * 10 FROM generate_series(1, 50) g");
  ExecOk(*sess,
         "INSERT INTO big_o "
         "SELECT g, (g % 50) + 1, g, repeat('z', 64) "
         "FROM generate_series(1, 5000) g");
  ExecOk(*sess, "ANALYZE small_u");
  ExecOk(*sess, "ANALYZE big_o");

  OptimizerContext opt_ctx;
  opt_ctx.catalog = db->catalog()->View();
  opt_ctx.snapshot_read_ts = std::numeric_limits<uint64_t>::max();

  // 1. Pure non-equi join: `PhysicalOptimizer`'s unified 5-way `LowerJoinNode`
  //    evaluates `INLJ` even when `equi_pairs` is empty and picks `INLJ` on
  //    `idx_o_score` over an `O(N*M)` `NestedLoopJoin`.
  {
    const std::string non_equi_sql =
        "SELECT u.id, o.id "
        "FROM small_u u JOIN big_o o "
        "  ON o.score > u.lo AND o.score < u.lo + 3 "
        "WHERE u.id <= 5";
    const std::string plan = ExplainText(*sess, non_equi_sql);
    EXPECT_NE(plan.find("IndexNestedLoopJoin"), std::string::npos) << plan;

    auto res_inlj = sess->Execute(non_equi_sql);
    ASSERT_TRUE(res_inlj.ok()) << res_inlj.status().message();
    ExecOk(*sess, "SET enable_indexscan = off");
    auto res_nlj = sess->Execute(non_equi_sql);
    ASSERT_TRUE(res_nlj.ok()) << res_nlj.status().message();
    ExecOk(*sess, "SET enable_indexscan = on");
    EXPECT_EQ(res_inlj.value()[0].rows.size(), res_nlj.value()[0].rows.size());
  }

  // 2. Order-preserving `INLJ`: `ORDER BY u.id` eliminates the enclosing `Sort`
  //    and stamps `preserve_order = true` onto the outer scan leaf so parallel
  //    execution never scrambles outer row order.
  {
    const std::string ordered_inlj_sql =
        "SELECT u.id, o.id "
        "FROM small_u u JOIN big_o o ON o.user_id = u.id "
        "WHERE u.tag = 1 "
        "ORDER BY u.id";
    auto opt =
        CompileLogicalPlan(*db, ordered_inlj_sql, /*run_optimizer=*/true);
    ASSERT_NE(opt, nullptr);
    auto phys = Planner::CreatePhysicalPlan(*opt, opt_ctx);
    ASSERT_TRUE(phys.ok()) << phys.status().message();

    bool saw_inlj = false;
    bool saw_sort = false;
    bool outer_preserve_order = false;
    WalkPhysicalTree(phys.value().get(), [&](const PhysicalPlanNode& n) {
      if (n.kind == PhysicalPlanKind::SORT) {
        saw_sort = true;
      }
      if (n.kind == PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN) {
        saw_inlj = true;
        if (!n.children.empty() && n.children[0] != nullptr) {
          WalkPhysicalTree(n.children[0].get(), [&](const PhysicalPlanNode& c) {
            if (c.kind == PhysicalPlanKind::SEQ_SCAN) {
              outer_preserve_order |=
                  static_cast<const PhysicalSeqScanNode&>(c).preserve_order;
            } else if (c.kind == PhysicalPlanKind::INDEX_SCAN) {
              outer_preserve_order |=
                  static_cast<const PhysicalIndexScanNode&>(c).preserve_order;
            }
          });
        }
      }
    });
    EXPECT_TRUE(saw_inlj) << ExplainText(*sess, ordered_inlj_sql);
    EXPECT_FALSE(saw_sort) << ExplainText(*sess, ordered_inlj_sql);
    EXPECT_TRUE(outer_preserve_order)
        << "Outer scan beneath order-preserving INLJ must set preserve_order";
  }

  // 3. Direct `Planner::CreatePhysicalPlan` WITHOUT `Optimizer::Optimize`
  //    (bypassing DPhyp completely): both `big_o` (5000 rows, PK `id`) and
  //    `tiny_u` (5 rows, PK `id`) are naturally PK-sorted on `id`. With
  //    `enable_runtime_filter = false`, zero-sort `MergeJoin` beats `HashJoin`;
  //    with `enable_runtime_filter = true`, `LowerJoinNode`'s native
  //    `EstimatePhysicalHashJoinRfSavings` slashes `big_o`'s probe cost so
  //    `HashJoin` flips ahead of `MergeJoin` without ever calling DPhyp.
  {
    ExecOk(*sess, "CREATE TABLE tiny_u (id INT PRIMARY KEY, v INT)");
    ExecOk(*sess,
           "INSERT INTO tiny_u SELECT g, g FROM generate_series(1, 5) g");
    ExecOk(*sess, "ANALYZE tiny_u");

    const std::string rf_sql =
        "SELECT o.id, u.id FROM big_o o JOIN tiny_u u ON o.id = u.id "
        "ORDER BY o.id";
    auto raw_logical = CompileLogicalPlan(*db, rf_sql, /*run_optimizer=*/false);
    ASSERT_NE(raw_logical, nullptr);

    OptimizerContext rf_on_ctx;
    rf_on_ctx.catalog = db->catalog()->View();
    rf_on_ctx.snapshot_read_ts = std::numeric_limits<uint64_t>::max();
    rf_on_ctx.config.max_parallel_workers = 0;
    rf_on_ctx.config.toggles.enable_runtime_filter = true;
    rf_on_ctx.config.toggles.enable_inlj = false;

    OptimizerContext rf_off_ctx = rf_on_ctx;
    rf_off_ctx.config.toggles.enable_runtime_filter = false;

    auto phys_rf_on = Planner::CreatePhysicalPlan(*raw_logical, rf_on_ctx);
    auto phys_rf_off = Planner::CreatePhysicalPlan(*raw_logical, rf_off_ctx);
    ASSERT_TRUE(phys_rf_on.ok()) << phys_rf_on.status().message();
    ASSERT_TRUE(phys_rf_off.ok()) << phys_rf_off.status().message();

    bool rf_on_has_hash = false;
    bool rf_off_has_merge = false;
    WalkPhysicalTree(phys_rf_on.value().get(), [&](const PhysicalPlanNode& n) {
      if (n.kind == PhysicalPlanKind::HASH_JOIN) {
        rf_on_has_hash = true;
      }
    });
    WalkPhysicalTree(phys_rf_off.value().get(), [&](const PhysicalPlanNode& n) {
      if (n.kind == PhysicalPlanKind::MERGE_JOIN) {
        rf_off_has_merge = true;
      }
    });
    EXPECT_TRUE(rf_off_has_merge)
        << "Without RF, zero-sort MergeJoin on PK-sorted tables should win:\n"
        << Planner::FormatExplain(*phys_rf_off.value());
    EXPECT_TRUE(rf_on_has_hash)
        << "With native PhysicalOptimizer RF costing, HashJoin should beat "
           "zero-sort MergeJoin even without Optimizer::Optimize / DPhyp:\n"
        << Planner::FormatExplain(*phys_rf_on.value());
  }

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

}  // namespace
}  // namespace rocksql
