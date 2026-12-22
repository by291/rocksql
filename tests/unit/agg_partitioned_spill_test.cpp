// =============================================================================
// tests/unit/agg_partitioned_spill_test.cpp — Partitioned Spill & Zero-Copy Tests
// =============================================================================
//
// Verifies unified `HashAggSink` `key_fmts_`, zero-rehash parallel combine,
// bounded pre-sizing under tight `work_mem`, and single-FD partitioned spill
// across `HashAgg`, `Distinct`, `SetOp`, `StreamAgg`, and `RecursiveUnion`.
//
// Sibling suites: `agg_radix_sort_test.cpp` and
// `agg_numeric_bounded_spill_test.cpp`.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "execution/exec_context.hpp"
#include "execution/operators/cte_subquery_operators.hpp"
#include "execution/operators/hash_agg_distinct_operators.hpp"
#include "execution/operators/join_operators.hpp"
#include "execution/operators/sort_topn_operators.hpp"
#include "execution/operators/stream_agg_distinct_operators.hpp"
#include "execution/operators/window_setop_operators.hpp"
#include "function/aggregate_function.hpp"
#include "function/function_registry.hpp"
#include "plan/physical_plan.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/tuple_data_collection.hpp"
#include "tests/common/test_temp_dir.hpp"

namespace rocksql {
namespace {

// =============================================================================
// Task 4 (F3b): Unified `HashAggSink` `key_fmts_`, Zero-Rehash Combine, &
// Bounded Pre-Sizing Under Tight `work_mem`
// =============================================================================

TEST(AggRadixSortTest,
     HashAggUnifiedKeyFmtsGroupingSetsDictionaryAndComposites) {
  const auto& reg = FunctionRegistry::Instance();
  const AggregateFunction* sum_fn = reg.LookupAggregate("sum");
  const AggregateFunction* count_fn = reg.LookupAggregate("count");
  const AggregateFunction* str_agg_fn = reg.LookupAggregate("string_agg");
  ASSERT_NE(sum_fn, nullptr);
  ASSERT_NE(count_fn, nullptr);
  ASSERT_NE(str_agg_fn, nullptr);

  const LogicalType int4_t{TypeId::INT4};
  const LogicalType int8_t{TypeId::INT8};
  const LogicalType text_t{TypeId::TEXT};
  const LogicalType arr_t = LogicalType::Array(int4_t);
  const LogicalType struct_t =
      LogicalType::Struct({StructField{"a", int4_t}, StructField{"b", text_t}});

  // Build an input chunk with DICTIONARY-sliced INT4, ARRAY[INT4], and
  // STRUCT(a INT4, b TEXT) group keys (including NULLs and repeated keys) so
  // `HashAggSink::Consume`'s unified `key_fmts_` path exercises CONSTANT
  // set_id, CONSTANT NULL masked keys, DICTIONARY indirection, and composite
  // logical-row extraction simultaneously.
  const std::vector<LogicalType> input_types = {int4_t, arr_t, struct_t, int8_t,
                                                text_t};
  DataChunk base_chunk;
  constexpr size_t kBaseRows = 6;
  base_chunk.Initialize(input_types, kBaseRows);
  for (size_t i = 0; i < kBaseRows; ++i) {
    if (i == 2) {
      base_chunk.data(0).SetNull(i);
    } else {
      base_chunk.data(0).SetInt4(i, static_cast<int32_t>(i % 2));
    }

    if (i == 3) {
      base_chunk.data(1).SetNull(i);
    } else {
      std::vector<Value> elems = {Value::MakeInt4(static_cast<int32_t>(i % 3)),
                                  Value::MakeInt4(10)};
      base_chunk.data(1).SetValue(i, Value::MakeArray(arr_t, std::move(elems)));
    }

    if (i == 4) {
      base_chunk.data(2).SetNull(i);
    } else {
      std::vector<Value> fields = {
          Value::MakeInt4(static_cast<int32_t>(i % 2)),
          Value::MakeText(i % 2 == 0 ? "even" : "odd")};
      base_chunk.data(2).SetValue(
          i, Value::MakeStruct(struct_t, std::move(fields)));
    }

    base_chunk.data(3).SetInt8(i, static_cast<int64_t>((i + 1) * 10));
    base_chunk.data(4).SetText(i, "v" + std::to_string(i));
  }
  base_chunk.SetCardinality(kBaseRows);

  // Slice into 18 rows via a non-identity `SelectionVector` (DICTIONARY layout).
  SelectionVector sel;
  constexpr size_t kSlicedRows = 18;
  sel.indices.reserve(kSlicedRows);
  for (size_t r = 0; r < kSlicedRows; ++r) {
    sel.indices.push_back(static_cast<uint32_t>((r * 5 + 1) % kBaseRows));
  }
  DataChunk sliced_chunk;
  sliced_chunk.Reference(base_chunk);
  sliced_chunk.Slice(sel, kSlicedRows);

  // ROLLUP(0, 1, 2) -> grouping sets {0, 1, 2}, {0, 1}, {0}, {}.
  const std::vector<std::vector<size_t>> grouping_sets = {
      {0, 1, 2}, {0, 1}, {0}, {}};
  const std::vector<std::vector<size_t>> grouping_func_args = {{0, 1, 2}};

  // Ground-truth key formatting: `(mask, k0, k1, k2) -> (sum, count)`.
  auto fmt_val = [](const Value& v) -> std::string {
    return v.IsNull() ? std::string("<NULL>") : v.ToPgText();
  };
  auto fmt_key = [&](int32_t mask, const Value& v0, const Value& v1,
                     const Value& v2) -> std::string {
    return std::to_string(mask) + "|" + fmt_val(v0) + "|" + fmt_val(v1) + "|" +
           fmt_val(v2);
  };

  std::map<std::string, std::pair<int64_t, int64_t>> expected;
  const int32_t expected_masks[4] = {0, 1, 3, 7};
  for (size_t s = 0; s < grouping_sets.size(); ++s) {
    const auto& active = grouping_sets[s];
    for (size_t r = 0; r < kSlicedRows; ++r) {
      Value v0 = std::binary_search(active.begin(), active.end(), size_t{0})
                     ? sliced_chunk.data(0).GetValue(r)
                     : Value::Null(int4_t);
      Value v1 = std::binary_search(active.begin(), active.end(), size_t{1})
                     ? sliced_chunk.data(1).GetValue(r)
                     : Value::Null(arr_t);
      Value v2 = std::binary_search(active.begin(), active.end(), size_t{2})
                     ? sliced_chunk.data(2).GetValue(r)
                     : Value::Null(struct_t);
      auto& acc = expected[fmt_key(expected_masks[s], v0, v1, v2)];
      acc.first += sliced_chunk.data(3).GetInt8(r);
      acc.second += 1;
    }
  }

  // Test both Stage 2 standard batch path (`use_unbounded_dynamic = false`) and
  // per-row `has_unbounded_dynamic_agg` path (`use_unbounded_dynamic = true`).
  for (bool use_unbounded_dynamic : {false, true}) {
    RootMemoryPool mm(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mm;

    auto state = std::make_shared<HashAggState>(&ctx);
    state->output_types = {int4_t, arr_t, struct_t, int8_t, int8_t};
    if (use_unbounded_dynamic) {
      state->output_types.push_back(text_t);
    }
    state->output_types.push_back(int4_t);  // GROUPING(0, 1, 2)

    std::vector<std::unique_ptr<PhysicalExpr>> gb;
    gb.push_back(std::make_unique<PhysicalColumnRefExpr>(0u, int4_t));
    gb.push_back(std::make_unique<PhysicalColumnRefExpr>(1u, arr_t));
    gb.push_back(std::make_unique<PhysicalColumnRefExpr>(2u, struct_t));

    std::vector<PhysicalAggSpec> aggs;
    {
      PhysicalAggSpec s;
      s.func = sum_fn;
      s.return_type = int8_t;
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(3u, int8_t));
      aggs.push_back(std::move(s));
    }
    {
      PhysicalAggSpec s;
      s.func = count_fn;
      s.is_star = true;
      s.return_type = int8_t;
      aggs.push_back(std::move(s));
    }
    if (use_unbounded_dynamic) {
      PhysicalAggSpec s;
      s.func = str_agg_fn;
      s.return_type = text_t;
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(4u, text_t));
      s.args.push_back(
          std::make_unique<PhysicalConstantExpr>(Value::MakeText(",")));
      aggs.push_back(std::move(s));
    }

    HashAggSink sink(state, std::move(gb), std::move(aggs), &ctx, grouping_sets,
                     grouping_func_args, /*estimated_groups=*/64);
    ASSERT_TRUE(sink.Consume(sliced_chunk).ok());
    ASSERT_TRUE(sink.Finalize().ok());

    HashAggSource src(state, state->output_types);
    DataChunk out;
    out.Initialize(state->output_types, kStandardVectorSize);
    std::map<std::string, std::pair<int64_t, int64_t>> actual;
    const size_t mask_col = state->output_types.size() - 1;
    while (true) {
      auto sr = src.GetData(&out);
      ASSERT_TRUE(sr.ok()) << sr.status().message();
      if (sr.value() == SourceResult::FINISHED) {
        break;
      }
      for (size_t r = 0; r < out.size(); ++r) {
        const std::string key =
            fmt_key(out.data(mask_col).GetInt4(r), out.data(0).GetValue(r),
                    out.data(1).GetValue(r), out.data(2).GetValue(r));
        const int64_t sum_v = out.data(3).GetInt8(r);
        const int64_t cnt_v = out.data(4).GetInt8(r);
        if (use_unbounded_dynamic) {
          const std::string_view agg_str = out.data(5).GetText(r);
          const int64_t pieces = 1 + static_cast<int64_t>(std::count(
                                         agg_str.begin(), agg_str.end(), ','));
          EXPECT_EQ(pieces, cnt_v);
        }
        EXPECT_TRUE(actual.emplace(key, std::make_pair(sum_v, cnt_v)).second)
            << "Duplicate group emitted: " << key;
      }
    }
    src.Close();

    EXPECT_EQ(actual, expected)
        << "use_unbounded_dynamic=" << use_unbounded_dynamic;
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  }
}

TEST(AggRadixSortTest,
     HashAggParallelZeroRehashCombineAndPartitionReserveBounded) {
  const auto& reg = FunctionRegistry::Instance();
  const AggregateFunction* sum_fn = reg.LookupAggregate("sum");
  const AggregateFunction* count_fn = reg.LookupAggregate("count");
  const AggregateFunction* min_fn = reg.LookupAggregate("min");
  ASSERT_NE(sum_fn, nullptr);
  ASSERT_NE(count_fn, nullptr);
  ASSERT_NE(min_fn, nullptr);

  const LogicalType int4_t{TypeId::INT4};
  const LogicalType int8_t{TypeId::INT8};
  const LogicalType text_t{TypeId::TEXT};
  const std::vector<LogicalType> in_types = {int4_t, text_t, int8_t};
  const std::vector<LogicalType> out_types = {int4_t, text_t, int8_t, int8_t,
                                              text_t};

  CooperativeScheduler scheduler(CooperativeSchedulerConfig{
      .compute_cores = 4, .olap_max_cores = 4, .lazy_start = false});

  auto run_combine_case = [&](bool parallel_radix, size_t groups_per_worker) {
    RootMemoryPool mm(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.services.scheduler = &scheduler;
    ctx.config.max_parallel_workers = 4;
    ctx.config.work_mem_bytes = 64ULL * 1024ULL * 1024ULL;

    auto global_state = std::make_shared<HashAggState>(&ctx);
    global_state->output_types = out_types;

    std::vector<std::unique_ptr<PhysicalExpr>> gb;
    gb.push_back(std::make_unique<PhysicalColumnRefExpr>(0u, int4_t));
    gb.push_back(std::make_unique<PhysicalColumnRefExpr>(1u, text_t));

    std::vector<PhysicalAggSpec> aggs;
    {
      PhysicalAggSpec s;
      s.func = sum_fn;
      s.return_type = int8_t;
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(2u, int8_t));
      aggs.push_back(std::move(s));
    }
    {
      PhysicalAggSpec s;
      s.func = count_fn;
      s.is_star = true;
      s.return_type = int8_t;
      aggs.push_back(std::move(s));
    }
    {
      PhysicalAggSpec s;
      s.func = min_fn;
      s.return_type = text_t;
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(1u, text_t));
      aggs.push_back(std::move(s));
    }

    HashAggSink global_sink(global_state, std::move(gb), std::move(aggs), &ctx,
                            {}, {}, /*estimated_groups=*/groups_per_worker * 2);

    struct ExpectedAcc {
      int64_t sum = 0;
      int64_t count = 0;
      std::optional<std::string> min_text;
      bool operator==(const ExpectedAcc&) const = default;
    };
    std::map<std::pair<std::optional<int32_t>, std::optional<std::string>>,
             ExpectedAcc>
        expected;

    constexpr size_t kWorkers = 4;
    std::vector<std::unique_ptr<PhysicalSink>> workers;
    workers.reserve(kWorkers);

    for (size_t w = 0; w < kWorkers; ++w) {
      auto ws = global_sink.CreateWorkerSink();
      ASSERT_NE(ws, nullptr);

      // Mix overlapping keys `[0 .. groups_per_worker/2)`, disjoint worker-own
      // keys, and NULL keys across all 4 workers.
      const size_t n_rows = groups_per_worker * 2;
      for (size_t offset = 0; offset < n_rows; offset += kStandardVectorSize) {
        const size_t batch =
            std::min<size_t>(kStandardVectorSize, n_rows - offset);
        DataChunk chunk;
        chunk.Initialize(in_types, batch);
        for (size_t r = 0; r < batch; ++r) {
          const size_t idx = offset + r;
          std::optional<int32_t> k0;
          std::optional<std::string> k1;
          if (idx == 0) {
            chunk.data(0).SetNull(r);
            chunk.data(1).SetNull(r);
          } else {
            const size_t overlap_cap = groups_per_worker / 2;
            const size_t raw_g = idx % groups_per_worker;
            const int32_t key_id =
                (raw_g < overlap_cap)
                    ? static_cast<int32_t>(raw_g)
                    : static_cast<int32_t>(overlap_cap + w * groups_per_worker +
                                           raw_g);
            k0 = key_id;
            k1 = "grp_" + std::to_string(key_id);
            chunk.data(0).SetInt4(r, *k0);
            chunk.data(1).SetText(r, *k1);
          }
          const int64_t val = static_cast<int64_t>((w + 1) * 100 + (idx % 37));
          chunk.data(2).SetInt8(r, val);

          auto& acc = expected[{k0, k1}];
          acc.sum += val;
          acc.count += 1;
          if (k1.has_value() &&
              (!acc.min_text.has_value() || *k1 < *acc.min_text)) {
            acc.min_text = *k1;
          }
        }
        chunk.SetCardinality(batch);
        ASSERT_TRUE(ws->Consume(chunk).ok());
      }
      workers.push_back(std::move(ws));
    }

    if (parallel_radix) {
      auto par_res = global_sink.CombineAndFinalizeParallel(&workers, 4);
      ASSERT_TRUE(par_res.ok()) << par_res.status().message();
      EXPECT_TRUE(par_res.value());
      EXPECT_FALSE(global_state->partitioned_results.empty());
    } else {
      ASSERT_TRUE(global_sink.CombineWorkerSinks(&workers).ok());
      ASSERT_TRUE(global_sink.Finalize().ok());
    }

    HashAggSource src(global_state, out_types);
    DataChunk out;
    out.Initialize(out_types, kStandardVectorSize);
    std::map<std::pair<std::optional<int32_t>, std::optional<std::string>>,
             ExpectedAcc>
        actual;
    while (true) {
      auto sr = src.GetData(&out);
      ASSERT_TRUE(sr.ok()) << sr.status().message();
      if (sr.value() == SourceResult::FINISHED) {
        break;
      }
      for (size_t r = 0; r < out.size(); ++r) {
        std::optional<int32_t> k0;
        if (!out.data(0).IsNull(r)) {
          k0 = out.data(0).GetInt4(r);
        }
        std::optional<std::string> k1;
        if (!out.data(1).IsNull(r)) {
          k1 = std::string(out.data(1).GetText(r));
        }
        ExpectedAcc acc;
        acc.sum = out.data(2).GetInt8(r);
        acc.count = out.data(3).GetInt8(r);
        if (!out.data(4).IsNull(r)) {
          acc.min_text = std::string(out.data(4).GetText(r));
        }
        EXPECT_TRUE(actual.emplace(std::make_pair(k0, k1), acc).second);
      }
    }
    src.Close();

    EXPECT_EQ(actual.size(), expected.size());
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  };

  // 1. Parallel 16-way radix combine (`>= 2048` total worker groups) exercising
  //    Phase 1 `ForEachEntry` zero-rehash + Phase 2 `ReserveBounded`.
  run_combine_case(/*parallel_radix=*/true, /*groups_per_worker=*/1200);

  // 2. Serial `CombineTypedWorkers` (`ForEachEntry` zero-rehash path).
  run_combine_case(/*parallel_radix=*/false, /*groups_per_worker=*/200);
}

TEST(AggRadixSortTest, HashAggAndHashJoinBoundedPreSizingUnderTightWorkMem) {
  const auto& reg = FunctionRegistry::Instance();
  const AggregateFunction* sum_fn = reg.LookupAggregate("sum");
  ASSERT_NE(sum_fn, nullptr);

  test::ScopedTempDir spill_root("rocksql_presize_tight_wm_test");
  ASSERT_TRUE(spill_root.CreateDir());

  const LogicalType int4_t{TypeId::INT4};
  const LogicalType int8_t{TypeId::INT8};
  const std::vector<LogicalType> kInt8Only = {int8_t};
  const std::vector<LogicalType> kInt4Int8 = {int4_t, int8_t};
  constexpr uint64_t kTightWorkMem = 64ULL * 1024ULL;
  constexpr uint64_t kHugeEstimate = 10'000'000ULL;

  // 1. Ungrouped global `HashAggSink` must NEVER allocate `group_ht`, even
  //    when given a huge `estimated_groups`.
  {
    RootMemoryPool mm(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.config.work_mem_bytes = kTightWorkMem;
    ctx.config.spill_dir = spill_root.string();

    auto state = std::make_shared<HashAggState>(&ctx);
    state->output_types = {int8_t};
    std::vector<PhysicalAggSpec> aggs;
    {
      PhysicalAggSpec s;
      s.func = sum_fn;
      s.return_type = int8_t;
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(0u, int8_t));
      aggs.push_back(std::move(s));
    }

    HashAggSink sink(state, {}, std::move(aggs), &ctx, {}, {}, kHugeEstimate);
    DataChunk chunk;
    chunk.Initialize(kInt8Only, 16);
    for (size_t r = 0; r < 16; ++r) {
      chunk.data(0).SetInt8(r, static_cast<int64_t>(r + 1));
    }
    chunk.SetCardinality(16);
    ASSERT_TRUE(sink.Consume(chunk).ok());
    EXPECT_EQ(state->group_ht.Capacity(), 0u);
    EXPECT_FALSE(state->spilled);
    ASSERT_TRUE(sink.Finalize().ok());
    state->Cleanup();
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  }

  // 2. Grouped `HashAggSink` with `estimated_groups = 10'000'000` and
  //    `work_mem = 64 KiB`:
  //    - Small actual input (16 groups): pre-sizes within `work_mem / 4` and
  //      does NOT trigger a false premature spill.
  //    - Large actual input (4000 groups): still spills cleanly and produces
  //      exact results.
  auto run_agg_presize = [&](size_t actual_groups, bool expect_spill) {
    RootMemoryPool mm(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.config.work_mem_bytes = kTightWorkMem;
    ctx.config.spill_dir = spill_root.string();

    auto state = std::make_shared<HashAggState>(&ctx);
    state->output_types = {int4_t, int8_t};

    std::vector<std::unique_ptr<PhysicalExpr>> gb;
    gb.push_back(std::make_unique<PhysicalColumnRefExpr>(0u, int4_t));
    std::vector<PhysicalAggSpec> aggs;
    {
      PhysicalAggSpec s;
      s.func = sum_fn;
      s.return_type = int8_t;
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(1u, int8_t));
      aggs.push_back(std::move(s));
    }

    HashAggSink sink(state, std::move(gb), std::move(aggs), &ctx, {}, {},
                     kHugeEstimate);
    std::map<int32_t, int64_t> expected;
    for (size_t offset = 0; offset < actual_groups;
         offset += kStandardVectorSize) {
      const size_t batch =
          std::min<size_t>(kStandardVectorSize, actual_groups - offset);
      DataChunk chunk;
      chunk.Initialize(kInt4Int8, batch);
      for (size_t r = 0; r < batch; ++r) {
        const int32_t k = static_cast<int32_t>(offset + r);
        const int64_t v = static_cast<int64_t>(k) * 3 + 7;
        chunk.data(0).SetInt4(r, k);
        chunk.data(1).SetInt8(r, v);
        expected[k] += v;
      }
      chunk.SetCardinality(batch);
      ASSERT_TRUE(sink.Consume(chunk).ok());
      if (offset == 0 && !expect_spill) {
        EXPECT_GT(state->group_ht.Capacity(), 0u);
        EXPECT_LE(state->group_ht.MemoryBytes(), kTightWorkMem / 4u);
      }
    }

    EXPECT_EQ(state->spilled, expect_spill);
    ASSERT_TRUE(sink.Finalize().ok());

    HashAggSource src(state, state->output_types);
    DataChunk out;
    out.Initialize(state->output_types, kStandardVectorSize);
    std::map<int32_t, int64_t> actual;
    while (true) {
      auto sr = src.GetData(&out);
      ASSERT_TRUE(sr.ok()) << sr.status().message();
      if (sr.value() == SourceResult::FINISHED) {
        break;
      }
      for (size_t r = 0; r < out.size(); ++r) {
        actual[out.data(0).GetInt4(r)] = out.data(1).GetInt8(r);
      }
    }
    src.Close();
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  };

  run_agg_presize(/*actual_groups=*/16, /*expect_spill=*/false);
  run_agg_presize(/*actual_groups=*/4000, /*expect_spill=*/true);

  // 3. `HashJoinBuildSink` with `build_estimated_rows = 10'000'000` and
  //    `work_mem = 64 KiB`:
  //    - Small actual input (16 rows): pre-sizes within `work_mem / 4` and
  //      does NOT trigger a false premature spill.
  //    - Large actual input (4000 rows): still spills cleanly.
  auto run_join_presize = [&](size_t actual_rows, bool expect_spill) {
    RootMemoryPool mm(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.config.work_mem_bytes = kTightWorkMem;
    ctx.config.spill_dir = spill_root.string();

    auto state = std::make_shared<HashJoinState>(&ctx);
    state->join_type = JoinType::INNER;
    state->build_types = {int4_t, int8_t};
    state->probe_types = {int4_t};
    state->output_types = {int4_t, int8_t, int4_t};

    std::vector<std::unique_ptr<PhysicalExpr>> bkeys;
    bkeys.push_back(std::make_unique<PhysicalColumnRefExpr>(0u, int4_t));

    HashJoinBuildSink sink(state, std::move(bkeys), &ctx, kHugeEstimate);
    for (size_t offset = 0; offset < actual_rows;
         offset += kStandardVectorSize) {
      const size_t batch =
          std::min<size_t>(kStandardVectorSize, actual_rows - offset);
      DataChunk chunk;
      chunk.Initialize(kInt4Int8, batch);
      for (size_t r = 0; r < batch; ++r) {
        const int32_t k = static_cast<int32_t>(offset + r);
        chunk.data(0).SetInt4(r, k);
        chunk.data(1).SetInt8(r, static_cast<int64_t>(k) * 5);
      }
      chunk.SetCardinality(batch);
      ASSERT_TRUE(sink.Consume(chunk).ok());
      if (offset == 0 && !expect_spill) {
        EXPECT_GT(state->build_ht.Capacity(), 0u);
        EXPECT_LE(state->build_ht.MemoryBytes(), kTightWorkMem / 4u);
      }
    }

    EXPECT_EQ(state->spilled, expect_spill);
    EXPECT_EQ(state->total_build_rows, actual_rows);
    ASSERT_TRUE(sink.Finalize().ok());
    state->Cleanup();
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  };

  run_join_presize(/*actual_rows=*/16, /*expect_spill=*/false);
  run_join_presize(/*actual_rows=*/4000, /*expect_spill=*/true);

  // 4. Parallel `HashJoinBuildSink::CombineAndFinalizeParallel` Phase 2
  //    partition `ReserveBounded` with 4 worker sinks and 6000 build rows.
  {
    CooperativeScheduler scheduler(CooperativeSchedulerConfig{
        .compute_cores = 4, .olap_max_cores = 4, .lazy_start = false});
    RootMemoryPool mm(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.services.scheduler = &scheduler;
    ctx.config.max_parallel_workers = 4;
    ctx.config.work_mem_bytes = 64ULL * 1024ULL * 1024ULL;
    ctx.config.spill_dir = spill_root.string();

    auto global_state = std::make_shared<HashJoinState>(&ctx);
    global_state->join_type = JoinType::INNER;
    global_state->build_types = {int4_t, int8_t};
    global_state->probe_types = {int4_t};
    global_state->output_types = {int4_t, int8_t, int4_t};

    std::vector<std::unique_ptr<PhysicalExpr>> bkeys;
    bkeys.push_back(std::make_unique<PhysicalColumnRefExpr>(0u, int4_t));

    HashJoinBuildSink global_sink(global_state, std::move(bkeys), &ctx,
                                  /*build_estimated_rows=*/6000);
    std::vector<std::unique_ptr<PhysicalSink>> workers;
    constexpr size_t kWorkers = 4;
    constexpr size_t kRowsPerWorker = 1500;
    for (size_t w = 0; w < kWorkers; ++w) {
      auto ws = global_sink.CreateWorkerSink();
      ASSERT_NE(ws, nullptr);
      for (size_t offset = 0; offset < kRowsPerWorker;
           offset += kStandardVectorSize) {
        const size_t batch =
            std::min<size_t>(kStandardVectorSize, kRowsPerWorker - offset);
        DataChunk chunk;
        chunk.Initialize(kInt4Int8, batch);
        for (size_t r = 0; r < batch; ++r) {
          const int32_t k =
              static_cast<int32_t>(w * kRowsPerWorker + offset + r);
          chunk.data(0).SetInt4(r, k);
          chunk.data(1).SetInt8(r, static_cast<int64_t>(k) * 2);
        }
        chunk.SetCardinality(batch);
        ASSERT_TRUE(ws->Consume(chunk).ok());
      }
      workers.push_back(std::move(ws));
    }

    auto par_res = global_sink.CombineAndFinalizeParallel(&workers, 4);
    ASSERT_TRUE(par_res.ok()) << par_res.status().message();
    EXPECT_TRUE(par_res.value());
    EXPECT_TRUE(global_state->use_partitioned_build);
    EXPECT_FALSE(global_state->spilled);
    uint64_t total_part_rows = 0;
    for (const auto& part : global_state->in_mem_partitions) {
      ASSERT_NE(part, nullptr);
      total_part_rows += part->build_tuples->RowCount();
      if (part->build_tuples->RowCount() > 0) {
        EXPECT_GT(part->build_ht.Capacity(), 0u);
      }
    }
    EXPECT_EQ(total_part_rows, kWorkers * kRowsPerWorker);
    global_state->Cleanup();
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  }
}

TEST(AggRadixSortTest, HashAggSingleFdPartitionedSpillAndZeroCopyCombine) {
  const AggregateFunction* sum_fn =
      FunctionRegistry::Instance().LookupAggregate("sum");
  const AggregateFunction* count_fn =
      FunctionRegistry::Instance().LookupAggregate("count");
  ASSERT_NE(sum_fn, nullptr);
  ASSERT_NE(count_fn, nullptr);

  test::ScopedTempDir spill_root("rocksql_hashagg_single_fd_zero_copy_test");
  ASSERT_TRUE(spill_root.CreateDir());

  auto count_spill_files = [&]() -> size_t {
    size_t n = 0;
    std::error_code it_ec;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(
             spill_root.path(), it_ec)) {
      if (entry.is_regular_file() &&
          entry.path().filename().string().ends_with(".spill")) {
        ++n;
      }
    }
    return n;
  };

  const LogicalType int4_t{TypeId::INT4};
  const LogicalType int8_t{TypeId::INT8};
  const std::vector<LogicalType> kInputTypes{int4_t, int8_t};
  const std::vector<LogicalType> kOutputTypes{int4_t, int8_t, int8_t};
  constexpr uint64_t kTightWorkMem = kMinWorkMemBytes;

  auto make_agg_sink = [&](std::shared_ptr<HashAggState> state,
                           const ExecContext* ctx) {
    state->output_types = kOutputTypes;
    std::vector<std::unique_ptr<PhysicalExpr>> gb;
    gb.push_back(std::make_unique<PhysicalColumnRefExpr>(0u, int4_t));
    std::vector<PhysicalAggSpec> aggs;
    {
      PhysicalAggSpec s;
      s.func = sum_fn;
      s.return_type = int8_t;
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(1u, int8_t));
      aggs.push_back(std::move(s));
    }
    {
      PhysicalAggSpec s;
      s.func = count_fn;
      s.return_type = int8_t;
      s.is_star = true;
      aggs.push_back(std::move(s));
    }
    return std::make_unique<HashAggSink>(std::move(state), std::move(gb),
                                         std::move(aggs), ctx);
  };

  // 1. Serial spilled `HashAgg`: strictly 1 OS backing file after `Finalize()`,
  //    0 scratch bytes retained, exact results, and 0 active files on finish.
  {
    RootMemoryPool mm(0);
    SpillEngine engine(spill_root.string());
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.services.spill_engine = &engine;
    ctx.config.work_mem_bytes = kTightWorkMem;
    ctx.config.spill_dir = spill_root.string();

    auto state = std::make_shared<HashAggState>(&ctx);
    auto sink = make_agg_sink(state, &ctx);

    std::map<int32_t, std::pair<int64_t, int64_t>> expected;
    constexpr size_t kRows = 5000;
    for (size_t offset = 0; offset < kRows; offset += kStandardVectorSize) {
      const size_t batch =
          std::min<size_t>(kStandardVectorSize, kRows - offset);
      DataChunk chunk;
      chunk.Initialize(kInputTypes, batch);
      for (size_t r = 0; r < batch; ++r) {
        const int32_t k = static_cast<int32_t>((offset + r) % 4000);
        const int64_t v = static_cast<int64_t>(offset + r + 1);
        chunk.data(0).SetInt4(r, k);
        chunk.data(1).SetInt8(r, v);
        expected[k].first += v;
        expected[k].second += 1;
      }
      chunk.SetCardinality(batch);
      ASSERT_TRUE(sink->Consume(chunk).ok());
    }

    ASSERT_TRUE(state->spilled);
    ASSERT_TRUE(sink->Finalize().ok());
    EXPECT_EQ(engine.GetStats().active_stream_files, 1u);
    EXPECT_LE(state->pending_partitions.size(), HashAggState::kNumPartitions);
    EXPECT_EQ(state->spill_scratch_pool.UsedBytes(), 0u);

    HashAggSource src(state, kOutputTypes);
    DataChunk out;
    out.Initialize(kOutputTypes, kStandardVectorSize);
    std::map<int32_t, std::pair<int64_t, int64_t>> actual;
    while (true) {
      auto sr = src.GetData(&out);
      ASSERT_TRUE(sr.ok()) << sr.status().message();
      if (sr.value() == SourceResult::FINISHED) {
        break;
      }
      for (size_t r = 0; r < out.size(); ++r) {
        actual[out.data(0).GetInt4(r)] = {out.data(1).GetInt8(r),
                                          out.data(2).GetInt8(r)};
      }
    }
    src.Close();
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
    EXPECT_EQ(count_spill_files(), 0u);
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  }

  // 2. Parallel spilled `HashAgg` (`CombineAndFinalizeParallel` Path A):
  //    4 spilled workers share 1 OS fd each (0 coordinator files), zero
  //    duplicate `pending_partitions`, exact results, and 0 files on finish.
  {
    RootMemoryPool mm(0);
    SpillEngine engine(spill_root.string());
    CooperativeScheduler scheduler(CooperativeSchedulerConfig{
        .compute_cores = 4, .olap_max_cores = 4, .lazy_start = false});
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.services.spill_engine = &engine;
    ctx.services.scheduler = &scheduler;
    ctx.config.max_parallel_workers = 4;
    ctx.config.work_mem_bytes = kTightWorkMem;
    ctx.config.spill_dir = spill_root.string();

    auto global_state = std::make_shared<HashAggState>(&ctx);
    auto global_sink = make_agg_sink(global_state, &ctx);

    constexpr size_t kWorkers = 4;
    constexpr size_t kRowsPerWorker = 4000;
    std::vector<std::unique_ptr<PhysicalSink>> workers;
    workers.reserve(kWorkers);
    std::map<int32_t, std::pair<int64_t, int64_t>> expected;

    for (size_t w = 0; w < kWorkers; ++w) {
      auto ws = global_sink->CreateWorkerSink();
      ASSERT_NE(ws, nullptr);
      for (size_t offset = 0; offset < kRowsPerWorker;
           offset += kStandardVectorSize) {
        const size_t batch =
            std::min<size_t>(kStandardVectorSize, kRowsPerWorker - offset);
        DataChunk chunk;
        chunk.Initialize(kInputTypes, batch);
        for (size_t r = 0; r < batch; ++r) {
          // Overlap keys across workers so partial + raw partitions merge
          // across every worker segment.
          const int32_t k = static_cast<int32_t>((offset + r + w * 250) % 3500);
          const int64_t v = static_cast<int64_t>(w + 1) * 10 +
                            static_cast<int64_t>(offset + r);
          chunk.data(0).SetInt4(r, k);
          chunk.data(1).SetInt8(r, v);
          expected[k].first += v;
          expected[k].second += 1;
        }
        chunk.SetCardinality(batch);
        ASSERT_TRUE(ws->Consume(chunk).ok());
      }
      workers.push_back(std::move(ws));
    }

    auto par_res = global_sink->CombineAndFinalizeParallel(&workers, 4);
    ASSERT_TRUE(par_res.ok()) << par_res.status().message();
    EXPECT_TRUE(par_res.value());
    workers.clear();

    // Strictly 1 backing file per spilled worker, 0 coordinator files!
    EXPECT_TRUE(global_state->spilled);
    EXPECT_EQ(engine.GetStats().active_stream_files, kWorkers);
    EXPECT_LE(global_state->pending_partitions.size(),
              HashAggState::kNumPartitions);
    EXPECT_EQ(global_state->spill_scratch_pool.UsedBytes(), 0u);

    HashAggSource src(global_state, kOutputTypes);
    DataChunk out;
    out.Initialize(kOutputTypes, kStandardVectorSize);
    std::map<int32_t, std::pair<int64_t, int64_t>> actual;
    while (true) {
      auto sr = src.GetData(&out);
      ASSERT_TRUE(sr.ok()) << sr.status().message();
      if (sr.value() == SourceResult::FINISHED) {
        break;
      }
      for (size_t r = 0; r < out.size(); ++r) {
        actual[out.data(0).GetInt4(r)] = {out.data(1).GetInt8(r),
                                          out.data(2).GetInt8(r)};
      }
    }
    src.Close();
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
    EXPECT_EQ(count_spill_files(), 0u);
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  }

  // 3. Serial `CombineWorkers` Case 2a with mixed spilled + unspilled workers
  //    and early `Close()` cancellation cleanup (`active_stream_files == 0`).
  {
    RootMemoryPool mm(0);
    SpillEngine engine(spill_root.string());
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.services.spill_engine = &engine;
    ctx.config.work_mem_bytes = kTightWorkMem;
    ctx.config.spill_dir = spill_root.string();

    auto global_state = std::make_shared<HashAggState>(&ctx);
    auto global_sink = make_agg_sink(global_state, &ctx);

    std::vector<std::unique_ptr<PhysicalSink>> workers;
    // Worker 0: spills heavily; Worker 1: stays resident (unspilled).
    for (size_t w = 0; w < 2; ++w) {
      auto ws = global_sink->CreateWorkerSink();
      ASSERT_NE(ws, nullptr);
      const size_t nrows = (w == 0) ? 4000u : 64u;
      for (size_t offset = 0; offset < nrows; offset += kStandardVectorSize) {
        const size_t batch =
            std::min<size_t>(kStandardVectorSize, nrows - offset);
        DataChunk chunk;
        chunk.Initialize(kInputTypes, batch);
        for (size_t r = 0; r < batch; ++r) {
          const int32_t k = static_cast<int32_t>(offset + r);
          chunk.data(0).SetInt4(r, k);
          chunk.data(1).SetInt8(r, static_cast<int64_t>(k));
        }
        chunk.SetCardinality(batch);
        ASSERT_TRUE(ws->Consume(chunk).ok());
      }
      workers.push_back(std::move(ws));
    }

    ASSERT_TRUE(global_sink->CombineWorkerSinks(&workers).ok());
    workers.clear();
    ASSERT_TRUE(global_sink->Finalize().ok());
    // Worker 0 (1 fd) + coordinator file for unspilled Worker 1 (1 fd) <= 2.
    EXPECT_LE(engine.GetStats().active_stream_files, 2u);
    EXPECT_LE(global_state->pending_partitions.size(),
              HashAggState::kNumPartitions);
    EXPECT_EQ(global_state->spill_scratch_pool.UsedBytes(), 0u);

    // Early close before draining must unlink every backing file cleanly.
    HashAggSource src(global_state, kOutputTypes);
    src.Close();
    EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
    EXPECT_EQ(count_spill_files(), 0u);
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  }
}

TEST(AggRadixSortTest, DistinctSingleFdPartitionedSpillAndZeroCopyCombine) {
  test::ScopedTempDir spill_root("rocksql_distinct_single_fd_zero_copy_test");
  ASSERT_TRUE(spill_root.CreateDir());

  auto count_spill_files = [&]() -> size_t {
    size_t n = 0;
    std::error_code it_ec;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(
             spill_root.path(), it_ec)) {
      if (entry.is_regular_file() &&
          entry.path().filename().string().ends_with(".spill")) {
        ++n;
      }
    }
    return n;
  };

  const LogicalType int4_t{TypeId::INT4};
  const LogicalType text_t{TypeId::TEXT};
  const std::vector<LogicalType> kSchema{int4_t, text_t};
  constexpr uint64_t kTightWorkMem = kMinWorkMemBytes;

  // 1. Parallel spilled `Distinct` (`W = 4` spilled workers): zero-copy combine
  //    keeps strictly `<= W` OS backing files (0 coordinator files, 0 copies),
  //    at most `kNumPartitions` compacted pending partitions, exact dedup, and
  //    0 active files on completion.
  {
    RootMemoryPool mm(0);
    SpillEngine engine(spill_root.string());
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.services.spill_engine = &engine;
    ctx.config.work_mem_bytes = kTightWorkMem;
    ctx.config.spill_dir = spill_root.string();

    auto global_state = std::make_shared<DistinctState>(&ctx);
    auto global_sink =
        std::make_unique<DistinctSink>(global_state, kSchema, &ctx);

    constexpr size_t kWorkers = 4;
    constexpr size_t kRowsPerWorker = 1500;
    const std::string pad(80, 'd');

    std::vector<std::unique_ptr<PhysicalSink>> workers;
    workers.reserve(kWorkers);
    std::set<std::pair<std::optional<int32_t>, std::optional<std::string>>>
        expected;

    for (size_t w = 0; w < kWorkers; ++w) {
      auto ws = global_sink->CreateWorkerSink();
      ASSERT_NE(ws, nullptr);
      for (size_t offset = 0; offset < kRowsPerWorker;
           offset += kStandardVectorSize) {
        const size_t batch =
            std::min<size_t>(kStandardVectorSize, kRowsPerWorker - offset);
        DataChunk chunk;
        chunk.Initialize(kSchema, batch);
        for (size_t r = 0; r < batch; ++r) {
          const size_t seq = offset + r;
          if ((seq % 250) == 0) {
            chunk.data(0).SetNull(r);
            chunk.data(1).SetNull(r);
            expected.insert({std::nullopt, std::nullopt});
          } else {
            const int32_t k = static_cast<int32_t>((seq + w * 200) % 1800);
            const std::string txt = pad + std::to_string(k);
            chunk.data(0).SetInt4(r, k);
            chunk.data(1).SetText(r, txt);
            expected.insert({k, txt});
          }
        }
        chunk.SetCardinality(batch);
        ASSERT_TRUE(ws->Consume(chunk).ok());
      }
      workers.push_back(std::move(ws));
    }

    ASSERT_TRUE(global_sink->CombineWorkerSinks(&workers).ok());
    workers.clear();
    ASSERT_TRUE(global_sink->Finalize().ok());

    EXPECT_TRUE(global_state->spilled);
    // Strictly <= W OS files (all 4 workers spilled -> 4 fds, 0 coordinator fds).
    EXPECT_LE(engine.GetStats().active_stream_files, kWorkers);
    EXPECT_GE(engine.GetStats().active_stream_files, 1u);
    EXPECT_LE(global_state->pending_partitions.size(),
              DistinctState::kNumPartitions);
    EXPECT_EQ(global_state->spill_scratch_pool.UsedBytes(), 0u);
    EXPECT_GT(global_state->tracker.SpilledBytesDisk(), 0u);

    DistinctSource src(global_state, kSchema);
    DataChunk out;
    out.Initialize(kSchema, kStandardVectorSize);
    std::set<std::pair<std::optional<int32_t>, std::optional<std::string>>>
        actual;
    size_t total_rows = 0;
    while (true) {
      auto sr = src.GetData(&out);
      ASSERT_TRUE(sr.ok()) << sr.status().message();
      if (sr.value() == SourceResult::FINISHED) {
        break;
      }
      for (size_t r = 0; r < out.size(); ++r) {
        std::optional<int32_t> c0 =
            out.data(0).IsNull(r)
                ? std::nullopt
                : std::optional<int32_t>(out.data(0).GetInt4(r));
        std::optional<std::string> c1 =
            out.data(1).IsNull(r)
                ? std::nullopt
                : std::optional<std::string>(out.data(1).GetText(r));
        actual.insert({std::move(c0), std::move(c1)});
        ++total_rows;
      }
    }
    src.Close();

    EXPECT_EQ(total_rows, expected.size());
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
    EXPECT_EQ(count_spill_files(), 0u);
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  }

  // 2. Mixed spilled + unspilled workers + early `Close()` cleanup.
  {
    RootMemoryPool mm(0);
    SpillEngine engine(spill_root.string());
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.services.spill_engine = &engine;
    ctx.config.work_mem_bytes = kTightWorkMem;
    ctx.config.spill_dir = spill_root.string();

    auto global_state = std::make_shared<DistinctState>(&ctx);
    auto global_sink =
        std::make_unique<DistinctSink>(global_state, kSchema, &ctx);
    const std::string pad(80, 'm');

    std::vector<std::unique_ptr<PhysicalSink>> workers;
    for (size_t w = 0; w < 2; ++w) {
      auto ws = global_sink->CreateWorkerSink();
      ASSERT_NE(ws, nullptr);
      const size_t nrows = (w == 0) ? 1500u : 24u;
      for (size_t offset = 0; offset < nrows; offset += kStandardVectorSize) {
        const size_t batch =
            std::min<size_t>(kStandardVectorSize, nrows - offset);
        DataChunk chunk;
        chunk.Initialize(kSchema, batch);
        for (size_t r = 0; r < batch; ++r) {
          const int32_t k = static_cast<int32_t>(offset + r + w * 5000);
          chunk.data(0).SetInt4(r, k);
          chunk.data(1).SetText(r, pad + std::to_string(k));
        }
        chunk.SetCardinality(batch);
        ASSERT_TRUE(ws->Consume(chunk).ok());
      }
      workers.push_back(std::move(ws));
    }

    ASSERT_TRUE(global_sink->CombineWorkerSinks(&workers).ok());
    workers.clear();
    ASSERT_TRUE(global_sink->Finalize().ok());
    EXPECT_LE(engine.GetStats().active_stream_files, 2u);
    EXPECT_LE(global_state->pending_partitions.size(),
              DistinctState::kNumPartitions);
    EXPECT_EQ(global_state->spill_scratch_pool.UsedBytes(), 0u);

    DistinctSource src(global_state, kSchema);
    src.Close();
    EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
    EXPECT_EQ(count_spill_files(), 0u);
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  }
}

TEST(AggRadixSortTest, SetOpAndStreamAggSingleFdPartitionedSpill) {
  test::ScopedTempDir spill_root("rocksql_setop_streamagg_single_fd_test");
  ASSERT_TRUE(spill_root.CreateDir());

  auto count_spill_files = [&]() -> size_t {
    size_t n = 0;
    std::error_code it_ec;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(
             spill_root.path(), it_ec)) {
      if (entry.is_regular_file() &&
          entry.path().filename().string().ends_with(".spill")) {
        ++n;
      }
    }
    return n;
  };

  const LogicalType int4_t{TypeId::INT4};
  const LogicalType int8_t{TypeId::INT8};
  const LogicalType text_t{TypeId::TEXT};
  constexpr uint64_t kTightWorkMem = kMinWorkMemBytes;

  // 1. `SetOp` (`INTERSECT ALL` and `EXCEPT ALL`): depth-0 left + right share
  //    strictly 1 OS backing file (`active_stream_files == 1`), exact parity
  //    against in-memory execution, 0 scratch retained, and 0 files on finish.
  {
    const std::vector<LogicalType> kSetOpSchema{int4_t, text_t};
    const std::string pad(90, 's');

    auto run_setop = [&](SetOpKind kind, uint64_t work_mem,
                         bool check_single_fd) {
      RootMemoryPool mm(0);
      SpillEngine engine(spill_root.string());
      ExecContext ctx;
      ctx.services.memory_pool = &mm;
      ctx.services.spill_engine = &engine;
      ctx.config.work_mem_bytes = work_mem;
      ctx.config.spill_dir = spill_root.string();

      auto state = std::make_shared<SetOpState>(kind, kSetOpSchema, &ctx);
      SetOpSink left_sink(state, /*is_right=*/false, &ctx);
      SetOpSink right_sink(state, /*is_right=*/true, &ctx);

      // Left: keys 0..1199 (keys 0..399 appear twice).
      constexpr size_t kLeftRows = 1600;
      for (size_t offset = 0; offset < kLeftRows;
           offset += kStandardVectorSize) {
        const size_t batch =
            std::min<size_t>(kStandardVectorSize, kLeftRows - offset);
        DataChunk chunk;
        chunk.Initialize(kSetOpSchema, batch);
        for (size_t r = 0; r < batch; ++r) {
          const int32_t k = static_cast<int32_t>((offset + r) % 1200);
          chunk.data(0).SetInt4(r, k);
          chunk.data(1).SetText(r, pad + std::to_string(k));
        }
        chunk.SetCardinality(batch);
        EXPECT_TRUE(left_sink.Consume(chunk).ok());
      }
      EXPECT_TRUE(left_sink.Finalize().ok());
      if (check_single_fd) {
        EXPECT_TRUE(state->spilled);
        EXPECT_EQ(engine.GetStats().active_stream_files, 1u);
        EXPECT_EQ(state->spill_scratch_pool.UsedBytes(), 0u);
      }

      // Right: keys 200..1399 (overlap 200..1199; 200..599 appear twice).
      constexpr size_t kRightRows = 1600;
      for (size_t offset = 0; offset < kRightRows;
           offset += kStandardVectorSize) {
        const size_t batch =
            std::min<size_t>(kStandardVectorSize, kRightRows - offset);
        DataChunk chunk;
        chunk.Initialize(kSetOpSchema, batch);
        for (size_t r = 0; r < batch; ++r) {
          const int32_t k = static_cast<int32_t>(200 + ((offset + r) % 1200));
          chunk.data(0).SetInt4(r, k);
          chunk.data(1).SetText(r, pad + std::to_string(k));
        }
        chunk.SetCardinality(batch);
        EXPECT_TRUE(right_sink.Consume(chunk).ok());
      }
      EXPECT_TRUE(right_sink.Finalize().ok());
      if (check_single_fd) {
        // Left + right depth-0 writers share ONE backing file (1 fd total).
        EXPECT_EQ(engine.GetStats().active_stream_files, 1u);
        EXPECT_EQ(state->spill_scratch_pool.UsedBytes(), 0u);
      }

      SetOpSource src(state, kSetOpSchema);
      DataChunk out;
      out.Initialize(kSetOpSchema, kStandardVectorSize);
      std::map<int32_t, int64_t> counts;
      while (true) {
        auto sr = src.GetData(&out);
        EXPECT_TRUE(sr.ok()) << sr.status().message();
        if (!sr.ok() || sr.value() == SourceResult::FINISHED) {
          break;
        }
        for (size_t r = 0; r < out.size(); ++r) {
          counts[out.data(0).GetInt4(r)] += 1;
        }
      }
      src.Close();

      EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
      EXPECT_EQ(count_spill_files(), 0u);
      EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
      return counts;
    };

    for (SetOpKind kind : {SetOpKind::INTERSECT, SetOpKind::INTERSECT_ALL,
                           SetOpKind::EXCEPT, SetOpKind::EXCEPT_ALL}) {
      auto expected = run_setop(kind, /*work_mem=*/64 * 1024 * 1024,
                                /*check_single_fd=*/false);
      auto spilled =
          run_setop(kind, /*work_mem=*/kTightWorkMem, /*check_single_fd=*/true);
      EXPECT_EQ(spilled, expected);
    }
  }

  // 2. `PhysicalStreamAgg` with spilled `COUNT(DISTINCT payload)`: parity
  //    against in-memory execution and `active_stream_files == 0` on finish.
  {
    const AggregateFunction* count_fn =
        FunctionRegistry::Instance().LookupAggregate("count");
    ASSERT_NE(count_fn, nullptr);
    const std::vector<LogicalType> kInSchema{int4_t, text_t};
    const std::vector<LogicalType> kOutSchema{int4_t, int8_t};
    const std::string pad(100, 'a');

    auto run_stream_agg = [&](uint64_t work_mem) {
      RootMemoryPool mm(0);
      SpillEngine engine(spill_root.string());
      ExecContext ctx;
      ctx.services.memory_pool = &mm;
      ctx.services.spill_engine = &engine;
      ctx.config.work_mem_bytes = work_mem;
      ctx.config.spill_dir = spill_root.string();

      std::vector<std::unique_ptr<PhysicalExpr>> gb;
      gb.push_back(std::make_unique<PhysicalColumnRefExpr>(0u, int4_t));
      std::vector<PhysicalAggSpec> aggs;
      {
        PhysicalAggSpec s;
        s.func = count_fn;
        s.return_type = int8_t;
        s.is_distinct = true;
        s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(1u, text_t));
        aggs.push_back(std::move(s));
      }

      PhysicalStreamAgg op(std::move(gb), std::move(aggs), kOutSchema, &ctx);
      std::map<int32_t, int64_t> out_map;
      DataChunk out;

      for (int32_t grp = 0; grp < 3; ++grp) {
        constexpr size_t kRowsPerGroup = 1600;
        for (size_t offset = 0; offset < kRowsPerGroup;
             offset += kStandardVectorSize) {
          const size_t batch =
              std::min<size_t>(kStandardVectorSize, kRowsPerGroup - offset);
          DataChunk in;
          in.Initialize(kInSchema, batch);
          for (size_t r = 0; r < batch; ++r) {
            const size_t uniq = (offset + r) % (900 + grp * 100);
            in.data(0).SetInt4(r, grp);
            in.data(1).SetText(r, pad + std::to_string(uniq));
          }
          in.SetCardinality(batch);
          auto er = op.Execute(in, &out);
          EXPECT_TRUE(er.ok()) << er.status().message();
          for (size_t r = 0; r < out.size(); ++r) {
            out_map[out.data(0).GetInt4(r)] = out.data(1).GetInt8(r);
          }
        }
      }

      auto dr = op.Drain(&out);
      EXPECT_TRUE(dr.ok()) << dr.status().message();
      for (size_t r = 0; r < out.size(); ++r) {
        out_map[out.data(0).GetInt4(r)] = out.data(1).GetInt8(r);
      }
      op.Close();

      EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
      EXPECT_EQ(count_spill_files(), 0u);
      EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
      return out_map;
    };

    auto expected = run_stream_agg(64 * 1024 * 1024);
    auto spilled = run_stream_agg(kTightWorkMem);
    EXPECT_EQ(spilled, expected);
    ASSERT_EQ(spilled.size(), 3u);
    EXPECT_EQ(spilled[0], 900);
    EXPECT_EQ(spilled[1], 1000);
    EXPECT_EQ(spilled[2], 1100);
  }
}

TEST(AggRadixSortTest,
     RecursiveUnionSingleFdMultiIterationCandUnlinkAndParity) {
  test::ScopedTempDir spill_root("rocksql_recursive_union_single_fd_test");
  ASSERT_TRUE(spill_root.CreateDir());

  auto count_spill_files = [&]() -> size_t {
    size_t n = 0;
    std::error_code it_ec;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(
             spill_root.path(), it_ec)) {
      if (entry.is_regular_file() &&
          entry.path().filename().string().ends_with(".spill")) {
        ++n;
      }
    }
    return n;
  };

  const LogicalType int4_t{TypeId::INT4};
  const LogicalType text_t{TypeId::TEXT};
  const std::vector<LogicalType> kOutTypes{int4_t, text_t};
  const std::vector<ColumnSchema> kOutSchema{{"id", int4_t}, {"pad", text_t}};
  constexpr uint64_t kCteId = 42;
  const std::string pad(120, 'r');

  // Anchor: 700 rows `(0..699, pad)` — exceeds `work_mem = 64 KiB` immediately.
  std::vector<std::vector<std::unique_ptr<PhysicalExpr>>> anchor_rows;
  anchor_rows.reserve(700);
  for (int32_t i = 0; i < 700; ++i) {
    std::vector<std::unique_ptr<PhysicalExpr>> row;
    row.push_back(std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(i)));
    row.push_back(std::make_unique<PhysicalConstantExpr>(Value::MakeText(pad)));
    anchor_rows.push_back(std::move(row));
  }
  PhysicalValuesNode anchor_plan(kOutSchema, std::move(anchor_rows));

  // Recursive term: `SELECT (id + 350) % 2100, pad FROM worktable(42)`.
  // Runs 5 spilled fixpoint iterations discovering 350 novel rows per step
  // (`0..2099`) plus overlapping duplicates that MUST unlink every iteration.
  std::vector<std::unique_ptr<PhysicalExpr>> proj_exprs;
  proj_exprs.push_back(std::make_unique<PhysicalBinaryExpr>(
      BinaryOp::MOD, int4_t,
      std::make_unique<PhysicalBinaryExpr>(
          BinaryOp::ADD, int4_t,
          std::make_unique<PhysicalColumnRefExpr>(0u, int4_t),
          std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(350))),
      std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(2100))));
  proj_exprs.push_back(std::make_unique<PhysicalColumnRefExpr>(1u, text_t));

  PhysicalProjectionNode recursive_plan(
      std::move(proj_exprs), kOutSchema,
      std::make_unique<PhysicalWorkTableScanNode>(kCteId, "rec", "rec",
                                                  kOutSchema));

  auto run_recursive = [&](uint64_t work_mem, uint64_t* out_peak_active_files) {
    RootMemoryPool mm(0);
    SpillEngine engine(spill_root.string());
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.services.spill_engine = &engine;
    ctx.state.work_table_registry = std::make_shared<
        std::unordered_map<uint64_t, std::shared_ptr<WorkingTableState>>>();
    ctx.config.work_mem_bytes = work_mem;
    ctx.config.spill_dir = spill_root.string();

    RecursiveUnionSource src(kCteId, /*union_all=*/false, kOutTypes,
                             &anchor_plan, &recursive_plan,
                             /*plan_node=*/nullptr, /*txn=*/nullptr,
                             /*catalog=*/nullptr, /*tel=*/nullptr, &ctx);

    DataChunk out;
    std::set<int32_t> seen_ids;
    size_t total_rows = 0;
    uint64_t peak_active_files = 0;
    while (true) {
      auto sr = src.GetData(&out);
      EXPECT_TRUE(sr.ok()) << sr.status().message();
      peak_active_files =
          std::max(peak_active_files, engine.GetStats().active_stream_files);
      if (!sr.ok() || sr.value() == SourceResult::FINISHED) {
        break;
      }
      for (size_t r = 0; r < out.size(); ++r) {
        seen_ids.insert(out.data(0).GetInt4(r));
        ++total_rows;
      }
    }
    src.Close();

    if (out_peak_active_files != nullptr) {
      *out_peak_active_files = peak_active_files;
    }
    EXPECT_EQ(total_rows, seen_ids.size());
    EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
    EXPECT_EQ(count_spill_files(), 0u);
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
    return seen_ids;
  };

  uint64_t in_mem_peak_files = 0;
  auto expected = run_recursive(64 * 1024 * 1024, &in_mem_peak_files);
  EXPECT_EQ(in_mem_peak_files, 0u);
  ASSERT_EQ(expected.size(), 2100u);

  uint64_t spilled_peak_files = 0;
  auto spilled = run_recursive(kMinWorkMemBytes, &spilled_peak_files);
  EXPECT_EQ(spilled, expected);
  // Across 5 spilled iterations: `seen_partitions_` (1 fd) + unlinked-per-iter
  // `cand_partitions_` (<= 1 fd, never retained across iterations) stays
  // strictly bounded (`<= 2` active stream files, vs 32+ previously).
  EXPECT_GE(spilled_peak_files, 1u);
  EXPECT_LE(spilled_peak_files, 2u);
}

}  // namespace
}  // namespace rocksql
