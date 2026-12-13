// =============================================================================
// tests/unit/exec_hardening_telemetry_test.cpp — Execution Unit Tests
// =============================================================================
//
// Verifies executor hardening deliverables in isolation:
//   - Task 2: `enable_spill_compression` GUC propagation, `OperatorMemoryPool`
//     uncompressed spill byte accounting, and `EXPLAIN ANALYZE` `raw=...`
//     formatting.
//   - Task 3: Streaming `LEFT`/`FULL` `HashJoin` via `HashJoinProbeOp::Drain()`,
//     `EmptyBuildGuard` upstream of `LEFT`, parallel `short_circuited` drain,
//     and parallel chained `LEFT JOIN` composition.
//   - Task 4: Lock-free `PipelineTelemetryTable::AddStatsBatch` and stage-local
//     telemetry accumulation on `Pipeline::Execute()` and `PullNextChunk()`.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "binder/bound_expr.hpp"
#include "catalog/catalog.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "runtime/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "runtime/resource/memory_pool.hpp"
#include "execution/operators/cte_subquery_operators.hpp"
#include "execution/operators/join_operators.hpp"
#include "execution/operators/scan_operators.hpp"
#include "execution/operators/sort_topn_operators.hpp"
#include "runtime/resource/cooperative_scheduler.hpp"
#include "execution/pipeline.hpp"
#include "execution/runtime_filter.hpp"
#include "execution/tuple_utils.hpp"
#include "planner/explain.hpp"
#include "planner/physical_plan.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

class ScopedTestTempDir {
 public:
  explicit ScopedTestTempDir(const std::string& suffix) {
    path_ = fs::temp_directory_path() / ("rocksql_p5_1a_unit_" + suffix);
    std::error_code ec;
    fs::remove_all(path_, ec);
    fs::create_directories(path_, ec);
  }

  ~ScopedTestTempDir() {
    std::error_code ec;
    fs::remove_all(path_, ec);
  }

  [[nodiscard]] std::string path() const { return path_.string(); }

 private:
  fs::path path_;
};

// Lightweight in-memory source emitting `row_count` `(INT4, TEXT)` rows with
// highly repetitive text payloads for exercising compressed vs raw spilling.
class RepetitiveSortSource final : public PhysicalSource {
 public:
  explicit RepetitiveSortSource(size_t row_count)
      : row_count_(row_count),
        output_types_{LogicalType{TypeId::INT4}, LogicalType{TypeId::TEXT}} {}

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override {
    chunk->Reset();
    if (cursor_ >= row_count_) {
      return SourceResult::FINISHED;
    }

    const size_t n = std::min(kStandardVectorSize, row_count_ - cursor_);
    for (size_t i = 0; i < n; ++i) {
      const size_t row_id = cursor_ + i;
      // Reverse integer keys so every external run requires real sorting.
      chunk->data(0).SetInt4(i, static_cast<int32_t>(row_count_ - row_id));
      chunk->data(1).SetText(
          i, "payload_" + std::string(180, static_cast<char>('a' + (row_id % 4))));
    }

    cursor_ += n;
    chunk->SetCardinality(n);
    return (cursor_ >= row_count_) ? SourceResult::FINISHED
                                   : SourceResult::HAVE_MORE_OUTPUT;
  }

 private:
  size_t row_count_ = 0;
  size_t cursor_ = 0;
  std::vector<LogicalType> output_types_;
};

// =============================================================================
// Task 2: Spill Compression Telemetry & `enable_spill_compression` GUC
// =============================================================================

TEST(ExecHardeningTelemetryTest, SpillCompressionTelemetryFormatting) {
  auto plan = std::make_unique<PhysicalValuesNode>(
      std::vector<ColumnSchema>{{"x", LogicalType{TypeId::INT4}}},
      std::vector<std::vector<std::unique_ptr<PhysicalExpr>>>{});

  // 1. When compressed on-disk spill bytes are strictly smaller than logical
  //    uncompressed bytes, `FormatExplainTree` appends `raw=...` right after
  //    `runs=...` while preserving the existing `(memory=... spill=... runs=...)`
  //    prefix intact.
  OperatorTelemetry compressed_tel;
  compressed_tel.plan_node = plan.get();
  compressed_tel.actual_rows = 1000;
  compressed_tel.elapsed_ms = 2.5;
  compressed_tel.loops = 1;
  compressed_tel.peak_memory_bytes = 64u * 1024u;
  compressed_tel.spilled_bytes = 4096u;
  compressed_tel.spill_runs = 2u;
  compressed_tel.spilled_uncompressed_bytes = 32768u;

  const std::vector<OperatorTelemetry> compressed_stats{compressed_tel};
  const std::string compressed_out =
      FormatExplainTree(*plan, &compressed_stats, 2.5);
  EXPECT_NE(compressed_out.find("(memory=64kB spill=4kB runs=2 raw=32kB)"),
            std::string::npos)
      << compressed_out;

  // 2. When `spilled_uncompressed_bytes <= spilled_bytes` (raw fallback or
  //    compression disabled), `raw=` must be omitted cleanly.
  OperatorTelemetry raw_tel = compressed_tel;
  raw_tel.spilled_bytes = 32800u;
  raw_tel.spilled_uncompressed_bytes = 32768u;

  const std::vector<OperatorTelemetry> raw_stats{raw_tel};
  const std::string raw_out = FormatExplainTree(*plan, &raw_stats, 2.5);
  EXPECT_NE(raw_out.find("(memory=64kB spill=32.0kB runs=2)"),
            std::string::npos)
      << raw_out;
  EXPECT_EQ(raw_out.find("raw="), std::string::npos) << raw_out;
}

TEST(ExecHardeningTelemetryTest, MemoryPoolRecordsUncompressedBytes) {
  RootMemoryPool mgr(0);
  OperatorMemoryPool tracker(&mgr, 64u * 1024u, /*is_spillable=*/true);

  // Explicit uncompressed byte count tracks both compressed and logical totals.
  tracker.RecordSpill(/*raw_bytes=*/20000u, /*disk_bytes=*/4096u, /*runs=*/1u);
  EXPECT_EQ(tracker.SpilledBytesDisk(), 4096u);
  EXPECT_EQ(tracker.SpillCount(), 1u);
  EXPECT_EQ(tracker.SpilledBytesRaw(), 20000u);

  // Zero `raw_bytes` defaults to `disk_bytes` so un-compressed callers stay
  // self-consistent without reporting spurious savings.
  tracker.RecordSpill(/*raw_bytes=*/0u, /*disk_bytes=*/1024u, /*runs=*/2u);
  EXPECT_EQ(tracker.SpilledBytesDisk(), 5120u);
  EXPECT_EQ(tracker.SpillCount(), 3u);
  EXPECT_EQ(tracker.SpilledBytesRaw(), 21024u);
}

TEST(ExecHardeningTelemetryTest, SortSpillRespectsEnableSpillCompressionGuc) {
  ScopedTestTempDir tmp("sort_compress_guc");

  auto run_sort = [&](bool enable_compression, uint64_t* out_disk_bytes,
                      uint64_t* out_raw_bytes) {
    RootMemoryPool mgr(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mgr;
    ctx.config.work_mem_bytes = 32u * 1024u;
    ctx.config.spill_dir = tmp.path();
    ctx.config.spill_compression = enable_compression ? SpillCompressionCodec::LZ4
                                               : SpillCompressionCodec::NONE;

    auto state = std::make_shared<SortState>(&ctx);
    std::vector<PhysicalOrderByItem> order_by;
    PhysicalOrderByItem item;
    item.expr =
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4});
    order_by.push_back(std::move(item));

    const std::vector<LogicalType> schema{LogicalType{TypeId::INT4},
                                          LogicalType{TypeId::TEXT}};
    auto sink = std::make_unique<SortSink>(state, std::move(order_by), schema,
                                           &ctx);
    auto src = std::make_unique<RepetitiveSortSource>(1200);

    Pipeline sort_pipe(std::move(src), {}, std::move(sink));
    ASSERT_TRUE(sort_pipe.Execute().ok());

    *out_disk_bytes = state->tracker.SpilledBytesDisk();
    *out_raw_bytes = state->tracker.SpilledBytesRaw();

    // Drain sorted output and verify ascending order + zero memory leak.
    auto sort_src = std::make_unique<SortSource>(state, schema);
    auto out_sink = std::make_unique<QueryResultSink>();
    QueryResultSink* out_ptr = out_sink.get();
    Pipeline drain_pipe(std::move(sort_src), {}, std::move(out_sink));
    ASSERT_TRUE(drain_pipe.Execute().ok());
    const auto out_rows = out_ptr->TakeRows();
    ASSERT_EQ(out_rows.size(), 1200u);
    EXPECT_EQ(out_rows.front()[0].GetInt4(), 1);
    EXPECT_EQ(out_rows.back()[0].GetInt4(), 1200);
    EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);
  };

  uint64_t comp_disk = 0;
  uint64_t comp_raw = 0;
  run_sort(/*enable_compression=*/true, &comp_disk, &comp_raw);

  uint64_t raw_disk = 0;
  uint64_t raw_uncomp = 0;
  run_sort(/*enable_compression=*/false, &raw_disk, &raw_uncomp);

  EXPECT_GT(comp_raw, 0u);
  EXPECT_LT(comp_disk, comp_raw / 2);
  EXPECT_GE(raw_disk, raw_uncomp);
  EXPECT_LT(comp_disk, raw_disk / 2);
}

// =============================================================================
// Task 3: Streaming `LEFT`/`FULL` HashJoin (`Drain()`), `EmptyBuildGuard`
//         Operator Indexing & Parallel Drain
// =============================================================================

namespace {

using IntPairRow = std::pair<std::optional<int32_t>, std::optional<int32_t>>;

// Deterministic in-memory `(INT4, INT4)` source that records exactly how many
// rows were pulled by downstream consumers (verifying early `LIMIT` cutoffs and
// AQE-1 empty-build scan short-circuits).
class CountingIntPairSource final : public PhysicalSource {
 public:
  CountingIntPairSource(std::vector<IntPairRow> rows, size_t* emitted_counter,
                        size_t batch_size = kStandardVectorSize)
      : rows_(std::move(rows)),
        emitted_counter_(emitted_counter),
        batch_size_(std::min(batch_size, kStandardVectorSize)),
        output_types_{LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4}} {}

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override {
    chunk->Reset();
    if (cursor_ >= rows_.size()) {
      return SourceResult::FINISHED;
    }

    const size_t n = std::min(batch_size_, rows_.size() - cursor_);
    for (size_t i = 0; i < n; ++i) {
      const auto& [c0, c1] = rows_[cursor_ + i];
      if (c0.has_value()) {
        chunk->data(0).SetInt4(i, *c0);
      } else {
        chunk->data(0).SetNull(i);
      }

      if (c1.has_value()) {
        chunk->data(1).SetInt4(i, *c1);
      } else {
        chunk->data(1).SetNull(i);
      }
    }

    cursor_ += n;
    if (emitted_counter_ != nullptr) {
      *emitted_counter_ += n;
    }
    chunk->SetCardinality(n);
    return (cursor_ >= rows_.size()) ? SourceResult::FINISHED
                                     : SourceResult::HAVE_MORE_OUTPUT;
  }

 private:
  std::vector<IntPairRow> rows_;
  size_t* emitted_counter_ = nullptr;
  size_t batch_size_ = kStandardVectorSize;
  size_t cursor_ = 0;
  std::vector<LogicalType> output_types_;
};

// Materializes a `HashJoinState` build table from `(INT4, INT4)` rows joining
// on column 0.
std::shared_ptr<HashJoinState> BuildIntPairHashState(
    JoinType join_type, const std::vector<IntPairRow>& build_rows,
    const ExecContext* ctx, bool output_build_first = true,
    size_t probe_col_count = 2,
    std::vector<RuntimeFilterBuildSpec> rf_builds = {}) {
  auto state = std::make_shared<HashJoinState>(ctx);
  state->join_type = join_type;
  state->build_outer =
      (join_type == JoinType::LEFT || join_type == JoinType::FULL);
  state->probe_outer =
      (join_type == JoinType::RIGHT || join_type == JoinType::FULL);
  state->output_build_first = output_build_first;
  state->build_types = {LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4}};
  state->probe_types.assign(probe_col_count, LogicalType{TypeId::INT4});
  state->output_types.assign(2 + probe_col_count, LogicalType{TypeId::INT4});
  state->rf_builds = std::move(rf_builds);

  std::vector<std::unique_ptr<PhysicalExpr>> build_keys;
  build_keys.push_back(
      std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}));

  auto src = std::make_unique<CountingIntPairSource>(build_rows, nullptr);
  auto sink =
      std::make_unique<HashJoinBuildSink>(state, std::move(build_keys), ctx);
  Pipeline build_pipe(std::move(src), {}, std::move(sink));
  Status st = build_pipe.Execute();
  EXPECT_TRUE(st.ok()) << st.message();
  return state;
}

std::vector<std::vector<std::optional<int32_t>>> NormalizeIntRows(
    const std::vector<std::vector<Value>>& rows) {
  std::vector<std::vector<std::optional<int32_t>>> out;
  out.reserve(rows.size());
  for (const auto& row : rows) {
    std::vector<std::optional<int32_t>> r;
    r.reserve(row.size());
    for (const Value& v : row) {
      if (v.IsNull()) {
        r.push_back(std::nullopt);
      } else {
        r.push_back(v.GetInt4());
      }
    }
    out.push_back(std::move(r));
  }
  std::sort(out.begin(), out.end());
  return out;
}

std::vector<std::vector<Value>> PullAllRows(Pipeline* pipe) {
  std::vector<std::vector<Value>> rows;
  DataChunk chunk;
  while (true) {
    auto res = pipe->PullNextChunk(&chunk);
    EXPECT_TRUE(res.ok()) << res.status().message();
    if (!res.ok()) {
      break;
    }
    for (size_t r = 0; r < chunk.size(); ++r) {
      rows.push_back(ExtractChunkRow(chunk, r, {}));
    }
    if (res.value() == SourceResult::FINISHED) {
      break;
    }
  }
  return rows;
}

}  // namespace

TEST(ExecHardeningTelemetryTest, StreamingLeftAndFullHashJoinDrainAndEarlyLimit) {
  RootMemoryPool mgr(0);
  ExecContext ctx;
  ctx.services.memory_pool = &mgr;
  ctx.config.work_mem_bytes = 4ULL * 1024ULL * 1024ULL;

  // 1. `LEFT` and `FULL` with NULL keys, duplicate keys, residual condition
  //    (`build.val < probe.val`), and `output_build_first = false` across BOTH
  //    `Pipeline::Execute()` and `Pipeline::PullNextChunk()`.
  const std::vector<IntPairRow> build_rows{
      {1, 10}, {1, 50}, {2, 20}, {std::nullopt, 99}};
  const std::vector<IntPairRow> probe_rows{
      {1, 30}, {3, 40}, {std::nullopt, 77}};

  auto run_join = [&](JoinType jt, bool build_first, bool with_residual,
                      bool streaming) {
    auto state =
        BuildIntPairHashState(jt, build_rows, &ctx, build_first);

    std::vector<std::unique_ptr<PhysicalExpr>> probe_keys;
    probe_keys.push_back(
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}));

    std::unique_ptr<PhysicalExpr> residual;
    if (with_residual) {
      // Output layout when `build_first == true`: [bk, bv, pk, pv] -> bv < pv
      // Output layout when `build_first == false`: [pk, pv, bk, bv] -> bv < pv
      const uint32_t bv_col = build_first ? 1u : 3u;
      const uint32_t pv_col = build_first ? 3u : 1u;
      residual = std::make_unique<PhysicalBinaryExpr>(
          BinaryOp::LT, LogicalType{TypeId::BOOLEAN},
          std::make_unique<PhysicalColumnRefExpr>(bv_col,
                                                  LogicalType{TypeId::INT4}),
          std::make_unique<PhysicalColumnRefExpr>(pv_col,
                                                  LogicalType{TypeId::INT4}));
    }

    auto src = std::make_unique<CountingIntPairSource>(probe_rows, nullptr);
    std::vector<std::unique_ptr<PhysicalOperator>> ops;
    ops.push_back(std::make_unique<HashJoinProbeOp>(
        state, std::move(probe_keys), std::move(residual), &ctx));

    if (streaming) {
      Pipeline pipe(std::move(src), std::move(ops), /*sink=*/nullptr);
      return NormalizeIntRows(PullAllRows(&pipe));
    }

    auto sink = std::make_unique<QueryResultSink>();
    QueryResultSink* sink_ptr = sink.get();
    Pipeline pipe(std::move(src), std::move(ops), std::move(sink));
    Status st = pipe.Execute();
    EXPECT_TRUE(st.ok()) << st.message();
    return NormalizeIntRows(sink_ptr->TakeRows());
  };

  // Expected `LEFT JOIN` with `bv < pv`, `output_build_first = true`:
  //   (1,10) matches (1,30); (1,50), (2,20), (NULL,99) unmatched -> NULL-padded.
  const std::vector<std::vector<std::optional<int32_t>>> exp_left_res{
      {std::nullopt, 99, std::nullopt, std::nullopt},
      {1, 10, 1, 30},
      {1, 50, std::nullopt, std::nullopt},
      {2, 20, std::nullopt, std::nullopt},
  };
  EXPECT_EQ(run_join(JoinType::LEFT, true, true, false), exp_left_res);
  EXPECT_EQ(run_join(JoinType::LEFT, true, true, true), exp_left_res);

  // Expected `FULL JOIN` with `bv < pv`, `output_build_first = false`
  // ([pk, pv, bk, bv]):
  //   (1,30) matches (1,10); (3,40) & (NULL,77) probe-unmatched;
  //   (1,50), (2,20), (NULL,99) build-unmatched.
  const std::vector<std::vector<std::optional<int32_t>>> exp_full_flipped{
      {std::nullopt, std::nullopt, std::nullopt, 99},
      {std::nullopt, std::nullopt, 1, 50},
      {std::nullopt, std::nullopt, 2, 20},
      {std::nullopt, 77, std::nullopt, std::nullopt},
      {1, 30, 1, 10},
      {3, 40, std::nullopt, std::nullopt},
  };
  EXPECT_EQ(run_join(JoinType::FULL, false, true, false), exp_full_flipped);
  EXPECT_EQ(run_join(JoinType::FULL, false, true, true), exp_full_flipped);

  // 2. Streaming `LEFT JOIN ... LIMIT 5` over 10,000 probe rows: the probe
  //    source MUST stop after the first matching batch (far fewer than 10,000
  //    rows pulled) and release all tracked memory on teardown.
  std::vector<IntPairRow> large_probe;
  large_probe.reserve(10000);
  for (int32_t i = 0; i < 10000; ++i) {
    large_probe.emplace_back(1, i);
  }

  size_t pulled_rows = 0;
  {
    auto state = BuildIntPairHashState(JoinType::LEFT, {{1, 100}, {2, 200}},
                                       &ctx);
    std::vector<std::unique_ptr<PhysicalExpr>> probe_keys;
    probe_keys.push_back(
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}));

    auto src = std::make_unique<CountingIntPairSource>(
        large_probe, &pulled_rows, /*batch_size=*/64);
    std::vector<std::unique_ptr<PhysicalOperator>> ops;
    ops.push_back(std::make_unique<HashJoinProbeOp>(
        state, std::move(probe_keys), /*residual=*/nullptr, &ctx));
    ops.push_back(std::make_unique<PhysicalLimit>(
        /*limit=*/5, /*offset=*/std::nullopt, state->output_types));

    auto sink = std::make_unique<QueryResultSink>();
    QueryResultSink* sink_ptr = sink.get();
    Pipeline pipe(std::move(src), std::move(ops), std::move(sink));
    ASSERT_TRUE(pipe.Execute().ok());
    EXPECT_EQ(sink_ptr->TakeRows().size(), 5u);
  }

  EXPECT_LE(pulled_rows, 64u);
  EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);
}

TEST(ExecHardeningTelemetryTest, EmptyBuildGuardUpstreamOfLeftJoinStillDrainsBuild) {
  RootMemoryPool mgr(0);
  ExecContext ctx;
  ctx.services.memory_pool = &mgr;
  ctx.config.enable_aqe = true;

  auto run_guarded = [&](bool streaming) {
    // Stage 0: INNER join against an EMPTY build table (`empty_state`).
    auto empty_state =
        BuildIntPairHashState(JoinType::INNER, /*build_rows=*/{}, &ctx);
    // Stage 1: LEFT join against a NON-EMPTY build table (`left_state`),
    // taking the 4-column output of Stage 0 as its probe input.
    auto left_state = BuildIntPairHashState(
        JoinType::LEFT, {{10, 100}, {20, 200}}, &ctx,
        /*output_build_first=*/true, /*probe_col_count=*/4);

    PhysicalValuesNode inner_plan_tag(
        std::vector<ColumnSchema>{{"k", LogicalType{TypeId::INT4}}},
        std::vector<std::vector<std::unique_ptr<PhysicalExpr>>>{});

    size_t probe_rows_pulled = 0;
    auto src = std::make_unique<CountingIntPairSource>(
        std::vector<IntPairRow>{{10, 1}, {20, 2}, {30, 3}}, &probe_rows_pulled);

    std::vector<std::unique_ptr<PhysicalExpr>> inner_keys;
    inner_keys.push_back(
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}));
    std::vector<std::unique_ptr<PhysicalExpr>> left_keys;
    left_keys.push_back(
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}));

    std::vector<std::unique_ptr<PhysicalOperator>> ops;
    ops.push_back(std::make_unique<HashJoinProbeOp>(
        empty_state, std::move(inner_keys), nullptr, &ctx));
    ops.push_back(std::make_unique<HashJoinProbeOp>(
        left_state, std::move(left_keys), nullptr, &ctx));

    detail::PipelineTelemetryTable tel;
    std::vector<std::vector<Value>> result_rows;

    if (streaming) {
      Pipeline pipe(std::move(src), std::move(ops), /*sink=*/nullptr,
                    /*source_plan_node=*/nullptr,
                    std::vector<const PhysicalPlanNode*>{&inner_plan_tag,
                                                         nullptr},
                    /*sink_plan_node=*/nullptr, &tel, &ctx);
      pipe.AddEmptyBuildGuard(empty_state, &inner_plan_tag,
                              /*guarded_op_idx=*/0);
      result_rows = PullAllRows(&pipe);
    } else {
      auto sink = std::make_unique<QueryResultSink>();
      QueryResultSink* sink_ptr = sink.get();
      Pipeline pipe(std::move(src), std::move(ops), std::move(sink),
                    /*source_plan_node=*/nullptr,
                    std::vector<const PhysicalPlanNode*>{&inner_plan_tag,
                                                         nullptr},
                    /*sink_plan_node=*/nullptr, &tel, &ctx);
      pipe.AddEmptyBuildGuard(empty_state, &inner_plan_tag,
                              /*guarded_op_idx=*/0);
      Status st = pipe.Execute();
      EXPECT_TRUE(st.ok()) << st.message();
      result_rows = sink_ptr->TakeRows();
    }

    // Upstream probe scan MUST be skipped completely (0 rows read), yet
    // downstream `LEFT JOIN` MUST still drain both unmatched build rows!
    EXPECT_EQ(probe_rows_pulled, 0u);
    const std::vector<std::vector<std::optional<int32_t>>> expected{
        {10, 100, std::nullopt, std::nullopt, std::nullopt, std::nullopt},
        {20, 200, std::nullopt, std::nullopt, std::nullopt, std::nullopt},
    };
    EXPECT_EQ(NormalizeIntRows(result_rows), expected);
  };

  run_guarded(/*streaming=*/false);
  run_guarded(/*streaming=*/true);
  EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);
}

TEST(ExecHardeningTelemetryTest, ParallelLeftJoinAllNullBuildShortCircuitStillDrains) {
  ScopedTestTempDir tmp("par_left_null_rf");
  DbConfig cfg;
  cfg.data_dir = tmp.path();
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto sess = db->CreateSession();
  ASSERT_TRUE(sess->Execute("CREATE TABLE probe_t (k INT, v INT)").ok());
  ASSERT_TRUE(sess->Execute(
                      "INSERT INTO probe_t VALUES (1, 10), (2, 20), (3, 30), "
                      "(4, 40), (5, 50), (6, 60), (7, 70), (8, 80)")
                  .ok());

  auto tbl_res = db->catalog()->GetTable("public", "probe_t");
  ASSERT_TRUE(tbl_res.ok()) << tbl_res.status().message();
  auto tbl = std::move(tbl_res).value();

  RootMemoryPool mgr(0);
  CooperativeScheduler par_exec(CooperativeSchedulerConfig{
      .compute_cores = 4, .olap_max_cores = 4, .lazy_start = false});

  ExecContext ctx;
  ctx.services.memory_pool = &mgr;
  ctx.services.scheduler = &par_exec;
  ctx.config.max_parallel_workers = 4;
  ctx.config.min_parallel_rows = 1;
  ctx.config.enable_runtime_filter = true;
  ctx.state.runtime_filters = std::make_shared<RuntimeFilterRegistry>();

  // Build side has ALL-NULL join keys -> publishes an `AlwaysFalse` Runtime
  // Filter (filter_id = 1) so `SeqScanGlobalState::short_circuited == true`!
  RuntimeFilterBuildSpec rf_spec;
  rf_spec.filter_id = 1;
  rf_spec.build_key_idx = 0;

  auto hj_state = BuildIntPairHashState(
      JoinType::LEFT, {{std::nullopt, 101}, {std::nullopt, 202}}, &ctx,
      /*output_build_first=*/true, /*probe_col_count=*/2, {rf_spec});

  RuntimeFilterProbeSpec probe_rf;
  probe_rf.filter_id = 1;
  probe_rf.probe_col_idx = 0;

  auto rtxn = db->txn_manager()->Begin();
  auto scan = std::make_unique<PhysicalSeqScan>(
      tbl, std::vector<uint32_t>{0, 1}, rtxn.get(),
      std::vector<RuntimeFilterProbeSpec>{probe_rf}, &ctx);

  std::vector<std::unique_ptr<PhysicalExpr>> probe_keys;
  probe_keys.push_back(
      std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}));

  std::vector<std::unique_ptr<PhysicalOperator>> ops;
  ops.push_back(std::make_unique<HashJoinProbeOp>(
      hj_state, std::move(probe_keys), nullptr, &ctx));

  auto sink = std::make_unique<QueryResultSink>();
  QueryResultSink* sink_ptr = sink.get();
  Pipeline pipe(std::move(scan), std::move(ops), std::move(sink), nullptr,
                {nullptr}, nullptr, nullptr, &ctx);
  ASSERT_TRUE(pipe.Execute().ok());

  const std::vector<std::vector<std::optional<int32_t>>> expected{
      {std::nullopt, 101, std::nullopt, std::nullopt},
      {std::nullopt, 202, std::nullopt, std::nullopt},
  };
  EXPECT_EQ(NormalizeIntRows(sink_ptr->TakeRows()), expected);
  ASSERT_TRUE(db->txn_manager()->Commit(rtxn.get()).ok());
  EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);
}

TEST(ExecHardeningTelemetryTest, ParallelChainedLeftJoinsCombineCleanly) {
  RootMemoryPool mgr(0);
  CooperativeScheduler par_exec(CooperativeSchedulerConfig{
      .compute_cores = 4, .olap_max_cores = 4, .lazy_start = false});

  auto run_chained = [&](uint32_t max_workers) {
    auto cte_reg = std::make_shared<CteExecRegistry>();
    ExecContext ctx;
    ctx.services.memory_pool = &mgr;
    ctx.services.scheduler = &par_exec;
    ctx.config.max_parallel_workers = max_workers;
    ctx.config.min_parallel_rows = 1;
    ctx.config.enable_aqe = false;
    ctx.state.cte_registry = cte_reg;

    // Probe source `c`: keys 0, 2, 4, ..., 198 (100 rows, materialized as a
    // parallelizable CTE so `Pipeline::ExecuteParallel` runs with 4 workers).
    const std::vector<LogicalType> pair_types{LogicalType{TypeId::INT4},
                                              LogicalType{TypeId::INT4}};
    auto cte_state = std::make_shared<CteMaterializeState>(pair_types, &ctx);
    std::vector<IntPairRow> c_rows;
    c_rows.reserve(100);
    for (int32_t i = 0; i < 100; ++i) {
      c_rows.emplace_back(i * 2, i * 1000);
    }
    {
      auto c_src = std::make_unique<CountingIntPairSource>(c_rows, nullptr);
      auto c_sink = std::make_unique<CteMaterializeSink>(cte_state, &ctx);
      Pipeline mat_pipe(std::move(c_src), {}, std::move(c_sink));
      EXPECT_TRUE(mat_pipe.Execute().ok());
    }
    (*cte_reg)[1] = cte_state;

    // Build `b`: keys 0..99 (even keys match `c`, odd keys are unmatched in
    // `b LEFT c` and will only be emitted during `op[0]::Drain()`!).
    std::vector<IntPairRow> b_rows;
    b_rows.reserve(100);
    for (int32_t i = 0; i < 100; ++i) {
      b_rows.emplace_back(i, i * 10);
    }
    auto b_state = BuildIntPairHashState(JoinType::LEFT, b_rows, &ctx,
                                         /*output_build_first=*/true,
                                         /*probe_col_count=*/2);

    // Build `a`: keys 0..119 (even 0..98 match `b` during parallel probe; odd
    // 1..99 match `b` ONLY when `b`'s coordinator drain pushes into `a`;
    // 100..119 remain unmatched and emit during `a`'s coordinator drain!).
    std::vector<IntPairRow> a_rows;
    a_rows.reserve(120);
    for (int32_t i = 0; i < 120; ++i) {
      a_rows.emplace_back(i, i * 100);
    }
    auto a_state = BuildIntPairHashState(JoinType::LEFT, a_rows, &ctx,
                                         /*output_build_first=*/true,
                                         /*probe_col_count=*/4);

    std::vector<std::unique_ptr<PhysicalExpr>> b_probe_keys;
    b_probe_keys.push_back(
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}));
    std::vector<std::unique_ptr<PhysicalExpr>> a_probe_keys;
    a_probe_keys.push_back(
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}));

    auto cte_src = std::make_unique<CteScanSource>(1, pair_types, &ctx);
    std::vector<std::unique_ptr<PhysicalOperator>> ops;
    ops.push_back(std::make_unique<HashJoinProbeOp>(
        b_state, std::move(b_probe_keys), nullptr, &ctx));
    ops.push_back(std::make_unique<HashJoinProbeOp>(
        a_state, std::move(a_probe_keys), nullptr, &ctx));

    auto sink = std::make_unique<QueryResultSink>();
    QueryResultSink* sink_ptr = sink.get();
    Pipeline pipe(std::move(cte_src), std::move(ops), std::move(sink), nullptr,
                  {nullptr, nullptr}, nullptr, nullptr, &ctx);
    EXPECT_TRUE(pipe.Execute().ok());
    return NormalizeIntRows(sink_ptr->TakeRows());
  };

  const auto seq_rows = run_chained(/*max_workers=*/1);
  const auto par_rows = run_chained(/*max_workers=*/4);
  ASSERT_EQ(seq_rows.size(), 120u);
  EXPECT_EQ(par_rows, seq_rows);
  EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);
}

// =============================================================================
// Task 4: Lock-Free Stage-Local Telemetry Accumulators (`AddStatsBatch`)
// =============================================================================

TEST(ExecHardeningTelemetryTest, AddStatsBatchAccumulatesUnderSingleLock) {
  const std::vector<ColumnSchema> schema{{"x", LogicalType{TypeId::INT4}}};
  PhysicalValuesNode node_a(schema, {});
  PhysicalValuesNode node_b(schema, {});

  detail::PipelineTelemetryTable table;
  const std::vector<detail::PipelineTelemetryTable::StatDelta> batch{
      {&node_a, 100, 1.25},
      {nullptr, 999, 50.0},
      {&node_b, 42, 0.50},
      {&node_a, 50, 0.75},
  };
  table.AddStatsBatch(batch);

  ASSERT_EQ(table.records.size(), 2u);
  EXPECT_EQ(table.records[0].plan_node, &node_a);
  EXPECT_EQ(table.records[0].actual_rows, 150u);
  EXPECT_DOUBLE_EQ(table.records[0].elapsed_ms, 2.0);
  EXPECT_EQ(table.records[1].plan_node, &node_b);
  EXPECT_EQ(table.records[1].actual_rows, 42u);
  EXPECT_DOUBLE_EQ(table.records[1].elapsed_ms, 0.5);
}

TEST(ExecHardeningTelemetryTest, SequentialAndStreamingLocalTelemetryFlushOnce) {
  const std::vector<ColumnSchema> schema{
      {"k", LogicalType{TypeId::INT4}},
      {"v", LogicalType{TypeId::INT4}},
  };
  PhysicalValuesNode src_node(schema, {});
  PhysicalValuesNode filter_node(schema, {});
  PhysicalValuesNode proj_node(schema, {});
  PhysicalValuesNode sink_node(schema, {});

  // Build 250 rows across 5 chunks of 50 rows (`k = 0..249`), filtering `k >= 100`
  // -> 150 passing rows.
  std::vector<IntPairRow> input_rows;
  input_rows.reserve(250);
  for (int32_t i = 0; i < 250; ++i) {
    input_rows.emplace_back(i, i * 2);
  }

  auto make_filter = []() {
    auto pred = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::GTE, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}),
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(100)));
    return std::make_unique<PhysicalFilter>(
        std::move(pred),
        std::vector<LogicalType>{LogicalType{TypeId::INT4},
                                 LogicalType{TypeId::INT4}});
  };

  auto make_proj = []() {
    std::vector<std::unique_ptr<PhysicalExpr>> exprs;
    exprs.push_back(
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}));
    exprs.push_back(
        std::make_unique<PhysicalColumnRefExpr>(1u, LogicalType{TypeId::INT4}));
    return std::make_unique<PhysicalProjection>(
        std::move(exprs),
        std::vector<LogicalType>{LogicalType{TypeId::INT4},
                                 LogicalType{TypeId::INT4}});
  };

  // 1. Sequential `Pipeline::Execute()` flushes exact source/filter/projection
  //    row counts and non-negative elapsed timings once on scope exit.
  {
    detail::PipelineTelemetryTable tel;
    auto src = std::make_unique<CountingIntPairSource>(input_rows, nullptr, 50);
    std::vector<std::unique_ptr<PhysicalOperator>> ops;
    ops.push_back(make_filter());
    ops.push_back(make_proj());
    auto sink = std::make_unique<QueryResultSink>();
    QueryResultSink* sink_ptr = sink.get();

    Pipeline pipe(std::move(src), std::move(ops), std::move(sink), &src_node,
                  {&filter_node, &proj_node}, &sink_node, &tel);
    ASSERT_TRUE(pipe.Execute().ok());
    EXPECT_EQ(sink_ptr->TakeRows().size(), 150u);

    auto find_rows = [&](const PhysicalPlanNode* n) -> uint64_t {
      auto it = tel.index_by_node.find(n);
      EXPECT_NE(it, tel.index_by_node.end());
      return (it != tel.index_by_node.end())
                 ? tel.records[it->second].actual_rows
                 : 0u;
    };
    EXPECT_EQ(find_rows(&src_node), 250u);
    EXPECT_EQ(find_rows(&filter_node), 150u);
    EXPECT_EQ(find_rows(&proj_node), 150u);
    EXPECT_NE(tel.index_by_node.find(&sink_node), tel.index_by_node.end());
  }

  // 2. Streaming `Pipeline::PullNextChunk()` with mid-stream `CloseStream()`,
  //    explicit double `CloseStream()`, and `~Pipeline()` flushes partial
  //    scanned rows EXACTLY ONCE (never lost, never double-counted).
  {
    detail::PipelineTelemetryTable tel;
    {
      auto src =
          std::make_unique<CountingIntPairSource>(input_rows, nullptr, 50);
      std::vector<std::unique_ptr<PhysicalOperator>> ops;
      ops.push_back(make_filter());
      ops.push_back(make_proj());

      Pipeline pipe(std::move(src), std::move(ops), /*sink=*/nullptr, &src_node,
                    {&filter_node, &proj_node}, /*sink_plan_node=*/nullptr,
                    &tel);

      // Chunks 0 (`0..49`) and 1 (`50..99`) are filtered empty; chunk 2
      // (`100..149`) produces the first non-empty output batch of 50 rows!
      DataChunk out;
      auto res = pipe.PullNextChunk(&out);
      ASSERT_TRUE(res.ok()) << res.status().message();
      EXPECT_EQ(res.value(), SourceResult::HAVE_MORE_OUTPUT);
      EXPECT_EQ(out.size(), 50u);

      // Close early mid-stream and invoke `CloseStream()` a second time before
      // `~Pipeline()` destroys the pipeline.
      pipe.CloseStream();
      pipe.CloseStream();
    }

    auto find_rows = [&](const PhysicalPlanNode* n) -> uint64_t {
      auto it = tel.index_by_node.find(n);
      EXPECT_NE(it, tel.index_by_node.end());
      return (it != tel.index_by_node.end())
                 ? tel.records[it->second].actual_rows
                 : 0u;
    };
    // Exactly 3 source batches (150 rows) were pulled; 50 passed filter & proj.
    EXPECT_EQ(find_rows(&src_node), 150u);
    EXPECT_EQ(find_rows(&filter_node), 50u);
    EXPECT_EQ(find_rows(&proj_node), 50u);
  }
}

}  // namespace
}  // namespace rocksql
