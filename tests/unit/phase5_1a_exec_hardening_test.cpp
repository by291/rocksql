// =============================================================================
// tests/unit/phase5_1a_exec_hardening_test.cpp — Phase 5.1a Execution Unit Tests
// =============================================================================
//
// Verifies Phase 5.1a executor hardening deliverables in isolation:
//   - Task 2: `enable_spill_compression` GUC propagation, `MemoryTracker`
//     uncompressed spill byte accounting, and `EXPLAIN ANALYZE` `raw=...`
//     formatting.
//   - Task 3: Streaming `LEFT`/`FULL` `HashJoin` via `HashJoinProbeOp::Drain()`,
//     `EmptyBuildGuard` upstream of `LEFT`, parallel `short_circuited` drain,
//     and parallel chained `LEFT JOIN` composition.
//   - Task 4: Lock-free `PipelineTelemetryTable::AddStatsBatch` and stage-local
//     telemetry accumulation on `Pipeline::Execute()` and `PullNextChunk()`.
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "binder/bound_expr.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/memory_manager.hpp"
#include "execution/operators/sort_topn_operators.hpp"
#include "execution/pipeline.hpp"
#include "planner/explain.hpp"
#include "planner/physical_plan.hpp"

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

TEST(Phase51aTest, SpillCompressionTelemetryFormatting) {
  auto plan = std::make_unique<PhysicalValuesNode>(
      std::vector<ColumnSchema>{{"x", LogicalType{TypeId::INT4}}},
      std::vector<std::vector<std::unique_ptr<BoundExpr>>>{});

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

TEST(Phase51aTest, MemoryTrackerRecordsUncompressedBytes) {
  MemoryManager mgr(0);
  MemoryTracker tracker(&mgr, 64u * 1024u);

  // Explicit uncompressed byte count tracks both compressed and logical totals.
  tracker.RecordSpill(/*bytes=*/4096u, /*runs=*/1u,
                      /*uncompressed_bytes=*/20000u);
  EXPECT_EQ(tracker.spilled_bytes(), 4096u);
  EXPECT_EQ(tracker.spill_count(), 1u);
  EXPECT_EQ(tracker.spilled_uncompressed_bytes(), 20000u);

  // Omitted `uncompressed_bytes` defaults to `bytes` so legacy callers stay
  // self-consistent without reporting spurious savings.
  tracker.RecordSpill(/*bytes=*/1024u, /*runs=*/2u);
  EXPECT_EQ(tracker.spilled_bytes(), 5120u);
  EXPECT_EQ(tracker.spill_count(), 3u);
  EXPECT_EQ(tracker.spilled_uncompressed_bytes(), 21024u);
}

TEST(Phase51aTest, SortSpillRespectsEnableSpillCompressionGuc) {
  ScopedTestTempDir tmp("sort_compress_guc");

  auto run_sort = [&](bool enable_compression, uint64_t* out_disk_bytes,
                      uint64_t* out_raw_bytes) {
    MemoryManager mgr(0);
    ExecContext ctx;
    ctx.memory_manager = &mgr;
    ctx.work_mem_bytes = 32u * 1024u;
    ctx.spill_dir = tmp.path();
    ctx.enable_spill_compression = enable_compression;

    auto state = std::make_shared<SortState>(&ctx);
    std::vector<BoundOrderByItem> order_by;
    BoundOrderByItem item;
    item.expr =
        std::make_unique<BoundColumnRefExpr>(0, LogicalType{TypeId::INT4}, "k");
    order_by.push_back(std::move(item));

    const std::vector<LogicalType> schema{LogicalType{TypeId::INT4},
                                          LogicalType{TypeId::TEXT}};
    auto sink = std::make_unique<SortSink>(state, std::move(order_by), schema,
                                           &ctx);
    auto src = std::make_unique<RepetitiveSortSource>(1200);

    Pipeline sort_pipe(std::move(src), {}, std::move(sink));
    ASSERT_TRUE(sort_pipe.Execute().ok());

    *out_disk_bytes = state->tracker.spilled_bytes();
    *out_raw_bytes = state->tracker.spilled_uncompressed_bytes();

    // Drain sorted output and verify ascending order + zero memory leak.
    auto sort_src = std::make_unique<SortSource>(state, schema);
    auto out_sink = std::make_unique<QueryResultSink>();
    QueryResultSink* out_ptr = out_sink.get();
    Pipeline drain_pipe(std::move(sort_src), {}, std::move(out_sink));
    ASSERT_TRUE(drain_pipe.Execute().ok());
    ASSERT_EQ(out_ptr->rows().size(), 1200u);
    EXPECT_EQ(out_ptr->rows().front()[0].GetInt4(), 1);
    EXPECT_EQ(out_ptr->rows().back()[0].GetInt4(), 1200);
    EXPECT_EQ(mgr.CurrentBytes(), 0u);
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

}  // namespace
}  // namespace rocksql
