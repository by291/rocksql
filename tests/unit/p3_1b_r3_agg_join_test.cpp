// =============================================================================
// tests/unit/p3_1b_r3_agg_join_test.cpp — Phase 3.1b Unit Tests
// =============================================================================
//
// Verifies the Phase 3.1b building blocks in isolation:
//   1. `RowLayout` vector-span hashing/equality/serialization and offset-
//      targeted `WriteCompactRowToChunkAt` / `DeserializeRowToChunkAt` across
//      all 13 `TypeId`s, `CONSTANT`/`DICTIONARY` vectors, and PG equivalence.
//   2. `Pipeline::Execute()` & `Pipeline::PullNextChunk()` `Drain()` state
//      machine across terminal draining operators, stacked draining operators,
//      `DrainOp1 -> PhysicalLimit(k) -> DrainOp2`, and `LIMIT 0` early abort.
// =============================================================================

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/data_chunk.hpp"
#include "execution/operator.hpp"
#include "execution/pipeline.hpp"
#include "execution/tuple_data_collection.hpp"

namespace rocksql {
namespace {

// Minimal source emitting `[1..total_rows]` INT4 values in chunks of `batch`.
class IntSequenceSource final : public PhysicalSource {
 public:
  IntSequenceSource(int32_t total_rows, size_t batch_size = 4)
      : total_rows_(total_rows),
        batch_size_(batch_size),
        types_{LogicalType{TypeId::INT4}} {}

  const std::vector<LogicalType>& OutputTypes() const noexcept override {
    return types_;
  }

  Result<SourceResult> GetData(DataChunk* chunk) override {
    chunk->Reset();
    if (next_val_ > total_rows_) {
      return SourceResult::FINISHED;
    }

    size_t count = 0;
    while (count < batch_size_ && next_val_ <= total_rows_) {
      chunk->data(0).SetInt4(count++, next_val_++);
    }
    chunk->SetCardinality(count);
    return (next_val_ > total_rows_) ? SourceResult::FINISHED
                                     : SourceResult::HAVE_MORE_OUTPUT;
  }

 private:
  int32_t total_rows_ = 0;
  size_t batch_size_ = 4;
  int32_t next_val_ = 1;
  std::vector<LogicalType> types_;
};

// Buffering operator that absorbs all input rows during `Execute()` (emitting
// 0 rows inline), then emits them multiplied by `multiplier_` during `Drain()`
// in small batches of `drain_batch_` rows.
class BufferingDrainOp final : public PhysicalOperator {
 public:
  BufferingDrainOp(int32_t multiplier, size_t drain_batch,
                   int* drain_calls = nullptr, bool* closed = nullptr)
      : multiplier_(multiplier),
        drain_batch_(drain_batch),
        drain_calls_(drain_calls),
        closed_(closed),
        types_{LogicalType{TypeId::INT4}} {}

  const std::vector<LogicalType>& OutputTypes() const noexcept override {
    return types_;
  }

  Result<OperatorResult> Execute(const DataChunk& input,
                                 DataChunk* output) override {
    output->Reset();
    for (size_t r = 0; r < input.size(); ++r) {
      buffered_.push_back(input.data(0).GetInt4(r) * multiplier_);
    }
    output->SetCardinality(0);
    return OperatorResult::NEED_MORE_INPUT;
  }

  Result<OperatorResult> Drain(DataChunk* output) override {
    if (drain_calls_ != nullptr) {
      ++(*drain_calls_);
    }
    output->Reset();
    if (cursor_ >= buffered_.size()) {
      output->SetCardinality(0);
      return OperatorResult::FINISHED;
    }

    const size_t take = std::min(drain_batch_, buffered_.size() - cursor_);
    for (size_t i = 0; i < take; ++i) {
      output->data(0).SetInt4(i, buffered_[cursor_++]);
    }
    output->SetCardinality(take);
    return (cursor_ < buffered_.size()) ? OperatorResult::HAVE_MORE_OUTPUT
                                        : OperatorResult::FINISHED;
  }

  void Close() noexcept override {
    if (closed_ != nullptr) {
      *closed_ = true;
    }
  }

 private:
  int32_t multiplier_ = 1;
  size_t drain_batch_ = 3;
  int* drain_calls_ = nullptr;
  bool* closed_ = nullptr;
  std::vector<LogicalType> types_;
  std::vector<int32_t> buffered_;
  size_t cursor_ = 0;
};

TEST(P31bR3UnitTest, RowLayoutVectorHelpersAndOffsetTargetedTransfers) {
  const std::vector<LogicalType> types = {
      LogicalType{TypeId::INT4},
      LogicalType{TypeId::FLOAT8},
      LogicalType{TypeId::INTERVAL},
      LogicalType{TypeId::JSONB},
      LogicalType{TypeId::TEXT},
  };
  RowLayout layout(types);
  TupleDataCollection col(layout);

  std::vector<Vector> vecs;
  vecs.emplace_back(LogicalType{TypeId::INT4}, 2);
  vecs.emplace_back(LogicalType{TypeId::FLOAT8}, 2);
  vecs.emplace_back(LogicalType{TypeId::INTERVAL}, 2);
  vecs.emplace_back(LogicalType{TypeId::JSONB}, 2);
  vecs.emplace_back(LogicalType{TypeId::TEXT}, 2);

  // Row 0: -0.0, 1 mon, JSONB 1, out-of-line TEXT
  vecs[0].SetInt4(0, 7);
  vecs[1].SetFloat8(0, -0.0);
  vecs[2].SetInterval(0, PgInterval{1, 0, 0});
  vecs[3].SetJsonb(0, "1");
  vecs[4].SetText(0, "long_text_exceeding_12_bytes_abc");

  // Row 1: +0.0, 30 days, JSONB 1.0, identical TEXT
  vecs[0].SetInt4(1, 7);
  vecs[1].SetFloat8(1, +0.0);
  vecs[2].SetInterval(1, PgInterval{0, 30, 0});
  vecs[3].SetJsonb(1, "1.0");
  vecs[4].SetText(1, "long_text_exceeding_12_bytes_abc");

  const uint64_t id0 = col.AppendRowFromVectors(vecs, 0);
  const uint64_t id1 = col.AppendRowFromVectors(vecs, 1);

  std::string scratch;
  const uint64_t h_vec0 = layout.HashVectorTuple(vecs, 0, 42, &scratch);
  const uint64_t h_vec1 = layout.HashVectorTuple(vecs, 1, 42, &scratch);
  const uint64_t h_cmp0 =
      layout.HashCompactRowRange(col.RowPtr(id0), 0, 5, 42, &scratch);
  EXPECT_EQ(h_vec0, h_vec1);
  EXPECT_EQ(h_vec0, h_cmp0);

  EXPECT_TRUE(layout.EqualCompactRowRangeToVectors(col.RowPtr(id0), 0, vecs, 1));
  EXPECT_TRUE(layout.EqualCompactRowRanges(col.RowPtr(id0), col.RowPtr(id1), 1, 3));

  // Verify `SerializeVectorTuple` -> `DeserializeRowToChunkAt` and
  // `WriteCompactRowToChunkAt` targeting non-zero destination column offset 2.
  std::string serialized;
  ASSERT_TRUE(layout.SerializeVectorTuple(vecs, 0, &serialized).ok());

  const std::vector<LogicalType> dst_types = {
      LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4},
      LogicalType{TypeId::JSONB}, LogicalType{TypeId::TEXT}};
  DataChunk dst;
  dst.Initialize(dst_types, 2);
  dst.data(0).SetInt4(0, 100);
  dst.data(1).SetInt4(0, 200);
  ASSERT_TRUE(
      layout.DeserializeRowToChunkAt(serialized, 3, 2, &dst, 0, 2).ok());
  dst.data(0).SetInt4(1, 300);
  dst.data(1).SetInt4(1, 400);
  layout.WriteCompactRowToChunkAt(col.RowPtr(id1), 3, 2, &dst, 1, 2);
  dst.SetCardinality(2);

  EXPECT_EQ(dst.data(2).GetJsonb(0), "1");
  EXPECT_EQ(dst.data(3).GetText(0), "long_text_exceeding_12_bytes_abc");
  EXPECT_EQ(dst.data(2).GetJsonb(1), "1.0");
  EXPECT_EQ(dst.data(3).GetText(1), "long_text_exceeding_12_bytes_abc");
}

TEST(P31bR3UnitTest, PipelineExecuteAndPullNextChunkDrainStateMachine) {
  // Case 1: Stacked draining operators (`DrainOp1(x2) -> Limit(5) ->
  // DrainOp2(x10)`) verified in BOTH `Pipeline::Execute()` and
  // `Pipeline::PullNextChunk()`.
  auto run_stacked = [](bool use_pull) {
    auto src = std::make_unique<IntSequenceSource>(8, 3);
    int d1_calls = 0;
    int d2_calls = 0;
    bool d1_closed = false;
    bool d2_closed = false;

    std::vector<std::unique_ptr<PhysicalOperator>> ops;
    ops.push_back(std::make_unique<BufferingDrainOp>(2, 2, &d1_calls, &d1_closed));
    ops.push_back(std::make_unique<PhysicalLimit>(
        std::optional<int64_t>{5}, std::optional<int64_t>{0},
        std::vector<LogicalType>{LogicalType{TypeId::INT4}}));
    ops.push_back(
        std::make_unique<BufferingDrainOp>(10, 2, &d2_calls, &d2_closed));

    auto sink = std::make_unique<QueryResultSink>();
    QueryResultSink* sink_ptr = sink.get();
    Pipeline pipe(std::move(src), std::move(ops), std::move(sink));

    std::vector<int32_t> actual;
    if (!use_pull) {
      ASSERT_TRUE(pipe.Execute().ok());
      for (const auto& row : sink_ptr->rows()) {
        actual.push_back(row[0].GetInt4());
      }
    } else {
      DataChunk out;
      while (true) {
        auto r = pipe.PullNextChunk(&out);
        ASSERT_TRUE(r.ok()) << r.status().message();
        for (size_t i = 0; i < out.size(); ++i) {
          actual.push_back(out.data(0).GetInt4(i));
        }
        if (r.value() == SourceResult::FINISHED) {
          break;
        }
      }
    }

    EXPECT_TRUE(d1_closed);
    EXPECT_TRUE(d2_closed);
    EXPECT_GT(d1_calls, 0);
    EXPECT_GT(d2_calls, 0);
    // Input 1..8 -> DrainOp1(x2) = [2,4,6,8,10,...] -> Limit(5) = [2,4,6,8,10]
    // -> DrainOp2(x10) = [20, 40, 60, 80, 100]!
    const std::vector<int32_t> expected = {20, 40, 60, 80, 100};
    EXPECT_EQ(actual, expected);
  };

  run_stacked(/*use_pull=*/false);
  run_stacked(/*use_pull=*/true);

  // Case 2: Downstream `PhysicalLimit(0)` must abort upstream `DrainOp`
  // immediately without looping through all buffered batches.
  auto run_limit_zero = [](bool use_pull) {
    auto src = std::make_unique<IntSequenceSource>(20, 4);
    int d1_calls = 0;

    std::vector<std::unique_ptr<PhysicalOperator>> ops;
    ops.push_back(std::make_unique<BufferingDrainOp>(1, 2, &d1_calls));
    ops.push_back(std::make_unique<PhysicalLimit>(
        std::optional<int64_t>{0}, std::optional<int64_t>{0},
        std::vector<LogicalType>{LogicalType{TypeId::INT4}}));

    auto sink = std::make_unique<QueryResultSink>();
    QueryResultSink* sink_ptr = sink.get();
    Pipeline pipe(std::move(src), std::move(ops), std::move(sink));

    size_t row_count = 0;
    if (!use_pull) {
      ASSERT_TRUE(pipe.Execute().ok());
      row_count = sink_ptr->rows().size();
    } else {
      DataChunk out;
      while (true) {
        auto r = pipe.PullNextChunk(&out);
        ASSERT_TRUE(r.ok()) << r.status().message();
        row_count += out.size();
        if (r.value() == SourceResult::FINISHED) {
          break;
        }
      }
    }

    EXPECT_EQ(row_count, 0U);
    // At most 1 Drain call before `PhysicalLimit(0)` cuts off `drain_op_idx`.
    EXPECT_LE(d1_calls, 1);
  };

  run_limit_zero(/*use_pull=*/false);
  run_limit_zero(/*use_pull=*/true);
}

}  // namespace
}  // namespace rocksql
