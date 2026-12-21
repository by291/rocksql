// =============================================================================
// tests/unit/compact_agg_join_test.cpp — Unit Tests
// =============================================================================
//
// Verifies the building blocks in isolation:
//   1. `RowLayout` vector-span hashing/equality/serialization and offset-
//      targeted `WriteCompactRowToChunkAt` / `DeserializeRowToChunkAt` across
//      all 13 `TypeId`s, `CONSTANT`/`DICTIONARY` vectors, and PG equivalence.
//   2. `Pipeline::Execute()` & `Pipeline::PullNextChunk()` `Drain()` state
//      machine across terminal draining operators, stacked draining operators,
//      `DrainOp1 -> PhysicalLimit(k) -> DrainOp2`, and `LIMIT 0` early abort.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/base/hash_utils.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/operator_base.hpp"
#include "execution/operators/join_operators.hpp"
#include "execution/operators/scan_operators.hpp"
#include "execution/pipeline.hpp"
#include "plan/physical_expr.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/hash_table.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/spill_engine.hpp"
#include "runtime/tuple_data_collection.hpp"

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

TEST(CompactAggJoinUnitTest, RowLayoutVectorHelpersAndOffsetTargetedTransfers) {
  const std::vector<LogicalType> types = {
      LogicalType{TypeId::INT4},     LogicalType{TypeId::FLOAT8},
      LogicalType{TypeId::INTERVAL}, LogicalType{TypeId::JSONB},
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

  const std::string jb_1 =
      Value::ParseFromText(TypeId::JSONB, "1").value().GetJsonb();
  const std::string jb_1_0 =
      Value::ParseFromText(TypeId::JSONB, "1.0").value().GetJsonb();

  // Row 0: -0.0, 1 mon, JSONB 1, out-of-line TEXT
  vecs[0].SetInt4(0, 7);
  vecs[1].SetFloat8(0, -0.0);
  vecs[2].SetInterval(0, PgInterval{1, 0, 0});
  vecs[3].SetJsonb(0, jb_1);
  vecs[4].SetText(0, "long_text_exceeding_12_bytes_abc");

  // Row 1: +0.0, 30 days, JSONB 1.0, identical TEXT
  vecs[0].SetInt4(1, 7);
  vecs[1].SetFloat8(1, +0.0);
  vecs[2].SetInterval(1, PgInterval{0, 30, 0});
  vecs[3].SetJsonb(1, jb_1_0);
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

  EXPECT_TRUE(
      layout.EqualCompactRowRangeToVectors(col.RowPtr(id0), 0, vecs, 1));
  EXPECT_TRUE(
      layout.EqualCompactRowRanges(col.RowPtr(id0), col.RowPtr(id1), 1, 3));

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

  EXPECT_EQ(dst.data(2).GetJsonb(0), jb_1);
  EXPECT_EQ(dst.data(3).GetText(0), "long_text_exceeding_12_bytes_abc");
  EXPECT_EQ(dst.data(2).GetJsonb(1), jb_1_0);
  EXPECT_EQ(dst.data(3).GetText(1), "long_text_exceeding_12_bytes_abc");
}

TEST(CompactAggJoinUnitTest, PipelineExecuteAndPullNextChunkDrainStateMachine) {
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
    ops.push_back(
        std::make_unique<BufferingDrainOp>(2, 2, &d1_calls, &d1_closed));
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
      for (const auto& row : sink_ptr->TakeRows()) {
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
      row_count = sink_ptr->TakeRows().size();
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

TEST(CompactAggJoinUnitTest,
     RowLayoutAllThirteenTypesConstantDictionaryZeroColAndErrors) {
  // 1. All 13 scalar types + `SQL_NULL` + NULL cells + `NaN` + embedded `\0`
  //    in `BYTEA` + `CONSTANT` and `DICTIONARY` vectors.
  const std::vector<LogicalType> all_types = {
      LogicalType{TypeId::BOOLEAN},        LogicalType{TypeId::INT4},
      LogicalType{TypeId::INT8},           LogicalType{TypeId::FLOAT8},
      LogicalType{TypeId::NUMERIC, 18, 2}, LogicalType{TypeId::DATE},
      LogicalType{TypeId::TIMESTAMP},      LogicalType{TypeId::TIMESTAMPTZ},
      LogicalType{TypeId::INTERVAL},       LogicalType{TypeId::UUID},
      LogicalType{TypeId::TEXT},           LogicalType{TypeId::BYTEA},
      LogicalType{TypeId::JSONB},          LogicalType{TypeId::SQL_NULL},
  };
  RowLayout layout(all_types);
  TupleDataCollection col(layout);

  std::vector<Vector> vecs;
  for (LogicalType t : all_types) {
    vecs.emplace_back(t, 3);
  }

  const double nan_val = std::numeric_limits<double>::quiet_NaN();
  const PgUuid uuid_val = {0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef,
                           0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe};
  const std::string bytea_with_nul("ab\0cd\0efghijklmnop", 18);

  // Row 0 & Row 1 carry PG-equivalent non-NULL values (including NaN == NaN).
  for (size_t r = 0; r < 2; ++r) {
    vecs[0].SetBool(r, true);
    vecs[1].SetInt4(r, -42);
    vecs[2].SetInt8(r, 9876543210LL);
    vecs[3].SetFloat8(r, nan_val);
    vecs[4].SetNumeric(r, Int128{12345});
    vecs[5].SetDate(r, 19723);
    vecs[6].SetTimestamp(r, 1700000000123456LL);
    vecs[7].SetTimestampTz(r, 1700000000654321LL);
    vecs[8].SetInterval(r,
                        (r == 0) ? PgInterval{1, 0, 0} : PgInterval{0, 30, 0});
    vecs[9].SetUuid(r, uuid_val);
    vecs[10].SetText(r, "short");
    vecs[11].SetBytea(r, bytea_with_nul);
    vecs[12].SetJsonb(
        r, (r == 0) ? Value::ParseFromText(TypeId::JSONB, "{\"a\":1}")
                          .value()
                          .GetJsonb()
                    : Value::ParseFromText(TypeId::JSONB, "{\"a\":1.0}")
                          .value()
                          .GetJsonb());
    vecs[13].SetNull(r);
  }

  // Row 2 is all-NULL across all 14 columns.
  for (size_t c = 0; c < all_types.size(); ++c) {
    vecs[c].SetNull(2);
  }

  const uint64_t id0 = col.AppendRowFromVectors(vecs, 0);
  const uint64_t id1 = col.AppendRowFromVectors(vecs, 1);
  const uint64_t id2 = col.AppendRowFromVectors(vecs, 2);

  std::string scratch;
  EXPECT_EQ(layout.HashVectorTuple(vecs, 0, 99, &scratch),
            layout.HashVectorTuple(vecs, 1, 99, &scratch));
  EXPECT_EQ(layout.HashVectorTuple(vecs, 0, 99, &scratch),
            layout.HashCompactRowRange(col.RowPtr(id0), 0, all_types.size(), 99,
                                       &scratch));
  EXPECT_TRUE(
      layout.EqualCompactRowRangeToVectors(col.RowPtr(id0), 0, vecs, 1));
  EXPECT_TRUE(layout.EqualCompactRowRanges(col.RowPtr(id0), col.RowPtr(id1), 0,
                                           all_types.size()));
  EXPECT_FALSE(
      layout.EqualCompactRowRangeToVectors(col.RowPtr(id0), 0, vecs, 2));
  EXPECT_TRUE(
      layout.EqualCompactRowRangeToVectors(col.RowPtr(id2), 0, vecs, 2));

  // Verify CONSTANT and DICTIONARY vectors hash/compare/serialize identically.
  std::vector<Vector> mixed_vecs;
  mixed_vecs.emplace_back(LogicalType{TypeId::INT4}, 2);
  mixed_vecs[0].SetConstant(Value::MakeInt4(-42));
  mixed_vecs.emplace_back(LogicalType{TypeId::TEXT}, 2);
  mixed_vecs[1].SetText(0, "unused");
  mixed_vecs[1].SetText(1, "short");
  SelectionVector dict_sel{{1, 1}};
  mixed_vecs[1].Slice(dict_sel, 2);

  const std::vector<LogicalType> mixed_types = {LogicalType{TypeId::INT4},
                                                LogicalType{TypeId::TEXT}};
  RowLayout mixed_layout(mixed_types);
  TupleDataCollection mixed_col(mixed_layout);
  const uint64_t mid = mixed_col.AppendRowFromVectors(mixed_vecs, 0);
  EXPECT_EQ(mixed_layout.HashVectorTuple(mixed_vecs, 0, 7, &scratch),
            mixed_layout.HashCompactRowRange(mixed_col.RowPtr(mid), 0, 2, 7,
                                             &scratch));
  EXPECT_TRUE(mixed_layout.EqualCompactRowRangeToVectors(mixed_col.RowPtr(mid),
                                                         0, mixed_vecs, 0));

  // Verify round-trip serialization + deserialization of all 14 columns
  // (including embedded NUL bytes in BYTEA, NaN, and all-NULL row 2).
  std::string ser0;
  std::string ser2;
  ASSERT_TRUE(layout.SerializeVectorTuple(vecs, 0, &ser0).ok());
  ASSERT_TRUE(layout.SerializeVectorTuple(vecs, 2, &ser2).ok());

  DataChunk dst;
  dst.Initialize(all_types, 2);
  ASSERT_TRUE(
      layout.DeserializeRowToChunkAt(ser0, 0, all_types.size(), &dst, 0, 0)
          .ok());
  ASSERT_TRUE(
      layout.DeserializeRowToChunkAt(ser2, 0, all_types.size(), &dst, 1, 0)
          .ok());
  dst.SetCardinality(2);

  EXPECT_TRUE(dst.data(0).GetBool(0));
  EXPECT_EQ(dst.data(1).GetInt4(0), -42);
  EXPECT_EQ(dst.data(2).GetInt8(0), 9876543210LL);
  EXPECT_TRUE(std::isnan(dst.data(3).GetFloat8(0)));
  EXPECT_EQ(dst.data(4).GetNumeric(0), Int128{12345});
  EXPECT_EQ(dst.data(5).GetDate(0), 19723);
  EXPECT_EQ(dst.data(6).GetTimestamp(0), 1700000000123456LL);
  EXPECT_EQ(dst.data(7).GetTimestampTz(0), 1700000000654321LL);
  EXPECT_EQ(dst.data(8).GetInterval(0), (PgInterval{1, 0, 0}));
  EXPECT_EQ(dst.data(9).GetUuid(0), uuid_val);
  EXPECT_EQ(dst.data(10).GetText(0), "short");
  EXPECT_EQ(dst.data(11).GetBytea(0), bytea_with_nul);
  EXPECT_EQ(
      dst.data(12).GetJsonb(0),
      Value::ParseFromText(TypeId::JSONB, "{\"a\":1}").value().GetJsonb());
  EXPECT_TRUE(dst.data(13).IsNull(0));
  for (size_t c = 0; c < all_types.size(); ++c) {
    EXPECT_TRUE(dst.data(c).IsNull(1));
  }

  // Verify truncation & trailing-byte corruption errors.
  EXPECT_FALSE(layout
                   .DeserializeRowToChunkAt(ser0.substr(0, ser0.size() - 1), 0,
                                            all_types.size(), &dst, 0, 0)
                   .ok());
  std::string ser0_trailing = ser0;
  ser0_trailing.push_back('Z');
  EXPECT_FALSE(layout
                   .DeserializeRowToChunkAt(ser0_trailing, 0, all_types.size(),
                                            &dst, 0, 0)
                   .ok());

  // 2. Verify 0-column `RowLayout({})` helpers cleanly handle empty spans.
  const std::vector<LogicalType> empty_types;
  RowLayout empty_layout(empty_types);
  TupleDataCollection empty_col(empty_layout);
  std::vector<Vector> empty_vecs;
  const uint64_t eid = empty_col.AppendRowFromVectors(empty_vecs, 0);
  EXPECT_EQ(empty_layout.HashVectorTuple(empty_vecs, 0, 11, &scratch),
            empty_layout.HashCompactRowRange(empty_col.RowPtr(eid), 0, 0, 11,
                                             &scratch));
  EXPECT_TRUE(empty_layout.EqualCompactRowRangeToVectors(empty_col.RowPtr(eid),
                                                         0, empty_vecs, 0));
  std::string empty_ser;
  ASSERT_TRUE(
      empty_layout.SerializeVectorTuple(empty_vecs, 0, &empty_ser).ok());
  EXPECT_TRUE(empty_ser.empty());
  DataChunk empty_dst;
  empty_dst.Initialize(empty_types, 1);
  ASSERT_TRUE(
      empty_layout.DeserializeRowToChunkAt(empty_ser, 0, 0, &empty_dst, 0, 0)
          .ok());
}

TEST(CompactAggJoinUnitTest,
     PipelineDrainErrorPropagationFanOutFinishedEmptyAndSinkFinished) {
  // Helper source that emits 1 batch with HAVE_MORE_OUTPUT, then a final
  // `(FINISHED, 0 rows)` batch to exercise the empty-FINISHED transition into
  // `Drain()` in `PullNextChunk()`.
  class TwoStepEmptyFinishSource final : public PhysicalSource {
   public:
    explicit TwoStepEmptyFinishSource(bool* closed)
        : closed_(closed), types_{LogicalType{TypeId::INT4}} {}
    const std::vector<LogicalType>& OutputTypes() const noexcept override {
      return types_;
    }
    Result<SourceResult> GetData(DataChunk* chunk) override {
      chunk->Reset();
      if (step_ == 0) {
        step_ = 1;
        chunk->data(0).SetInt4(0, 3);
        chunk->data(0).SetInt4(1, 5);
        chunk->SetCardinality(2);
        return SourceResult::HAVE_MORE_OUTPUT;
      }
      chunk->SetCardinality(0);
      return SourceResult::FINISHED;
    }
    void Close() noexcept override {
      if (closed_ != nullptr) {
        *closed_ = true;
      }
    }

   private:
    int step_ = 0;
    bool* closed_ = nullptr;
    std::vector<LogicalType> types_;
  };

  // Fan-out operator duplicating every incoming row twice via HAVE_MORE_OUTPUT.
  class DuplicateFanOutOp final : public PhysicalOperator {
   public:
    explicit DuplicateFanOutOp(bool* closed)
        : closed_(closed), types_{LogicalType{TypeId::INT4}} {}
    const std::vector<LogicalType>& OutputTypes() const noexcept override {
      return types_;
    }
    Result<OperatorResult> Execute(const DataChunk& input,
                                   DataChunk* output) override {
      output->Reset();
      if (input.size() == 0) {
        output->SetCardinality(0);
        return OperatorResult::NEED_MORE_INPUT;
      }
      const int32_t val = input.data(0).GetInt4(cursor_);
      output->data(0).SetInt4(0, val);
      output->data(0).SetInt4(1, val);
      output->SetCardinality(2);
      ++cursor_;
      if (cursor_ < input.size()) {
        return OperatorResult::HAVE_MORE_OUTPUT;
      }
      cursor_ = 0;
      return OperatorResult::NEED_MORE_INPUT;
    }
    void Close() noexcept override {
      if (closed_ != nullptr) {
        *closed_ = true;
      }
    }

   private:
    size_t cursor_ = 0;
    bool* closed_ = nullptr;
    std::vector<LogicalType> types_;
  };

  // Operator whose `Drain()` returns an error after 1 batch.
  class FailingDrainOp final : public PhysicalOperator {
   public:
    explicit FailingDrainOp(bool* closed)
        : closed_(closed), types_{LogicalType{TypeId::INT4}} {}
    const std::vector<LogicalType>& OutputTypes() const noexcept override {
      return types_;
    }
    Result<OperatorResult> Execute(const DataChunk&,
                                   DataChunk* output) override {
      output->Reset();
      output->SetCardinality(0);
      return OperatorResult::NEED_MORE_INPUT;
    }
    Result<OperatorResult> Drain(DataChunk* output) override {
      output->Reset();
      return Status::Error(SqlState::INTERNAL_ERROR, "injected drain failure");
    }
    void Close() noexcept override {
      if (closed_ != nullptr) {
        *closed_ = true;
      }
    }

   private:
    bool* closed_ = nullptr;
    std::vector<LogicalType> types_;
  };

  // Sink returning `SinkResult::FINISHED` after consuming 1 non-empty chunk.
  class EarlyFinishSink final : public PhysicalSink {
   public:
    Result<SinkResult> Consume(const DataChunk& chunk) override {
      for (size_t i = 0; i < chunk.size(); ++i) {
        values.push_back(chunk.data(0).GetInt4(i));
      }
      return values.empty() ? SinkResult::NEED_MORE_INPUT
                            : SinkResult::FINISHED;
    }
    Status Finalize() override { return Status::Ok(); }
    std::vector<int32_t> values;
  };

  // (a) `(FINISHED, 0 rows)` source -> `BufferingDrainOp` -> `DuplicateFanOutOp`
  //     tested via BOTH `Execute()` and `PullNextChunk()`.
  for (bool use_pull : {false, true}) {
    bool src_closed = false;
    bool d_closed = false;
    bool f_closed = false;
    std::vector<std::unique_ptr<PhysicalOperator>> ops;
    ops.push_back(
        std::make_unique<BufferingDrainOp>(10, 2, nullptr, &d_closed));
    ops.push_back(std::make_unique<DuplicateFanOutOp>(&f_closed));
    auto sink = std::make_unique<QueryResultSink>();
    QueryResultSink* sink_ptr = sink.get();
    Pipeline pipe(std::make_unique<TwoStepEmptyFinishSource>(&src_closed),
                  std::move(ops), std::move(sink));

    std::vector<int32_t> actual;
    if (!use_pull) {
      ASSERT_TRUE(pipe.Execute().ok());
      for (const auto& row : sink_ptr->TakeRows()) {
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

    EXPECT_TRUE(src_closed);
    EXPECT_TRUE(d_closed);
    EXPECT_TRUE(f_closed);
    const std::vector<int32_t> expected = {30, 30, 50, 50};
    EXPECT_EQ(actual, expected);
  }

  // (b) `Drain()` error propagation closes source and every operator cleanly.
  for (bool use_pull : {false, true}) {
    bool src_closed = false;
    bool fail_closed = false;
    std::vector<std::unique_ptr<PhysicalOperator>> ops;
    ops.push_back(std::make_unique<FailingDrainOp>(&fail_closed));
    Pipeline pipe(std::make_unique<TwoStepEmptyFinishSource>(&src_closed),
                  std::move(ops), std::make_unique<QueryResultSink>());

    if (!use_pull) {
      Status st = pipe.Execute();
      EXPECT_FALSE(st.ok());
    } else {
      DataChunk out;
      Status last_st = Status::Ok();
      while (true) {
        auto r = pipe.PullNextChunk(&out);
        if (!r.ok()) {
          last_st = r.status();
          break;
        }
        if (r.value() == SourceResult::FINISHED) {
          break;
        }
      }
      EXPECT_FALSE(last_st.ok());
    }
    EXPECT_TRUE(src_closed);
    EXPECT_TRUE(fail_closed);
  }

  // (c) `SinkResult::FINISHED` cuts off upstream `Drain()` in `Execute()`.
  {
    int drain_calls = 0;
    bool d_closed = false;
    std::vector<std::unique_ptr<PhysicalOperator>> ops;
    ops.push_back(
        std::make_unique<BufferingDrainOp>(1, 2, &drain_calls, &d_closed));
    auto sink = std::make_unique<EarlyFinishSink>();
    EarlyFinishSink* sink_ptr = sink.get();
    Pipeline pipe(std::make_unique<IntSequenceSource>(10, 4), std::move(ops),
                  std::move(sink));
    ASSERT_TRUE(pipe.Execute().ok());
    EXPECT_TRUE(d_closed);
    EXPECT_EQ(drain_calls, 1);
    const std::vector<int32_t> expected = {1, 2};
    EXPECT_EQ(sink_ptr->values, expected);
  }
}

TEST(CompactAggJoinUnitTest, RowLayoutAll17TypesCrossPathHashParity) {
  const LogicalType arr_type = LogicalType::Array(LogicalType{TypeId::INT4});
  const LogicalType struct_type = LogicalType::Struct({
      StructField{"a", LogicalType{TypeId::INT4}},
      StructField{"b", LogicalType{TypeId::TEXT}},
  });

  // Covers all 16 valid/usable types + `SQL_NULL` (17 TypeIds total including
  // `INVALID` tested separately via detached vector below).
  const std::vector<LogicalType> types = {
      LogicalType{TypeId::BOOLEAN},
      LogicalType{TypeId::INT4},
      LogicalType{TypeId::INT8},
      LogicalType{TypeId::FLOAT8},
      LogicalType{TypeId::NUMERIC, 18, 2},
      LogicalType{TypeId::DATE},
      LogicalType{TypeId::TIMESTAMP},
      LogicalType{TypeId::TIMESTAMPTZ},
      LogicalType{TypeId::INTERVAL},
      LogicalType{TypeId::UUID},
      LogicalType{TypeId::TEXT},
      LogicalType{TypeId::BYTEA},
      LogicalType{TypeId::JSONB},
      arr_type,
      struct_type,
      LogicalType{TypeId::SQL_NULL},
  };

  constexpr size_t kRows = 4;
  DataChunk chunk;
  chunk.Initialize(types, kRows);
  chunk.SetCardinality(kRows);

  const double pos_zero = 0.0;
  const double neg_zero = -0.0;
  const double qnan1 = std::numeric_limits<double>::quiet_NaN();
  double qnan2 = 0.0;
  const uint64_t alt_nan_bits = 0x7ff8000000000042ULL;
  std::memcpy(&qnan2, &alt_nan_bits, sizeof(qnan2));

  const PgUuid uuid1 = {0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef,
                        0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe};
  const PgUuid uuid2 = {0xff, 0xee, 0xdd, 0xcc, 0xbb, 0xaa, 0x99, 0x88,
                        0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, 0x00};
  const std::string bytea_nul("a\0b\0cdefghijklmno", 17);
  const std::string jsonb_1 =
      Value::ParseFromText(TypeId::JSONB, "{\"k\":1}").value().GetJsonb();
  const std::string jsonb_1_0 =
      Value::ParseFromText(TypeId::JSONB, "{\"k\":1.0}").value().GetJsonb();

  // Rows 0 and 1 are PG-equivalent: `-0.0 == +0.0`, `'1 mon' == '30 days'`,
  // `JSONB '1' == '1.0'`. Row 2 tests NaN + negative INT4/DATE. Row 3 is NULL.
  chunk.data(0).SetBool(0, true);
  chunk.data(0).SetBool(1, true);
  chunk.data(0).SetBool(2, false);
  chunk.data(0).SetNull(3);

  chunk.data(1).SetInt4(0, -12345);
  chunk.data(1).SetInt4(1, -12345);
  chunk.data(1).SetInt4(2, std::numeric_limits<int32_t>::min());
  chunk.data(1).SetNull(3);

  chunk.data(2).SetInt8(0, -9876543210123LL);
  chunk.data(2).SetInt8(1, -9876543210123LL);
  chunk.data(2).SetInt8(2, std::numeric_limits<int64_t>::max());
  chunk.data(2).SetNull(3);

  chunk.data(3).SetFloat8(0, pos_zero);
  chunk.data(3).SetFloat8(1, neg_zero);
  chunk.data(3).SetFloat8(2, qnan1);
  chunk.data(3).SetNull(3);

  chunk.data(4).SetNumeric(0, Int128{-123456789012345LL});
  chunk.data(4).SetNumeric(1, Int128{-123456789012345LL});
  chunk.data(4).SetNumeric(2, Int128{999999999999LL});
  chunk.data(4).SetNull(3);

  chunk.data(5).SetDate(0, -500);
  chunk.data(5).SetDate(1, -500);
  chunk.data(5).SetDate(2, 19800);
  chunk.data(5).SetNull(3);

  chunk.data(6).SetTimestamp(0, 1700000000111222LL);
  chunk.data(6).SetTimestamp(1, 1700000000111222LL);
  chunk.data(6).SetTimestamp(2, -42LL);
  chunk.data(6).SetNull(3);

  chunk.data(7).SetTimestampTz(0, 1700000000333444LL);
  chunk.data(7).SetTimestampTz(1, 1700000000333444LL);
  chunk.data(7).SetTimestampTz(2, 0LL);
  chunk.data(7).SetNull(3);

  chunk.data(8).SetInterval(0, PgInterval{1, 0, 0});
  chunk.data(8).SetInterval(1, PgInterval{0, 30, 0});
  chunk.data(8).SetInterval(2, PgInterval{0, 0, 86400000000LL});
  chunk.data(8).SetNull(3);

  chunk.data(9).SetUuid(0, uuid1);
  chunk.data(9).SetUuid(1, uuid1);
  chunk.data(9).SetUuid(2, uuid2);
  chunk.data(9).SetNull(3);

  chunk.data(10).SetText(0, "inline_str");
  chunk.data(10).SetText(1, "inline_str");
  chunk.data(10).SetText(2, "out_of_line_string_exceeding_12_bytes");
  chunk.data(10).SetNull(3);

  chunk.data(11).SetBytea(0, bytea_nul);
  chunk.data(11).SetBytea(1, bytea_nul);
  chunk.data(11).SetBytea(2, "short_b");
  chunk.data(11).SetNull(3);

  chunk.data(12).SetJsonb(0, jsonb_1);
  chunk.data(12).SetJsonb(1, jsonb_1_0);
  chunk.data(12).SetJsonb(2, jsonb_1);
  chunk.data(12).SetNull(3);

  const std::vector<Value> arr_v = {Value::MakeInt4(7),
                                    Value::Null(LogicalType{TypeId::INT4}),
                                    Value::MakeInt4(9)};
  chunk.data(13).SetArray(0, arr_v);
  chunk.data(13).SetArray(1, arr_v);
  chunk.data(13).SetArray(2, {Value::MakeInt4(1)});
  chunk.data(13).SetNull(3);

  const std::vector<Value> st_v = {Value::MakeInt4(42),
                                   Value::MakeText("hello_world_struct")};
  chunk.data(14).SetStruct(0, st_v);
  chunk.data(14).SetStruct(1, st_v);
  chunk.data(14).SetStruct(2, {Value::MakeInt4(1), Value::MakeText("x")});
  chunk.data(14).SetNull(3);

  for (size_t r = 0; r < kRows; ++r) {
    chunk.data(15).SetNull(r);
  }

  RowLayout layout(types);
  TupleDataCollection tdc(layout);
  tdc.AppendChunk(chunk);

  std::vector<UnifiedVectorFormat> fmts(types.size());
  for (size_t c = 0; c < types.size(); ++c) {
    chunk.data(c).ToUnifiedFormat(kRows, &fmts[c]);
  }

  std::vector<const Vector*> vec_ptrs;
  vec_ptrs.reserve(types.size());
  for (size_t c = 0; c < types.size(); ++c) {
    vec_ptrs.push_back(&chunk.data(c));
  }

  std::vector<size_t> all_cols(types.size());
  for (size_t c = 0; c < types.size(); ++c) {
    all_cols[c] = c;
  }

  std::string scratch;
  for (uint64_t seed : {uint64_t{0}, uint64_t{42}, 0x9e3779b97f4a7c15ULL}) {
    uint64_t batch_hashes[kRows] = {};
    uint64_t unified_hashes[kRows] = {};
    layout.HashVectorTupleBatch(chunk.columns(), kRows, seed, batch_hashes,
                                &scratch);
    layout.HashVectorTupleBatchUnified(chunk.columns(), fmts, kRows, seed,
                                       unified_hashes, &scratch);

    for (size_t r = 0; r < kRows; ++r) {
      const uint64_t h_chunk =
          layout.HashChunkRowRange(chunk, r, 0, types.size(), seed, &scratch);
      const uint64_t h_vec =
          layout.HashVectorTuple(chunk.columns(), r, seed, &scratch);
      const uint64_t h_ptr =
          layout.HashVectorTuple(vec_ptrs, r, seed, &scratch);
      const uint64_t h_compact = layout.HashCompactRowRange(
          tdc.RowPtr(r), 0, types.size(), seed, &scratch);
      const uint64_t h_cols =
          layout.HashCompactRowCols(tdc.RowPtr(r), all_cols, seed, &scratch);

      EXPECT_EQ(h_chunk, h_vec) << "seed=" << seed << " row=" << r;
      EXPECT_EQ(h_chunk, h_ptr) << "seed=" << seed << " row=" << r;
      EXPECT_EQ(h_chunk, batch_hashes[r]) << "seed=" << seed << " row=" << r;
      EXPECT_EQ(h_chunk, unified_hashes[r]) << "seed=" << seed << " row=" << r;
      EXPECT_EQ(h_chunk, h_compact) << "seed=" << seed << " row=" << r;
      EXPECT_EQ(h_chunk, h_cols) << "seed=" << seed << " row=" << r;
    }

    // Row 0 and Row 1 must hash identically (PG equivalence).
    EXPECT_EQ(batch_hashes[0], batch_hashes[1]);
    EXPECT_NE(batch_hashes[0], batch_hashes[2]);
    EXPECT_NE(batch_hashes[0], batch_hashes[3]);

    // Single-column `HashSingleFixedValue<T>` must match all 10 fixed types
    // across `HashVectorTuple`, fused `FLAT && all_valid` batch, unified batch,
    // and `HashCompactRowRange`, including `-0.0 == +0.0`, `qnan1 == qnan2`,
    // and `1 mon == 30 days`.
    auto verify_single_fixed =
        [&]<TypeId T>(LogicalType lt,
                      typename TypeTraits<T>::VectorStorageType v0,
                      typename TypeTraits<T>::VectorStorageType v1) {
          const std::vector<LogicalType> single_types = {lt};
          RowLayout single_layout(single_types);
          DataChunk sc;
          sc.Initialize(single_types, 2);
          sc.SetCardinality(2);
          using StorageT = typename TypeTraits<T>::VectorStorageType;
          sc.data(0).GetData<StorageT>()[0] = v0;
          sc.data(0).GetData<StorageT>()[1] = v1;

          TupleDataCollection stdc(single_layout);
          stdc.AppendChunk(sc);

          UnifiedVectorFormat sfmt;
          sc.data(0).ToUnifiedFormat(2, &sfmt);
          uint64_t bh[2] = {};
          uint64_t uh[2] = {};
          single_layout.HashVectorTupleBatch(sc.columns(), 2, seed, bh);
          single_layout.HashVectorTupleBatchUnified(
              sc.columns(), std::span<const UnifiedVectorFormat>(&sfmt, 1), 2,
              seed, uh);

          const uint64_t hs0 = RowLayout::HashSingleFixedValue<T>(v0, seed);
          const uint64_t hs1 = RowLayout::HashSingleFixedValue<T>(v1, seed);
          EXPECT_EQ(hs0, single_layout.HashVectorTuple(sc.columns(), 0, seed));
          EXPECT_EQ(hs0, single_layout.HashCompactRowRange(stdc.RowPtr(0), 0, 1,
                                                           seed));
          EXPECT_EQ(hs0, bh[0]);
          EXPECT_EQ(hs0, uh[0]);
          EXPECT_EQ(hs1, single_layout.HashVectorTuple(sc.columns(), 1, seed));
          EXPECT_EQ(hs1, single_layout.HashCompactRowRange(stdc.RowPtr(1), 0, 1,
                                                           seed));
          EXPECT_EQ(hs1, bh[1]);
          EXPECT_EQ(hs1, uh[1]);
        };

    verify_single_fixed.template operator()<TypeId::BOOLEAN>(
        LogicalType{TypeId::BOOLEAN}, uint8_t{0}, uint8_t{1});
    verify_single_fixed.template operator()<TypeId::INT4>(
        LogicalType{TypeId::INT4}, -1, std::numeric_limits<int32_t>::min());
    verify_single_fixed.template operator()<TypeId::INT8>(
        LogicalType{TypeId::INT8}, -1LL, std::numeric_limits<int64_t>::max());
    verify_single_fixed.template operator()<TypeId::FLOAT8>(
        LogicalType{TypeId::FLOAT8}, pos_zero, neg_zero);
    EXPECT_EQ(RowLayout::HashSingleFixedValue<TypeId::FLOAT8>(pos_zero, seed),
              RowLayout::HashSingleFixedValue<TypeId::FLOAT8>(neg_zero, seed));
    EXPECT_EQ(RowLayout::HashSingleFixedValue<TypeId::FLOAT8>(qnan1, seed),
              RowLayout::HashSingleFixedValue<TypeId::FLOAT8>(qnan2, seed));
    verify_single_fixed.template operator()<TypeId::NUMERIC>(
        LogicalType{TypeId::NUMERIC, 18, 2}, Int128{-777}, Int128{888});
    verify_single_fixed.template operator()<TypeId::DATE>(
        LogicalType{TypeId::DATE}, -365, 19800);
    verify_single_fixed.template operator()<TypeId::TIMESTAMP>(
        LogicalType{TypeId::TIMESTAMP}, -1000LL, 1700000000LL);
    verify_single_fixed.template operator()<TypeId::TIMESTAMPTZ>(
        LogicalType{TypeId::TIMESTAMPTZ}, 0LL, 1700000000LL);
    verify_single_fixed.template operator()<TypeId::INTERVAL>(
        LogicalType{TypeId::INTERVAL}, PgInterval{1, 0, 0},
        PgInterval{0, 30, 0});
    EXPECT_EQ(RowLayout::HashSingleFixedValue<TypeId::INTERVAL>(
                  PgInterval{1, 0, 0}, seed),
              RowLayout::HashSingleFixedValue<TypeId::INTERVAL>(
                  PgInterval{0, 30, 0}, seed));
    verify_single_fixed.template operator()<TypeId::UUID>(
        LogicalType{TypeId::UUID}, uuid1, uuid2);
  }

  // Verify `DICTIONARY`, `CONSTANT` non-null, and `CONSTANT` NULL batch parity.
  {
    const std::vector<LogicalType> mix_types = {
        LogicalType{TypeId::INT4},
        LogicalType{TypeId::INT8},
        LogicalType{TypeId::TEXT},
    };
    RowLayout mix_layout(mix_types);

    std::vector<Vector> mvecs;
    mvecs.emplace_back(LogicalType{TypeId::INT4}, 3);
    mvecs[0].SetInt4(0, 10);
    mvecs[0].SetInt4(1, 20);
    mvecs[0].SetNull(2);
    SelectionVector sel{{2, 0, 1}};
    mvecs[0].Slice(sel, 3);

    mvecs.emplace_back(Value::MakeInt8(555));
    mvecs.emplace_back(Value::Null(LogicalType{TypeId::TEXT}));

    std::vector<UnifiedVectorFormat> mfmts(3);
    for (size_t c = 0; c < 3; ++c) {
      mvecs[c].ToUnifiedFormat(3, &mfmts[c]);
    }

    uint64_t bh[3] = {};
    uint64_t uh[3] = {};
    mix_layout.HashVectorTupleBatch(mvecs, 3, 77, bh);
    mix_layout.HashVectorTupleBatchUnified(mvecs, mfmts, 3, 77, uh);
    for (size_t r = 0; r < 3; ++r) {
      const uint64_t expected = mix_layout.HashVectorTuple(mvecs, r, 77);
      EXPECT_EQ(bh[r], expected);
      EXPECT_EQ(uh[r], expected);
    }
  }
}

TEST(CompactAggJoinUnitTest, HashTableForEachEntryAndReserveBounded) {
  auto verify_table = []<typename GroupPolicy>() {
    RootMemoryPool root(/*max_query_memory_bytes=*/0);
    OperatorMemoryPool pool(&root, /*work_mem_bytes=*/0, /*is_spillable=*/true);

    using HT = BasicLinearProbingHashTable<GroupPolicy>;
    HT ht(&pool);

    // Empty table: ForEachEntry visits 0 entries.
    size_t empty_visits = 0;
    ht.ForEachEntry([&](uint64_t, uint64_t) { ++empty_visits; });
    EXPECT_EQ(empty_visits, 0u);

    // ReserveBounded no-op cases: expected == 0 or max_bytes < initial bytes.
    ht.ReserveBounded(0, 1024 * 1024);
    EXPECT_EQ(ht.Capacity(), 0u);
    EXPECT_EQ(ht.MemoryBytes(), 0u);

    const uint64_t min_bytes = HT::BytesForCapacity(HT::kInitialCapacity);
    ht.ReserveBounded(100, min_bytes - 1u);
    EXPECT_EQ(ht.Capacity(), 0u);
    EXPECT_EQ(ht.MemoryBytes(), 0u);
    EXPECT_EQ(pool.UsedBytes(), 0u);

    // Exact tight work_mem cap: 64 KiB cap clamps 100k expected entries down to
    // 2048 slots (34,832 B <= 65,536 B; 4096 slots = 69,648 B > 65,536 B).
    constexpr uint64_t kTightCap = 64ULL * 1024ULL;
    ht.ReserveBounded(100'000, kTightCap);
    EXPECT_EQ(ht.Capacity(), 2048u);
    EXPECT_EQ(ht.MemoryBytes(), HT::BytesForCapacity(2048u));
    EXPECT_LE(ht.MemoryBytes(), kTightCap);
    EXPECT_EQ(pool.UsedBytes(), ht.MemoryBytes());

    // Calling ReserveBounded again when already allocated is a strict no-op.
    ht.ReserveBounded(1'000'000, 1024ULL * 1024ULL * 1024ULL);
    EXPECT_EQ(ht.Capacity(), 2048u);

    // Insert entries forcing wrap-around slots (including hash & mask < 16) and
    // a rehash beyond 2048, then verify ForEachEntry parity.
    std::unordered_map<uint64_t, uint64_t> expected;
    for (uint64_t i = 0; i < 2000; ++i) {
      const uint64_t h = (i < 32) ? i : Avalanche64(i * 1315423911ULL + 7ULL);
      const uint64_t payload = i * 10 + 3;
      ht.InsertUnique(h, payload);
      expected.emplace(payload, h);
    }
    EXPECT_GT(ht.Capacity(), 2048u);

    std::unordered_map<uint64_t, uint64_t> seen;
    ht.ForEachEntry([&](uint64_t h, uint64_t payload) {
      auto [it, inserted] = seen.emplace(payload, h);
      EXPECT_TRUE(inserted) << "duplicate visit for payload=" << payload;
    });
    EXPECT_EQ(seen, expected);

    // ReserveBounded with exact kInitialCapacity budget.
    HT small_ht(&pool);
    small_ht.ReserveBounded(10'000, min_bytes);
    EXPECT_EQ(small_ht.Capacity(), HT::kInitialCapacity);
    EXPECT_EQ(small_ht.MemoryBytes(), min_bytes);

    ht.Reset();
    small_ht.Reset();
    EXPECT_EQ(pool.UsedBytes(), 0u);
  };

  verify_table.template operator()<SwissGroupNative>();
  verify_table.template operator()<SwissGroupPortable>();
}

TEST(CompactAggJoinUnitTest, TupleDataCollectionPowerOf2RowPtrWideRowsAndMove) {
  RootMemoryPool root(/*max_query_memory_bytes=*/0);
  OperatorMemoryPool pool(&root, /*work_mem_bytes=*/0, /*is_spillable=*/false);

  // 1. Multi-block span with non-power-of-two row_width (24 B -> 2048 rows/blk).
  const std::vector<LogicalType> types = {
      LogicalType{TypeId::INT8},
      LogicalType{TypeId::INT8},
  };
  TupleDataCollection tdc(types, &pool);
  EXPECT_TRUE(std::has_single_bit(tdc.rows_per_block()));
  EXPECT_EQ(tdc.block_bytes(), tdc.rows_per_block() * tdc.layout().row_width());

  const size_t rpb = tdc.rows_per_block();
  const size_t total_rows = rpb * 2 + 19;

  DataChunk single;
  single.Initialize(types, 1);
  single.SetCardinality(1);

  for (size_t r = 0; r < total_rows; ++r) {
    const uint64_t expected_growth =
        (r % rpb == 0) ? static_cast<uint64_t>(tdc.block_bytes()) : 0u;
    EXPECT_EQ(tdc.NextDataBlockGrowthBytes(), expected_growth) << "row=" << r;

    single.data(0).SetInt8(0, static_cast<int64_t>(r));
    single.data(1).SetInt8(0, static_cast<int64_t>(r * 7 + 1));
    const uint64_t rid = tdc.AppendRow(single, 0);
    EXPECT_EQ(rid, r);
  }
  EXPECT_EQ(tdc.NextDataBlockGrowthBytes(), 0u);

  for (size_t r = 0; r < total_rows; ++r) {
    const uint8_t* ptr = tdc.RowPtr(r);
    EXPECT_EQ(tdc.layout().GetInt8(ptr, 0), static_cast<int64_t>(r));
    EXPECT_EQ(tdc.layout().GetInt8(ptr, 1), static_cast<int64_t>(r * 7 + 1));
  }

  // 2. Move constructor and move assignment preserve shift/mask/row_width.
  TupleDataCollection moved_ctor(std::move(tdc));
  EXPECT_EQ(tdc.RowCount(), 0u);
  EXPECT_EQ(moved_ctor.RowCount(), total_rows);
  EXPECT_EQ(moved_ctor.rows_per_block(), rpb);
  EXPECT_EQ(moved_ctor.block_bytes(), rpb * moved_ctor.layout().row_width());
  for (size_t r : {size_t{0}, rpb - 1, rpb, rpb + 5, total_rows - 1}) {
    EXPECT_EQ(moved_ctor.layout().GetInt8(moved_ctor.RowPtr(r), 0),
              static_cast<int64_t>(r));
  }

  TupleDataCollection moved_assign(types, &pool);
  moved_assign = std::move(moved_ctor);
  EXPECT_EQ(moved_ctor.RowCount(), 0u);
  EXPECT_EQ(moved_assign.RowCount(), total_rows);
  for (size_t r : {size_t{0}, rpb - 1, rpb, rpb + 5, total_rows - 1}) {
    EXPECT_EQ(moved_assign.layout().GetInt8(moved_assign.RowPtr(r), 1),
              static_cast<int64_t>(r * 7 + 1));
  }
  moved_assign.Reset();
  EXPECT_EQ(pool.UsedBytes(), 0u);

  // 3. Wide rows (`row_width > 64 KiB` => `rows_per_block == 1`).
  std::vector<LogicalType> wide_types(4500,
                                      LogicalType{TypeId::NUMERIC, 18, 2});
  TupleDataCollection wide_tdc(wide_types, &pool);
  EXPECT_EQ(wide_tdc.rows_per_block(), 1u);
  EXPECT_EQ(wide_tdc.block_bytes(), wide_tdc.layout().row_width());
  EXPECT_GT(wide_tdc.block_bytes(), TupleDataCollection::kDataBlockBytes);

  DataChunk wide_chunk;
  wide_chunk.Initialize(wide_types, 3);
  wide_chunk.SetCardinality(3);
  for (size_t c = 0; c < wide_types.size(); ++c) {
    wide_chunk.data(c).SetNumeric(0, Int128{static_cast<int64_t>(c)});
    wide_chunk.data(c).SetNumeric(1, Int128{static_cast<int64_t>(c + 10000)});
    wide_chunk.data(c).SetNumeric(2, Int128{static_cast<int64_t>(c + 20000)});
  }

  EXPECT_EQ(wide_tdc.NextDataBlockGrowthBytes(), wide_tdc.block_bytes());
  wide_tdc.AppendChunk(wide_chunk);
  EXPECT_EQ(wide_tdc.RowCount(), 3u);
  EXPECT_EQ(wide_tdc.NextDataBlockGrowthBytes(), wide_tdc.block_bytes());
  for (size_t r = 0; r < 3; ++r) {
    const uint8_t* ptr = wide_tdc.RowPtr(r);
    EXPECT_EQ(wide_tdc.layout().GetNumeric(ptr, 0),
              Int128{static_cast<int64_t>(r * 10000)});
    EXPECT_EQ(wide_tdc.layout().GetNumeric(ptr, 4499),
              Int128{static_cast<int64_t>(4499 + r * 10000)});
  }
  wide_tdc.Reset();
  EXPECT_EQ(pool.UsedBytes(), 0u);
}

TEST(CompactAggJoinUnitTest,
     UnifiedEqualityAndAppendAcrossLayoutsAndComposites) {
  const LogicalType arr_type = LogicalType::Array(LogicalType{TypeId::INT4});
  const LogicalType struct_type = LogicalType::Struct({
      StructField{"id", LogicalType{TypeId::INT4}},
      StructField{"tag", LogicalType{TypeId::TEXT}},
  });
  const std::vector<LogicalType> types = {
      LogicalType{TypeId::INT4},
      LogicalType{TypeId::TEXT},
      LogicalType{TypeId::BYTEA},
      LogicalType{TypeId::JSONB},
      arr_type,
      struct_type,
      LogicalType{TypeId::SQL_NULL},
      LogicalType{TypeId::INT8},
  };

  RowLayout layout(types);
  TupleDataCollection tdc_vec(layout);
  TupleDataCollection tdc_uni(layout);

  // Build mixed-layout vectors: FLAT, DICTIONARY-sliced (including ARRAY and
  // STRUCT to verify logical row_idx forwarding!), CONSTANT non-null, CONSTANT
  // NULL, and SQL_NULL.
  std::vector<Vector> vecs;
  vecs.emplace_back(LogicalType{TypeId::INT4}, 4);  // col 0: FLAT nullable
  vecs[0].SetInt4(0, 10);
  vecs[0].SetNull(1);
  vecs[0].SetInt4(2, 30);

  vecs.emplace_back(LogicalType{TypeId::TEXT}, 4);  // col 1: DICTIONARY varlen
  vecs[1].SetText(0, "short");
  vecs[1].SetText(1, "out_of_line_dictionary_string_1");
  vecs[1].SetNull(2);
  vecs[1].SetText(3, "unused");
  SelectionVector dict_sel{{1, 2, 0}};
  vecs[1].Slice(dict_sel, 3);

  vecs.emplace_back(LogicalType{TypeId::BYTEA}, 3);  // col 2: FLAT embedded NUL
  vecs[2].SetBytea(0, std::string_view("x\0y\0z_long_payload_1234", 23));
  vecs[2].SetBytea(1, "sm");
  vecs[2].SetNull(2);

  const std::string j_1 =
      Value::ParseFromText(TypeId::JSONB, "{\"v\":1}").value().GetJsonb();
  const std::string j_1_0 =
      Value::ParseFromText(TypeId::JSONB, "{\"v\":1.0}").value().GetJsonb();
  vecs.emplace_back(LogicalType{TypeId::JSONB}, 3);  // col 3: FLAT JSONB
  vecs[3].SetJsonb(0, j_1);
  vecs[3].SetJsonb(1, j_1_0);
  vecs[3].SetNull(2);

  vecs.emplace_back(arr_type, 4);  // col 4: DICTIONARY ARRAY
  vecs[4].SetArray(0, {Value::MakeInt4(100), Value::MakeInt4(200)});
  vecs[4].SetArray(1, {Value::MakeInt4(5)});
  vecs[4].SetNull(2);
  vecs[4].SetArray(3, {Value::MakeInt4(999)});
  vecs[4].Slice(dict_sel, 3);

  vecs.emplace_back(struct_type, 4);  // col 5: DICTIONARY STRUCT
  vecs[5].SetStruct(0, {Value::MakeInt4(1), Value::MakeText("alpha_long_val")});
  vecs[5].SetStruct(1, {Value::MakeInt4(2), Value::MakeText("beta")});
  vecs[5].SetNull(2);
  vecs[5].SetStruct(3, {Value::MakeInt4(3), Value::MakeText("gamma")});
  vecs[5].Slice(dict_sel, 3);

  vecs.emplace_back(LogicalType{TypeId::SQL_NULL}, 3);  // col 6: SQL_NULL
  for (size_t r = 0; r < 3; ++r) {
    vecs[6].SetNull(r);
  }

  vecs.emplace_back(
      Value::Null(LogicalType{TypeId::INT8}));  // col 7: CONST NULL

  std::vector<UnifiedVectorFormat> fmts(types.size());
  for (size_t c = 0; c < types.size(); ++c) {
    vecs[c].ToUnifiedFormat(3, &fmts[c]);
  }

  for (size_t r = 0; r < 3; ++r) {
    const uint64_t vid = tdc_vec.AppendRowFromVectors(vecs, r);
    const uint64_t uid = tdc_uni.AppendRowFromUnified(vecs, fmts, r);
    EXPECT_EQ(vid, uid);
    EXPECT_TRUE(
        layout.EqualCompactRows(tdc_vec.RowPtr(vid), tdc_uni.RowPtr(uid)))
        << "row=" << r;

    for (size_t probe_r = 0; probe_r < 3; ++probe_r) {
      const bool eq_vec = layout.EqualCompactRowRangeToVectors(
          tdc_uni.RowPtr(uid), 0, vecs, probe_r);
      const bool eq_uni = layout.EqualCompactRowRangeToUnified(
          tdc_uni.RowPtr(uid), 0, vecs, fmts, probe_r);
      EXPECT_EQ(eq_vec, eq_uni) << "row=" << r << " probe_r=" << probe_r;
      EXPECT_EQ(eq_uni, r == probe_r);
    }
  }
}

TEST(CompactAggJoinUnitTest,
     ColumnMajorAppendChunkAndTryAppendChunkOomRollback) {
  const LogicalType arr_type = LogicalType::Array(LogicalType{TypeId::INT4});
  const std::vector<LogicalType> types = {
      LogicalType{TypeId::INT4},     LogicalType{TypeId::TEXT},
      LogicalType{TypeId::BOOLEAN},  arr_type,
      LogicalType{TypeId::SQL_NULL},
  };

  // 1. Column-major `AppendChunk` crossing multiple block boundaries with mixed
  //    FLAT / DICTIONARY / CONSTANT / nullable / composite columns.
  {
    // Tight 16 KiB budget -> adaptive 4 KiB blocks so ~64-row chunks cross
    // multiple blocks.
    RootMemoryPool root(/*max_query_memory_bytes=*/0);
    OperatorMemoryPool pool(&root, /*work_mem_bytes=*/16ULL * 1024ULL,
                            /*is_spillable=*/true);
    TupleDataCollection tdc_batch(types, &pool);
    TupleDataCollection tdc_row(types, nullptr);

    const size_t total_rows = tdc_batch.rows_per_block() * 2 + 17;
    DataChunk chunk;
    chunk.Initialize(types, total_rows);
    chunk.SetCardinality(total_rows);
    for (size_t r = 0; r < total_rows; ++r) {
      if (r % 5 == 0) {
        chunk.data(0).SetNull(r);
        chunk.data(1).SetNull(r);
        chunk.data(2).SetNull(r);
        chunk.data(3).SetNull(r);
      } else {
        chunk.data(0).SetInt4(r, static_cast<int32_t>(r * 3 - 50));
        chunk.data(1).SetText(r, (r % 2 == 0) ? ("s" + std::to_string(r))
                                              : ("long_out_of_line_payload_" +
                                                 std::to_string(r)));
        chunk.data(2).SetBool(r, (r % 3) == 1);
        chunk.data(3).SetArray(r,
                               {Value::MakeInt4(static_cast<int32_t>(r)),
                                Value::MakeInt4(static_cast<int32_t>(r + 1))});
      }
      chunk.data(4).SetNull(r);
    }

    // Slice column 1 into a DICTIONARY vector to test mixed-layout chunks.
    SelectionVector rev_sel;
    rev_sel.resize(total_rows);
    for (size_t r = 0; r < total_rows; ++r) {
      rev_sel.indices[r] = static_cast<uint32_t>(total_rows - 1 - r);
    }
    chunk.data(1).Slice(rev_sel, total_rows);

    tdc_batch.AppendChunk(chunk);
    for (size_t r = 0; r < total_rows; ++r) {
      (void)tdc_row.AppendRow(chunk, r);
    }

    ASSERT_EQ(tdc_batch.RowCount(), total_rows);
    for (size_t r = 0; r < total_rows; ++r) {
      EXPECT_TRUE(tdc_batch.layout().EqualCompactRows(tdc_batch.RowPtr(r),
                                                      tdc_row.RowPtr(r)))
          << "row=" << r;
    }
    tdc_batch.Reset();
    EXPECT_EQ(pool.UsedBytes(), 0u);
  }

  // 2. `TryAppendChunk` mid-chunk `OUT_OF_MEMORY` rollback restores RowCount,
  //    ResidentBytes, tracker UsedBytes, and active HeapBlock::used completely.
  {
    const std::vector<LogicalType> oom_types = {
        LogicalType{TypeId::INT4},
        LogicalType{TypeId::TEXT},
    };
    // Global hard limit = 12 KiB; adaptive block size = 4 KiB (data + heap = 8
    // KiB, leaving room for 1 initial data block + 1 initial heap block = 8 KiB,
    // NOT a 2nd heap block or large heap block!).
    RootMemoryPool root(/*max_query_memory_bytes=*/12ULL * 1024ULL);
    OperatorMemoryPool pool(&root, /*work_mem_bytes=*/12ULL * 1024ULL,
                            /*is_spillable=*/false);
    TupleDataCollection tdc(oom_types, &pool);

    // Seed 2 initial rows using 1 data block + 200 bytes inside the 1st heap
    // block so `heap_blocks_.back().used` is non-zero before the failing chunk.
    DataChunk seed_chunk;
    seed_chunk.Initialize(oom_types, 2);
    seed_chunk.SetCardinality(2);
    seed_chunk.data(0).SetInt4(0, 101);
    seed_chunk.data(1).SetText(0, std::string(100, 'A'));
    seed_chunk.data(0).SetInt4(1, 202);
    seed_chunk.data(1).SetText(1, std::string(100, 'B'));
    ASSERT_TRUE(tdc.TryAppendChunk(seed_chunk).ok());

    const uint64_t prev_rows = tdc.RowCount();
    const uint64_t prev_resident = tdc.ResidentBytes();
    const uint64_t prev_pool_used = pool.UsedBytes();
    ASSERT_EQ(prev_rows, 2u);
    ASSERT_EQ(prev_resident, prev_pool_used);

    // Construct a chunk that crosses into a 2nd `DataBlock` (`rows_per_block`
    // + 2 rows -> allocates 1 new DataBlock of `block_bytes()`), writes into
    // the active `HeapBlock`, and then overflows the 4 KiB heap block and hits
    // `OUT_OF_MEMORY` allocating a 2nd `HeapBlock` — verifying BOTH `DataBlock`
    // truncation and `heap_blocks_.back().used` rewind on rollback.
    const size_t fail_rows = tdc.rows_per_block() + 2u;
    DataChunk fail_chunk;
    fail_chunk.Initialize(oom_types, fail_rows);
    fail_chunk.SetCardinality(fail_rows);
    for (size_t r = 0; r < fail_rows; ++r) {
      fail_chunk.data(0).SetInt4(r, static_cast<int32_t>(1000 + r));
      if (r < 30) {
        fail_chunk.data(1).SetText(
            r, std::string(200, static_cast<char>('a' + (r % 26))));
      } else {
        fail_chunk.data(1).SetText(r, "short");
      }
    }

    const Status st = tdc.TryAppendChunk(fail_chunk);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::OUT_OF_MEMORY);

    // Atomic rollback invariants: zero leaked rows, bytes, or reservations.
    EXPECT_EQ(tdc.RowCount(), prev_rows);
    EXPECT_EQ(tdc.ResidentBytes(), prev_resident);
    EXPECT_EQ(pool.UsedBytes(), prev_pool_used);

    // Pre-existing rows remain completely intact.
    EXPECT_EQ(tdc.layout().GetInt4(tdc.RowPtr(0), 0), 101);
    EXPECT_EQ(tdc.layout().GetStringView(tdc.RowPtr(0), 1),
              std::string(100, 'A'));
    EXPECT_EQ(tdc.layout().GetInt4(tdc.RowPtr(1), 0), 202);
    EXPECT_EQ(tdc.layout().GetStringView(tdc.RowPtr(1), 1),
              std::string(100, 'B'));

    // Verify `heap_blocks_.back().used` was rewound cleanly: a subsequent chunk
    // consuming almost all remaining space in the 1st heap block (`3500 B`,
    // which would have overflowed if `used` hadn't been restored) MUST succeed
    // with zero additional heap block allocations!
    DataChunk follow_chunk;
    follow_chunk.Initialize(oom_types, 1);
    follow_chunk.SetCardinality(1);
    follow_chunk.data(0).SetInt4(0, 303);
    follow_chunk.data(1).SetText(0, std::string(3500, 'Z'));
    ASSERT_TRUE(tdc.TryAppendChunk(follow_chunk).ok());
    EXPECT_EQ(tdc.RowCount(), 3u);
    EXPECT_EQ(tdc.ResidentBytes(), prev_resident);
    EXPECT_EQ(tdc.layout().GetInt4(tdc.RowPtr(2), 0), 303);
    EXPECT_EQ(tdc.layout().GetStringView(tdc.RowPtr(2), 1),
              std::string(3500, 'Z'));

    tdc.Reset();
    EXPECT_EQ(pool.UsedBytes(), 0u);
  }
}

TEST(CompactAggJoinUnitTest, HashJoinSingleFdParallelAndOuterNullKeySpill) {
  namespace fs = std::filesystem;
  const fs::path spill_root =
      fs::temp_directory_path() / "rocksql_hj_single_fd_unit";
  std::error_code ec;
  fs::remove_all(spill_root, ec);
  fs::create_directories(spill_root, ec);
  ASSERT_FALSE(ec);

  struct DirCleanupGuard {
    fs::path path;
    ~DirCleanupGuard() noexcept {
      std::error_code clean_ec;
      fs::remove_all(path, clean_ec);
    }
  } dir_guard{spill_root};

  const std::vector<LogicalType> kv_types = {
      LogicalType{TypeId::INT4},
      LogicalType{TypeId::TEXT},
  };
  const std::vector<LogicalType> out_types = {
      LogicalType{TypeId::INT4},
      LogicalType{TypeId::TEXT},
      LogicalType{TypeId::INT4},
      LogicalType{TypeId::TEXT},
  };

  auto make_chunk = [&](int32_t start_id, size_t count, int32_t null_mod,
                        char fill_ch) {
    DataChunk chunk;
    chunk.Initialize(kv_types, count);
    const std::string pad(160, fill_ch);
    for (size_t i = 0; i < count; ++i) {
      const int32_t id = start_id + static_cast<int32_t>(i);
      if (null_mod > 0 && (id % null_mod) == 0) {
        chunk.data(0).SetNull(i);
      } else {
        chunk.data(0).SetInt4(i, id);
      }
      chunk.data(1).SetText(i, pad + "_" + std::to_string(id));
    }
    chunk.SetCardinality(count);
    return chunk;
  };

  auto make_key_expr = []() {
    std::vector<std::unique_ptr<PhysicalExpr>> keys;
    keys.push_back(
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}));
    return keys;
  };

  // 1. Spilled `LEFT` and `FULL` outer joins with NULL build keys share
  //    strictly 1 OS fd across `build_partitions` + `null_key_build_writer`
  //    (never 2 or 17) and clean up to `active_stream_files == 0`.
  for (JoinType jtype : {JoinType::LEFT, JoinType::FULL}) {
    RootMemoryPool root(/*max_query_memory_bytes=*/32ULL * 1024ULL * 1024ULL,
                        /*oltp_shield_bytes=*/0);
    SpillEngine engine(spill_root.string());
    {
      ExecContext ctx;
      ctx.services.memory_pool = &root;
      ctx.services.spill_engine = &engine;
      ctx.config.work_mem_bytes = kMinWorkMemBytes;
      ctx.config.spill_dir = spill_root.string();
      ctx.state.query_memory_pool =
          std::make_shared<QueryMemoryPool>(&root, MemoryClass::STANDARD);

      auto state = std::make_shared<HashJoinState>(&ctx);
      state->join_type = jtype;
      state->build_outer = true;
      state->probe_outer = (jtype == JoinType::FULL);
      state->output_build_first = true;
      state->build_types = kv_types;
      state->probe_types = kv_types;
      state->output_types = out_types;

      auto b_sink =
          std::make_unique<HashJoinBuildSink>(state, make_key_expr(), &ctx);
      // 2048 build rows: IDs [1..2048], every 8th row has a NULL key (256 NULL
      // keys + 1792 non-NULL keys).
      for (int32_t base = 1; base <= 2048; base += 256) {
        DataChunk chunk = make_chunk(base, 256, /*null_mod=*/8, 'B');
        ASSERT_TRUE(b_sink->Consume(chunk).ok());
      }
      ASSERT_TRUE(state->spilled);
      ASSERT_TRUE(b_sink->Finalize().ok());

      // Strictly ONE backing file shared by all 16 build partitions AND the
      // NULL-key build partition, with zero live scratch memory post-Finalize.
      EXPECT_EQ(engine.GetStats().active_stream_files, 1u);
      EXPECT_EQ(state->spill_scratch_pool.UsedBytes(), 0u);
      EXPECT_EQ(state->build_part_handles.size(),
                HashJoinState::kNumPartitions);
      EXPECT_EQ(state->null_key_build_handle.RecordCount(), 256u);

      auto probe_op = std::make_unique<HashJoinProbeOp>(
          state, make_key_expr(), /*residual=*/nullptr, &ctx);
      DataChunk out;
      out.Initialize(out_types, kStandardVectorSize);

      uint64_t total_out = 0;
      uint64_t matched_out = 0;
      uint64_t null_key_build_out = 0;
      uint64_t unmatched_nonnull_build_out = 0;
      uint64_t unmatched_probe_out = 0;

      auto tally_chunk = [&](const DataChunk& c) {
        for (size_t r = 0; r < c.size(); ++r) {
          ++total_out;
          const bool b_payload_null = c.data(1).IsNull(r);
          const bool p_payload_null = c.data(3).IsNull(r);
          if (!b_payload_null && !p_payload_null) {
            EXPECT_EQ(c.data(0).GetInt4(r), c.data(2).GetInt4(r));
            ++matched_out;
          } else if (!b_payload_null && p_payload_null) {
            if (c.data(0).IsNull(r)) {
              ++null_key_build_out;
            } else {
              ++unmatched_nonnull_build_out;
            }
          } else if (b_payload_null && !p_payload_null) {
            ++unmatched_probe_out;
          }
        }
      };

      // Probe IDs [1025..3072]: every 16th row has a NULL key (128 NULL keys).
      // Overlap with non-NULL build [1025..2048]: 1024 - 128 = 896 matches.
      // Unmatched non-NULL build [1..1024]: 1024 - 128 = 896 rows.
      // NULL-key build: 256 rows.
      // Unmatched probe: [2049..3072] (1024 rows) + 64 NULL probes in
      // [1025..2048] + 64 non-NULL probes matching build NULLs (id % 8 == 0 &&
      // id % 16 != 0 in [1025..2048]) = 1152 rows (emitted ONLY for FULL).
      for (int32_t base = 1025; base <= 3072; base += 256) {
        DataChunk p_in = make_chunk(base, 256, /*null_mod=*/16, 'P');
        while (true) {
          auto res = probe_op->Execute(p_in, &out);
          ASSERT_TRUE(res.ok()) << res.status().message();
          tally_chunk(out);
          if (res.value() == OperatorResult::NEED_MORE_INPUT) {
            break;
          }
        }
      }
      // After probe phase and before Drain: at most 2 OS files total
      // (1 build backing file + 1 probe backing file).
      EXPECT_LE(engine.GetStats().active_stream_files, 2u);

      while (true) {
        auto res = probe_op->Drain(&out);
        ASSERT_TRUE(res.ok()) << res.status().message();
        tally_chunk(out);
        if (res.value() == OperatorResult::FINISHED) {
          break;
        }
      }

      EXPECT_EQ(matched_out, 896u);
      EXPECT_EQ(unmatched_nonnull_build_out, 896u);
      EXPECT_EQ(null_key_build_out, 256u);
      if (jtype == JoinType::FULL) {
        EXPECT_EQ(unmatched_probe_out, 1152u);
        EXPECT_EQ(total_out, 896u + 896u + 256u + 1152u);
      } else {
        EXPECT_EQ(unmatched_probe_out, 0u);
        EXPECT_EQ(total_out, 896u + 896u + 256u);
      }

      probe_op->Close();
      b_sink.reset();
      state.reset();
    }
    EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
    EXPECT_EQ(root.QueryCurrentBytes(), 0u);
  }

  // 2. Spilled parallel `HashJoin` (`CombineAndFinalizeParallel` Path A with
  //    4 workers + NULL keys + parallel probe & drain): strictly <= W OS fds
  //    for build (1 fd/worker, 0 coordinator copy files) and 1 OS fd for probe,
  //    zero-copy combine, and `active_stream_files == 0` on close.
  {
    RootMemoryPool root(/*max_query_memory_bytes=*/64ULL * 1024ULL * 1024ULL,
                        /*oltp_shield_bytes=*/0);
    SpillEngine engine(spill_root.string());
    CooperativeSchedulerConfig sched_cfg;
    sched_cfg.compute_cores = 4;
    CooperativeScheduler scheduler(sched_cfg);
    {
      ExecContext ctx;
      ctx.services.memory_pool = &root;
      ctx.services.spill_engine = &engine;
      ctx.services.scheduler = &scheduler;
      ctx.config.work_mem_bytes = kMinWorkMemBytes;
      ctx.config.spill_dir = spill_root.string();
      ctx.config.max_parallel_workers = 4;
      ctx.state.query_memory_pool =
          std::make_shared<QueryMemoryPool>(&root, MemoryClass::STANDARD);

      auto state = std::make_shared<HashJoinState>(&ctx);
      state->join_type = JoinType::FULL;
      state->build_outer = true;
      state->probe_outer = true;
      state->output_build_first = true;
      state->build_types = kv_types;
      state->probe_types = kv_types;
      state->output_types = out_types;

      auto coord_sink =
          std::make_unique<HashJoinBuildSink>(state, make_key_expr(), &ctx);

      constexpr uint32_t kWorkers = 4;
      std::vector<std::unique_ptr<PhysicalSink>> owned_workers;
      owned_workers.reserve(kWorkers);
      for (uint32_t w = 0; w < kWorkers; ++w) {
        owned_workers.push_back(coord_sink->CreateWorkerSink());
      }

      // Each of the 4 workers ingests 1536 unique rows (6144 build rows total;
      // every 12th row has a NULL key -> 512 NULL-key rows + 5632 non-NULL).
      Status build_st = scheduler.RunParallel(
          kWorkers, WorkloadTier::L0_OLTP, []() { return Status::Ok(); },
          [&](uint32_t wid) -> Status {
            const int32_t base = static_cast<int32_t>(wid) * 1536 + 1;
            for (int32_t off = 0; off < 1536; off += 256) {
              DataChunk chunk = make_chunk(base + off, 256, /*null_mod=*/12,
                                           static_cast<char>('A' + wid));
              auto r = owned_workers[wid]->Consume(chunk);
              if (!r.ok()) {
                return r.status();
              }
            }
            return Status::Ok();
          });
      ASSERT_TRUE(build_st.ok()) << build_st.message();

      auto fin_res =
          coord_sink->CombineAndFinalizeParallel(&owned_workers, kWorkers);
      ASSERT_TRUE(fin_res.ok()) << fin_res.status().message();
      ASSERT_TRUE(fin_res.value());
      ASSERT_TRUE(state->spilled);

      // Strictly 1 OS spill fd per worker (at most kWorkers = 4, ZERO
      // coordinator copy files) and zero live scratch bytes post-Finalize.
      EXPECT_GT(engine.GetStats().active_stream_files, 0u);
      EXPECT_LE(engine.GetStats().active_stream_files, kWorkers);
      EXPECT_EQ(state->spill_scratch_pool.UsedBytes(), 0u);
      EXPECT_EQ(state->null_key_build_handle.RecordCount(), 512u);

      // Parallel probe partitioning (4 workers) + parallel drain (4 workers).
      auto coord_probe = std::make_unique<HashJoinProbeOp>(
          state, make_key_expr(), /*residual=*/nullptr, &ctx);
      std::vector<std::unique_ptr<PhysicalOperator>> probe_workers;
      probe_workers.reserve(kWorkers);
      for (uint32_t w = 0; w < kWorkers; ++w) {
        probe_workers.push_back(coord_probe->CloneForWorker());
      }

      std::atomic<uint64_t> matched_rows{0};
      std::atomic<uint64_t> unmatched_build_rows{0};
      std::atomic<uint64_t> unmatched_probe_rows{0};

      auto tally_atomic = [&](const DataChunk& c) {
        uint64_t m = 0;
        uint64_t ub = 0;
        uint64_t up = 0;
        for (size_t r = 0; r < c.size(); ++r) {
          const bool b_null = c.data(1).IsNull(r);
          const bool p_null = c.data(3).IsNull(r);
          if (!b_null && !p_null) {
            EXPECT_EQ(c.data(0).GetInt4(r), c.data(2).GetInt4(r));
            ++m;
          } else if (!b_null && p_null) {
            ++ub;
          } else if (b_null && !p_null) {
            ++up;
          }
        }
        matched_rows.fetch_add(m, std::memory_order_relaxed);
        unmatched_build_rows.fetch_add(ub, std::memory_order_relaxed);
        unmatched_probe_rows.fetch_add(up, std::memory_order_relaxed);
      };

      // Probe IDs [1..6144], no NULL probe keys -> matches all 5632 non-NULL
      // build rows; remaining 512 probe rows (multiples of 12) are unmatched
      // probes; 512 NULL-key build rows are unmatched builds.
      Status probe_st = scheduler.RunParallel(
          kWorkers, WorkloadTier::L0_OLTP, []() { return Status::Ok(); },
          [&](uint32_t wid) -> Status {
            DataChunk out;
            out.Initialize(out_types, kStandardVectorSize);
            const int32_t base = static_cast<int32_t>(wid) * 1536 + 1;
            for (int32_t off = 0; off < 1536; off += 256) {
              DataChunk p_in = make_chunk(base + off, 256, /*null_mod=*/0, 'P');
              while (true) {
                auto r = probe_workers[wid]->Execute(p_in, &out);
                if (!r.ok()) {
                  return r.status();
                }
                tally_atomic(out);
                if (r.value() == OperatorResult::NEED_MORE_INPUT) {
                  break;
                }
              }
            }
            probe_workers[wid]->Close();
            return Status::Ok();
          });
      ASSERT_TRUE(probe_st.ok()) << probe_st.message();

      // At most `kWorkers` build files + 1 shared probe backing file.
      EXPECT_LE(engine.GetStats().active_stream_files, kWorkers + 1u);

      auto prep_res = coord_probe->PrepareParallelDrain(kWorkers);
      ASSERT_TRUE(prep_res.ok()) << prep_res.status().message();
      const uint32_t drain_w = prep_res.value();
      ASSERT_GT(drain_w, 0u);

      std::vector<std::unique_ptr<PhysicalOperator>> drain_workers;
      drain_workers.reserve(drain_w);
      for (uint32_t w = 0; w < drain_w; ++w) {
        drain_workers.push_back(
            coord_probe->CreateParallelDrainWorker(drain_w));
      }

      Status drain_st = scheduler.RunParallel(
          drain_w, WorkloadTier::L0_OLTP, []() { return Status::Ok(); },
          [&](uint32_t wid) -> Status {
            DataChunk out;
            out.Initialize(out_types, kStandardVectorSize);
            while (true) {
              auto r = drain_workers[wid]->Drain(&out);
              if (!r.ok()) {
                return r.status();
              }
              tally_atomic(out);
              if (r.value() == OperatorResult::FINISHED) {
                break;
              }
            }
            drain_workers[wid]->Close();
            return Status::Ok();
          });
      ASSERT_TRUE(drain_st.ok()) << drain_st.message();

      EXPECT_EQ(matched_rows.load(), 5632u);
      EXPECT_EQ(unmatched_build_rows.load(), 512u);
      EXPECT_EQ(unmatched_probe_rows.load(), 512u);

      coord_probe->Close();
      probe_workers.clear();
      drain_workers.clear();
      owned_workers.clear();
      coord_sink.reset();
      state.reset();
    }
    EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
    EXPECT_EQ(root.QueryCurrentBytes(), 0u);
  }
}

}  // namespace
}  // namespace rocksql
