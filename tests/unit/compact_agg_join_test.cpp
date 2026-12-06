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

TEST(CompactAggJoinUnitTest, RowLayoutVectorHelpersAndOffsetTargetedTransfers) {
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
      LogicalType{TypeId::BOOLEAN},     LogicalType{TypeId::INT4},
      LogicalType{TypeId::INT8},        LogicalType{TypeId::FLOAT8},
      LogicalType{TypeId::NUMERIC, 18, 2}, LogicalType{TypeId::DATE},
      LogicalType{TypeId::TIMESTAMP},   LogicalType{TypeId::TIMESTAMPTZ},
      LogicalType{TypeId::INTERVAL},    LogicalType{TypeId::UUID},
      LogicalType{TypeId::TEXT},        LogicalType{TypeId::BYTEA},
      LogicalType{TypeId::JSONB},       LogicalType{TypeId::SQL_NULL},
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
    vecs[8].SetInterval(r, (r == 0) ? PgInterval{1, 0, 0} : PgInterval{0, 30, 0});
    vecs[9].SetUuid(r, uuid_val);
    vecs[10].SetText(r, "short");
    vecs[11].SetBytea(r, bytea_with_nul);
    vecs[12].SetJsonb(
        r, (r == 0)
               ? Value::ParseFromText(TypeId::JSONB, "{\"a\":1}")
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
  EXPECT_EQ(dst.data(12).GetJsonb(0),
            Value::ParseFromText(TypeId::JSONB, "{\"a\":1}")
                .value()
                .GetJsonb());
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
  ASSERT_TRUE(empty_layout.SerializeVectorTuple(empty_vecs, 0, &empty_ser).ok());
  EXPECT_TRUE(empty_ser.empty());
  DataChunk empty_dst;
  empty_dst.Initialize(empty_types, 1);
  ASSERT_TRUE(empty_layout.DeserializeRowToChunkAt(empty_ser, 0, 0, &empty_dst,
                                                   0, 0)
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

}  // namespace
}  // namespace rocksql
