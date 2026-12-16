// =============================================================================
// tests/unit/table_func_ext_test.cpp — Extended TableFunction Contract Tests
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/operators/scan_operators.hpp"
#include "execution/pipeline.hpp"
#include "function/function_context.hpp"
#include "function/table_function.hpp"
#include "plan/physical_plan.hpp"
#include "runtime/memory_pool.hpp"

namespace rocksql {
namespace {

struct SharedTestBindData final : public TableFuncBindData {
  uint64_t reserve_bytes = 0;
  int total_batches = 0;
  std::vector<uint8_t>* observed_proj_out = nullptr;
  bool* destroyed_flag = nullptr;
};

struct TrackingTableFuncState final : public TableFuncState {
  explicit TrackingTableFuncState(OperatorMemoryPool* pool,
                                  uint64_t reserve_bytes, int total_batches,
                                  std::vector<uint8_t> observed_proj,
                                  bool* state_destroyed_flag)
      : reservation(pool),
        remaining_batches(total_batches),
        projected(std::move(observed_proj)),
        destroyed_flag(state_destroyed_flag) {
    reserved_status = reservation.TryAdd(reserve_bytes);
  }

  ~TrackingTableFuncState() override {
    if (destroyed_flag != nullptr) {
      *destroyed_flag = true;
    }
  }

  [[nodiscard]] std::string FormatTelemetry() const override {
    return "custom_key=42";
  }

  TrackedReservation reservation;
  Status reserved_status = Status::Ok();
  int remaining_batches = 0;
  std::vector<uint8_t> projected;
  bool* destroyed_flag = nullptr;
};

TableFunction MakeTestTableFunc() {
  TableFunction fn;
  fn.name = "test_tracked_tvf";
  fn.min_args = 0;
  fn.max_args = 0;
  fn.resolve = [](const TableFunction&,
                  const FunctionBindInput&) -> Result<TableFuncResolveResult> {
    return TableFuncResolveResult{};
  };
  fn.init = [](const TableFunction&, const std::vector<Value>&,
               const TableFuncBindData* raw_bind,
               const std::vector<LogicalType>&, const FunctionContext* ctx)
      -> Result<std::unique_ptr<TableFuncState>> {
    const auto* bd = static_cast<const SharedTestBindData*>(raw_bind);
    if (ctx == nullptr || ctx->operator_pool == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR, "missing operator_pool");
    }
    std::vector<uint8_t> proj(ctx->projected_columns.begin(),
                              ctx->projected_columns.end());
    if (bd->observed_proj_out != nullptr) {
      *bd->observed_proj_out = proj;
    }
    auto st = std::make_unique<TrackingTableFuncState>(
        ctx->operator_pool, bd->reserve_bytes, bd->total_batches,
        std::move(proj), bd->destroyed_flag);
    if (!st->reserved_status.ok()) {
      return st->reserved_status;
    }
    return std::unique_ptr<TableFuncState>(std::move(st));
  };
  fn.scan = [](TableFuncState* raw_state, DataChunk* chunk) -> Result<bool> {
    auto* st = static_cast<TrackingTableFuncState*>(raw_state);
    if (st->remaining_batches <= 0) {
      return false;
    }
    --st->remaining_batches;
    chunk->SetCardinality(1);
    chunk->data(0).SetValue(0, Value::MakeInt8(1));
    return true;
  };
  return fn;
}

TEST(TableFuncExtTest, OperatorMemoryPoolTrackingAndOomEnforcement) {
  RootMemoryPool root(/*max_query_memory_bytes=*/4ULL * 1024 * 1024);
  ExecContext exec_ctx;
  exec_ctx.services.memory_pool = &root;
  exec_ctx.config.work_mem_bytes = 64ULL * 1024;

  TableFunction fn = MakeTestTableFunc();
  PhysicalTableFuncNode plan_node(
      &fn, {}, nullptr, {ColumnSchema{"c", LogicalType{TypeId::INT8}}});
  detail::PipelineTelemetryTable tel;
  tel.Register(&plan_node);

  // Case 1: Fits within memory pool -> tracks bytes, reports peak + note,
  // releases cleanly to 0 on destruction.
  {
    auto bd = std::make_shared<SharedTestBindData>();
    bd->reserve_bytes = 16ULL * 1024;
    bd->total_batches = 1;
    PhysicalTableFuncSource src(&fn, {}, bd, {LogicalType{TypeId::INT8}},
                                &exec_ctx, {}, &tel, &plan_node);
    DataChunk chunk;
    chunk.Initialize(std::vector<LogicalType>{LogicalType{TypeId::INT8}}, 4);
    auto r1 = src.GetData(&chunk);
    ASSERT_TRUE(r1.ok()) << r1.status().message();
    EXPECT_EQ(r1.value(), SourceResult::HAVE_MORE_OUTPUT);
    EXPECT_EQ(root.QueryCurrentBytes(), 16ULL * 1024);

    auto r2 = src.GetData(&chunk);
    ASSERT_TRUE(r2.ok()) << r2.status().message();
    EXPECT_EQ(r2.value(), SourceResult::FINISHED);
  }
  EXPECT_EQ(root.QueryCurrentBytes(), 0u);
  ASSERT_EQ(tel.records.size(), 1u);
  EXPECT_EQ(tel.records[0].peak_memory_bytes, 16ULL * 1024);
  EXPECT_EQ(tel.records[0].custom_note, "custom_key=42");

  // Case 2: Reservation exceeding per-operator `work_mem_bytes` (even when
  // well below the 4 MiB global cap) returns 53200 OUT_OF_MEMORY.
  {
    ExecContext bounded_ctx = exec_ctx;
    bounded_ctx.config.work_mem_bytes = 64ULL * 1024;  // 64 KiB < 4 MiB global

    auto bd = std::make_shared<SharedTestBindData>();
    bd->reserve_bytes = 128ULL * 1024;  // > 64 KiB work_mem, < 4 MiB global
    bd->total_batches = 1;
    PhysicalTableFuncSource src(&fn, {}, bd, {LogicalType{TypeId::INT8}},
                                &bounded_ctx, {}, &tel, &plan_node);
    DataChunk chunk;
    chunk.Initialize(std::vector<LogicalType>{LogicalType{TypeId::INT8}}, 4);
    auto r = src.GetData(&chunk);
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().sql_state(), SqlState::OUT_OF_MEMORY);
  }
  EXPECT_EQ(root.QueryCurrentBytes(), 0u);

  // Case 3: Reservation exceeding global cap returns 53200 OUT_OF_MEMORY.
  {
    ExecContext large_wm_ctx = exec_ctx;
    large_wm_ctx.config.work_mem_bytes = 16ULL * 1024 * 1024;  // > 4 MiB global

    auto bd = std::make_shared<SharedTestBindData>();
    bd->reserve_bytes = 8ULL * 1024 * 1024;  // > 4 MiB global cap
    bd->total_batches = 1;
    PhysicalTableFuncSource src(&fn, {}, bd, {LogicalType{TypeId::INT8}},
                                &large_wm_ctx, {}, &tel, &plan_node);
    DataChunk chunk;
    chunk.Initialize(std::vector<LogicalType>{LogicalType{TypeId::INT8}}, 4);
    auto r = src.GetData(&chunk);
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().sql_state(), SqlState::OUT_OF_MEMORY);
  }
  EXPECT_EQ(root.QueryCurrentBytes(), 0u);
}

TEST(TableFuncExtTest, CloseFlushesTelemetryAndDestroysStateBeforeDestructor) {
  RootMemoryPool root(/*max_query_memory_bytes=*/4ULL * 1024 * 1024);
  ExecContext exec_ctx;
  exec_ctx.services.memory_pool = &root;
  exec_ctx.config.work_mem_bytes = 1ULL * 1024 * 1024;

  std::vector<uint8_t> observed_proj;
  bool state_destroyed = false;
  TableFunction fn = MakeTestTableFunc();
  PhysicalTableFuncNode plan_node(
      &fn, {}, nullptr, {ColumnSchema{"c", LogicalType{TypeId::INT8}}});
  detail::PipelineTelemetryTable tel;
  tel.Register(&plan_node);

  {
    auto bd = std::make_shared<SharedTestBindData>();
    bd->reserve_bytes = 8ULL * 1024;
    bd->total_batches = 5;  // Simulate early LIMIT 1 stopping after batch 1.
    bd->observed_proj_out = &observed_proj;
    bd->destroyed_flag = &state_destroyed;

    const std::vector<uint8_t> proj_mask = {1, 0, 1};
    PhysicalTableFuncSource src(&fn, {}, bd, {LogicalType{TypeId::INT8}},
                                &exec_ctx, proj_mask, &tel, &plan_node);
    DataChunk chunk;
    chunk.Initialize(std::vector<LogicalType>{LogicalType{TypeId::INT8}}, 4);
    auto r1 = src.GetData(&chunk);
    ASSERT_TRUE(r1.ok()) << r1.status().message();
    EXPECT_EQ(r1.value(), SourceResult::HAVE_MORE_OUTPUT);

    // `Pipeline::Execute()` / `Pipeline::CloseStream()` invoke `Close()` while
    // `PhysicalTableFuncSource` is still owned by `PipelineExecutor`, BEFORE
    // `EXPLAIN (ANALYZE, BUFFERS)` reads `PipelineTelemetryTable`.
    src.Close();

    EXPECT_TRUE(state_destroyed);
    EXPECT_EQ(root.QueryCurrentBytes(), 0u);
    EXPECT_EQ(observed_proj, (std::vector<uint8_t>{1, 0, 1}));
    ASSERT_EQ(tel.records.size(), 1u);
    EXPECT_EQ(tel.records[0].peak_memory_bytes, 8ULL * 1024);
    EXPECT_EQ(tel.records[0].custom_note, "custom_key=42");
  }

  // Destructor after `Close()` must be idempotent.
  EXPECT_EQ(root.QueryCurrentBytes(), 0u);
  ASSERT_EQ(tel.records.size(), 1u);
  EXPECT_EQ(tel.records[0].peak_memory_bytes, 8ULL * 1024);
  EXPECT_EQ(tel.records[0].custom_note, "custom_key=42");
}

TEST(TableFuncExtTest, WithOrdinalityAppendsSequentialInt8AndSlicesProjection) {
  RootMemoryPool root(/*max_query_memory_bytes=*/4ULL * 1024 * 1024);
  ExecContext exec_ctx;
  exec_ctx.services.memory_pool = &root;
  exec_ctx.config.work_mem_bytes = 1ULL * 1024 * 1024;

  std::vector<uint8_t> observed_proj;
  bool state_destroyed = false;
  TableFunction fn = MakeTestTableFunc();
  auto bd = std::make_shared<SharedTestBindData>();
  bd->reserve_bytes = 1024u;
  bd->total_batches = 3;
  bd->observed_proj_out = &observed_proj;
  bd->destroyed_flag = &state_destroyed;

  // Base function produces 1 column (INT8); `with_ordinality = true` appends
  // trailing INT8 ordinality column. Projection mask has 2 entries; the
  // underlying function must receive only the prefix `[1]`.
  const std::vector<LogicalType> out_types = {LogicalType{TypeId::INT8},
                                              LogicalType{TypeId::INT8}};
  const std::vector<uint8_t> proj_mask = {1, 1};

  PhysicalTableFuncSource src(&fn, {}, bd, out_types, &exec_ctx, proj_mask,
                              nullptr, nullptr, /*with_ordinality=*/true);
  DataChunk chunk;
  chunk.Initialize(out_types, 4);

  for (int64_t expected_ord = 1; expected_ord <= 3; ++expected_ord) {
    auto r = src.GetData(&chunk);
    ASSERT_TRUE(r.ok()) << r.status().message();
    ASSERT_EQ(r.value(), SourceResult::HAVE_MORE_OUTPUT);
    ASSERT_EQ(chunk.size(), 1u);
    EXPECT_EQ(chunk.data(0).GetInt8(0), 1);
    EXPECT_EQ(chunk.data(1).GetInt8(0), expected_ord);
  }

  auto eof = src.GetData(&chunk);
  ASSERT_TRUE(eof.ok());
  EXPECT_EQ(eof.value(), SourceResult::FINISHED);
  EXPECT_EQ(observed_proj, (std::vector<uint8_t>{1}));

  src.Close();
  EXPECT_TRUE(state_destroyed);
  EXPECT_EQ(root.QueryCurrentBytes(), 0u);
}

}  // namespace
}  // namespace rocksql
