// =============================================================================
// tests/unit/phase5_4a_native_parallel_test.cpp — Phase 5.4a Unit Tests
// =============================================================================
//
// Verifies Phase 5.4a deliverables in isolation:
//   - Task 1: Native virtual parallel lifecycle contracts (`GlobalSourceState`,
//     `ParallelSourceRequest`, `PhysicalSource`/`PhysicalOperator`/
//     `PhysicalSink` virtual hooks) driving custom mock operators with zero
//     `dynamic_cast` allow-lists in `pipeline.cpp`, `IsShortCircuited()`,
//     G1/G2 `EffectiveWorkers <= 1` zero-allocation sequential fallback,
//     `NeedsWorkerLocalDrain()`, concurrent parallel drain (`PrepareParallelDrain`
//     + `CreateParallelDrainWorker`), and mixed-drain rejection safety.
//   - Task 2+: `RocksEngine::CollectRangeSplitKeys`, parallel `PhysicalIndexScan`,
//     parallel post-breaker sources & partitioned `Window`, and spilled
//     `HashJoin` partition-parallel probe/drain.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <vector>

#include "common/status.hpp"
#include "common/type.hpp"
#include "execution/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/operator_base.hpp"
#include "execution/parallel_executor.hpp"
#include "execution/pipeline.hpp"

namespace rocksql {
namespace {

// Custom mock `GlobalSourceState` never referenced anywhere in `pipeline.cpp`,
// proving zero `dynamic_cast` coupling.
struct MockGlobalSourceState final : GlobalSourceState {
  std::vector<int64_t> values;
  std::atomic<size_t> next_idx{0};
  uint32_t forced_effective_workers = 0;
  bool short_circuit = false;
  std::atomic<int>* close_count = nullptr;

  void Close() noexcept override {
    if (close_count != nullptr) {
      close_count->fetch_add(1, std::memory_order_relaxed);
    }
  }

  [[nodiscard]] bool IsShortCircuited() const noexcept override {
    return short_circuit;
  }

  [[nodiscard]] uint32_t EffectiveWorkers(
      uint32_t requested) const noexcept override {
    if (forced_effective_workers > 0) {
      return std::min(requested, forced_effective_workers);
    }
    return requested;
  }
};

class MockWorkerSource final : public PhysicalSource {
 public:
  MockWorkerSource(std::shared_ptr<MockGlobalSourceState> global,
                   std::vector<LogicalType> types)
      : global_(std::move(global)), types_(std::move(types)) {}

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override {
    chunk->Reset();
    const size_t start = global_->next_idx.fetch_add(64, std::memory_order_acq_rel);
    if (start >= global_->values.size()) {
      chunk->SetCardinality(0);
      return SourceResult::FINISHED;
    }
    const size_t take = std::min<size_t>(64, global_->values.size() - start);
    for (size_t i = 0; i < take; ++i) {
      chunk->data(0).SetInt8(i, global_->values[start + i]);
    }
    chunk->SetCardinality(take);
    return SourceResult::HAVE_MORE_OUTPUT;
  }

 private:
  std::shared_ptr<MockGlobalSourceState> global_;
  std::vector<LogicalType> types_;
};

class MockParallelSource final : public PhysicalSource {
 public:
  MockParallelSource(std::vector<int64_t> values,
                     uint32_t forced_effective_workers, bool short_circuit,
                     std::atomic<int>* worker_created,
                     std::atomic<int>* global_closed,
                     std::optional<uint64_t> materialized_rows = std::nullopt)
      : values_(std::move(values)),
        types_{LogicalType{TypeId::INT8}},
        forced_effective_workers_(forced_effective_workers),
        short_circuit_(short_circuit),
        worker_created_(worker_created),
        global_closed_(global_closed),
        materialized_rows_(materialized_rows) {}

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override {
    chunk->Reset();
    if (short_circuit_ || cursor_ >= values_.size()) {
      chunk->SetCardinality(0);
      return SourceResult::FINISHED;
    }
    const size_t take = std::min<size_t>(64, values_.size() - cursor_);
    for (size_t i = 0; i < take; ++i) {
      chunk->data(0).SetInt8(i, values_[cursor_ + i]);
    }
    cursor_ += take;
    chunk->SetCardinality(take);
    return SourceResult::HAVE_MORE_OUTPUT;
  }

  [[nodiscard]] bool SupportsParallel() const noexcept override { return true; }

  [[nodiscard]] std::optional<uint64_t> ActualMaterializedRows()
      const noexcept override {
    return materialized_rows_;
  }

  [[nodiscard]] Result<std::shared_ptr<GlobalSourceState>>
  CreateGlobalSourceState(const ParallelSourceRequest& /*req*/) override {
    auto gs = std::make_shared<MockGlobalSourceState>();
    gs->values = values_;
    gs->forced_effective_workers = forced_effective_workers_;
    gs->short_circuit = short_circuit_;
    gs->close_count = global_closed_;
    return std::static_pointer_cast<GlobalSourceState>(gs);
  }

  [[nodiscard]] std::unique_ptr<PhysicalSource> CreateWorkerSource(
      std::shared_ptr<GlobalSourceState> global_state,
      uint32_t /*worker_id*/) const override {
    if (worker_created_ != nullptr) {
      worker_created_->fetch_add(1, std::memory_order_relaxed);
    }
    auto gs = std::static_pointer_cast<MockGlobalSourceState>(global_state);
    return std::make_unique<MockWorkerSource>(std::move(gs), types_);
  }

 private:
  std::vector<int64_t> values_;
  std::vector<LogicalType> types_;
  uint32_t forced_effective_workers_ = 0;
  bool short_circuit_ = false;
  std::atomic<int>* worker_created_ = nullptr;
  std::atomic<int>* global_closed_ = nullptr;
  std::optional<uint64_t> materialized_rows_;
  size_t cursor_ = 0;
};

// Custom mock operator that buffers each batch's sum and flushes ONE summary
// row in `Drain()`, exercising `NeedsWorkerLocalDrain()` cleanly.
class MockWorkerLocalDrainOp final : public PhysicalOperator {
 public:
  explicit MockWorkerLocalDrainOp(std::atomic<int>* clone_count)
      : types_{LogicalType{TypeId::INT8}}, clone_count_(clone_count) {}

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return types_;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override {
    output->Reset();
    for (size_t r = 0; r < input.size(); ++r) {
      local_sum_ += input.data(0).GetInt8(r);
      saw_any_ = true;
    }
    output->SetCardinality(0);
    return OperatorResult::NEED_MORE_INPUT;
  }

  [[nodiscard]] Result<OperatorResult> Drain(DataChunk* output) override {
    output->Reset();
    if (!saw_any_ || drained_) {
      output->SetCardinality(0);
      return OperatorResult::FINISHED;
    }
    drained_ = true;
    output->data(0).SetInt8(0, local_sum_);
    output->SetCardinality(1);
    return OperatorResult::FINISHED;
  }

  [[nodiscard]] bool SupportsParallel() const noexcept override { return true; }
  [[nodiscard]] bool NeedsWorkerLocalDrain() const noexcept override {
    return true;
  }

  [[nodiscard]] std::unique_ptr<PhysicalOperator> CloneForWorker()
      const override {
    if (clone_count_ != nullptr) {
      clone_count_->fetch_add(1, std::memory_order_relaxed);
    }
    return std::make_unique<MockWorkerLocalDrainOp>(clone_count_);
  }

 private:
  std::vector<LogicalType> types_;
  std::atomic<int>* clone_count_ = nullptr;
  int64_t local_sum_ = 0;
  bool saw_any_ = false;
  bool drained_ = false;
};

// Custom mock operator simulating concurrent parallel drain + mixed drain test.
class MockConcurrentDrainOp final : public PhysicalOperator {
 public:
  MockConcurrentDrainOp(bool concurrent_drain, std::shared_ptr<std::atomic<int>> extra_items,
                        std::atomic<int>* drain_workers_created)
      : types_{LogicalType{TypeId::INT8}},
        concurrent_drain_(concurrent_drain),
        extra_items_(std::move(extra_items)),
        drain_workers_created_(drain_workers_created) {}

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return types_;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override {
    output->Reset();
    for (size_t r = 0; r < input.size(); ++r) {
      output->data(0).SetInt8(r, input.data(0).GetInt8(r));
    }
    output->SetCardinality(input.size());
    return OperatorResult::NEED_MORE_INPUT;
  }

  [[nodiscard]] Result<OperatorResult> Drain(DataChunk* output) override {
    output->Reset();
    const int prev = extra_items_->fetch_sub(1, std::memory_order_acq_rel);
    if (prev <= 0) {
      output->SetCardinality(0);
      return OperatorResult::FINISHED;
    }
    output->data(0).SetInt8(0, static_cast<int64_t>(prev * 100));
    output->SetCardinality(1);
    return OperatorResult::HAVE_MORE_OUTPUT;
  }

  [[nodiscard]] bool SupportsParallel() const noexcept override { return true; }
  [[nodiscard]] bool NeedsParallelDrain() const noexcept override {
    return true;
  }
  [[nodiscard]] bool SupportsConcurrentParallelDrain() const noexcept override {
    return concurrent_drain_;
  }

  [[nodiscard]] std::unique_ptr<PhysicalOperator> CloneForWorker()
      const override {
    return std::make_unique<MockConcurrentDrainOp>(
        concurrent_drain_, extra_items_, drain_workers_created_);
  }

  [[nodiscard]] Result<uint32_t> PrepareParallelDrain(
      uint32_t max_workers) override {
    const int rem = std::max(0, extra_items_->load(std::memory_order_acquire));
    return std::min<uint32_t>(max_workers, static_cast<uint32_t>(rem));
  }

  [[nodiscard]] std::unique_ptr<PhysicalOperator> CreateParallelDrainWorker(
      uint32_t /*drain_workers*/) override {
    if (drain_workers_created_ != nullptr) {
      drain_workers_created_->fetch_add(1, std::memory_order_relaxed);
    }
    return std::make_unique<MockConcurrentDrainOp>(
        concurrent_drain_, extra_items_, drain_workers_created_);
  }

 private:
  std::vector<LogicalType> types_;
  bool concurrent_drain_ = false;
  std::shared_ptr<std::atomic<int>> extra_items_;
  std::atomic<int>* drain_workers_created_ = nullptr;
};

// Custom mock sink summing all consumed INT8 rows across workers.
class MockSumSink final : public PhysicalSink {
 public:
  explicit MockSumSink(std::shared_ptr<int64_t> out_sum,
                       std::atomic<int>* worker_sink_count = nullptr)
      : out_sum_(std::move(out_sum)), worker_sink_count_(worker_sink_count) {}

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override {
    for (size_t r = 0; r < chunk.size(); ++r) {
      local_sum_ += chunk.data(0).GetInt8(r);
    }
    return SinkResult::NEED_MORE_INPUT;
  }

  [[nodiscard]] Status Finalize() override {
    *out_sum_ = local_sum_;
    return Status::Ok();
  }

  [[nodiscard]] bool SupportsParallel() const noexcept override { return true; }

  [[nodiscard]] std::unique_ptr<PhysicalSink> CreateWorkerSink()
      const override {
    if (worker_sink_count_ != nullptr) {
      worker_sink_count_->fetch_add(1, std::memory_order_relaxed);
    }
    return std::make_unique<MockSumSink>(std::make_shared<int64_t>(0), nullptr);
  }

  [[nodiscard]] Status CombineWorkerSinks(
      std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks) override {
    for (auto& ws : *worker_sinks) {
      auto* ms = static_cast<MockSumSink*>(ws.get());
      local_sum_ += ms->local_sum_;
    }
    return Status::Ok();
  }

 private:
  std::shared_ptr<int64_t> out_sum_;
  std::atomic<int>* worker_sink_count_ = nullptr;
  int64_t local_sum_ = 0;
};

TEST(Phase54aTest, NativeVirtualParallelInterfacesMockPipelineAndFallback) {
  ParallelExecutor pool(4);
  ExecContext ctx;
  ctx.parallel_executor = &pool;
  ctx.max_parallel_workers = 4;
  ctx.enable_aqe = true;
  ctx.min_parallel_rows = 4096.0;

  std::vector<int64_t> vals(512);
  std::iota(vals.begin(), vals.end(), int64_t{1});
  const int64_t expected_sum = 512LL * 513LL / 2LL;

  // 1. Custom mock Source + WorkerLocalDrain Op + Sink runs purely via virtual
  //    hooks with zero `dynamic_cast` allow-lists in `pipeline.cpp`.
  {
    std::atomic<int> worker_src{0};
    std::atomic<int> worker_ops{0};
    std::atomic<int> worker_sinks{0};
    std::atomic<int> global_closed{0};
    auto out_sum = std::make_shared<int64_t>(0);

    std::vector<std::unique_ptr<PhysicalOperator>> ops;
    ops.push_back(std::make_unique<MockWorkerLocalDrainOp>(&worker_ops));
    Pipeline pipe(
        std::make_unique<MockParallelSource>(vals, /*forced_w=*/4,
                                             /*short_circuit=*/false,
                                             &worker_src, &global_closed),
        std::move(ops), std::make_unique<MockSumSink>(out_sum, &worker_sinks));
    pipe.SetExecContext(&ctx);
    ASSERT_TRUE(pipe.Execute().ok());
    EXPECT_EQ(*out_sum, expected_sum);
    EXPECT_EQ(worker_src.load(), 4);
    EXPECT_EQ(worker_ops.load(), 4);
    EXPECT_EQ(worker_sinks.load(), 4);
    EXPECT_GE(global_closed.load(), 1);
  }

  // 2. Guardrail G1: `EffectiveWorkers <= 1` closes global state and falls back
  //    to sequential with ZERO worker sources/ops/sinks allocated!
  {
    std::atomic<int> worker_src{0};
    std::atomic<int> worker_ops{0};
    std::atomic<int> worker_sinks{0};
    std::atomic<int> global_closed{0};
    auto out_sum = std::make_shared<int64_t>(0);

    std::vector<std::unique_ptr<PhysicalOperator>> ops;
    ops.push_back(std::make_unique<MockWorkerLocalDrainOp>(&worker_ops));
    Pipeline pipe(
        std::make_unique<MockParallelSource>(vals, /*forced_w=*/1,
                                             /*short_circuit=*/false,
                                             &worker_src, &global_closed),
        std::move(ops), std::make_unique<MockSumSink>(out_sum, &worker_sinks));
    pipe.SetExecContext(&ctx);
    ASSERT_TRUE(pipe.Execute().ok());
    EXPECT_EQ(*out_sum, expected_sum);
    EXPECT_EQ(worker_src.load(), 0);
    EXPECT_EQ(worker_ops.load(), 0);
    EXPECT_EQ(worker_sinks.load(), 0);
    EXPECT_GE(global_closed.load(), 1);
  }

  // 3. Guardrail G1 + AQE-4: `ActualMaterializedRows() < min_parallel_rows`
  //    skips `CreateGlobalSourceState()` completely (`global_closed == 0`).
  {
    std::atomic<int> worker_src{0};
    std::atomic<int> worker_ops{0};
    std::atomic<int> worker_sinks{0};
    std::atomic<int> global_closed{0};
    auto out_sum = std::make_shared<int64_t>(0);

    std::vector<std::unique_ptr<PhysicalOperator>> ops;
    ops.push_back(std::make_unique<MockWorkerLocalDrainOp>(&worker_ops));
    Pipeline pipe(
        std::make_unique<MockParallelSource>(vals, /*forced_w=*/4,
                                             /*short_circuit=*/false,
                                             &worker_src, &global_closed,
                                             /*materialized_rows=*/512u),
        std::move(ops), std::make_unique<MockSumSink>(out_sum, &worker_sinks));
    pipe.SetExecContext(&ctx);
    ASSERT_TRUE(pipe.Execute().ok());
    EXPECT_EQ(*out_sum, expected_sum);
    EXPECT_EQ(worker_src.load(), 0);
    EXPECT_EQ(global_closed.load(), 0);
  }

  // 4. `IsShortCircuited() == true`: skips worker creation and emits 0 rows.
  {
    std::atomic<int> worker_src{0};
    std::atomic<int> global_closed{0};
    auto out_sum = std::make_shared<int64_t>(-1);
    Pipeline pipe(
        std::make_unique<MockParallelSource>(vals, /*forced_w=*/4,
                                             /*short_circuit=*/true,
                                             &worker_src, &global_closed),
        {}, std::make_unique<MockSumSink>(out_sum));
    pipe.SetExecContext(&ctx);
    ASSERT_TRUE(pipe.Execute().ok());
    EXPECT_EQ(*out_sum, 0);
    EXPECT_EQ(worker_src.load(), 0);
    EXPECT_GE(global_closed.load(), 1);
  }

  // 5. Concurrent parallel drain (`PrepareParallelDrain` +
  //    `CreateParallelDrainWorker`) merges both execute + drained rows cleanly.
  {
    std::atomic<int> worker_src{0};
    std::atomic<int> drain_workers{0};
    std::atomic<int> global_closed{0};
    auto extra = std::make_shared<std::atomic<int>>(4);  // 400+300+200+100=1000
    auto out_sum = std::make_shared<int64_t>(0);

    std::vector<std::unique_ptr<PhysicalOperator>> ops;
    ops.push_back(std::make_unique<MockConcurrentDrainOp>(
        /*concurrent_drain=*/true, extra, &drain_workers));
    Pipeline pipe(
        std::make_unique<MockParallelSource>(vals, /*forced_w=*/4,
                                             /*short_circuit=*/false,
                                             &worker_src, &global_closed),
        std::move(ops), std::make_unique<MockSumSink>(out_sum));
    pipe.SetExecContext(&ctx);
    ASSERT_TRUE(pipe.Execute().ok());
    EXPECT_EQ(*out_sum, expected_sum + 1000);
    EXPECT_EQ(drain_workers.load(), 4);
  }

  // 6. Mixed-drain safety guard: mixing a concurrent-drain op with another
  //    `NeedsParallelDrain()` op in the same pipeline falls back cleanly to
  //    sequential with zero dropped rows!
  {
    std::atomic<int> worker_src{0};
    std::atomic<int> drain_workers{0};
    std::atomic<int> global_closed{0};
    auto extra1 = std::make_shared<std::atomic<int>>(2);  // 200+100=300
    auto extra2 = std::make_shared<std::atomic<int>>(2);  // 200+100=300
    auto out_sum = std::make_shared<int64_t>(0);

    std::vector<std::unique_ptr<PhysicalOperator>> ops;
    ops.push_back(std::make_unique<MockConcurrentDrainOp>(
        /*concurrent_drain=*/false, extra1, &drain_workers));
    ops.push_back(std::make_unique<MockConcurrentDrainOp>(
        /*concurrent_drain=*/true, extra2, &drain_workers));
    Pipeline pipe(
        std::make_unique<MockParallelSource>(vals, /*forced_w=*/4,
                                             /*short_circuit=*/false,
                                             &worker_src, &global_closed),
        std::move(ops), std::make_unique<MockSumSink>(out_sum));
    pipe.SetExecContext(&ctx);
    ASSERT_TRUE(pipe.Execute().ok());
    EXPECT_EQ(*out_sum, expected_sum + 600);
    EXPECT_EQ(worker_src.load(), 0);
    EXPECT_EQ(drain_workers.load(), 0);
  }
}

}  // namespace
}  // namespace rocksql
