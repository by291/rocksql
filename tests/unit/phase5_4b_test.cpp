// =============================================================================
// tests/unit/phase5_4b_test.cpp — Phase 5.4b Unit Tests
// =============================================================================
//
// Exercises all Phase 5.4b subsystems:
//   - Task 1: DRR fair `ParallelExecutor` (`NextFairKey` / `SubmitAsync`),
//             `TupleDataCollection::RebindTracker` & `GatherColumnsFromRowPtrs`,
//             and `PhysicalSink::CombineAndFinalizeParallel` native hook.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "common/type.hpp"
#include "execution/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/memory_manager.hpp"
#include "execution/operator_base.hpp"
#include "execution/parallel_executor.hpp"
#include "execution/pipeline.hpp"
#include "execution/tuple_data_collection.hpp"

namespace rocksql {
namespace {

// -----------------------------------------------------------------------------
// Task 1: DRR Fair ParallelExecutor, TupleDataCollection & CombineAndFinalizeParallel
// -----------------------------------------------------------------------------

TEST(Phase54bTest, ParallelExecutorDrrFairnessAndAsyncNonDeadlock) {
  ParallelExecutor pool(/*num_threads=*/2);

  const uint64_t key_heavy = pool.NextFairKey();
  const uint64_t key_short = pool.NextFairKey();
  ASSERT_NE(key_heavy, 0u);
  ASSERT_NE(key_short, 0u);
  ASSERT_NE(key_heavy, key_short);

  // Hold both worker threads briefly on an initial barrier so all heavy + short
  // tasks enter the DRR fair ring before the workers start draining them.
  std::mutex gate_mu;
  std::condition_variable gate_cv;
  bool gate_open = false;
  std::atomic<uint32_t> gate_arrived{0};

  for (int i = 0; i < 2; ++i) {
    ASSERT_TRUE(pool.SubmitAsync(pool.NextFairKey(), [&]() {
      gate_arrived.fetch_add(1, std::memory_order_acq_rel);
      std::unique_lock<std::mutex> lk(gate_mu);
      gate_cv.wait(lk, [&]() { return gate_open; });
    }));
  }

  while (gate_arrived.load(std::memory_order_acquire) < 2) {
    std::this_thread::yield();
  }

  constexpr uint32_t kHeavyTasks = 16;
  constexpr uint32_t kShortTasks = 4;

  std::atomic<uint32_t> heavy_done{0};
  std::atomic<uint32_t> short_done{0};
  std::atomic<uint32_t> heavy_done_when_short_finished{0};
  std::atomic<bool> nested_ran_inline{false};

  std::mutex done_mu;
  std::condition_variable done_cv;

  // Enqueue 16 slow tasks under `key_heavy` first.
  for (uint32_t i = 0; i < kHeavyTasks; ++i) {
    ASSERT_TRUE(pool.SubmitAsync(key_heavy, [&]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      if (heavy_done.fetch_add(1, std::memory_order_acq_rel) + 1 ==
          kHeavyTasks) {
        std::lock_guard<std::mutex> lk(done_mu);
        done_cv.notify_all();
      }
    }));
  }

  // Enqueue 4 short tasks under `key_short` AFTER all 16 heavy tasks.
  // Under FIFO they would wait until all 16 heavy tasks started; under DRR
  // round-robin they interleave immediately with `key_heavy`.
  for (uint32_t i = 0; i < kShortTasks; ++i) {
    ASSERT_TRUE(pool.SubmitAsync(key_short, [&, i]() {
      if (i == 0) {
        // Verify nested `RunParallel` inside a `SubmitAsync` worker executes
        // inline without self-deadlock.
        EXPECT_TRUE(ParallelExecutor::InParallelWorker());
        std::atomic<uint32_t> inner_calls{0};
        Status st = pool.RunParallel(4, nullptr, [&](uint32_t wid) {
          EXPECT_EQ(wid, 0u);
          inner_calls.fetch_add(1, std::memory_order_relaxed);
          return Status::Ok();
        });
        EXPECT_TRUE(st.ok());
        EXPECT_EQ(inner_calls.load(), 1u);
        nested_ran_inline.store(true, std::memory_order_release);
      }

      if (short_done.fetch_add(1, std::memory_order_acq_rel) + 1 ==
          kShortTasks) {
        heavy_done_when_short_finished.store(
            heavy_done.load(std::memory_order_acquire),
            std::memory_order_release);
        std::lock_guard<std::mutex> lk(done_mu);
        done_cv.notify_all();
      }
    }));
  }

  {
    std::lock_guard<std::mutex> lk(gate_mu);
    gate_open = true;
  }
  gate_cv.notify_all();

  {
    std::unique_lock<std::mutex> lk(done_mu);
    done_cv.wait(lk, [&]() {
      return heavy_done.load(std::memory_order_acquire) == kHeavyTasks &&
             short_done.load(std::memory_order_acquire) == kShortTasks;
    });
  }

  EXPECT_TRUE(nested_ran_inline.load(std::memory_order_acquire));
  // All 4 short tasks must finish well before the 16 heavy tasks complete.
  EXPECT_LT(heavy_done_when_short_finished.load(std::memory_order_acquire),
            kHeavyTasks - 2);

  // Submitting after `Stop()` must cleanly return `false`.
  pool.Stop();
  EXPECT_FALSE(pool.SubmitAsync(pool.NextFairKey(), []() {}));
}

TEST(Phase54bTest, TupleDataCollectionRebindTrackerAndGatherFromRowPtrs) {
  MemoryManager mgr(64ULL * 1024ULL * 1024ULL);
  MemoryTracker tracker_a(&mgr, 16ULL * 1024ULL * 1024ULL);
  MemoryTracker tracker_b(&mgr, 16ULL * 1024ULL * 1024ULL);

  std::vector<LogicalType> types = {
      LogicalType{TypeId::INT8},
      LogicalType{TypeId::TEXT},
  };

  {
    TupleDataCollection coll(types, &tracker_a);

    DataChunk in;
    in.Initialize(types, 256);
    for (size_t batch = 0; batch < 8; ++batch) {
      in.Reset();
      for (size_t r = 0; r < 256; ++r) {
        const int64_t v = static_cast<int64_t>(batch * 256 + r);
        in.data(0).SetInt8(r, v);
        in.data(1).SetText(r, "payload_long_string_" + std::to_string(v));
      }
      in.SetCardinality(256);
      coll.AppendChunk(in);
    }

    ASSERT_EQ(coll.RowCount(), 2048u);
    const uint64_t bytes = coll.ResidentBytes();
    ASSERT_GT(bytes, 0u);
    EXPECT_EQ(tracker_a.used_bytes(), bytes);
    EXPECT_EQ(tracker_b.used_bytes(), 0u);

    // Transfer tracked ownership from `tracker_a` to `tracker_b` with zero copy.
    coll.RebindTracker(&tracker_b);
    EXPECT_EQ(tracker_a.used_bytes(), 0u);
    EXPECT_EQ(tracker_b.used_bytes(), bytes);
    EXPECT_EQ(mgr.CurrentBytes(), bytes);

    // Verify `GatherColumnsFromRowPtrs` matches `GatherColumns`, including
    // `nullptr` sentinel entries emitting SQL NULLs.
    std::vector<const uint8_t*> ptrs = {
        coll.RowPtr(0),
        nullptr,
        coll.RowPtr(1023),
        coll.RowPtr(2047),
    };
    DataChunk out;
    out.Initialize(types, 4);
    TupleDataCollection::GatherColumnsFromRowPtrs(
        coll.layout(), ptrs, /*src_col_offset=*/0, /*col_count=*/2, &out,
        /*dst_row_offset=*/0, /*dst_col_offset=*/0);
    out.SetCardinality(4);

    EXPECT_FALSE(out.data(0).IsNull(0));
    EXPECT_EQ(out.data(0).GetInt8(0), 0);
    EXPECT_EQ(out.data(1).GetText(0), "payload_long_string_0");

    EXPECT_TRUE(out.data(0).IsNull(1));
    EXPECT_TRUE(out.data(1).IsNull(1));

    EXPECT_EQ(out.data(0).GetInt8(2), 1023);
    EXPECT_EQ(out.data(1).GetText(2), "payload_long_string_1023");

    EXPECT_EQ(out.data(0).GetInt8(3), 2047);
    EXPECT_EQ(out.data(1).GetText(3), "payload_long_string_2047");
  }

  EXPECT_EQ(tracker_a.used_bytes(), 0u);
  EXPECT_EQ(tracker_b.used_bytes(), 0u);
  EXPECT_EQ(mgr.CurrentBytes(), 0u);
}

// Minimal stub source and sink to verify `Pipeline::ExecuteParallel()` Step 7
// invokes `CombineAndFinalizeParallel` and bypasses sequential combine/finalize
// strictly when it returns `true`.
class StubParallelGlobalState final : public GlobalSourceState {
 public:
  explicit StubParallelGlobalState(uint32_t workers) : workers_(workers) {}

  [[nodiscard]] uint32_t EffectiveWorkers(
      uint32_t requested) const noexcept override {
    return std::min(requested, workers_);
  }

 private:
  uint32_t workers_;
};

class StubParallelWorkerSource final : public PhysicalSource {
 public:
  StubParallelWorkerSource(std::vector<LogicalType> types, uint32_t wid)
      : types_(std::move(types)), wid_(wid) {}

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override {
    chunk->Reset();
    if (done_) {
      return SourceResult::FINISHED;
    }
    done_ = true;
    chunk->data(0).SetInt8(0, static_cast<int64_t>(wid_ + 1));
    chunk->SetCardinality(1);
    return SourceResult::HAVE_MORE_OUTPUT;
  }

 private:
  std::vector<LogicalType> types_;
  uint32_t wid_;
  bool done_ = false;
};

class StubParallelSource final : public PhysicalSource {
 public:
  StubParallelSource() : types_{LogicalType{TypeId::INT8}} {}

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override {
    chunk->Reset();
    return SourceResult::FINISHED;
  }

  [[nodiscard]] bool SupportsParallel() const noexcept override { return true; }

  [[nodiscard]] Result<std::shared_ptr<GlobalSourceState>>
  CreateGlobalSourceState(const ParallelSourceRequest& req) override {
    return std::static_pointer_cast<GlobalSourceState>(
        std::make_shared<StubParallelGlobalState>(req.max_workers));
  }

  [[nodiscard]] std::unique_ptr<PhysicalSource> CreateWorkerSource(
      std::shared_ptr<GlobalSourceState> /*global_state*/,
      uint32_t worker_id) const override {
    return std::make_unique<StubParallelWorkerSource>(types_, worker_id);
  }

 private:
  std::vector<LogicalType> types_;
};

struct StubSinkCounters {
  int parallel_finalize_calls = 0;
  uint32_t last_effective_workers = 0;
  int combine_calls = 0;
  int finalize_calls = 0;
  int64_t sum = 0;
};

class StubParallelFinalizeSink final : public PhysicalSink {
 public:
  StubParallelFinalizeSink(bool handle_parallel_finalize,
                           StubSinkCounters* counters)
      : handle_parallel_finalize_(handle_parallel_finalize),
        counters_(counters) {}

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override {
    for (size_t r = 0; r < chunk.size(); ++r) {
      local_sum_ += chunk.data(0).GetInt8(r);
    }
    return SinkResult::NEED_MORE_INPUT;
  }

  [[nodiscard]] Status Finalize() override {
    if (counters_ != nullptr) {
      ++counters_->finalize_calls;
      counters_->sum = local_sum_;
    }
    return Status::Ok();
  }

  [[nodiscard]] bool SupportsParallel() const noexcept override { return true; }

  [[nodiscard]] std::unique_ptr<PhysicalSink> CreateWorkerSink() const override {
    return std::make_unique<StubParallelFinalizeSink>(false, nullptr);
  }

  [[nodiscard]] Status CombineWorkerSinks(
      std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks) override {
    if (counters_ != nullptr) {
      ++counters_->combine_calls;
    }
    for (auto& ws : *worker_sinks) {
      auto* s = static_cast<StubParallelFinalizeSink*>(ws.get());
      local_sum_ += s->local_sum_;
    }
    return Status::Ok();
  }

  [[nodiscard]] Result<bool> CombineAndFinalizeParallel(
      std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks,
      uint32_t effective_workers) override {
    if (counters_ != nullptr) {
      ++counters_->parallel_finalize_calls;
      counters_->last_effective_workers = effective_workers;
    }
    if (!handle_parallel_finalize_) {
      return false;
    }
    for (auto& ws : *worker_sinks) {
      auto* s = static_cast<StubParallelFinalizeSink*>(ws.get());
      local_sum_ += s->local_sum_;
    }
    if (counters_ != nullptr) {
      counters_->sum = local_sum_;
    }
    return true;
  }

 private:
  bool handle_parallel_finalize_ = false;
  StubSinkCounters* counters_ = nullptr;
  int64_t local_sum_ = 0;
};

TEST(Phase54bTest, PipelineCallsCombineAndFinalizeParallelHook) {
  ParallelExecutor pool(/*num_threads=*/4);

  auto run_case = [&](bool handle_parallel) -> StubSinkCounters {
    auto ctx = std::make_shared<ExecContext>();
    ctx->parallel_executor = &pool;
    ctx->max_parallel_workers = 4;

    StubSinkCounters counters;
    Pipeline pipe(
        std::make_unique<StubParallelSource>(), {},
        std::make_unique<StubParallelFinalizeSink>(handle_parallel, &counters));
    pipe.SetOwnedExecContext(ctx);
    Status st = pipe.Execute();
    EXPECT_TRUE(st.ok()) << st.message();
    return counters;
  };

  // Case 1: Hook returns `true` -> skips sequential Combine + Finalize.
  {
    StubSinkCounters c = run_case(/*handle_parallel=*/true);
    EXPECT_EQ(c.parallel_finalize_calls, 1);
    EXPECT_EQ(c.last_effective_workers, 4u);
    EXPECT_EQ(c.combine_calls, 0);
    EXPECT_EQ(c.finalize_calls, 0);
    EXPECT_EQ(c.sum, 1 + 2 + 3 + 4);
  }

  // Case 2: Hook returns `false` -> falls back cleanly to Combine + Finalize.
  {
    StubSinkCounters c = run_case(/*handle_parallel=*/false);
    EXPECT_EQ(c.parallel_finalize_calls, 1);
    EXPECT_EQ(c.last_effective_workers, 4u);
    EXPECT_EQ(c.combine_calls, 1);
    EXPECT_EQ(c.finalize_calls, 1);
    EXPECT_EQ(c.sum, 1 + 2 + 3 + 4);
  }
}

}  // namespace
}  // namespace rocksql
