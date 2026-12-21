// =============================================================================
// tests/unit/radix_dag_gather_parallel_test.cpp — Radix Finalize & DAG Scheduler Unit Tests
// =============================================================================
//
// Exercises all subsystems:
//   - DRR fair `CooperativeScheduler` (`NextFairKey` / `SubmitAsync`),
//             `TupleDataCollection::RebindTracker` & `GatherColumnsFromRowPtrs`,
//             and `PhysicalSink::CombineAndFinalizeParallel` native hook.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr.hpp"
#include "binder/bound_stmt.hpp"
#include "common/types/type.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/operator_base.hpp"
#include "execution/operators/hash_agg_distinct_operators.hpp"
#include "execution/operators/join_operators.hpp"
#include "execution/operators/scan_operators.hpp"
#include "execution/operators/sort_topn_operators.hpp"
#include "execution/pipeline.hpp"
#include "execution/scan/range_split.hpp"
#include "function/function_registry.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/tuple_data_collection.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/rocks_engine_test_access.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

// -----------------------------------------------------------------------------
// DRR Fair CooperativeScheduler, TupleDataCollection & CombineAndFinalizeParallel
// -----------------------------------------------------------------------------

TEST(RadixDagGatherParallelTest,
     CooperativeSchedulerDrrFairnessAndAsyncNonDeadlock) {
  CooperativeScheduler pool(CooperativeSchedulerConfig{
      .compute_cores = 2, .olap_max_cores = 2, .lazy_start = false});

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
    ASSERT_TRUE(
        pool.SubmitAsync(WorkloadTier::L2_OLAP, pool.NextFairKey(), [&]() {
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
    ASSERT_TRUE(pool.SubmitAsync(WorkloadTier::L2_OLAP, key_heavy, [&]() {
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
    ASSERT_TRUE(pool.SubmitAsync(WorkloadTier::L2_OLAP, key_short, [&, i]() {
      if (i == 0) {
        // Verify nested `RunParallel` inside a `SubmitAsync` worker executes
        // inline without self-deadlock.
        EXPECT_TRUE(CooperativeScheduler::InParallelWorker());
        std::atomic<uint32_t> inner_calls{0};
        Status st = pool.RunParallel(
            4, WorkloadTier::L2_OLAP, nullptr, [&](uint32_t wid) {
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
  EXPECT_FALSE(
      pool.SubmitAsync(WorkloadTier::L2_OLAP, pool.NextFairKey(), []() {}));
}

TEST(RadixDagGatherParallelTest,
     TupleDataCollectionRebindTrackerAndGatherFromRowPtrs) {
  RootMemoryPool mgr(64ULL * 1024ULL * 1024ULL);
  OperatorMemoryPool tracker_a(&mgr, 16ULL * 1024ULL * 1024ULL,
                               /*is_spillable=*/true);
  OperatorMemoryPool tracker_b(&mgr, 16ULL * 1024ULL * 1024ULL,
                               /*is_spillable=*/true);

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
    EXPECT_EQ(tracker_a.UsedBytes(), bytes);
    EXPECT_EQ(tracker_b.UsedBytes(), 0u);

    // Transfer tracked ownership from `tracker_a` to `tracker_b` with zero copy.
    coll.RebindTracker(&tracker_b);
    EXPECT_EQ(tracker_a.UsedBytes(), 0u);
    EXPECT_EQ(tracker_b.UsedBytes(), bytes);
    EXPECT_EQ(mgr.QueryCurrentBytes(), bytes);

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

  EXPECT_EQ(tracker_a.UsedBytes(), 0u);
  EXPECT_EQ(tracker_b.UsedBytes(), 0u);
  EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);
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

  [[nodiscard]] std::unique_ptr<PhysicalSink> CreateWorkerSink()
      const override {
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

TEST(RadixDagGatherParallelTest, PipelineCallsCombineAndFinalizeParallelHook) {
  CooperativeScheduler pool(CooperativeSchedulerConfig{
      .compute_cores = 4, .olap_max_cores = 4, .lazy_start = false});

  auto run_case = [&](bool handle_parallel) -> StubSinkCounters {
    auto ctx = std::make_shared<ExecContext>();
    ctx->services.scheduler = &pool;
    ctx->config.max_parallel_workers = 4;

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

// -----------------------------------------------------------------------------
// Task 2: Prefix-Free ComputeMidpointKey & DynamicRangeQueue Work-Stealing
// -----------------------------------------------------------------------------

namespace {

// Verifies the `TxnIterator` prefix-free safety invariant: every proper prefix
// `mid[0 .. len)` (`len < mid.size()`) must be a proper prefix of `lo` or `hi`.
bool IsPrefixFreeRelativeToBounds(std::string_view lo, std::string_view hi,
                                  std::string_view mid) {
  for (size_t len = 1; len < mid.size(); ++len) {
    const std::string_view p = mid.substr(0, len);
    const bool pref_lo = (len < lo.size() && lo.substr(0, len) == p);
    const bool pref_hi = (len < hi.size() && hi.substr(0, len) == p);
    if (!pref_lo && !pref_hi) {
      return false;
    }
  }
  return true;
}

std::filesystem::path MakeTempTestDir(const std::string& tag) {
  static std::atomic<uint64_t> seq{0};
  const auto dir =
      std::filesystem::temp_directory_path() /
      ("rocksql_p54b_" + tag + "_" + std::to_string(seq.fetch_add(1)));
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

}  // namespace

TEST(RadixDagGatherParallelTest, ComputeMidpointKeyPrefixFreeAndEdgeCases) {
  // Reversed / equal / empty-hi bounds must return nullopt.
  EXPECT_FALSE(ComputeMidpointKey("abc", "abc").has_value());
  EXPECT_FALSE(ComputeMidpointKey("abd", "abc").has_value());
  EXPECT_FALSE(ComputeMidpointKey("a", "").has_value());

  // Case A (b - a >= 2): interior single-byte midpoint.
  {
    const std::string lo("\x00\x00\x00\x01\x10", 5);
    const std::string hi("\x00\x00\x00\x01\x30", 5);
    auto mid = ComputeMidpointKey(lo, hi);
    ASSERT_TRUE(mid.has_value());
    EXPECT_EQ(*mid, std::string("\x00\x00\x00\x01\x20", 5));
    EXPECT_LT(lo, *mid);
    EXPECT_LT(*mid, hi);
    EXPECT_TRUE(IsPrefixFreeRelativeToBounds(lo, hi, *mid));
  }

  // Case A1 (b - a == 1, lo has trailing byte < 0xFF).
  {
    const std::string lo("\x01\x10\x40", 3);
    const std::string hi("\x01\x11\x00", 3);
    auto mid = ComputeMidpointKey(lo, hi);
    ASSERT_TRUE(mid.has_value());
    EXPECT_LT(lo, *mid);
    EXPECT_LT(*mid, hi);
    EXPECT_TRUE(IsPrefixFreeRelativeToBounds(lo, hi, *mid));
  }

  // Case A2 (b - a == 1, lo tail is all 0xFF, hi has trailing byte > 0x00).
  {
    const std::string lo("\x01\x10\xFF\xFF", 4);
    const std::string hi("\x01\x11\x00\x80", 4);
    auto mid = ComputeMidpointKey(lo, hi);
    ASSERT_TRUE(mid.has_value());
    EXPECT_LT(lo, *mid);
    EXPECT_LT(*mid, hi);
    EXPECT_TRUE(IsPrefixFreeRelativeToBounds(lo, hi, *mid));
  }

  // Case A3 (adjacent fixed-width keys Key(id=1) vs Key(id=2)): MUST return
  // nullopt instead of appending `\x80` (which would violate `TxnIterator`'s
  // prefix-free `iterate_upper_bound` invariant and silently drop `Key(1)`).
  {
    const std::string lo("\x00\x00\x00\x01\x80\x00\x00\x01", 8);
    const std::string hi("\x00\x00\x00\x01\x80\x00\x00\x02", 8);
    EXPECT_FALSE(ComputeMidpointKey(lo, hi).has_value());
  }

  // Case B (strict prefix `lo` vs longer `hi`, e.g. table prefix vs key).
  {
    const std::string lo("\x00\x00\x00\x01", 4);
    const std::string hi("\x00\x00\x00\x01\x80\x00\x01\x00", 8);
    auto mid = ComputeMidpointKey(lo, hi);
    ASSERT_TRUE(mid.has_value());
    EXPECT_LT(lo, *mid);
    EXPECT_LT(*mid, hi);
    EXPECT_TRUE(IsPrefixFreeRelativeToBounds(lo, hi, *mid));
  }
  {
    // Strict prefix with all-zero tail in `hi`: no safe interior split.
    const std::string lo("\x00\x01", 2);
    const std::string hi("\x00\x01\x00\x00", 4);
    EXPECT_FALSE(ComputeMidpointKey(lo, hi).has_value());
  }

  // Randomized fuzz across 1,000 byte-string pairs.
  std::mt19937 rng(0x54B02026u);
  std::uniform_int_distribution<int> len_dist(1, 16);
  std::uniform_int_distribution<int> byte_dist(0, 255);

  for (int iter = 0; iter < 1000; ++iter) {
    auto gen = [&]() {
      std::string s(static_cast<size_t>(len_dist(rng)), '\0');
      for (char& ch : s) {
        ch = static_cast<char>(byte_dist(rng));
      }
      return s;
    };
    std::string a = gen();
    std::string b = gen();
    if (a > b) {
      std::swap(a, b);
    }
    auto mid = ComputeMidpointKey(a, b);
    if (mid.has_value()) {
      ASSERT_LT(a, *mid);
      ASSERT_LT(*mid, b);
      ASSERT_TRUE(IsPrefixFreeRelativeToBounds(a, b, *mid));
    }
  }
}

TEST(RadixDagGatherParallelTest,
     DynamicRangeQueueSkewWorkStealingAndNoWaitMode) {
  // Part A: `allow_wait = true` — 1 hot range `[0, 10000)` + 3 empty ranges;
  // idle workers must trigger dynamic splits and steal disjoint sub-ranges.
  {
    auto encode_key = [](uint32_t v) -> std::string {
      std::string k(4, '\0');
      k[0] = static_cast<char>((v >> 24) & 0xFF);
      k[1] = static_cast<char>((v >> 16) & 0xFF);
      k[2] = static_cast<char>((v >> 8) & 0xFF);
      k[3] = static_cast<char>(v & 0xFF);
      return k;
    };

    DynamicRangeQueue queue;
    std::vector<KeyRange> initial = {
        KeyRange{encode_key(0), encode_key(10000)},
        KeyRange{encode_key(10000), encode_key(10001)},
        KeyRange{encode_key(10001), encode_key(10002)},
        KeyRange{encode_key(10002), encode_key(10003)},
    };
    queue.Init(std::move(initial), /*effective_workers=*/4,
               /*allow_wait=*/true, /*exec_ctx=*/nullptr);

    // Track exact coverage of every integer key in `[0, 10000)`.
    std::vector<std::atomic<uint32_t>> seen(10000);
    for (auto& a : seen) {
      a.store(0, std::memory_order_relaxed);
    }
    std::atomic<uint32_t> workers_with_work{0};

    CooperativeScheduler pool(CooperativeSchedulerConfig{
        .compute_cores = 4, .olap_max_cores = 4, .lazy_start = false});
    Status st = pool.RunParallel(
        4, WorkloadTier::L2_OLAP, nullptr, [&](uint32_t wid) -> Status {
          uint64_t local_processed = 0;
          KeyRange rng;
          while (queue.ClaimRange(wid, &rng)) {
            std::string local_end = rng.end_key;
            auto decode_be = [](const std::string& s) -> uint32_t {
              uint32_t v = 0;
              for (size_t i = 0; i < 4; ++i) {
                v = (v << 8) | (i < s.size() ? static_cast<uint8_t>(s[i]) : 0u);
              }
              return v;
            };

            uint32_t cur = decode_be(rng.start_key);
            uint64_t rows_in_range = 0;

            while (cur < 10000) {
              const std::string cur_key = encode_key(cur);
              if (cur_key >= local_end) {
                break;
              }
              seen[cur].fetch_add(1, std::memory_order_relaxed);
              ++cur;
              ++rows_in_range;
              ++local_processed;

              if ((rows_in_range % 1024) == 0 && cur < 10000) {
                const std::string next_key = encode_key(cur);
                if (next_key < local_end) {
                  queue.MaybeSplitActive(wid, next_key, &local_end,
                                         rows_in_range);
                }
              }
            }
            queue.MarkWorkerInactive(wid);
          }

          if (local_processed > 0) {
            workers_with_work.fetch_add(1, std::memory_order_relaxed);
          }
          return Status::Ok();
        });
    ASSERT_TRUE(st.ok()) << st.message();

    // Every key `[0, 10000)` processed strictly once; multiple workers helped.
    for (uint32_t i = 0; i < 10000; ++i) {
      ASSERT_EQ(seen[i].load(std::memory_order_relaxed), 1u) << "key=" << i;
    }
    EXPECT_GE(workers_with_work.load(), 2u);
  }

  // Part B: `allow_wait = false` (streaming Gather mode) — idle thief MUST NOT
  // block even while worker 0 stays active on a range.
  {
    DynamicRangeQueue queue;
    queue.Init({KeyRange{"a000", "z999"}}, /*effective_workers=*/2,
               /*allow_wait=*/false, /*exec_ctx=*/nullptr);

    KeyRange w0_rng;
    ASSERT_TRUE(queue.ClaimRange(/*worker_id=*/0, &w0_rng));

    KeyRange w1_rng;
    const auto t0 = std::chrono::steady_clock::now();
    EXPECT_FALSE(queue.ClaimRange(/*worker_id=*/1, &w1_rng));
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0)
            .count();
    EXPECT_LT(elapsed_ms, 50);

    queue.MarkWorkerInactive(0);
    queue.Close();
  }
}

TEST(RadixDagGatherParallelTest,
     ParallelSeqScanAndIndexScanDynamicSplitPrefixFreeParity) {
  const auto dir = MakeTempTestDir("scan_split_parity");
  DbConfig cfg;
  cfg.data_dir = dir.string();

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  ASSERT_TRUE(RocksEngineTestAccess::Db(db->engine())
                  ->SetOptions(RocksEngineTestAccess::CfData(db->engine()),
                               {{"disable_auto_compactions", "true"}})
                  .ok());
  std::optional<Session> sess_opt;
  sess_opt.emplace(db.get());
  Session& sess = *sess_opt;

  ASSERT_TRUE(
      sess.Execute(
              "CREATE TABLE t_int (id INT PRIMARY KEY, grp INT, payload TEXT)")
          .ok());
  ASSERT_TRUE(sess.Execute("CREATE INDEX idx_t_int_grp ON t_int (grp)").ok());
  ASSERT_TRUE(
      sess.Execute("CREATE TABLE t_txt (k TEXT PRIMARY KEY, v INT)").ok());

  rocksdb::FlushOptions flush_opts;
  for (int b = 0; b < 4; ++b) {
    const int lo = b * 1500 + 1;
    const int hi = (b + 1) * 1500;
    ASSERT_TRUE(
        sess.Execute("INSERT INTO t_int SELECT g, g % 100, 'p_' || g::TEXT "
                     "FROM generate_series(" +
                     std::to_string(lo) + ", " + std::to_string(hi) + ") AS g")
            .ok());
    ASSERT_TRUE(
        RocksEngineTestAccess::Db(db->engine())
            ->Flush(flush_opts, RocksEngineTestAccess::CfData(db->engine()))
            .ok());
    ASSERT_TRUE(
        sess.Execute(
                "INSERT INTO t_txt SELECT 'key_' || lpad(g::TEXT, 6, '0'), g "
                "FROM generate_series(" +
                std::to_string(lo) + ", " + std::to_string(hi) + ") AS g")
            .ok());
    ASSERT_TRUE(
        RocksEngineTestAccess::Db(db->engine())
            ->Flush(flush_opts, RocksEngineTestAccess::CfData(db->engine()))
            .ok());
  }

  ASSERT_TRUE(sess.Execute("ANALYZE t_int").ok());
  ASSERT_TRUE(sess.Execute("ANALYZE t_txt").ok());

  auto query_one = [&](const std::string& sql,
                       int workers) -> std::vector<Value> {
    EXPECT_TRUE(sess.Execute("SET max_parallel_workers_per_gather = " +
                             std::to_string(workers))
                    .ok());
    auto res = sess.Execute(sql);
    EXPECT_TRUE(res.ok()) << sql << " -> " << res.status().message();
    if (!res.ok() || res.value().empty() || res.value()[0].rows.empty()) {
      return {};
    }
    return res.value()[0].rows[0];
  };

  // 1. Mode A SeqScan over adjacent INT4 PKs (6,000 rows).
  const std::string q_int_seq = "SELECT COUNT(*), SUM(id) FROM t_int";
  EXPECT_EQ(query_one(q_int_seq, 4), query_one(q_int_seq, 1));
  EXPECT_EQ(query_one(q_int_seq, 4)[0].GetInt8(), 6000);

  // 2. Mode A SeqScan over variable-length TEXT PKs (6,000 rows).
  const std::string q_txt_seq = "SELECT COUNT(*), SUM(v) FROM t_txt";
  EXPECT_EQ(query_one(q_txt_seq, 4), query_one(q_txt_seq, 1));
  EXPECT_EQ(query_one(q_txt_seq, 4)[0].GetInt8(), 6000);

  // 3. Wide-range IndexScan over secondary index (`grp >= 10 AND grp <= 89`).
  ASSERT_TRUE(sess.Execute("SET enable_seqscan = off").ok());
  const std::string q_idx =
      "SELECT COUNT(*), SUM(id) FROM t_int WHERE grp >= 10 AND grp <= 89";
  EXPECT_EQ(query_one(q_idx, 4), query_one(q_idx, 1));
  EXPECT_EQ(query_one(q_idx, 4)[0].GetInt8(), 4800);
  ASSERT_TRUE(sess.Execute("RESET enable_seqscan").ok());

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  sess_opt.reset();
  db.reset();
  std::filesystem::remove_all(dir);
}

// -----------------------------------------------------------------------------
// Task 3: Radix-Partitioned Parallel Finalize for HashAggSink & SortSink
// -----------------------------------------------------------------------------

TEST(RadixDagGatherParallelTest,
     HashAggRadixParallelFinalizeInMemorySpilledAndG1Bypass) {
  const auto spill_dir = MakeTempTestDir("hashagg_radix_finalize");
  RootMemoryPool mgr(64ULL * 1024ULL * 1024ULL);
  CooperativeScheduler pool(CooperativeSchedulerConfig{
      .compute_cores = 4, .olap_max_cores = 4, .lazy_start = false});

  // Helper building a `HashAggSink` for `GROUP BY col0` computing
  // `COUNT(col1), SUM(col1), AVG(col1), STRING_AGG(col2, ',')`.
  auto make_agg_sink = [&](std::shared_ptr<HashAggState> state,
                           const ExecContext* ctx) {
    std::vector<std::unique_ptr<PhysicalExpr>> gb;
    gb.push_back(std::make_unique<PhysicalColumnRefExpr>(
        uint32_t{0}, LogicalType{TypeId::INT4}));

    auto& reg = FunctionRegistry::Instance();
    std::vector<PhysicalAggSpec> aggs;
    {
      PhysicalAggSpec s;
      s.func = reg.LookupAggregate("count");
      s.return_type = LogicalType{TypeId::INT8};
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(
          uint32_t{1}, LogicalType{TypeId::INT8}));
      aggs.push_back(std::move(s));
    }
    {
      PhysicalAggSpec s;
      s.func = reg.LookupAggregate("sum");
      s.return_type = LogicalType{TypeId::INT8};
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(
          uint32_t{1}, LogicalType{TypeId::INT8}));
      aggs.push_back(std::move(s));
    }
    {
      PhysicalAggSpec s;
      s.func = reg.LookupAggregate("avg");
      s.return_type = LogicalType{TypeId::FLOAT8};
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(
          uint32_t{1}, LogicalType{TypeId::INT8}));
      aggs.push_back(std::move(s));
    }
    {
      PhysicalAggSpec s;
      s.func = reg.LookupAggregate("string_agg");
      s.return_type = LogicalType{TypeId::TEXT};
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(
          uint32_t{2}, LogicalType{TypeId::TEXT}));
      s.args.push_back(
          std::make_unique<PhysicalConstantExpr>(Value::MakeText(",")));
      aggs.push_back(std::move(s));
    }

    state->output_types = {
        LogicalType{TypeId::INT4}, LogicalType{TypeId::INT8},
        LogicalType{TypeId::INT8}, LogicalType{TypeId::FLOAT8},
        LogicalType{TypeId::TEXT},
    };
    return std::make_unique<HashAggSink>(std::move(state), std::move(gb),
                                         std::move(aggs), ctx);
  };

  const std::vector<LogicalType> in_types = {
      LogicalType{TypeId::INT4},
      LogicalType{TypeId::INT8},
      LogicalType{TypeId::TEXT},
  };

  auto feed_worker = [&](PhysicalSink* sink, int32_t num_groups, int rows,
                         int worker_offset) {
    DataChunk chunk;
    chunk.Initialize(in_types, 256);
    int produced = 0;
    while (produced < rows) {
      chunk.Reset();
      const size_t n = static_cast<size_t>(std::min(256, rows - produced));
      for (size_t r = 0; r < n; ++r) {
        const int idx = worker_offset + produced + static_cast<int>(r);
        chunk.data(0).SetInt4(r, idx % num_groups);
        chunk.data(1).SetInt8(r, static_cast<int64_t>((idx % 17) + 1));
        chunk.data(2).SetText(r, "s" + std::to_string(idx % 7));
      }
      chunk.SetCardinality(n);
      auto res = sink->Consume(chunk);
      ASSERT_TRUE(res.ok()) << res.status().message();
      produced += static_cast<int>(n);
    }
  };

  // Case 1 (G1 Bypass): 50 groups < 2048 -> `CombineAndFinalizeParallel`
  // declines (`false`) with zero `partitioned_results` allocation.
  {
    ExecContext ctx;
    ctx.services.memory_pool = &mgr;
    ctx.config.work_mem_bytes = 8ULL * 1024ULL * 1024ULL;
    ctx.config.spill_dir = spill_dir.string();
    ctx.services.scheduler = &pool;
    ctx.config.max_parallel_workers = 4;

    auto state = std::make_shared<HashAggState>(&ctx);
    auto sink = make_agg_sink(state, &ctx);

    std::vector<std::unique_ptr<PhysicalSink>> workers(4);
    for (size_t w = 0; w < 4; ++w) {
      workers[w] = sink->CreateWorkerSink();
      feed_worker(workers[w].get(), /*num_groups=*/50, /*rows=*/200,
                  static_cast<int>(w * 200));
    }

    auto handled = sink->CombineAndFinalizeParallel(&workers, 4);
    ASSERT_TRUE(handled.ok()) << handled.status().message();
    EXPECT_FALSE(handled.value());
    EXPECT_TRUE(state->partitioned_results.empty());
    ASSERT_TRUE(sink->CombineWorkerSinks(&workers).ok());
    workers.clear();
    ASSERT_TRUE(sink->Finalize().ok());
    ASSERT_TRUE(state->ActualOutputRows().has_value());
    EXPECT_EQ(*state->ActualOutputRows(), 50u);
    state->Cleanup();
  }

  // Case 2 (In-Memory Radix Parallel Finalize): 4,000 groups, 12,000 rows
  // across 4 workers -> `CombineAndFinalizeParallel` returns `true`, populates
  // `partitioned_results`, and matches sequential `HashAgg` bit-for-bit.
  {
    ExecContext ctx;
    ctx.services.memory_pool = &mgr;
    ctx.config.work_mem_bytes = 16ULL * 1024ULL * 1024ULL;
    ctx.config.spill_dir = spill_dir.string();
    ctx.services.scheduler = &pool;
    ctx.config.max_parallel_workers = 4;

    auto par_state = std::make_shared<HashAggState>(&ctx);
    auto par_sink = make_agg_sink(par_state, &ctx);
    std::vector<std::unique_ptr<PhysicalSink>> workers(4);
    for (size_t w = 0; w < 4; ++w) {
      workers[w] = par_sink->CreateWorkerSink();
      feed_worker(workers[w].get(), /*num_groups=*/4000, /*rows=*/3000,
                  static_cast<int>(w * 3000));
    }

    auto handled = par_sink->CombineAndFinalizeParallel(&workers, 4);
    ASSERT_TRUE(handled.ok()) << handled.status().message();
    ASSERT_TRUE(handled.value());
    workers.clear();
    EXPECT_FALSE(par_state->partitioned_results.empty());
    ASSERT_TRUE(par_state->ActualOutputRows().has_value());
    EXPECT_EQ(*par_state->ActualOutputRows(), 4000u);

    // Drain via `HashAggSource` (sequential) and compare against 1-worker run.
    auto drain_to_map = [&](std::shared_ptr<HashAggState> st) {
      std::unordered_map<int32_t, std::pair<int64_t, int64_t>> out;
      const auto types = st->output_types;
      HashAggSource src(std::move(st), types);
      DataChunk chunk;
      chunk.Initialize(src.OutputTypes(), kStandardVectorSize);
      while (true) {
        auto r = src.GetData(&chunk);
        EXPECT_TRUE(r.ok()) << r.status().message();
        for (size_t i = 0; i < chunk.size(); ++i) {
          out[chunk.data(0).GetInt4(i)] = {chunk.data(1).GetInt8(i),
                                           chunk.data(2).GetInt8(i)};
        }
        if (r.value() == SourceResult::FINISHED) {
          break;
        }
      }
      return out;
    };

    const auto par_map = drain_to_map(par_state);

    auto seq_state = std::make_shared<HashAggState>(&ctx);
    auto seq_sink = make_agg_sink(seq_state, &ctx);
    for (size_t w = 0; w < 4; ++w) {
      feed_worker(seq_sink.get(), /*num_groups=*/4000, /*rows=*/3000,
                  static_cast<int>(w * 3000));
    }
    ASSERT_TRUE(seq_sink->Finalize().ok());
    const auto seq_map = drain_to_map(seq_state);

    EXPECT_EQ(par_map, seq_map);
  }

  // Case 3 (Spilled Parallel Radix Finalize under tight `work_mem = 64KB`):
  // verifies zero memory leaks and zero leftover `.spill` files.
  {
    ExecContext ctx;
    ctx.services.memory_pool = &mgr;
    ctx.config.work_mem_bytes = 64ULL * 1024ULL;
    ctx.config.spill_dir = spill_dir.string();
    ctx.services.scheduler = &pool;
    ctx.config.max_parallel_workers = 4;

    auto par_state = std::make_shared<HashAggState>(&ctx);
    auto par_sink = make_agg_sink(par_state, &ctx);
    std::vector<std::unique_ptr<PhysicalSink>> workers(4);
    for (size_t w = 0; w < 4; ++w) {
      workers[w] = par_sink->CreateWorkerSink();
      feed_worker(workers[w].get(), /*num_groups=*/3000, /*rows=*/1500,
                  static_cast<int>(w * 1500));
    }

    auto handled = par_sink->CombineAndFinalizeParallel(&workers, 4);
    ASSERT_TRUE(handled.ok()) << handled.status().message();
    ASSERT_TRUE(handled.value());
    workers.clear();

    // Drain all groups through `HashAggSource` and verify count & sum parity.
    HashAggSource src(par_state, par_state->output_types);
    DataChunk chunk;
    chunk.Initialize(src.OutputTypes(), kStandardVectorSize);
    size_t group_count = 0;
    int64_t total_count_agg = 0;
    while (true) {
      auto r = src.GetData(&chunk);
      ASSERT_TRUE(r.ok()) << r.status().message();
      for (size_t i = 0; i < chunk.size(); ++i) {
        ++group_count;
        total_count_agg += chunk.data(1).GetInt8(i);
      }
      if (r.value() == SourceResult::FINISHED) {
        break;
      }
    }
    EXPECT_EQ(group_count, 3000u);
    EXPECT_EQ(total_count_agg, 6000);
  }

  EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);
  size_t leftover_spills = 0;
  for (const auto& entry : std::filesystem::directory_iterator(spill_dir)) {
    if (entry.path().extension() == ".spill") {
      ++leftover_spills;
    }
  }
  EXPECT_EQ(leftover_spills, 0u);
  std::filesystem::remove_all(spill_dir);
}

TEST(RadixDagGatherParallelTest,
     SortRadixParallelFinalizeZeroCopySkewStabilityAndSpill) {
  const auto spill_dir = MakeTempTestDir("sort_radix_finalize");
  RootMemoryPool mgr(64ULL * 1024ULL * 1024ULL);
  CooperativeScheduler pool(CooperativeSchedulerConfig{
      .compute_cores = 4, .olap_max_cores = 4, .lazy_start = false});

  const std::vector<LogicalType> schema = {
      LogicalType{TypeId::INT8},  // key (skewed prefix / duplicates / NULLs)
      LogicalType{TypeId::INT4},  // worker/row arrival order (stability check)
      LogicalType{TypeId::TEXT},  // payload
  };

  auto make_sort_sink = [&](std::shared_ptr<SortState> state,
                            const ExecContext* ctx) {
    std::vector<PhysicalOrderByItem> ob;
    ob.push_back(
        PhysicalOrderByItem{std::make_unique<PhysicalColumnRefExpr>(
                                uint32_t{0}, LogicalType{TypeId::INT8}),
                            /*is_desc=*/false, /*nulls_first=*/true});
    return std::make_unique<SortSink>(std::move(state), std::move(ob), schema,
                                      ctx);
  };

  auto feed_rows = [&](PhysicalSink* sink, int count, int worker_idx,
                       bool skewed_byte0) {
    DataChunk chunk;
    chunk.Initialize(schema, 256);
    int emitted = 0;
    while (emitted < count) {
      chunk.Reset();
      const size_t n = static_cast<size_t>(std::min(256, count - emitted));
      for (size_t r = 0; r < n; ++r) {
        const int seq = worker_idx * 100000 + emitted + static_cast<int>(r);
        if ((seq % 200) == 0) {
          chunk.data(0).SetNull(r);
        } else if (skewed_byte0) {
          // All keys share the same leading bytes (classic timestamp skew),
          // exercising byte-1 skew sub-splitting + duplicate stability.
          const int64_t ts_base = 1700000000000000LL;
          chunk.data(0).SetInt8(r, ts_base + ((seq * 37) % 1024));
        } else {
          chunk.data(0).SetInt8(r, static_cast<int64_t>((seq * 131) % 500));
        }
        chunk.data(1).SetInt4(r, seq);
        chunk.data(2).SetText(r, "row_" + std::to_string(seq));
      }
      chunk.SetCardinality(n);
      auto res = sink->Consume(chunk);
      ASSERT_TRUE(res.ok()) << res.status().message();
      emitted += static_cast<int>(n);
    }
  };

  // Case 1 (G1 Bypass): 500 rows < 4096 -> declines parallel finalize.
  {
    ExecContext ctx;
    ctx.services.memory_pool = &mgr;
    ctx.config.work_mem_bytes = 8ULL * 1024ULL * 1024ULL;
    ctx.config.spill_dir = spill_dir.string();
    ctx.services.scheduler = &pool;
    ctx.config.max_parallel_workers = 4;

    auto state = std::make_shared<SortState>(&ctx);
    auto sink = make_sort_sink(state, &ctx);
    std::vector<std::unique_ptr<PhysicalSink>> workers(4);
    for (size_t w = 0; w < 4; ++w) {
      workers[w] = sink->CreateWorkerSink();
      feed_rows(workers[w].get(), 125, static_cast<int>(w), false);
    }

    auto handled = sink->CombineAndFinalizeParallel(&workers, 4);
    ASSERT_TRUE(handled.ok()) << handled.status().message();
    EXPECT_FALSE(handled.value());
    EXPECT_TRUE(state->chunked_tuples.empty());
    ASSERT_TRUE(sink->CombineWorkerSinks(&workers).ok());
    workers.clear();
    ASSERT_TRUE(sink->Finalize().ok());
    EXPECT_EQ(state->total_rows, 500u);
    state->Cleanup();
  }

  // Case 2 (Zero-Copy Parallel MSD Radix Sort + Skew Byte-1 Sub-Split +
  // Stability + Partition-Aligned `SortSource`): 16,384 rows across 4 workers.
  {
    ExecContext ctx;
    ctx.services.memory_pool = &mgr;
    ctx.config.work_mem_bytes = 16ULL * 1024ULL * 1024ULL;
    ctx.config.spill_dir = spill_dir.string();
    ctx.services.scheduler = &pool;
    ctx.config.max_parallel_workers = 4;

    auto state = std::make_shared<SortState>(&ctx);
    auto sink = make_sort_sink(state, &ctx);
    std::vector<std::unique_ptr<PhysicalSink>> workers(4);
    for (size_t w = 0; w < 4; ++w) {
      workers[w] = sink->CreateWorkerSink();
      feed_rows(workers[w].get(), 4096, static_cast<int>(w),
                /*skewed_byte0=*/true);
    }

    auto handled = sink->CombineAndFinalizeParallel(&workers, 4);
    ASSERT_TRUE(handled.ok()) << handled.status().message();
    ASSERT_TRUE(handled.value());
    workers.clear();

    EXPECT_EQ(state->total_rows, 16384u);
    EXPECT_EQ(state->chunked_tuples.size(), 4u);

    // Verify `SortSource` partition-aligned parallel slicing (`Window` contract)
    // works seamlessly over `chunked_tuples`.
    SortSource src(state, schema);
    ParallelSourceRequest req;
    req.max_workers = 4;
    req.required_partition_keys = 1;
    auto gs_res = src.CreateGlobalSourceState(req);
    ASSERT_TRUE(gs_res.ok()) << gs_res.status().message();
    const uint32_t eff_w = gs_res.value()->EffectiveWorkers(4);
    EXPECT_EQ(eff_w, 4u);

    // Pull slices in worker order `0 .. eff_w - 1` and verify strict PG order,
    // NULLS FIRST, stability (ascending seq on ties), and zero split partitions.
    bool saw_non_null = false;
    int64_t prev_key = 0;
    int32_t prev_seq = -1;
    bool has_prev = false;
    size_t total_read = 0;
    std::optional<int64_t> prev_worker_last_key;
    bool prev_worker_last_null = false;

    for (uint32_t w = 0; w < eff_w; ++w) {
      auto ws = src.CreateWorkerSource(gs_res.value(), w);
      DataChunk chunk;
      chunk.Initialize(schema, kStandardVectorSize);
      bool first_in_worker = true;
      std::optional<int64_t> cur_last_key;
      bool cur_last_null = false;

      while (true) {
        auto r = ws->GetData(&chunk);
        ASSERT_TRUE(r.ok()) << r.status().message();
        for (size_t i = 0; i < chunk.size(); ++i) {
          const bool is_null = chunk.data(0).IsNull(i);
          const int64_t key = is_null ? 0 : chunk.data(0).GetInt8(i);
          const int32_t seq = chunk.data(1).GetInt4(i);

          if (first_in_worker && w > 0) {
            // Partition boundary guarantee: worker `w` must not start with the
            // same key as worker `w - 1`'s final row.
            EXPECT_FALSE(is_null && prev_worker_last_null);
            if (!is_null && prev_worker_last_key.has_value()) {
              EXPECT_NE(key, *prev_worker_last_key);
            }
          }
          first_in_worker = false;

          if (is_null) {
            EXPECT_FALSE(saw_non_null);
            if (has_prev) {
              EXPECT_GT(seq, prev_seq);
            }
          } else {
            if (saw_non_null) {
              EXPECT_GE(key, prev_key);
              if (key == prev_key) {
                EXPECT_GT(seq, prev_seq);
              }
            }
            saw_non_null = true;
            prev_key = key;
          }
          prev_seq = seq;
          has_prev = true;
          cur_last_null = is_null;
          cur_last_key = is_null ? std::nullopt : std::optional<int64_t>(key);
          ++total_read;
        }
        if (r.value() == SourceResult::FINISHED) {
          break;
        }
      }
      prev_worker_last_null = cur_last_null;
      prev_worker_last_key = cur_last_key;
    }

    EXPECT_EQ(total_read, 16384u);
    src.Close();
  }

  // Case 3 (Spilled Parallel Run Flush): tight `work_mem = 64KB`.
  {
    ExecContext ctx;
    ctx.services.memory_pool = &mgr;
    ctx.config.work_mem_bytes = 64ULL * 1024ULL;
    ctx.config.spill_dir = spill_dir.string();
    ctx.services.scheduler = &pool;
    ctx.config.max_parallel_workers = 4;

    auto state = std::make_shared<SortState>(&ctx);
    auto sink = make_sort_sink(state, &ctx);
    std::vector<std::unique_ptr<PhysicalSink>> workers(4);
    for (size_t w = 0; w < 4; ++w) {
      workers[w] = sink->CreateWorkerSink();
      feed_rows(workers[w].get(), 1500, static_cast<int>(w), false);
    }

    auto handled = sink->CombineAndFinalizeParallel(&workers, 4);
    ASSERT_TRUE(handled.ok()) << handled.status().message();
    ASSERT_TRUE(handled.value());
    workers.clear();
    EXPECT_EQ(state->total_rows, 6000u);

    SortSource src(state, schema);
    DataChunk chunk;
    chunk.Initialize(schema, kStandardVectorSize);
    bool saw_non_null = false;
    int64_t prev_key = 0;
    size_t count = 0;
    while (true) {
      auto r = src.GetData(&chunk);
      ASSERT_TRUE(r.ok()) << r.status().message();
      for (size_t i = 0; i < chunk.size(); ++i) {
        if (chunk.data(0).IsNull(i)) {
          EXPECT_FALSE(saw_non_null);
        } else {
          const int64_t k = chunk.data(0).GetInt8(i);
          if (saw_non_null) {
            EXPECT_GE(k, prev_key);
          }
          saw_non_null = true;
          prev_key = k;
        }
        ++count;
      }
      if (r.value() == SourceResult::FINISHED) {
        break;
      }
    }
    EXPECT_EQ(count, 6000u);
  }

  EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);
  size_t leftover_spills = 0;
  for (const auto& entry : std::filesystem::directory_iterator(spill_dir)) {
    if (entry.path().extension() == ".spill") {
      ++leftover_spills;
    }
  }
  EXPECT_EQ(leftover_spills, 0u);
  std::filesystem::remove_all(spill_dir);
}

// -----------------------------------------------------------------------------
// Task 4: Radix-Partitioned Parallel Finalize for HashJoinBuildSink
// -----------------------------------------------------------------------------

TEST(RadixDagGatherParallelTest,
     HashJoinRadixParallelBuildAllEightTypesRfAndSpill) {
  const auto spill_dir = MakeTempTestDir("hashjoin_radix_build");
  RootMemoryPool mgr(64ULL * 1024ULL * 1024ULL);
  CooperativeScheduler pool(CooperativeSchedulerConfig{
      .compute_cores = 4, .olap_max_cores = 4, .lazy_start = false});

  const std::vector<LogicalType> build_types = {
      LogicalType{TypeId::INT4},  // bk
      LogicalType{TypeId::INT8},  // bv
  };
  const std::vector<LogicalType> probe_types = {
      LogicalType{TypeId::INT4},  // pk
      LogicalType{TypeId::INT8},  // pv
  };

  auto make_join_state = [&](JoinType jt, const ExecContext* ctx,
                             bool with_rf) {
    auto state = std::make_shared<HashJoinState>(ctx);
    state->join_type = jt;
    state->build_outer = (jt == JoinType::LEFT || jt == JoinType::FULL);
    state->probe_outer = (jt == JoinType::RIGHT || jt == JoinType::FULL);
    state->output_build_first =
        (jt == JoinType::INNER || jt == JoinType::LEFT ||
         jt == JoinType::RIGHT || jt == JoinType::FULL);
    state->build_types = build_types;
    state->probe_types = probe_types;
    if (jt == JoinType::SEMI || jt == JoinType::ANTI) {
      state->output_types = probe_types;
    } else if (jt == JoinType::MARK) {
      state->output_types = {LogicalType{TypeId::INT4},
                             LogicalType{TypeId::INT8},
                             LogicalType{TypeId::BOOLEAN}};
      state->mark_uncorrelated_equi = true;
    } else if (jt == JoinType::SINGLE) {
      state->output_types = {
          LogicalType{TypeId::INT4}, LogicalType{TypeId::INT8},
          LogicalType{TypeId::INT4}, LogicalType{TypeId::INT8}};
    } else {
      state->output_types = {
          LogicalType{TypeId::INT4}, LogicalType{TypeId::INT8},
          LogicalType{TypeId::INT4}, LogicalType{TypeId::INT8}};
    }
    state->null_safe_keys = {false};
    state->InitLayouts({LogicalType{TypeId::INT4}});
    if (with_rf && ctx->state.runtime_filters != nullptr) {
      state->rf_builds.push_back(RuntimeFilterBuildSpec{/*filter_id=*/0,
                                                        /*build_key_idx=*/0});
    }
    return state;
  };

  auto make_build_sink = [&](std::shared_ptr<HashJoinState> state,
                             const ExecContext* ctx) {
    std::vector<std::unique_ptr<PhysicalExpr>> keys;
    keys.push_back(std::make_unique<PhysicalColumnRefExpr>(
        uint32_t{0}, LogicalType{TypeId::INT4}));
    return std::make_unique<HashJoinBuildSink>(std::move(state),
                                               std::move(keys), ctx);
  };

  auto make_probe_op = [&](std::shared_ptr<HashJoinState> state,
                           const ExecContext* ctx) {
    std::vector<std::unique_ptr<PhysicalExpr>> keys;
    keys.push_back(std::make_unique<PhysicalColumnRefExpr>(
        uint32_t{0}, LogicalType{TypeId::INT4}));
    return std::make_unique<HashJoinProbeOp>(std::move(state), std::move(keys),
                                             /*residual_condition=*/nullptr,
                                             ctx);
  };

  auto feed_build = [&](PhysicalSink* sink, int count, int worker_idx,
                        bool unique_keys) {
    DataChunk chunk;
    chunk.Initialize(build_types, 256);
    int emitted = 0;
    while (emitted < count) {
      chunk.Reset();
      const size_t n = static_cast<size_t>(std::min(256, count - emitted));
      for (size_t r = 0; r < n; ++r) {
        const int idx = worker_idx * count + emitted + static_cast<int>(r);
        if (!unique_keys && (idx % 250) == 0) {
          chunk.data(0).SetNull(r);
        } else {
          // For `SINGLE` join, keep keys strictly unique; otherwise include
          // duplicate keys (`idx % (count * 2)`).
          const int32_t key = unique_keys ? (idx + 1) : ((idx % 3000) + 1);
          chunk.data(0).SetInt4(r, key);
        }
        chunk.data(1).SetInt8(r, static_cast<int64_t>(idx));
      }
      chunk.SetCardinality(n);
      auto res = sink->Consume(chunk);
      ASSERT_TRUE(res.ok()) << res.status().message();
      emitted += static_cast<int>(n);
    }
  };

  auto run_probe_checksum = [&](HashJoinProbeOp* probe, int probe_rows) {
    DataChunk in;
    in.Initialize(probe_types, 256);
    DataChunk out;
    out.Initialize(probe->OutputTypes(), kStandardVectorSize);

    uint64_t out_rows = 0;
    int64_t checksum = 0;

    auto absorb = [&](const DataChunk& ch) {
      for (size_t r = 0; r < ch.size(); ++r) {
        ++out_rows;
        for (size_t c = 0; c < ch.column_count(); ++c) {
          if (ch.data(c).IsNull(r)) {
            checksum += static_cast<int64_t>(c + 1) * 13;
          } else if (ch.data(c).type().id == TypeId::INT4) {
            checksum += ch.data(c).GetInt4(r);
          } else if (ch.data(c).type().id == TypeId::INT8) {
            checksum += ch.data(c).GetInt8(r);
          } else if (ch.data(c).type().id == TypeId::BOOLEAN) {
            checksum += ch.data(c).GetBool(r) ? 7 : 3;
          }
        }
      }
    };

    int emitted = 0;
    while (emitted < probe_rows) {
      in.Reset();
      const size_t n = static_cast<size_t>(std::min(256, probe_rows - emitted));
      for (size_t r = 0; r < n; ++r) {
        const int idx = emitted + static_cast<int>(r);
        if ((idx % 199) == 0) {
          in.data(0).SetNull(r);
        } else {
          // Half matching keys `[1..3000]`, half unmatched `[3001..5000]`.
          in.data(0).SetInt4(r, (idx % 4000) + 1);
        }
        in.data(1).SetInt8(r, static_cast<int64_t>(idx * 3));
      }
      in.SetCardinality(n);

      while (true) {
        out.Reset();
        auto r = probe->Execute(in, &out);
        EXPECT_TRUE(r.ok()) << r.status().message();
        if (out.size() > 0) {
          absorb(out);
        }
        if (!r.ok() || r.value() != OperatorResult::HAVE_MORE_OUTPUT) {
          break;
        }
      }
      emitted += static_cast<int>(n);
    }

    while (true) {
      out.Reset();
      auto r = probe->Drain(&out);
      EXPECT_TRUE(r.ok()) << r.status().message();
      if (out.size() > 0) {
        absorb(out);
      }
      if (!r.ok() || r.value() != OperatorResult::HAVE_MORE_OUTPUT) {
        break;
      }
    }

    return std::pair<uint64_t, int64_t>{out_rows, checksum};
  };

  // Case 1 (G1 Bypass): 200 build rows < 4096 -> `use_partitioned_build == false`.
  {
    ExecContext ctx;
    ctx.services.memory_pool = &mgr;
    ctx.config.work_mem_bytes = 8ULL * 1024ULL * 1024ULL;
    ctx.config.spill_dir = spill_dir.string();
    ctx.services.scheduler = &pool;
    ctx.config.max_parallel_workers = 4;

    auto state = make_join_state(JoinType::INNER, &ctx, /*with_rf=*/false);
    auto sink = make_build_sink(state, &ctx);
    std::vector<std::unique_ptr<PhysicalSink>> workers(4);
    for (size_t w = 0; w < 4; ++w) {
      workers[w] = sink->CreateWorkerSink();
      feed_build(workers[w].get(), 50, static_cast<int>(w), false);
    }

    auto handled = sink->CombineAndFinalizeParallel(&workers, 4);
    ASSERT_TRUE(handled.ok()) << handled.status().message();
    EXPECT_FALSE(handled.value());
    EXPECT_FALSE(state->use_partitioned_build);
    EXPECT_TRUE(state->in_mem_partitions.empty());
    ASSERT_TRUE(sink->CombineWorkerSinks(&workers).ok());
    workers.clear();
    ASSERT_TRUE(sink->Finalize().ok());
    EXPECT_TRUE(state->HasAnyInMemoryBuildKeys());
    state->Cleanup();
  }

  // Case 2 (In-Memory 16-Partition Radix Build + RF + All 8 Join Types):
  // 8,192 build rows across 4 workers -> exact parity with sequential build.
  const std::vector<JoinType> all_types = {
      JoinType::INNER, JoinType::LEFT, JoinType::RIGHT, JoinType::FULL,
      JoinType::SEMI,  JoinType::ANTI, JoinType::MARK,  JoinType::SINGLE,
  };

  for (JoinType jt : all_types) {
    const bool unique_keys = (jt == JoinType::SINGLE);

    ExecContext par_ctx;
    par_ctx.services.memory_pool = &mgr;
    par_ctx.config.work_mem_bytes = 16ULL * 1024ULL * 1024ULL;
    par_ctx.config.spill_dir = spill_dir.string();
    par_ctx.services.scheduler = &pool;
    par_ctx.config.max_parallel_workers = 4;
    par_ctx.state.runtime_filters = std::make_shared<RuntimeFilterRegistry>();

    auto par_state =
        make_join_state(jt, &par_ctx, /*with_rf=*/(jt == JoinType::INNER));
    auto par_sink = make_build_sink(par_state, &par_ctx);
    std::vector<std::unique_ptr<PhysicalSink>> workers(4);
    for (size_t w = 0; w < 4; ++w) {
      workers[w] = par_sink->CreateWorkerSink();
      feed_build(workers[w].get(), 2048, static_cast<int>(w), unique_keys);
    }

    auto handled = par_sink->CombineAndFinalizeParallel(&workers, 4);
    ASSERT_TRUE(handled.ok()) << handled.status().message();
    ASSERT_TRUE(handled.value());
    workers.clear();
    EXPECT_TRUE(par_state->use_partitioned_build);
    EXPECT_EQ(par_state->in_mem_partitions.size(),
              HashJoinState::kNumPartitions);
    EXPECT_TRUE(par_state->HasAnyInMemoryBuildKeys());

    if (jt == JoinType::INNER) {
      auto rf = par_ctx.state.runtime_filters->Find(0);
      ASSERT_NE(rf, nullptr);
      EXPECT_TRUE(rf->published);
      EXPECT_FALSE(
          rf->MayContainValue(Value::MakeInt4(1)));  // idx%3000==0 => NULL
      EXPECT_TRUE(rf->MayContainValue(Value::MakeInt4(2)));
      EXPECT_TRUE(rf->MayContainValue(Value::MakeInt4(3000)));
      EXPECT_FALSE(rf->MayContainValue(Value::MakeInt4(999999)));
    }

    auto par_probe = make_probe_op(par_state, &par_ctx);
    const auto par_res =
        run_probe_checksum(par_probe.get(), /*probe_rows=*/2000);
    par_state->Cleanup();

    // Compare against 1-worker sequential build.
    ExecContext seq_ctx;
    seq_ctx.services.memory_pool = &mgr;
    seq_ctx.config.work_mem_bytes = 16ULL * 1024ULL * 1024ULL;
    seq_ctx.config.spill_dir = spill_dir.string();
    auto seq_state = make_join_state(jt, &seq_ctx, /*with_rf=*/false);
    auto seq_sink = make_build_sink(seq_state, &seq_ctx);
    for (size_t w = 0; w < 4; ++w) {
      feed_build(seq_sink.get(), 2048, static_cast<int>(w), unique_keys);
    }
    ASSERT_TRUE(seq_sink->Finalize().ok());
    auto seq_probe = make_probe_op(seq_state, &seq_ctx);
    const auto seq_res =
        run_probe_checksum(seq_probe.get(), /*probe_rows=*/2000);
    seq_state->Cleanup();

    EXPECT_EQ(par_res, seq_res) << "JoinType=" << static_cast<int>(jt);
  }

  // Case 3 (Spilled Parallel Radix Build under tight `work_mem = 64KB`):
  for (JoinType jt :
       {JoinType::INNER, JoinType::LEFT, JoinType::FULL, JoinType::ANTI}) {
    ExecContext par_ctx;
    par_ctx.services.memory_pool = &mgr;
    par_ctx.config.work_mem_bytes = 64ULL * 1024ULL;
    par_ctx.config.spill_dir = spill_dir.string();
    par_ctx.services.scheduler = &pool;
    par_ctx.config.max_parallel_workers = 4;
    par_ctx.state.runtime_filters = std::make_shared<RuntimeFilterRegistry>();

    auto par_state =
        make_join_state(jt, &par_ctx, /*with_rf=*/(jt == JoinType::INNER));
    auto par_sink = make_build_sink(par_state, &par_ctx);
    std::vector<std::unique_ptr<PhysicalSink>> workers(4);
    for (size_t w = 0; w < 4; ++w) {
      workers[w] = par_sink->CreateWorkerSink();
      feed_build(workers[w].get(), 1500, static_cast<int>(w), false);
    }

    auto handled = par_sink->CombineAndFinalizeParallel(&workers, 4);
    ASSERT_TRUE(handled.ok()) << handled.status().message();
    ASSERT_TRUE(handled.value());
    workers.clear();
    EXPECT_TRUE(par_state->spilled);

    auto par_probe = make_probe_op(par_state, &par_ctx);
    const auto par_res =
        run_probe_checksum(par_probe.get(), /*probe_rows=*/1200);
    par_state->Cleanup();

    ExecContext seq_ctx;
    seq_ctx.services.memory_pool = &mgr;
    seq_ctx.config.work_mem_bytes = 16ULL * 1024ULL * 1024ULL;
    seq_ctx.config.spill_dir = spill_dir.string();
    auto seq_state = make_join_state(jt, &seq_ctx, /*with_rf=*/false);
    auto seq_sink = make_build_sink(seq_state, &seq_ctx);
    for (size_t w = 0; w < 4; ++w) {
      feed_build(seq_sink.get(), 1500, static_cast<int>(w), false);
    }
    ASSERT_TRUE(seq_sink->Finalize().ok());
    auto seq_probe = make_probe_op(seq_state, &seq_ctx);
    const auto seq_res =
        run_probe_checksum(seq_probe.get(), /*probe_rows=*/1200);
    seq_state->Cleanup();

    EXPECT_EQ(par_res, seq_res) << "Spilled JoinType=" << static_cast<int>(jt);
  }

  EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);
  size_t leftover_spills = 0;
  for (const auto& entry : std::filesystem::directory_iterator(spill_dir)) {
    if (entry.path().extension() == ".spill") {
      ++leftover_spills;
    }
  }
  EXPECT_EQ(leftover_spills, 0u);
  std::filesystem::remove_all(spill_dir);
}

// -----------------------------------------------------------------------------
// Task 5: Per-Branch UnionState & Dependency-Driven PipelineExecutor DAG Scheduler
// -----------------------------------------------------------------------------

TEST(RadixDagGatherParallelTest,
     PipelineExecutorDagRunsIndependentBranchesConcurrentlyAndSerializesDeps) {
  CooperativeScheduler pool(CooperativeSchedulerConfig{
      .compute_cores = 4, .olap_max_cores = 4, .lazy_start = false});

  // Synthetic source invoking a callback once and emitting 1 dummy row.
  class CallbackSource final : public PhysicalSource {
   public:
    explicit CallbackSource(std::function<Status()> fn)
        : fn_(std::move(fn)), types_{LogicalType(TypeId::INT4)} {}

    [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
        const noexcept override {
      return types_;
    }

    [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override {
      if (done_) {
        chunk->Reset();
        return SourceResult::FINISHED;
      }
      done_ = true;
      if (fn_) {
        if (Status st = fn_(); !st.ok()) {
          return st;
        }
      }
      chunk->Reset();
      chunk->data(0).SetValue(0, Value::MakeInt4(1));
      chunk->SetCardinality(1);
      return SourceResult::HAVE_MORE_OUTPUT;
    }

   private:
    std::function<Status()> fn_;
    std::vector<LogicalType> types_;
    bool done_ = false;
  };

  class NoopSink final : public PhysicalSink {
   public:
    [[nodiscard]] Result<SinkResult> Consume(const DataChunk&) override {
      return SinkResult::NEED_MORE_INPUT;
    }
    [[nodiscard]] Status Finalize() override { return Status::Ok(); }
  };

  // Case 1: Diamond/Star DAG of 4 independent branches feeding root stage 4.
  {
    std::atomic<int> active{0};
    std::atomic<int> max_concurrent{0};
    std::atomic<int> branches_done{0};
    std::atomic<bool> root_saw_all_done{false};
    std::mutex barrier_mu;
    std::condition_variable barrier_cv;
    int arrived = 0;

    auto make_branch_pipe = [&]() {
      return std::make_unique<Pipeline>(
          std::make_unique<CallbackSource>([&]() -> Status {
            const int cur = active.fetch_add(1, std::memory_order_acq_rel) + 1;
            int prev_max = max_concurrent.load(std::memory_order_relaxed);
            while (cur > prev_max &&
                   !max_concurrent.compare_exchange_weak(prev_max, cur)) {}
            {
              std::unique_lock<std::mutex> lk(barrier_mu);
              ++arrived;
              barrier_cv.notify_all();
              // Wait briefly for at least 2 branches to overlap concurrently.
              barrier_cv.wait_for(lk, std::chrono::milliseconds(300),
                                  [&]() { return arrived >= 2; });
            }
            active.fetch_sub(1, std::memory_order_acq_rel);
            branches_done.fetch_add(1, std::memory_order_acq_rel);
            return Status::Ok();
          }),
          std::vector<std::unique_ptr<PhysicalOperator>>{},
          std::make_unique<NoopSink>());
    };

    auto ctx = std::make_shared<ExecContext>();
    ctx->services.scheduler = &pool;
    ctx->config.max_parallel_workers = 4;

    std::vector<PipelineExecutor::PipelineStage> stages;
    for (int i = 0; i < 4; ++i) {
      auto p = make_branch_pipe();
      p->SetExecContext(ctx.get());
      stages.push_back(PipelineExecutor::PipelineStage{
          std::move(p), /*deps=*/{}, /*must_run_serial=*/false,
          /*is_hash_join_build=*/true});
    }

    auto root_sink = std::make_unique<QueryResultSink>();
    QueryResultSink* root_sink_ptr = root_sink.get();
    auto root_pipe = std::make_unique<Pipeline>(
        std::make_unique<CallbackSource>([&]() -> Status {
          root_saw_all_done.store(
              branches_done.load(std::memory_order_acquire) == 4 &&
                  active.load(std::memory_order_acquire) == 0,
              std::memory_order_release);
          return Status::Ok();
        }),
        std::vector<std::unique_ptr<PhysicalOperator>>{}, std::move(root_sink));
    root_pipe->SetExecContext(ctx.get());
    stages.push_back(PipelineExecutor::PipelineStage{
        std::move(root_pipe), /*deps=*/{0, 1, 2, 3},
        /*must_run_serial=*/false, /*is_hash_join_build=*/false});

    PipelineExecutor exec(std::move(stages), nullptr, nullptr, ctx,
                          PhysicalPlanKind::SEQ_SCAN, nullptr, root_sink_ptr,
                          nullptr, nullptr, nullptr);
    Status st = exec.Execute();
    ASSERT_TRUE(st.ok()) << st.message();
    EXPECT_GE(max_concurrent.load(), 2);
    EXPECT_EQ(branches_done.load(), 4);
    EXPECT_TRUE(root_saw_all_done.load());
    EXPECT_EQ(exec.TakeResultRows().size(), 1u);
  }

  // Case 2: Linear 3-stage chain bypasses DAG overhead cleanly and runs 0->1->2.
  {
    std::vector<int> order;
    auto ctx = std::make_shared<ExecContext>();
    ctx->services.scheduler = &pool;
    ctx->config.max_parallel_workers = 4;

    std::vector<PipelineExecutor::PipelineStage> stages;
    for (int i = 0; i < 3; ++i) {
      auto p = std::make_unique<Pipeline>(
          std::make_unique<CallbackSource>([&, i]() -> Status {
            order.push_back(i);
            return Status::Ok();
          }),
          std::vector<std::unique_ptr<PhysicalOperator>>{},
          std::make_unique<NoopSink>());
      p->SetExecContext(ctx.get());
      std::vector<size_t> deps;
      if (i > 0) {
        deps.push_back(static_cast<size_t>(i - 1));
      }
      stages.push_back(PipelineExecutor::PipelineStage{
          std::move(p), std::move(deps), false, false});
    }

    PipelineExecutor exec(std::move(stages), nullptr, nullptr, ctx,
                          PhysicalPlanKind::SEQ_SCAN, nullptr, nullptr, nullptr,
                          nullptr, nullptr);
    ASSERT_TRUE(exec.Execute().ok());
    EXPECT_EQ(order, (std::vector<int>{0, 1, 2}));
  }

  // Case 3: `must_run_serial = true` stage runs exclusively (`active_parallel == 0`).
  {
    std::atomic<int> active_parallel{0};
    std::atomic<bool> serial_saw_zero_active{false};
    auto ctx = std::make_shared<ExecContext>();
    ctx->services.scheduler = &pool;
    ctx->config.max_parallel_workers = 4;

    std::vector<PipelineExecutor::PipelineStage> stages;
    for (int i = 0; i < 2; ++i) {
      auto p = std::make_unique<Pipeline>(
          std::make_unique<CallbackSource>([&]() -> Status {
            active_parallel.fetch_add(1, std::memory_order_acq_rel);
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            active_parallel.fetch_sub(1, std::memory_order_acq_rel);
            return Status::Ok();
          }),
          std::vector<std::unique_ptr<PhysicalOperator>>{},
          std::make_unique<NoopSink>());
      p->SetExecContext(ctx.get());
      stages.push_back(PipelineExecutor::PipelineStage{
          std::move(p), {}, /*must_run_serial=*/false, false});
    }

    // Serial stage has NO explicit deps yet MUST wait for `active_bg_count == 0`.
    auto serial_p = std::make_unique<Pipeline>(
        std::make_unique<CallbackSource>([&]() -> Status {
          serial_saw_zero_active.store(
              active_parallel.load(std::memory_order_acquire) == 0,
              std::memory_order_release);
          return Status::Ok();
        }),
        std::vector<std::unique_ptr<PhysicalOperator>>{},
        std::make_unique<NoopSink>());
    serial_p->SetExecContext(ctx.get());
    stages.push_back(PipelineExecutor::PipelineStage{
        std::move(serial_p), {}, /*must_run_serial=*/true, false});

    PipelineExecutor exec(std::move(stages), nullptr, nullptr, ctx,
                          PhysicalPlanKind::SEQ_SCAN, nullptr, nullptr, nullptr,
                          nullptr, nullptr);
    ASSERT_TRUE(exec.Execute().ok());
    EXPECT_TRUE(serial_saw_zero_active.load());
  }

  // Case 4: Failing sibling branch latches error and waits for all in-flight
  // siblings to unwind cleanly before returning.
  {
    std::atomic<int> in_flight{0};
    std::atomic<bool> root_ran{false};
    auto ctx = std::make_shared<ExecContext>();
    ctx->services.scheduler = &pool;
    ctx->config.max_parallel_workers = 4;

    std::vector<PipelineExecutor::PipelineStage> stages;
    for (int i = 0; i < 3; ++i) {
      auto p = std::make_unique<Pipeline>(
          std::make_unique<CallbackSource>([&, i]() -> Status {
            in_flight.fetch_add(1, std::memory_order_acq_rel);
            if (i == 1) {
              in_flight.fetch_sub(1, std::memory_order_acq_rel);
              return Status::Error(SqlState::INTERNAL_ERROR,
                                   "synthetic branch 1 failure");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            in_flight.fetch_sub(1, std::memory_order_acq_rel);
            return Status::Ok();
          }),
          std::vector<std::unique_ptr<PhysicalOperator>>{},
          std::make_unique<NoopSink>());
      p->SetExecContext(ctx.get());
      stages.push_back(
          PipelineExecutor::PipelineStage{std::move(p), {}, false, false});
    }

    auto root_p = std::make_unique<Pipeline>(
        std::make_unique<CallbackSource>([&]() -> Status {
          root_ran.store(true, std::memory_order_release);
          return Status::Ok();
        }),
        std::vector<std::unique_ptr<PhysicalOperator>>{},
        std::make_unique<NoopSink>());
    root_p->SetExecContext(ctx.get());
    stages.push_back(PipelineExecutor::PipelineStage{
        std::move(root_p), {0, 1, 2}, false, false});

    PipelineExecutor exec(std::move(stages), nullptr, nullptr, ctx,
                          PhysicalPlanKind::SEQ_SCAN, nullptr, nullptr, nullptr,
                          nullptr, nullptr);
    Status st = exec.Execute();
    EXPECT_FALSE(st.ok());
    EXPECT_NE(st.message().find("synthetic branch 1 failure"),
              std::string::npos);
    EXPECT_EQ(in_flight.load(std::memory_order_acquire), 0);
    EXPECT_FALSE(root_ran.load(std::memory_order_acquire));
  }

  // Case 5: Lock-free per-branch `UnionState` preserves exact deterministic
  // branch order `0 .. 3` across 4 concurrent DAG producer branches.
  {
    auto ustate = std::make_shared<UnionState>();
    ustate->output_types = {LogicalType(TypeId::INT4)};
    ustate->InitBranches(4);

    class BranchSeqSource final : public PhysicalSource {
     public:
      BranchSeqSource(int32_t base, int32_t count)
          : base_(base), count_(count), types_{LogicalType(TypeId::INT4)} {}
      [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
          const noexcept override {
        return types_;
      }
      [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override {
        if (pos_ >= count_) {
          chunk->Reset();
          return SourceResult::FINISHED;
        }
        const int32_t n = std::min<int32_t>(
            count_ - pos_, static_cast<int32_t>(kStandardVectorSize));
        chunk->Reset();
        for (int32_t i = 0; i < n; ++i) {
          chunk->data(0).SetValue(static_cast<size_t>(i),
                                  Value::MakeInt4(base_ + pos_ + i));
        }
        pos_ += n;
        chunk->SetCardinality(static_cast<size_t>(n));
        return SourceResult::HAVE_MORE_OUTPUT;
      }

     private:
      int32_t base_;
      int32_t count_;
      int32_t pos_ = 0;
      std::vector<LogicalType> types_;
    };

    auto ctx = std::make_shared<ExecContext>();
    ctx->services.scheduler = &pool;
    ctx->config.max_parallel_workers = 4;

    std::vector<PipelineExecutor::PipelineStage> stages;
    for (uint32_t bi = 0; bi < 4; ++bi) {
      auto p = std::make_unique<Pipeline>(
          std::make_unique<BranchSeqSource>(static_cast<int32_t>(bi * 100),
                                            100),
          std::vector<std::unique_ptr<PhysicalOperator>>{},
          std::make_unique<UnionSink>(ustate, bi, 4u));
      p->SetExecContext(ctx.get());
      stages.push_back(
          PipelineExecutor::PipelineStage{std::move(p), {}, false, false});
    }

    auto qrs = std::make_unique<QueryResultSink>();
    QueryResultSink* qrs_ptr = qrs.get();
    auto read_p = std::make_unique<Pipeline>(
        std::make_unique<UnionSource>(ustate, ustate->output_types),
        std::vector<std::unique_ptr<PhysicalOperator>>{}, std::move(qrs));
    read_p->SetExecContext(ctx.get());
    // Force sequential UnionSource read to verify exact `0..399` branch order.
    read_p->SetWorkerBudgetOverride(1u);
    stages.push_back(PipelineExecutor::PipelineStage{
        std::move(read_p), {0, 1, 2, 3}, false, false});

    PipelineExecutor exec(std::move(stages), nullptr, nullptr, ctx,
                          PhysicalPlanKind::UNION, nullptr, qrs_ptr, nullptr,
                          nullptr, nullptr);
    Status st = exec.Execute();
    ASSERT_TRUE(st.ok()) << st.message();
    const auto out_rows = exec.TakeResultRows();
    ASSERT_EQ(out_rows.size(), 400u);
    for (int32_t i = 0; i < 400; ++i) {
      ASSERT_EQ(out_rows[static_cast<size_t>(i)][0].GetInt4(), i);
    }
  }
}

TEST(RadixDagGatherParallelTest,
     SqlStarJoinSnowflakeRfUnionAndIndependentCtesDagExecution) {
  const std::filesystem::path db_dir =
      std::filesystem::temp_directory_path() /
      ("rocksql_p54b_dag_sql_" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::remove_all(db_dir);

  DbConfig cfg;
  cfg.data_dir = db_dir.string();
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();

  std::optional<Session> sess_opt;
  sess_opt.emplace(db.get());
  Session& sess = *sess_opt;
  auto run_sql =
      [&](const std::string& sql) -> std::vector<std::vector<Value>> {
    auto res = sess.Execute(sql);
    EXPECT_TRUE(res.ok()) << sql << " => " << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return {};
    }
    return res.value()[0].rows;
  };

  run_sql("CREATE TABLE d1 (id INT PRIMARY KEY, v INT)");
  run_sql("CREATE TABLE d2 (id INT PRIMARY KEY, v INT)");
  run_sql("CREATE TABLE d3 (id INT PRIMARY KEY, v INT)");
  run_sql("CREATE TABLE empty_dim (id INT PRIMARY KEY, v INT)");
  run_sql(
      "CREATE TABLE fact (id INT PRIMARY KEY, k1 INT, k2 INT, k3 INT, val "
      "INT)");
  run_sql("CREATE TABLE snow_mid (id INT PRIMARY KEY, k3 INT, v INT)");

  run_sql("INSERT INTO d1 SELECT g, g * 2 FROM generate_series(1, 200) AS g");
  run_sql("INSERT INTO d2 SELECT g, g * 3 FROM generate_series(1, 200) AS g");
  run_sql("INSERT INTO d3 SELECT g, g * 5 FROM generate_series(1, 100) AS g");
  run_sql(
      "INSERT INTO snow_mid SELECT g, (g % 100) + 1, g * 7 "
      "FROM generate_series(1, 300) AS g");
  run_sql(
      "INSERT INTO fact SELECT g, (g % 200) + 1, (g % 200) + 1, "
      "(g % 100) + 1, g FROM generate_series(1, 2000) AS g");
  run_sql(
      "ANALYZE d1; ANALYZE d2; ANALYZE d3; ANALYZE empty_dim; "
      "ANALYZE snow_mid; ANALYZE fact;");

  // 1. Inspect lowered DAG for 3-dimension star INNER JOIN under default
  // `enable_aqe = on`: sibling `is_hash_join_build` stages MUST have disjoint
  // `deps` so dimension builds execute concurrently!
  const std::string star_sql =
      "SELECT COUNT(*), SUM(f.val + d1.v + d2.v + d3.v) "
      "FROM fact f "
      "JOIN d1 ON f.k1 = d1.id "
      "JOIN d2 ON f.k2 = d2.id "
      "JOIN d3 ON f.k3 = d3.id";
  {
    auto txn = db->txn_manager()->Begin();
    ASSERT_NE(txn, nullptr);
    auto parsed = Parser::Parse(star_sql);
    ASSERT_TRUE(parsed.ok());
    auto bound = Binder::Bind(*parsed.value()[0], db->catalog()->View());
    ASSERT_TRUE(bound.ok());
    auto logical = Planner::CreateLogicalPlan(*bound.value());
    ASSERT_TRUE(logical.ok());
    OptimizerContext opt_ctx;
    opt_ctx.catalog = db->catalog()->View();
    opt_ctx.snapshot_read_ts = txn->read_ts();
    auto opt =
        Planner::OptimizeLogicalPlan(std::move(logical).value(), opt_ctx);
    auto phys = Planner::CreatePhysicalPlan(*opt, opt_ctx);
    ASSERT_TRUE(phys.ok());

    ExecContext inspect_ctx;
    inspect_ctx.config.enable_aqe = true;
    inspect_ctx.config.enable_runtime_filter = true;
    inspect_ctx.config.max_parallel_workers = 4;
    auto exec_res = PipelineBuilder::BuildExecutor(
        *phys.value(), txn.get(), db->catalog(), false, &inspect_ctx);
    ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();

    const auto& meta = exec_res.value()->stage_meta();
    size_t disjoint_hj_builds = 0;
    for (const auto& sm : meta) {
      if (sm.is_hash_join_build && sm.deps.empty()) {
        ++disjoint_hj_builds;
      }
    }
    EXPECT_GE(disjoint_hj_builds, 2u);
    db->txn_manager()->Abort(txn.get());
  }

  // Helper verifying `max_parallel_workers_per_gather = 1` vs `4` exact SQL parity.
  auto assert_sql_parity = [&](const std::string& sql) {
    run_sql("SET enable_aqe = on");
    run_sql("SET enable_runtime_filter = on");
    run_sql("SET max_parallel_workers_per_gather = 1");
    auto r1 = run_sql(sql);
    run_sql("SET max_parallel_workers_per_gather = 4");
    auto r4 = run_sql(sql);
    EXPECT_EQ(r4, r1) << "Parity mismatch for: " << sql;
  };

  assert_sql_parity(star_sql);

  // 2. Snowflake join (`d3` filters `snow_mid` -> joins `fact`).
  assert_sql_parity(
      "SELECT COUNT(*), SUM(f.val + m.v + d3.v) "
      "FROM fact f "
      "JOIN snow_mid m ON f.k1 = m.id "
      "JOIN d3 ON m.k3 = d3.id "
      "WHERE d3.v <= 100");

  // 3. `small_empty JOIN HashAgg(big_probe)` preserves AQE-1 empty-build skip.
  {
    const std::string aqe1_sql =
        "SELECT COUNT(*) FROM empty_dim e "
        "JOIN (SELECT k1, SUM(val) AS s FROM fact GROUP BY k1) g "
        "ON e.id = g.k1";
    assert_sql_parity(aqe1_sql);
    run_sql("SET max_parallel_workers_per_gather = 4");
    run_sql("SET enable_aqe = on");
    auto rows = run_sql(aqe1_sql);
    ASSERT_EQ(rows.size(), 1u);
    EXPECT_EQ(rows[0][0].GetInt8(), 0);

    auto exp_rows = run_sql("EXPLAIN ANALYZE " + aqe1_sql);
    std::string plan_text;
    for (const auto& r : exp_rows) {
      if (!r.empty()) {
        plan_text += r[0].GetText() + "\n";
      }
    }
    EXPECT_NE(plan_text.find("empty-build-skip"), std::string::npos)
        << plan_text;
  }

  // 4. 4-branch `UNION ALL` concurrent lock-free materialization.
  assert_sql_parity(
      "SELECT COUNT(*), SUM(v) FROM ("
      "  SELECT id AS v FROM d1 "
      "  UNION ALL SELECT id AS v FROM d2 "
      "  UNION ALL SELECT id AS v FROM d3 "
      "  UNION ALL SELECT id AS v FROM snow_mid"
      ") u");

  // 5. 2 independent + 1 dependent materialized CTEs: verify independent CTEs
  // have disjoint `deps` while the dependent CTE waits for its upstream CTE.
  const std::string cte_sql =
      "WITH a AS MATERIALIZED (SELECT id, v FROM d1 WHERE id <= 100), "
      "     b AS MATERIALIZED (SELECT id, v FROM d2 WHERE id <= 100), "
      "     c AS MATERIALIZED (SELECT id, v * 2 AS v2 FROM a WHERE id <= 50) "
      "SELECT COUNT(*), SUM(c.v2 + b.v) FROM c JOIN b ON c.id = b.id";
  {
    auto txn = db->txn_manager()->Begin();
    ASSERT_NE(txn, nullptr);
    auto parsed = Parser::Parse(cte_sql);
    ASSERT_TRUE(parsed.ok());
    auto bound = Binder::Bind(*parsed.value()[0], db->catalog()->View());
    ASSERT_TRUE(bound.ok());
    auto logical = Planner::CreateLogicalPlan(*bound.value());
    ASSERT_TRUE(logical.ok());
    OptimizerContext opt_ctx;
    opt_ctx.catalog = db->catalog()->View();
    opt_ctx.snapshot_read_ts = txn->read_ts();
    auto opt =
        Planner::OptimizeLogicalPlan(std::move(logical).value(), opt_ctx);
    auto phys = Planner::CreatePhysicalPlan(*opt, opt_ctx);
    ASSERT_TRUE(phys.ok());

    ExecContext inspect_ctx;
    inspect_ctx.config.max_parallel_workers = 4;
    auto exec_res = PipelineBuilder::BuildExecutor(
        *phys.value(), txn.get(), db->catalog(), false, &inspect_ctx);
    ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();

    const auto& meta = exec_res.value()->stage_meta();
    // Stages 0 (`a`) and 1 (`b`) are independent (`deps.empty()`), while
    // stage 2 (`c`) scans `a` so `deps` contains `0`!
    ASSERT_GE(meta.size(), 4u);
    EXPECT_TRUE(meta[0].deps.empty());
    EXPECT_TRUE(meta[1].deps.empty());
    EXPECT_NE(std::find(meta[2].deps.begin(), meta[2].deps.end(), 0u),
              meta[2].deps.end());
    db->txn_manager()->Abort(txn.get());
  }
  assert_sql_parity(cte_sql);

  sess_opt.reset();
  db.reset();
  std::filesystem::remove_all(db_dir);
}

// -----------------------------------------------------------------------------
// Task 6: Yield-on-Full Bounded ParallelGatherState for PullNextChunk()
// -----------------------------------------------------------------------------

TEST(RadixDagGatherParallelTest,
     ParallelGatherYieldOnFullSuspendedPortalsAndPostGatherDrain) {
  CooperativeScheduler pool(CooperativeSchedulerConfig{
      .compute_cores = 2, .olap_max_cores = 2, .lazy_start = false});
  RootMemoryPool mgr(128ULL * 1024ULL * 1024ULL);

  // Synthetic parallelizable source emitting `total_rows` int4 rows across
  // chunks of `kStandardVectorSize`, verifying `req.for_streaming_gather == true`.
  struct StreamGatherGlobal final : public GlobalSourceState {
    [[nodiscard]] bool IsShortCircuited() const noexcept override {
      return total_rows == 0;
    }
    [[nodiscard]] uint32_t EffectiveWorkers(
        uint32_t requested) const noexcept override {
      return std::min<uint32_t>(requested, 2u);
    }
    uint64_t total_rows = 0;
    bool saw_streaming_flag = false;
    std::atomic<uint64_t> next_row{0};
  };

  class StreamGatherWorker final : public PhysicalSource {
   public:
    explicit StreamGatherWorker(std::shared_ptr<StreamGatherGlobal> gs)
        : gs_(std::move(gs)), types_{LogicalType(TypeId::INT4)} {}

    [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
        const noexcept override {
      return types_;
    }

    [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override {
      const uint64_t start = gs_->next_row.fetch_add(kStandardVectorSize,
                                                     std::memory_order_relaxed);
      if (start >= gs_->total_rows) {
        chunk->Reset();
        return SourceResult::FINISHED;
      }
      const uint64_t end =
          std::min<uint64_t>(start + kStandardVectorSize, gs_->total_rows);
      const size_t n = static_cast<size_t>(end - start);
      chunk->Reset();
      for (size_t i = 0; i < n; ++i) {
        chunk->data(0).SetValue(
            i, Value::MakeInt4(static_cast<int32_t>(start + i)));
      }
      chunk->SetCardinality(n);
      return SourceResult::HAVE_MORE_OUTPUT;
    }

   private:
    std::shared_ptr<StreamGatherGlobal> gs_;
    std::vector<LogicalType> types_;
  };

  class StreamGatherSource final : public PhysicalSource {
   public:
    StreamGatherSource(uint64_t total_rows, bool report_actual_rows,
                       std::atomic<uint32_t>* streaming_flag_hits)
        : total_rows_(total_rows),
          report_actual_rows_(report_actual_rows),
          streaming_flag_hits_(streaming_flag_hits),
          types_{LogicalType(TypeId::INT4)} {}

    [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
        const noexcept override {
      return types_;
    }

    [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override {
      if (pos_ >= total_rows_) {
        chunk->Reset();
        return SourceResult::FINISHED;
      }
      const uint64_t n =
          std::min<uint64_t>(kStandardVectorSize, total_rows_ - pos_);
      chunk->Reset();
      for (uint64_t i = 0; i < n; ++i) {
        chunk->data(0).SetValue(
            static_cast<size_t>(i),
            Value::MakeInt4(static_cast<int32_t>(pos_ + i)));
      }
      pos_ += n;
      chunk->SetCardinality(static_cast<size_t>(n));
      return SourceResult::HAVE_MORE_OUTPUT;
    }

    [[nodiscard]] bool SupportsParallel() const noexcept override {
      return true;
    }
    [[nodiscard]] std::optional<uint64_t> ActualMaterializedRows()
        const noexcept override {
      if (!report_actual_rows_) {
        return std::nullopt;
      }
      return total_rows_;
    }
    [[nodiscard]] Result<std::shared_ptr<GlobalSourceState>>
    CreateGlobalSourceState(const ParallelSourceRequest& req) override {
      if (req.for_streaming_gather && streaming_flag_hits_ != nullptr) {
        streaming_flag_hits_->fetch_add(1, std::memory_order_relaxed);
      }
      auto gs = std::make_shared<StreamGatherGlobal>();
      gs->total_rows = total_rows_;
      gs->saw_streaming_flag = req.for_streaming_gather;
      return gs;
    }
    [[nodiscard]] std::unique_ptr<PhysicalSource> CreateWorkerSource(
        std::shared_ptr<GlobalSourceState> gs, uint32_t) const override {
      return std::make_unique<StreamGatherWorker>(
          std::static_pointer_cast<StreamGatherGlobal>(std::move(gs)));
    }

   private:
    uint64_t total_rows_;
    bool report_actual_rows_;
    std::atomic<uint32_t>* streaming_flag_hits_;
    uint64_t pos_ = 0;
    std::vector<LogicalType> types_;
  };

  auto ctx = std::make_shared<ExecContext>();
  ctx->services.memory_pool = &mgr;
  ctx->services.scheduler = &pool;
  ctx->config.max_parallel_workers = 4;
  ctx->config.enable_aqe = true;
  ctx->config.min_parallel_rows = 2000.0;

  // 1. Open 16 concurrently suspended streaming pipelines on a 2-thread pool:
  //    each pulls 1 chunk and suspends!
  constexpr size_t kNumPortals = 16;
  constexpr uint64_t kRowsPerPortal = 20000;
  std::atomic<uint32_t> streaming_flag_hits{0};
  std::vector<std::unique_ptr<Pipeline>> portals;
  std::vector<uint64_t> portal_rows(kNumPortals, 0);
  std::vector<uint64_t> portal_sum(kNumPortals, 0);
  portals.reserve(kNumPortals);

  for (size_t i = 0; i < kNumPortals; ++i) {
    auto p = std::make_unique<Pipeline>(
        std::make_unique<StreamGatherSource>(kRowsPerPortal, false,
                                             &streaming_flag_hits),
        std::vector<std::unique_ptr<PhysicalOperator>>{},
        std::make_unique<QueryResultSink>());
    p->SetExecContext(ctx.get());

    DataChunk first;
    auto res = p->PullNextChunk(&first);
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value(), SourceResult::HAVE_MORE_OUTPUT);
    ASSERT_GT(first.size(), 0u);
    EXPECT_TRUE(p->IsUsingParallelGather());
    for (size_t r = 0; r < first.size(); ++r) {
      portal_sum[i] +=
          static_cast<uint64_t>(first.data(0).GetValue(r).GetInt4());
    }
    portal_rows[i] += first.size();
    portals.push_back(std::move(p));
  }
  EXPECT_EQ(streaming_flag_hits.load(), kNumPortals);

  // 2. While ALL 16 portals are simultaneously suspended, run a new parallel
  //    query on the EXACT SAME 2-thread pool: must finish promptly with ZERO
  //    deadlock (proving 0 pool threads are parked across the 16 portals!).
  {
    std::atomic<uint32_t> work_done{0};
    const auto t0 = std::chrono::steady_clock::now();
    Status par_st = pool.RunParallel(
        2, WorkloadTier::L2_OLAP,
        [c = ctx.get()]() { return c->CheckCancelled(); },
        [&](uint32_t) -> Status {
          work_done.fetch_add(1, std::memory_order_relaxed);
          return Status::Ok();
        });
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0)
            .count();
    ASSERT_TRUE(par_st.ok()) << par_st.message();
    EXPECT_EQ(work_done.load(), 2u);
    EXPECT_LT(elapsed_ms, 2000);
  }

  // 3. Close 8 portals early via `CloseStream()`, drain remaining 8 to EOF.
  for (size_t i = 0; i < 8; ++i) {
    portals[i]->CloseStream();
    DataChunk after;
    auto res = portals[i]->PullNextChunk(&after);
    ASSERT_TRUE(res.ok());
    EXPECT_EQ(res.value(), SourceResult::FINISHED);
  }

  const uint64_t expected_sum = (kRowsPerPortal * (kRowsPerPortal - 1)) / 2;
  for (size_t i = 8; i < kNumPortals; ++i) {
    DataChunk chunk;
    while (true) {
      auto res = portals[i]->PullNextChunk(&chunk);
      ASSERT_TRUE(res.ok()) << res.status().message();
      if (res.value() == SourceResult::FINISHED) {
        break;
      }
      for (size_t r = 0; r < chunk.size(); ++r) {
        portal_sum[i] +=
            static_cast<uint64_t>(chunk.data(0).GetValue(r).GetInt4());
      }
      portal_rows[i] += chunk.size();
    }
    EXPECT_EQ(portal_rows[i], kRowsPerPortal);
    EXPECT_EQ(portal_sum[i], expected_sum);
  }
  portals.clear();

  // 4. G1 small-stage bypass: materialized source with 200 rows < 2000 skips
  //    `ParallelGatherState` completely.
  {
    auto small_p = std::make_unique<Pipeline>(
        std::make_unique<StreamGatherSource>(200, /*report_actual_rows=*/true,
                                             nullptr),
        std::vector<std::unique_ptr<PhysicalOperator>>{},
        std::make_unique<QueryResultSink>());
    small_p->SetExecContext(ctx.get());
    DataChunk c;
    auto res = small_p->PullNextChunk(&c);
    ASSERT_TRUE(res.ok());
    ASSERT_EQ(res.value(), SourceResult::HAVE_MORE_OUTPUT);
    EXPECT_FALSE(small_p->IsUsingParallelGather());
    EXPECT_EQ(c.size(), 200u);
    small_p->CloseStream();
  }

  // 5. `LEFT` and `FULL` `HashJoin` streaming `PullNextChunk()` transitions
  //    cleanly from parallel Gather into post-gather unmatched `Drain()` with
  //    exact row parity against sequential execution.
  for (JoinType jt : {JoinType::LEFT, JoinType::FULL}) {
    auto run_join = [&](uint32_t workers,
                        bool* saw_gather) -> std::pair<uint64_t, int64_t> {
      ExecContext run_ctx = *ctx;
      run_ctx.config.max_parallel_workers = workers;

      auto state = std::make_shared<HashJoinState>(&run_ctx);
      state->join_type = jt;
      state->build_outer = true;
      state->probe_outer = (jt == JoinType::FULL);
      state->output_build_first = true;
      state->build_types = {LogicalType(TypeId::INT4)};
      state->probe_types = {LogicalType(TypeId::INT4)};
      state->output_types = {LogicalType(TypeId::INT4),
                             LogicalType(TypeId::INT4)};

      // Build keys: even integers `0, 2, 4, ..., 11998` (6000 rows).
      // Probe keys: `0..7999` (8000 rows).
      //   - Matched pairs: even keys `0..7998` (4000 rows).
      //   - Unmatched build (drained post-Gather!): even keys `8000..11998` (2000 rows).
      //   - Unmatched probe (FULL only): odd keys `1..7999` (4000 rows).
      std::vector<std::unique_ptr<PhysicalExpr>> bkeys;
      bkeys.push_back(std::make_unique<PhysicalColumnRefExpr>(
          0u, LogicalType(TypeId::INT4)));
      HashJoinBuildSink bsink(state, std::move(bkeys), &run_ctx);
      DataChunk bchunk;
      bchunk.Initialize(state->build_types, kStandardVectorSize);
      for (int32_t idx = 0; idx < 6000;
           idx += static_cast<int32_t>(kStandardVectorSize)) {
        const size_t n = std::min<size_t>(kStandardVectorSize,
                                          static_cast<size_t>(6000 - idx));
        bchunk.Reset();
        for (size_t i = 0; i < n; ++i) {
          bchunk.data(0).SetValue(
              i, Value::MakeInt4((idx + static_cast<int32_t>(i)) * 2));
        }
        bchunk.SetCardinality(n);
        EXPECT_TRUE(bsink.Consume(bchunk).ok());
      }
      EXPECT_TRUE(bsink.Finalize().ok());

      std::vector<std::unique_ptr<PhysicalExpr>> pkeys;
      pkeys.push_back(std::make_unique<PhysicalColumnRefExpr>(
          0u, LogicalType(TypeId::INT4)));
      std::vector<std::unique_ptr<PhysicalOperator>> ops;
      ops.push_back(std::make_unique<HashJoinProbeOp>(state, std::move(pkeys),
                                                      nullptr, &run_ctx));

      Pipeline pipe(std::make_unique<StreamGatherSource>(8000, false, nullptr),
                    std::move(ops), std::make_unique<QueryResultSink>());
      pipe.SetExecContext(&run_ctx);

      uint64_t rows = 0;
      int64_t sum = 0;
      bool used_gather = false;
      DataChunk chunk;
      while (true) {
        auto res = pipe.PullNextChunk(&chunk);
        EXPECT_TRUE(res.ok()) << res.status().message();
        if (!res.ok() || res.value() == SourceResult::FINISHED) {
          break;
        }
        if (pipe.IsUsingParallelGather()) {
          used_gather = true;
        }
        for (size_t r = 0; r < chunk.size(); ++r) {
          const Value vb = chunk.data(0).GetValue(r);
          const Value vp = chunk.data(1).GetValue(r);
          if (!vb.IsNull()) {
            sum += vb.GetInt4();
          }
          if (!vp.IsNull()) {
            sum += vp.GetInt4();
          }
        }
        rows += chunk.size();
      }
      if (saw_gather != nullptr) {
        *saw_gather = used_gather;
      }
      state->Cleanup();
      return {rows, sum};
    };

    bool seq_gather = false;
    bool par_gather = false;
    const auto seq_out = run_join(1u, &seq_gather);
    const auto par_out = run_join(4u, &par_gather);
    EXPECT_FALSE(seq_gather);
    EXPECT_TRUE(par_gather);
    EXPECT_EQ(par_out, seq_out);
    EXPECT_EQ(par_out.first, (jt == JoinType::LEFT) ? 6000u : 10000u);
  }

  EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);
}

TEST(RadixDagGatherParallelTest,
     AdaptiveHashJoinParallelPartitionedBuildDoesNotFalseEmptySkip) {
  const std::filesystem::path db_dir =
      std::filesystem::temp_directory_path() /
      ("rocksql_p54b_aqe3_reg_" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::remove_all(db_dir);

  DbConfig cfg;
  cfg.data_dir = db_dir.string();
  cfg.max_parallel_workers_per_gather = 4;
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();

  std::optional<Session> sess_opt;
  sess_opt.emplace(db.get());
  Session& sess = *sess_opt;
  auto run_sql =
      [&](const std::string& sql) -> std::vector<std::vector<Value>> {
    auto res = sess.Execute(sql);
    EXPECT_TRUE(res.ok()) << sql << " => " << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return {};
    }
    return res.value()[0].rows;
  };

  run_sql("CREATE TABLE big_src (id INT PRIMARY KEY, v INT NOT NULL)");
  run_sql("CREATE TABLE small_probe (id INT PRIMARY KEY, v INT NOT NULL)");
  run_sql(
      "INSERT INTO big_src SELECT g, g * 2 FROM generate_series(1, 5000) AS g");
  run_sql(
      "INSERT INTO small_probe SELECT g, g * 3 FROM generate_series(1, 2000) "
      "AS g");
  run_sql("ANALYZE big_src; ANALYZE small_probe;");

  // Materialized CTE (`5000` rows >= 4096 Radix HashJoin threshold) joined
  // `INNER` with `small_probe` (`2000` rows < `min_parallel_rows = 4096`)
  // uses a parallel partitioned build populating `in_mem_partitions` while
  // leaving legacy `build_ht` empty. Must NOT falsely trigger
  // `empty-build-skip`!
  run_sql("SET enable_aqe = on");
  run_sql("SET enable_mergejoin = off");
  run_sql("SET enable_nestloop = off");

  const std::string sql =
      "WITH m AS MATERIALIZED (SELECT id, v FROM big_src) "
      "SELECT COUNT(*), SUM(m.v + p.v) "
      "FROM m INNER JOIN small_probe p ON m.id = p.id";

  run_sql("SET max_parallel_workers_per_gather = 1");
  auto r1 = run_sql(sql);
  ASSERT_EQ(r1.size(), 1u);
  EXPECT_EQ(r1[0][0].GetInt8(), 2000);

  run_sql("SET max_parallel_workers_per_gather = 4");
  auto r4 = run_sql(sql);
  ASSERT_EQ(r4.size(), 1u);
  EXPECT_EQ(r4[0][0].GetInt8(), 2000);
  EXPECT_EQ(r4, r1);

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  sess_opt.reset();
  db.reset();
  std::filesystem::remove_all(db_dir);
}

}  // namespace
}  // namespace rocksql
