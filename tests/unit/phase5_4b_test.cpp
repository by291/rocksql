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

#include "common/type.hpp"
#include "execution/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/memory_manager.hpp"
#include "execution/operator_base.hpp"
#include "execution/parallel_executor.hpp"
#include "execution/pipeline.hpp"
#include "execution/range_split_utils.hpp"
#include "execution/tuple_data_collection.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/rocks_engine.hpp"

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
  const auto dir = std::filesystem::temp_directory_path() /
                   ("rocksql_p54b_" + tag + "_" +
                    std::to_string(seq.fetch_add(1)));
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

}  // namespace

TEST(Phase54bTest, ComputeMidpointKeyPrefixFreeAndEdgeCases) {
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

TEST(Phase54bTest, DynamicRangeQueueSkewWorkStealingAndNoWaitMode) {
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

    ParallelExecutor pool(/*num_threads=*/4);
    Status st = pool.RunParallel(4, nullptr, [&](uint32_t wid) -> Status {
      uint64_t local_processed = 0;
      KeyRange rng;
      while (queue.ClaimRange(wid, &rng)) {
        std::string local_end = rng.end_key;
        auto decode_be = [](const std::string& s) -> uint32_t {
          uint32_t v = 0;
          for (size_t i = 0; i < 4; ++i) {
            v = (v << 8) |
                (i < s.size() ? static_cast<uint8_t>(s[i]) : 0u);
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
              queue.MaybeSplitActive(wid, next_key, &local_end, rows_in_range);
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

TEST(Phase54bTest, ParallelSeqScanAndIndexScanDynamicSplitPrefixFreeParity) {
  const auto dir = MakeTempTestDir("scan_split_parity");
  DbConfig cfg;
  cfg.data_dir = dir.string();

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  ASSERT_TRUE(
      db->engine()
          ->db()
          ->SetOptions(db->engine()->cf_data(),
                       {{"disable_auto_compactions", "true"}})
          .ok());
  Session sess(db.get());

  ASSERT_TRUE(
      sess.Execute("CREATE TABLE t_int (id INT PRIMARY KEY, grp INT, payload TEXT)")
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
        db->engine()->db()->Flush(flush_opts, db->engine()->cf_data()).ok());
    ASSERT_TRUE(
        sess.Execute("INSERT INTO t_txt SELECT 'key_' || lpad(g::TEXT, 6, '0'), g "
                     "FROM generate_series(" +
                     std::to_string(lo) + ", " + std::to_string(hi) + ") AS g")
            .ok());
    ASSERT_TRUE(
        db->engine()->db()->Flush(flush_opts, db->engine()->cf_data()).ok());
  }

  ASSERT_TRUE(sess.Execute("ANALYZE t_int").ok());
  ASSERT_TRUE(sess.Execute("ANALYZE t_txt").ok());

  auto query_one = [&](const std::string& sql, int workers) -> std::vector<Value> {
    EXPECT_TRUE(
        sess.Execute("SET max_parallel_workers_per_gather = " +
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

  EXPECT_EQ(db->memory_manager()->CurrentBytes(), 0u);
  db.reset();
  std::filesystem::remove_all(dir);
}

}  // namespace
}  // namespace rocksql
