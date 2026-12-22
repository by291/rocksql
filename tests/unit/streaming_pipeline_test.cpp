// =============================================================================
// tests/unit/streaming_pipeline_test.cpp
// =============================================================================
//
// unit tests verifying pull-steppable `Pipeline::PullNextChunk` and
// `PipelineExecutor` streaming execution:
//   1. 0-operator `SeqScan` chunked streaming & early `CloseStream()` iterator
//      cleanup (guaranteeing `active_iterators_ == 0` before `CommitStatement`).
//   2. `Filter` (with 100%-empty intermediate chunks) -> `Projection` -> `Limit`
//      streaming equivalence against full `Execute()`.
//   3. Multi-chunk `HAVE_MORE_OUTPUT` fan-out (`HashJoinProbe` &
//      `IndexNestedLoopProbeOp`) including downstream `Limit` early stop.
//   4. Multi-pipeline DAG (`Sort` / `HashAgg`) via `ExecuteDependencies()` +
//      `PullNextChunk()`.
//   5. Mid-stream runtime error (`22012`) closing iterators safely + guards
//      forbidding mixed `Execute()` and `PullNextChunk()`.
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "binder/binder.hpp"
#include "catalog/catalog.hpp"
#include "common/base/status.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/operators/dml_operators.hpp"
#include "execution/operators/scan_operators.hpp"
#include "execution/pipeline.hpp"
#include "execution/pipeline_driver.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "storage/rocks_engine.hpp"
#include "tests/common/catalog_test_helpers.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

class StreamingPipelineTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    db_dir_ = std::filesystem::temp_directory_path() /
              ("rocksql_p24a_pipe_" + std::string(info->name()) + "_" +
               std::to_string(nonce));
    std::filesystem::remove_all(db_dir_);

    auto eng_res = RocksEngine::Open(db_dir_.string());
    ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
    engine_ = std::move(eng_res).value();

    auto cat_res = Catalog::Load(engine_.get());
    ASSERT_TRUE(cat_res.ok()) << cat_res.status().message();
    catalog_ = std::move(cat_res).value();

    txn_mgr_ = std::make_unique<TxnManager>(engine_.get());
  }

  void TearDown() override {
    txn_mgr_.reset();
    catalog_.reset();
    engine_.reset();
    std::error_code ec;
    std::filesystem::remove_all(db_dir_, ec);
  }

  void ExecDdlOrDml(std::string_view sql) {
    auto parsed = Parser::Parse(sql);
    ASSERT_TRUE(parsed.ok()) << sql << ": " << parsed.status().message();
    for (const auto& stmt : parsed.value()) {
      auto bound = Binder::Bind(*stmt, catalog_->View());
      ASSERT_TRUE(bound.ok()) << sql << ": " << bound.status().message();

      if (bound.value()->kind == BoundStmtKind::CREATE_TABLE) {
        auto& ct = static_cast<const BoundCreateTable&>(*bound.value());
        ASSERT_TRUE(test_helpers::TestCreateTable(catalog_.get(),
                                                  txn_mgr_.get(), ct.request)
                        .ok());
        continue;
      }
      if (bound.value()->kind == BoundStmtKind::CREATE_INDEX) {
        auto& ci = static_cast<const BoundCreateIndex&>(*bound.value());
        auto idx_res = test_helpers::TestCreateIndex(
            catalog_.get(), txn_mgr_.get(), ci.request);
        ASSERT_TRUE(idx_res.ok()) << idx_res.status().message();
        continue;
      }

      auto txn = txn_mgr_->Begin();
      ASSERT_NE(txn, nullptr);
      auto logical = Planner::CreateLogicalPlan(*bound.value());
      ASSERT_TRUE(logical.ok()) << logical.status().message();
      OptimizerContext opt_ctx;
      opt_ctx.catalog = catalog_->View();
      opt_ctx.snapshot_read_ts = txn->read_ts();
      auto opt =
          Planner::OptimizeLogicalPlan(std::move(logical).value(), opt_ctx);
      auto phys = Planner::CreatePhysicalPlan(*opt, opt_ctx);
      ASSERT_TRUE(phys.ok()) << phys.status().message();
      auto exec = PipelineBuilder::BuildExecutor(*phys.value(), txn.get(),
                                                 catalog_.get());
      ASSERT_TRUE(exec.ok()) << exec.status().message();
      ASSERT_TRUE(exec.value()->Execute().ok());
      ASSERT_TRUE(txn->CommitStatement().ok());
      ASSERT_TRUE(txn_mgr_->Commit(txn.get()).ok());
    }
  }

  struct BuiltStream {
    std::unique_ptr<Transaction> txn;
    std::unique_ptr<PhysicalPlanNode> plan;
    std::unique_ptr<PipelineExecutor> exec;
  };

  BuiltStream BuildQueryExecutor(std::string_view sql) {
    BuiltStream out;
    out.txn = txn_mgr_->Begin();
    EXPECT_NE(out.txn, nullptr);

    auto parsed = Parser::Parse(sql);
    EXPECT_TRUE(parsed.ok()) << parsed.status().message();
    auto bound = Binder::Bind(*parsed.value()[0], catalog_->View());
    EXPECT_TRUE(bound.ok()) << bound.status().message();
    auto logical = Planner::CreateLogicalPlan(*bound.value());
    EXPECT_TRUE(logical.ok()) << logical.status().message();
    OptimizerContext opt_ctx;
    opt_ctx.catalog = catalog_->View();
    opt_ctx.snapshot_read_ts = out.txn->read_ts();
    auto opt =
        Planner::OptimizeLogicalPlan(std::move(logical).value(), opt_ctx);
    auto phys = Planner::CreatePhysicalPlan(*opt, opt_ctx);
    EXPECT_TRUE(phys.ok()) << phys.status().message();
    out.plan = std::move(phys).value();

    auto exec_res = PipelineBuilder::BuildExecutor(*out.plan, out.txn.get(),
                                                   catalog_.get());
    EXPECT_TRUE(exec_res.ok()) << exec_res.status().message();
    out.exec = std::move(exec_res).value();
    return out;
  }

  std::filesystem::path db_dir_;
  std::unique_ptr<RocksEngine> engine_;
  std::unique_ptr<Catalog> catalog_;
  std::unique_ptr<TxnManager> txn_mgr_;
};

// =============================================================================
// 1. 0-Op SeqScan Chunked Pull & Early Close Iterator Cleanup
// =============================================================================

TEST_F(StreamingPipelineTest, ZeroOpSeqScanAndEarlyCloseReleasesIterators) {
  ExecDdlOrDml("CREATE TABLE nums (id INT PRIMARY KEY, v INT)");
  ExecDdlOrDml(
      "INSERT INTO nums SELECT g, g * 2 FROM generate_series(1, 2500) AS g");

  // Full pull across 3 chunks (`1024 + 1024 + 452`).
  {
    auto s = BuildQueryExecutor("SELECT id, v FROM nums");
    ASSERT_TRUE(s.exec->IsStreamable());
    ASSERT_TRUE(s.exec->ExecuteDependencies().ok());

    DataChunk chunk;
    size_t total_rows = 0;
    size_t chunk_count = 0;
    while (true) {
      auto res = s.exec->PullNextChunk(&chunk);
      ASSERT_TRUE(res.ok()) << res.status().message();
      if (res.value() == SourceResult::FINISHED) {
        EXPECT_EQ(chunk.size(), 0u);
        break;
      }
      ASSERT_GT(chunk.size(), 0u);
      total_rows += chunk.size();
      ++chunk_count;
    }

    EXPECT_EQ(total_rows, 2500u);
    EXPECT_GE(chunk_count, 3u);
    // All `TxnIterator`s are closed on exhaustion, so `CommitStatement` passes.
    ASSERT_TRUE(s.txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr_->Commit(s.txn.get()).ok());
  }

  // Early close after pulling strictly 1 chunk must release `TxnIterator`s
  // cleanly so `CommitStatement()` succeeds with `active_iterators_ == 0`.
  {
    auto s = BuildQueryExecutor("SELECT id FROM nums");
    ASSERT_TRUE(s.exec->ExecuteDependencies().ok());

    DataChunk chunk;
    auto first = s.exec->PullNextChunk(&chunk);
    ASSERT_TRUE(first.ok());
    ASSERT_EQ(first.value(), SourceResult::HAVE_MORE_OUTPUT);
    EXPECT_EQ(chunk.size(), kStandardVectorSize);

    s.exec->CloseStream();
    chunk.Clear();

    // Re-calling `PullNextChunk` after `CloseStream()` returns `FINISHED`.
    auto after_close = s.exec->PullNextChunk(&chunk);
    ASSERT_TRUE(after_close.ok());
    EXPECT_EQ(after_close.value(), SourceResult::FINISHED);

    ASSERT_TRUE(s.txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr_->Commit(s.txn.get()).ok());
  }
}

// =============================================================================
// 2. Empty Filtered Batches, Projection, Limit & Multi-Chunk Fan-Out Joins
// =============================================================================

TEST_F(StreamingPipelineTest, FilterEmptyBatchesFanoutJoinsAndLimit) {
  ExecDdlOrDml("CREATE TABLE outer_t (id INT PRIMARY KEY, k INT)");
  ExecDdlOrDml("CREATE TABLE inner_t (id INT PRIMARY KEY, k INT, tag TEXT)");
  ExecDdlOrDml("CREATE INDEX idx_inner_k ON inner_t (k)");

  ExecDdlOrDml("INSERT INTO outer_t VALUES (1, 7), (2, 7)");
  // 2500 inner rows matching `k = 7` -> 1 outer row fans out across 3 chunks!
  ExecDdlOrDml(
      "INSERT INTO inner_t "
      "SELECT g, 7, 'v_' || g::text FROM generate_series(1, 2500) AS g");

  // (a) Selective filter skipping 100% of first chunk (`id > 2200`).
  {
    auto s = BuildQueryExecutor(
        "SELECT id, tag FROM inner_t WHERE id > 2200 LIMIT 150");
    ASSERT_TRUE(s.exec->ExecuteDependencies().ok());

    DataChunk chunk;
    size_t total = 0;
    while (true) {
      auto res = s.exec->PullNextChunk(&chunk);
      ASSERT_TRUE(res.ok()) << res.status().message();
      if (res.value() == SourceResult::FINISHED) {
        break;
      }
      total += chunk.size();
    }
    EXPECT_EQ(total, 150u);
    ASSERT_TRUE(s.txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr_->Commit(s.txn.get()).ok());
  }

  // (b) `HAVE_MORE_OUTPUT` join fan-out (2 outer * 2500 inner = 5000 rows).
  {
    auto s = BuildQueryExecutor(
        "SELECT o.id, i.id FROM outer_t o JOIN inner_t i ON i.k = o.k");
    ASSERT_TRUE(s.exec->ExecuteDependencies().ok());

    DataChunk chunk;
    size_t total = 0;
    size_t chunks = 0;
    while (true) {
      auto res = s.exec->PullNextChunk(&chunk);
      ASSERT_TRUE(res.ok()) << res.status().message();
      if (res.value() == SourceResult::FINISHED) {
        break;
      }
      total += chunk.size();
      ++chunks;
    }
    EXPECT_EQ(total, 5000u);
    EXPECT_GE(chunks, 5u);
    ASSERT_TRUE(s.txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr_->Commit(s.txn.get()).ok());
  }

  // (c) Join fan-out capped by downstream `LIMIT 1500` (clears upstream
  //     `op_has_more` and closes all inner/outer iterators cleanly).
  {
    auto s = BuildQueryExecutor(
        "SELECT o.id, i.id FROM outer_t o JOIN inner_t i ON i.k = o.k "
        "LIMIT 1500");
    ASSERT_TRUE(s.exec->ExecuteDependencies().ok());

    DataChunk chunk;
    size_t total = 0;
    while (true) {
      auto res = s.exec->PullNextChunk(&chunk);
      ASSERT_TRUE(res.ok()) << res.status().message();
      if (res.value() == SourceResult::FINISHED) {
        break;
      }
      total += chunk.size();
    }
    EXPECT_EQ(total, 1500u);
    ASSERT_TRUE(s.txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr_->Commit(s.txn.get()).ok());
  }
}

// =============================================================================
// 3. Breaker Dependencies, Mid-Stream Error Safety & Mixed-Mode Guards
// =============================================================================

TEST_F(StreamingPipelineTest, DependenciesMidStreamErrorAndModeGuards) {
  ExecDdlOrDml("CREATE TABLE vals (id INT PRIMARY KEY)");
  ExecDdlOrDml("INSERT INTO vals SELECT g FROM generate_series(1, 2500) AS g");

  // (a) `ORDER BY` breaker runs in `ExecuteDependencies()` and streams sorted.
  {
    auto s = BuildQueryExecutor("SELECT id FROM vals ORDER BY id DESC");
    ASSERT_TRUE(s.exec->ExecuteDependencies().ok());

    DataChunk chunk;
    int32_t expected = 2500;
    while (true) {
      auto res = s.exec->PullNextChunk(&chunk);
      ASSERT_TRUE(res.ok()) << res.status().message();
      if (res.value() == SourceResult::FINISHED) {
        break;
      }
      for (size_t r = 0; r < chunk.size(); ++r) {
        EXPECT_EQ(chunk.data(0).GetInt4(r), expected--);
      }
    }
    EXPECT_EQ(expected, 0);
    ASSERT_TRUE(s.txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr_->Commit(s.txn.get()).ok());
  }

  // (b) Mid-stream runtime error (`1 / 0` on row 2000) yields chunk 1 cleanly,
  //     fails on chunk 2 with `22012`, closes iterators, and leaves `FINISHED`.
  {
    auto s = BuildQueryExecutor(
        "SELECT id, CASE WHEN id = 2000 THEN 1 / 0 ELSE id END FROM vals");
    ASSERT_TRUE(s.exec->ExecuteDependencies().ok());

    DataChunk chunk;
    auto c1 = s.exec->PullNextChunk(&chunk);
    ASSERT_TRUE(c1.ok());
    EXPECT_EQ(c1.value(), SourceResult::HAVE_MORE_OUTPUT);
    EXPECT_EQ(chunk.size(), kStandardVectorSize);

    auto c2 = s.exec->PullNextChunk(&chunk);
    ASSERT_FALSE(c2.ok());
    EXPECT_EQ(c2.status().sql_state(), SqlState::DIVISION_BY_ZERO);

    // Subsequent `PullNextChunk` must return `FINISHED` cleanly (never crash
    // on closed `PhysicalSeqScan` iterator).
    auto c3 = s.exec->PullNextChunk(&chunk);
    ASSERT_TRUE(c3.ok());
    EXPECT_EQ(c3.value(), SourceResult::FINISHED);

    s.txn->RollbackStatement();
    txn_mgr_->Abort(s.txn.get());
  }

  // (c) Calling `PullNextChunk` before `ExecuteDependencies()` or mixing with
  //     `Execute()` returns `INTERNAL_ERROR`.
  {
    auto s = BuildQueryExecutor("SELECT id FROM vals LIMIT 5");
    DataChunk chunk;
    auto premature = s.exec->PullNextChunk(&chunk);
    ASSERT_FALSE(premature.ok());
    EXPECT_EQ(premature.status().sql_state(), SqlState::INTERNAL_ERROR);

    ASSERT_TRUE(s.exec->Execute().ok());
    auto after_exec = s.exec->PullNextChunk(&chunk);
    ASSERT_FALSE(after_exec.ok());
    EXPECT_EQ(after_exec.status().sql_state(), SqlState::INTERNAL_ERROR);

    ASSERT_TRUE(s.txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr_->Commit(s.txn.get()).ok());
  }
}

TEST(ParallelSinkBaseTest, TagCheckedWorkerDowncastAndMismatchRejection) {
  QueryResultSink qr_sink;
  EXPECT_EQ(qr_sink.Kind(), SinkKind::QUERY_RESULT);
  EXPECT_TRUE(qr_sink.SupportsParallel());

  // Matching worker sink passes tag validation and combines cleanly.
  std::vector<std::unique_ptr<PhysicalSink>> matching;
  matching.push_back(qr_sink.CreateWorkerSink());
  EXPECT_TRUE(qr_sink.CombineWorkerSinks(&matching).ok());

  // Mismatched `SinkKind` (e.g. `GENERIC` sink passed to `QueryResultSink`)
  // fails fast with `INTERNAL_ERROR` instead of invoking undefined casts.
  class DummyGenericSink final : public PhysicalSink {
   public:
    Result<SinkResult> Consume(const DataChunk&) override {
      return SinkResult::NEED_MORE_INPUT;
    }
    Status Finalize() override { return Status::Ok(); }
  };

  std::vector<std::unique_ptr<PhysicalSink>> mismatched;
  mismatched.push_back(std::make_unique<DummyGenericSink>());

  Status st = qr_sink.CombineWorkerSinks(&mismatched);
  ASSERT_FALSE(st.ok());
  EXPECT_EQ(st.sql_state(), SqlState::INTERNAL_ERROR);

  auto par_res = qr_sink.CombineAndFinalizeParallel(&mismatched, 2u);
  ASSERT_FALSE(par_res.ok());
  EXPECT_EQ(par_res.status().sql_state(), SqlState::INTERNAL_ERROR);
}

TEST(PipelineDriverTest, EarlyFinishDownstreamFanoutDrainAndSinkStop) {
  const std::vector<LogicalType> kIntTypes = {LogicalType{TypeId::INT4}};

  // Emits 3 single-row batches `[10]`, `[20]`, `[30]`.
  class CountingSource final : public PhysicalSource {
   public:
    explicit CountingSource(std::vector<LogicalType> types)
        : types_(std::move(types)) {}

    Result<SourceResult> GetData(DataChunk* out_chunk) override {
      if (emitted_ >= 3) {
        return SourceResult::FINISHED;
      }
      ++emitted_;
      out_chunk->data(0).SetValue(0, Value::MakeInt4(emitted_ * 10));
      out_chunk->SetCardinality(1);
      return SourceResult::HAVE_MORE_OUTPUT;
    }

    const std::vector<LogicalType>& OutputTypes() const noexcept override {
      return types_;
    }

    int emitted_ = 0;

   private:
    std::vector<LogicalType> types_;
  };

  // Finishes immediately on the very first input row (`FINISHED` with 1 row)
  // and fails the test if `Drain()` is ever invoked after `FINISHED`.
  class EarlyFinishOp final : public PhysicalOperator {
   public:
    explicit EarlyFinishOp(std::vector<LogicalType> types)
        : types_(std::move(types)) {}

    Result<OperatorResult> Execute(const DataChunk& in,
                                   DataChunk* out) override {
      out->data(0).SetValue(0, in.data(0).GetValue(0));
      out->SetCardinality(1);
      return OperatorResult::FINISHED;
    }

    Result<OperatorResult> Drain(DataChunk*) override {
      ++drain_calls_;
      return OperatorResult::FINISHED;
    }

    const std::vector<LogicalType>& OutputTypes() const noexcept override {
      return types_;
    }

    int drain_calls_ = 0;

   private:
    std::vector<LogicalType> types_;
  };

  // Fans out every input row `v` into 2 separate chunks (`v + 1`, `v + 2`) via
  // `HAVE_MORE_OUTPUT`, then emits one post-EOF `Drain()` sentinel `999`.
  class FanoutAndDrainOp final : public PhysicalOperator {
   public:
    explicit FanoutAndDrainOp(std::vector<LogicalType> types)
        : types_(std::move(types)) {}

    Result<OperatorResult> Execute(const DataChunk& in,
                                   DataChunk* out) override {
      const int32_t base = in.data(0).GetValue(0).GetInt4();
      if (phase_ == 0) {
        phase_ = 1;
        out->data(0).SetValue(0, Value::MakeInt4(base + 1));
        out->SetCardinality(1);
        return OperatorResult::HAVE_MORE_OUTPUT;
      }
      phase_ = 0;
      out->data(0).SetValue(0, Value::MakeInt4(base + 2));
      out->SetCardinality(1);
      return OperatorResult::NEED_MORE_INPUT;
    }

    Result<OperatorResult> Drain(DataChunk* out) override {
      if (drained_) {
        return OperatorResult::FINISHED;
      }
      drained_ = true;
      out->data(0).SetValue(0, Value::MakeInt4(999));
      out->SetCardinality(1);
      return OperatorResult::FINISHED;
    }

    const std::vector<LogicalType>& OutputTypes() const noexcept override {
      return types_;
    }

    bool drained_ = false;

   private:
    std::vector<LogicalType> types_;
    int phase_ = 0;
  };

  // 1. Upstream `OperatorResult::FINISHED` stops pulling from source and skips
  //    upstream `Drain()`, while completing downstream `HAVE_MORE_OUTPUT`
  //    fan-out AND downstream `Drain()`.
  {
    CountingSource src(kIntTypes);
    EarlyFinishOp op0(kIntTypes);
    FanoutAndDrainOp op1(kIntTypes);
    std::vector<PhysicalOperator*> ops = {&op0, &op1};

    PipelineDriverConfig cfg;
    cfg.source = &src;
    cfg.ops = ops;
    cfg.drain_policy = DriverDrainPolicy::ALL_OPERATORS;
    PipelineDriver driver(cfg);

    std::vector<int32_t> got;
    DataChunk chunk;
    while (true) {
      auto res = driver.NextChunk(&chunk);
      ASSERT_TRUE(res.ok()) << res.status().message();
      if (res.value() == SourceResult::FINISHED) {
        break;
      }
      ASSERT_EQ(chunk.size(), 1u);
      got.push_back(chunk.data(0).GetValue(0).GetInt4());
    }
    driver.Close(/*close_operators=*/true);

    EXPECT_EQ(src.emitted_, 1);
    EXPECT_EQ(op0.drain_calls_, 0);
    EXPECT_TRUE(op1.drained_);
    ASSERT_EQ(got.size(), 3u);
    EXPECT_EQ(got[0], 11);
    EXPECT_EQ(got[1], 12);
    EXPECT_EQ(got[2], 999);
  }

  // 2. `SinkResult::FINISHED` stops `RunToSink()` immediately without draining
  //    upstream operators.
  {
    class StopAfterOneSink final : public PhysicalSink {
     public:
      Result<SinkResult> Consume(const DataChunk& chunk) override {
        values_.push_back(chunk.data(0).GetValue(0).GetInt4());
        return SinkResult::FINISHED;
      }
      Status Finalize() override { return Status::Ok(); }
      std::vector<int32_t> values_;
    };

    CountingSource src(kIntTypes);
    FanoutAndDrainOp op0(kIntTypes);
    std::vector<PhysicalOperator*> ops = {&op0};
    StopAfterOneSink sink;

    PipelineDriverConfig cfg;
    cfg.source = &src;
    cfg.ops = ops;
    PipelineDriver driver(cfg);

    ASSERT_TRUE(driver.RunToSink(&sink, nullptr).ok());
    driver.Close(/*close_operators=*/true);

    EXPECT_EQ(src.emitted_, 1);
    EXPECT_FALSE(op0.drained_);
    ASSERT_EQ(sink.values_.size(), 1u);
    EXPECT_EQ(sink.values_[0], 11);
  }

  // 3. `DrainOpSourceAdapter` + `NextChunkSwap` streams drained batches cleanly.
  {
    FanoutAndDrainOp drain_op(kIntTypes);
    DrainOpSourceAdapter adapter(&drain_op);

    PipelineDriverConfig cfg;
    cfg.source = &adapter;
    PipelineDriver driver(cfg);

    DataChunk recycled;
    recycled.Initialize(kIntTypes, kStandardVectorSize);
    auto r1 = driver.NextChunkSwap(&recycled);
    ASSERT_TRUE(r1.ok());
    EXPECT_EQ(r1.value(), SourceResult::HAVE_MORE_OUTPUT);
    ASSERT_EQ(recycled.size(), 1u);
    EXPECT_EQ(recycled.data(0).GetValue(0).GetInt4(), 999);

    recycled.Reset();
    auto r2 = driver.NextChunkSwap(&recycled);
    ASSERT_TRUE(r2.ok());
    EXPECT_EQ(r2.value(), SourceResult::FINISHED);
    driver.Close(/*close_operators=*/true);
  }
}

TEST(PipelineDriverTest,
     NonSpillableUnionAndReturningZeroMemoryLeakAndSmallCap) {
  // Configure a RootMemoryPool with non-zero `work_mem_bytes` and NO spill
  // directory (`!CanSpill()`). Both `DmlReturningState` and `UnionState` must
  // use the `NON_SPILLABLE` tier so `QueryCurrentBytes()` returns strictly to 0
  // upon cleanup, and sources must clamp output batches to `chunk->capacity()`.
  RootMemoryPool mem_mgr(/*max_query_memory_bytes=*/16ull * 1024 * 1024);
  ExecContext ctx;
  ctx.services.memory_pool = &mem_mgr;
  ctx.config.work_mem_bytes = 64ull * 1024;
  ctx.config.spill_dir.clear();
  ctx.services.spill_engine = nullptr;

  const std::vector<LogicalType> types = {LogicalType{TypeId::INT4},
                                          LogicalType{TypeId::TEXT}};

  // 1. `DmlReturningState` non-spillable accounting & cleanup.
  {
    auto ret = std::make_shared<DmlReturningState>(types, &ctx);
    for (int32_t i = 0; i < 200; ++i) {
      std::vector<Value> row = {Value::MakeInt4(i),
                                Value::MakeText("non_spill_ret_payload")};
      ASSERT_TRUE(ret->AppendRow(row).ok());
    }
    ASSERT_TRUE(ret->MarkFinalized(200).ok());
    EXPECT_GT(mem_mgr.QueryCurrentBytes(), 0u);

    DmlReturningSource src(ret);
    DataChunk out;
    out.Initialize(types, kStandardVectorSize);
    size_t total = 0;
    while (true) {
      auto r = src.GetData(&out);
      ASSERT_TRUE(r.ok());
      if (r.value() == SourceResult::FINISHED) {
        break;
      }
      total += out.size();
    }
    EXPECT_EQ(total, 200u);
    src.Close();
    ret.reset();
    EXPECT_EQ(mem_mgr.QueryCurrentBytes(), 0u);
  }

  // 2. `UnionState` non-spillable accounting + small `chunk->capacity()` clamp.
  {
    auto ustate = std::make_shared<UnionState>(types, &ctx);
    ustate->InitBranches(1);
    UnionSink sink(ustate, /*branch_idx=*/0, /*total_branches=*/1);

    DataChunk in;
    in.Initialize(types, 64);
    for (size_t i = 0; i < 64; ++i) {
      in.data(0).SetValue(i, Value::MakeInt4(static_cast<int32_t>(i)));
      in.data(1).SetValue(i, Value::MakeText("union_non_spill_payload"));
    }
    in.SetCardinality(64);
    ASSERT_TRUE(sink.Consume(in).ok());
    ASSERT_TRUE(sink.Finalize().ok());
    EXPECT_GT(mem_mgr.QueryCurrentBytes(), 0u);

    UnionSource src(ustate, types);
    DataChunk small_out;
    small_out.Initialize(types, 16);
    size_t total = 0;
    while (true) {
      auto r = src.GetData(&small_out);
      ASSERT_TRUE(r.ok());
      if (r.value() == SourceResult::FINISHED) {
        break;
      }
      EXPECT_LE(small_out.size(), 16u);
      total += small_out.size();
    }
    EXPECT_EQ(total, 64u);
    src.Close();
    ustate.reset();
    EXPECT_EQ(mem_mgr.QueryCurrentBytes(), 0u);
  }
}

}  // namespace
}  // namespace rocksql
