// =============================================================================
// tests/unit/native_parallel_exec_test.cpp — Native Parallel Exec Unit Tests
// =============================================================================
//
// Verifies native parallel source/operator/sink interfaces in isolation:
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
#include <filesystem>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

#include <rocksdb/options.h>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "runtime/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/operator_base.hpp"
#include "execution/operators/cte_subquery_operators.hpp"
#include "execution/operators/hash_agg_distinct_operators.hpp"
#include "execution/operators/join_operators.hpp"
#include "execution/operators/scan_operators.hpp"
#include "execution/operators/sort_topn_operators.hpp"
#include "execution/operators/window_setop_operators.hpp"
#include "runtime/resource/cooperative_scheduler.hpp"
#include "execution/pipeline.hpp"
#include "execution/runtime_filter.hpp"
#include "function/function_registry.hpp"
#include "planner/physical_plan.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/rocks_engine_test_access.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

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

TEST(NativeParallelExecTest, NativeVirtualParallelInterfacesMockPipelineAndFallback) {
  CooperativeScheduler pool(CooperativeSchedulerConfig{
      .compute_cores = 4, .olap_max_cores = 4, .lazy_start = false});
  ExecContext ctx;
  ctx.services.scheduler = &pool;
  ctx.config.max_parallel_workers = 4;
  ctx.config.enable_aqe = true;
  ctx.config.min_parallel_rows = 4096.0;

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

// =============================================================================
// Task 2: `RocksEngine::CollectRangeSplitKeys`, `preserve_order`, and
//         Native Parallel `PhysicalIndexScan` (With Guardrails G1/G2)
// =============================================================================

namespace fs = std::filesystem;

class ScopedTestTempDir {
 public:
  explicit ScopedTestTempDir(const std::string& suffix) {
    path_ = fs::temp_directory_path() / ("rocksql_p5_4a_unit_" + suffix);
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

std::shared_ptr<TableCatalogEntry> MakeIndexedTestTable() {
  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 77;
  tbl->table_name = "items";
  tbl->schema_version = 1;
  tbl->columns = {
      ColumnDef(0, "id", LogicalType{TypeId::INT4}, false),
      ColumnDef(1, "grp", LogicalType{TypeId::INT4}, false),
      ColumnDef(2, "val", LogicalType{TypeId::INT4}, false),
  };
  tbl->pk_col_indices = {0};

  IndexCatalogEntry idx_grp;
  idx_grp.index_id = 101;
  idx_grp.index_name = "idx_items_grp";
  idx_grp.is_unique = false;
  idx_grp.key_columns = {IndexColumnDef{1, false}};
  tbl->indexes.push_back(idx_grp);

  IndexCatalogEntry idx_val_u;
  idx_val_u.index_id = 102;
  idx_val_u.index_name = "idx_items_val_u";
  idx_val_u.is_unique = true;
  idx_val_u.key_columns = {IndexColumnDef{2, false}};
  tbl->indexes.push_back(idx_val_u);

  return tbl;
}

TEST(NativeParallelExecTest,
     RocksRangeSplitKeysAndParallelIndexScanWithOrderAndG1Guards) {
  ScopedTestTempDir tmp("index_scan_parallel");
  auto eng_res = RocksEngine::Open(tmp.path());
  ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
  std::unique_ptr<RocksEngine> engine = std::move(eng_res).value();

  TxnManager txn_mgr(engine.get());
  auto tbl = MakeIndexedTestTable();

  // Disable auto-compaction during setup so the 4 PK SSTs and 4 secondary-index
  // SSTs stay distinct on disk (avoiding L0->L1 merge into 1 tiny SST under
  // `level0_file_num_compaction_trigger = 4`).
  ASSERT_TRUE(RocksEngineTestAccess::Db(engine.get())
                  ->SetOptions(RocksEngineTestAccess::CfData(engine.get()),
                               {{"disable_auto_compactions", "true"}})
                  .ok());

  // Populate 4 flushed SST batches (4 x 400 = 1600 rows) for PK rows +
  // unique index, and 4 flushed SST batches for `idx_items_grp` (mirroring
  // multi-SST index backfill / L1 SST boundaries) so interior SST split keys
  // exist strictly inside BOTH `[0x01]` PK and `[0x02]` secondary-index spans.
  const std::vector<bool> asc_one{false};
  for (int32_t batch = 0; batch < 4; ++batch) {
    auto txn = txn_mgr.Begin(IsolationLevel::SERIALIZABLE);
    for (int32_t i = batch * 400; i < (batch + 1) * 400; ++i) {
      const int32_t id = i;
      const int32_t grp = i;
      const int32_t val = i * 10;
      const std::vector<Value> pk_v{Value::MakeInt4(id)};
      const std::vector<Value> val_v{Value::MakeInt4(val)};
      const std::vector<Value> row_v{Value::MakeInt4(id), Value::MakeInt4(grp),
                                     Value::MakeInt4(val)};

      const std::string pk_key =
          KeyCodec::EncodeTableLogicalKey(tbl->table_id, pk_v);
      const std::string row_val = RowCodec::EncodeLiveRow(1, row_v);
      ASSERT_TRUE(txn->BufferPut(pk_key, row_val, WriteIntent::INSERT).ok());

      bool has_null = false;
      const std::string val_u_key = KeyCodec::EncodeUniqueIndexKey(
          tbl->table_id, tbl->indexes[1].index_id, val_v, asc_one, pk_v,
          &has_null);
      const std::string val_u_val =
          KeyCodec::EncodeIndexValue(/*is_unique_non_null=*/true, pk_v);
      ASSERT_TRUE(
          txn->BufferPut(val_u_key, val_u_val, WriteIntent::INSERT).ok());
    }
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(txn.get()).ok());

    rocksdb::FlushOptions flush_opts;
    flush_opts.wait = true;
    ASSERT_TRUE(RocksEngineTestAccess::Db(engine.get())
                    ->Flush(flush_opts,
                            RocksEngineTestAccess::CfData(engine.get()))
                    .ok());
    ASSERT_TRUE(RocksEngineTestAccess::Db(engine.get())
                    ->Flush(flush_opts,
                            RocksEngineTestAccess::CfIndex(engine.get()))
                    .ok());
  }

  for (int32_t batch = 0; batch < 4; ++batch) {
    auto txn = txn_mgr.Begin(IsolationLevel::SERIALIZABLE);
    for (int32_t i = batch * 400; i < (batch + 1) * 400; ++i) {
      const std::vector<Value> pk_v{Value::MakeInt4(i)};
      const std::vector<Value> grp_v{Value::MakeInt4(i)};
      const std::string grp_key = KeyCodec::EncodeNonUniqueIndexKey(
          tbl->table_id, tbl->indexes[0].index_id, grp_v, asc_one, pk_v);
      const std::string grp_val =
          KeyCodec::EncodeIndexValue(/*is_unique_non_null=*/false, pk_v);
      ASSERT_TRUE(txn->BufferPut(grp_key, grp_val, WriteIntent::INSERT).ok());
    }
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(txn.get()).ok());

    rocksdb::FlushOptions flush_opts;
    flush_opts.wait = true;
    ASSERT_TRUE(RocksEngineTestAccess::Db(engine.get())
                    ->Flush(flush_opts,
                            RocksEngineTestAccess::CfIndex(engine.get()))
                    .ok());
  }

  // 1. Verify `RocksEngine::CollectRangeSplitKeys(start_key, end_key, max)`
  //    on BOTH `[0x01]` PK sub-ranges and `[0x02]` secondary index prefixes.
  {
    const std::vector<Value> k100{Value::MakeInt4(100)};
    const std::vector<Value> k1500{Value::MakeInt4(1500)};
    const std::string pk_start =
        KeyCodec::EncodeTableLogicalKey(tbl->table_id, k100);
    const std::string pk_end =
        KeyCodec::EncodeTableLogicalKey(tbl->table_id, k1500);
    const std::vector<std::string> pk_splits =
        engine->CollectRangeSplitKeys(pk_start, pk_end, /*max_splits=*/8);
    EXPECT_FALSE(pk_splits.empty());
    EXPECT_TRUE(std::is_sorted(pk_splits.begin(), pk_splits.end()));
    for (const std::string& sk : pk_splits) {
      EXPECT_GT(sk, pk_start);
      EXPECT_LT(sk, pk_end);
    }

    const std::string idx_prefix =
        KeyCodec::EncodeIndexPrefix(tbl->table_id, tbl->indexes[0].index_id);
    const std::string idx_end = KeyCodec::PrefixUpperBound(idx_prefix);
    const std::vector<std::string> idx_splits =
        engine->CollectRangeSplitKeys(idx_prefix, idx_end, /*max_splits=*/8);
    EXPECT_FALSE(idx_splits.empty());
    for (const std::string& sk : idx_splits) {
      EXPECT_GT(sk, idx_prefix);
      EXPECT_LT(sk, idx_end);
    }

    // Empty / max_splits <= 1 returns empty cleanly.
    EXPECT_TRUE(engine->CollectRangeSplitKeys(pk_start, pk_end, 1).empty());
    EXPECT_TRUE(engine->CollectRangeSplitKeys(pk_end, pk_start, 8).empty());
  }

  CooperativeScheduler par_exec(CooperativeSchedulerConfig{
      .compute_cores = 4, .olap_max_cores = 4, .lazy_start = false});
  ExecContext par_ctx;
  par_ctx.services.scheduler = &par_exec;
  par_ctx.config.max_parallel_workers = 4;

  ExecContext seq_ctx;
  seq_ctx.config.max_parallel_workers = 1;

  auto run_scan = [&](const Transaction* txn, const PhysicalIndexScanSpec& spec,
                      const std::vector<uint32_t>& cols, bool preserve_order,
                      const ExecContext& ctx, uint32_t* out_workers) {
    detail::PipelineTelemetryTable tel;
    PhysicalIndexScanNode dummy_node(tbl, spec.Clone(), cols, {}, 0);
    dummy_node.preserve_order = preserve_order;
    auto sink = std::make_unique<QueryResultSink>();
    QueryResultSink* sink_ptr = sink.get();

    Pipeline pipe(
        std::make_unique<PhysicalIndexScan>(tbl, spec.Clone(), cols, txn, &ctx,
                                            std::vector<RuntimeFilterProbeSpec>{},
                                            &tel, &dummy_node, 0,
                                            preserve_order),
        {}, std::move(sink), &dummy_node, {}, nullptr, &tel, &ctx);
    Status st = pipe.Execute();
    EXPECT_TRUE(st.ok()) << st.message();
    if (out_workers != nullptr) {
      uint32_t w = 0;
      for (const auto& rec : tel.records) {
        if (rec.plan_node == &dummy_node) {
          w = std::max(w, rec.workers_used);
        }
      }
      *out_workers = w;
    }
    return sink_ptr->TakeRows();
  };

  auto sort_rows = [](std::vector<std::vector<Value>>* rows) {
    std::sort(rows->begin(), rows->end(),
              [](const std::vector<Value>& a, const std::vector<Value>& b) {
                return a[0].GetInt4() < b[0].GetInt4();
              });
  };

  auto read_txn = txn_mgr.Begin(IsolationLevel::SERIALIZABLE);

  // 2. G1 Guardrail: single PK point lookup MUST stay strictly sequential.
  {
    PhysicalIndexScanSpec spec;
    PhysicalIndexScanRange r;
    r.is_point_lookup = true;
    r.eq_prefix_exprs.push_back(
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(42)));
    spec.ranges.push_back(std::move(r));

    uint32_t workers = 99;
    auto rows = run_scan(read_txn.get(), spec, {0, 2}, false, par_ctx, &workers);
    ASSERT_EQ(rows.size(), 1u);
    EXPECT_EQ(rows[0][0].GetInt4(), 42);
    EXPECT_EQ(rows[0][1].GetInt4(), 420);
    EXPECT_EQ(workers, 0u);
  }

  // 3. Large `IN` point lookup (>= 256 keys) parallelizes across workers and
  //    matches sequential row-for-row (both PK and non-covering unique index).
  {
    PhysicalIndexScanSpec pk_in_spec;
    PhysicalIndexScanSpec idx_in_spec;
    idx_in_spec.index = tbl->indexes[1];
    idx_in_spec.is_covering = false;
    for (int32_t i = 0; i < 400; ++i) {
      const int32_t id = i * 3;  // includes existing & missing keys
      PhysicalIndexScanRange pr;
      pr.is_point_lookup = true;
      pr.eq_prefix_exprs.push_back(
          std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(id)));
      pk_in_spec.ranges.push_back(std::move(pr));

      PhysicalIndexScanRange ir;
      ir.is_point_lookup = true;
      ir.eq_prefix_exprs.push_back(
          std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(id * 10)));
      idx_in_spec.ranges.push_back(std::move(ir));
    }

    uint32_t pk_w = 0;
    auto par_pk =
        run_scan(read_txn.get(), pk_in_spec, {0, 2}, false, par_ctx, &pk_w);
    auto seq_pk =
        run_scan(read_txn.get(), pk_in_spec, {0, 2}, false, seq_ctx, nullptr);
    EXPECT_GT(pk_w, 1u);
    sort_rows(&par_pk);
    sort_rows(&seq_pk);
    EXPECT_EQ(par_pk, seq_pk);

    uint32_t idx_w = 0;
    auto par_idx =
        run_scan(read_txn.get(), idx_in_spec, {0, 2}, false, par_ctx, &idx_w);
    auto seq_idx =
        run_scan(read_txn.get(), idx_in_spec, {0, 2}, false, seq_ctx, nullptr);
    EXPECT_GT(idx_w, 1u);
    sort_rows(&par_idx);
    sort_rows(&seq_idx);
    EXPECT_EQ(par_idx, seq_idx);
  }

  // 4. Wide single-range secondary index scan (non-covering & covering) splits
  //    across SSTs via `CollectRangeSplitKeys`, while `preserve_order == true`
  //    stays strictly sequential and preserves exact `ASC` ordering.
  {
    PhysicalIndexScanSpec rng_spec;
    rng_spec.index = tbl->indexes[0];
    rng_spec.is_covering = false;
    PhysicalIndexScanRange r;
    r.range_low = PhysicalIndexKeyBound{
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(100)), true};
    r.range_high = PhysicalIndexKeyBound{
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(1499)), true};
    rng_spec.ranges.push_back(std::move(r));

    uint32_t par_w = 0;
    auto par_rows =
        run_scan(read_txn.get(), rng_spec, {0, 1, 2}, false, par_ctx, &par_w);
    EXPECT_GT(par_w, 1u);
    EXPECT_EQ(par_rows.size(), 1400u);

    uint32_t ord_w = 99;
    auto ord_rows =
        run_scan(read_txn.get(), rng_spec, {0, 1, 2}, true, par_ctx, &ord_w);
    EXPECT_EQ(ord_w, 0u);
    ASSERT_EQ(ord_rows.size(), 1400u);
    for (size_t i = 0; i < ord_rows.size(); ++i) {
      EXPECT_EQ(ord_rows[i][1].GetInt4(), static_cast<int32_t>(100 + i));
    }

    sort_rows(&par_rows);
    EXPECT_EQ(par_rows, ord_rows);
  }

  // 4b. G1 Guardrail on narrow single-SST range + multi-range parallel scan.
  {
    PhysicalIndexScanSpec narrow_spec;
    narrow_spec.index = tbl->indexes[0];
    narrow_spec.is_covering = true;
    PhysicalIndexScanRange nr;
    nr.range_low = PhysicalIndexKeyBound{
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(10)), true};
    nr.range_high = PhysicalIndexKeyBound{
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(50)), true};
    narrow_spec.ranges.push_back(std::move(nr));

    uint32_t narrow_w = 99;
    auto narrow_rows =
        run_scan(read_txn.get(), narrow_spec, {0, 1}, false, par_ctx,
                 &narrow_w);
    EXPECT_EQ(narrow_rows.size(), 41u);
    EXPECT_EQ(narrow_w, 0u);

    PhysicalIndexScanSpec multi_spec;
    multi_spec.index = tbl->indexes[0];
    multi_spec.is_covering = true;
    for (int32_t base : {10, 500, 900, 1300}) {
      PhysicalIndexScanRange mr;
      mr.range_low = PhysicalIndexKeyBound{
          std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(base)), true};
      mr.range_high = PhysicalIndexKeyBound{
          std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(base + 29)),
          true};
      multi_spec.ranges.push_back(std::move(mr));
    }
    uint32_t multi_w = 0;
    auto par_multi =
        run_scan(read_txn.get(), multi_spec, {0, 1}, false, par_ctx, &multi_w);
    auto seq_multi =
        run_scan(read_txn.get(), multi_spec, {0, 1}, false, seq_ctx, nullptr);
    EXPECT_GT(multi_w, 1u);
    sort_rows(&par_multi);
    sort_rows(&seq_multi);
    EXPECT_EQ(par_multi, seq_multi);
    EXPECT_EQ(par_multi.size(), 120u);
  }

  // 5. `PhysicalIndexScanNode::preserve_order` defaults to false.
  PhysicalIndexScanNode default_node(tbl, PhysicalIndexScanSpec{}, {0}, {});
  EXPECT_FALSE(default_node.preserve_order);

  ASSERT_TRUE(txn_mgr.Commit(read_txn.get()).ok());
}

// =============================================================================
// Task 3: Parallel `HashAggSource`, `DistinctSource`, `Union`, `CteMaterialize`,
//         `SortSource`, and Partition-Sharded `PhysicalWindowOperator`
// =============================================================================

namespace {

// Simple parallel-capable source emitting `(k, v)` INT4 pairs for Task 3 tests.
struct PairGlobalState final : public GlobalSourceState {
  std::vector<std::pair<int32_t, int32_t>> rows;
  std::atomic<size_t> cursor{0};
};

class PairWorkerSource final : public PhysicalSource {
 public:
  explicit PairWorkerSource(std::shared_ptr<PairGlobalState> gs)
      : gs_(std::move(gs)),
        types_{LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4}} {}

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override {
    const size_t start = gs_->cursor.fetch_add(256, std::memory_order_relaxed);
    if (start >= gs_->rows.size()) {
      return SourceResult::FINISHED;
    }
    const size_t end = std::min(start + 256, gs_->rows.size());
    chunk->Reset();
    for (size_t i = start; i < end; ++i) {
      chunk->data(0).SetValue(i - start, Value::MakeInt4(gs_->rows[i].first));
      chunk->data(1).SetValue(i - start, Value::MakeInt4(gs_->rows[i].second));
    }
    chunk->SetCardinality(end - start);
    return SourceResult::HAVE_MORE_OUTPUT;
  }

 private:
  std::shared_ptr<PairGlobalState> gs_;
  std::vector<LogicalType> types_;
};

class PairSource final : public PhysicalSource {
 public:
  explicit PairSource(std::vector<std::pair<int32_t, int32_t>> rows)
      : rows_(std::move(rows)),
        types_{LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4}} {}

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override {
    if (pos_ >= rows_.size()) {
      return SourceResult::FINISHED;
    }
    const size_t end = std::min(pos_ + 256, rows_.size());
    chunk->Reset();
    for (size_t i = pos_; i < end; ++i) {
      chunk->data(0).SetValue(i - pos_, Value::MakeInt4(rows_[i].first));
      chunk->data(1).SetValue(i - pos_, Value::MakeInt4(rows_[i].second));
    }
    chunk->SetCardinality(end - pos_);
    pos_ = end;
    return SourceResult::HAVE_MORE_OUTPUT;
  }

  [[nodiscard]] bool SupportsParallel() const noexcept override { return true; }

  [[nodiscard]] Result<std::shared_ptr<GlobalSourceState>>
  CreateGlobalSourceState(const ParallelSourceRequest&) override {
    auto gs = std::make_shared<PairGlobalState>();
    gs->rows = rows_;
    return gs;
  }

  [[nodiscard]] std::unique_ptr<PhysicalSource> CreateWorkerSource(
      std::shared_ptr<GlobalSourceState> gs, uint32_t) const override {
    return std::make_unique<PairWorkerSource>(
        std::static_pointer_cast<PairGlobalState>(std::move(gs)));
  }

 private:
  std::vector<std::pair<int32_t, int32_t>> rows_;
  std::vector<LogicalType> types_;
  size_t pos_ = 0;
};

}  // namespace

TEST(NativeParallelExecTest, ParallelPostBreakerSourcesUnionCteAndPartitionAlignedWindow) {
  ScopedTestTempDir spill_tmp("task3_spills");
  CooperativeScheduler par_exec(CooperativeSchedulerConfig{
      .compute_cores = 4, .olap_max_cores = 4, .lazy_start = false});
  RootMemoryPool mem_mgr;

  ExecContext ctx;
  ctx.services.scheduler = &par_exec;
  ctx.config.max_parallel_workers = 4;
  ctx.config.enable_aqe = false;  // exercise parallel paths directly at unit scale
  ctx.services.memory_pool = &mem_mgr;
  ctx.config.work_mem_bytes = 4 * 1024 * 1024;
  ctx.config.spill_dir = spill_tmp.path();

  const std::vector<LogicalType> two_int4{LogicalType{TypeId::INT4},
                                          LogicalType{TypeId::INT4}};

  // Build 4096 rows across 256 distinct keys (16 rows per key).
  std::vector<std::pair<int32_t, int32_t>> input_pairs;
  input_pairs.reserve(4096);
  for (int32_t i = 0; i < 4096; ++i) {
    input_pairs.emplace_back(i % 256, (i / 256) + 1);
  }

  // 1. Parallel `HashAggSource` (in-memory AND spilled under tight work_mem).
  {
    const auto* sum_fn = FunctionRegistry::Instance().LookupAggregate("sum");
    ASSERT_NE(sum_fn, nullptr);
    const LogicalType sum_ret_type{TypeId::INT8};

    for (bool force_spill : {false, true}) {
      ExecContext run_ctx = ctx;
      if (force_spill) {
        run_ctx.config.work_mem_bytes = 32 * 1024;  // force 16-way partition spill
      }

      std::vector<std::pair<int32_t, int32_t>> agg_input;
      agg_input.reserve(6000);
      for (int32_t i = 0; i < 6000; ++i) {
        agg_input.emplace_back(i % 1500, 1);
      }

      auto agg_state =
          std::make_shared<HashAggState>(&run_ctx, nullptr, nullptr);
      agg_state->output_types = {LogicalType{TypeId::INT4}, sum_ret_type};

      std::vector<std::unique_ptr<PhysicalExpr>> gb;
      gb.push_back(std::make_unique<PhysicalColumnRefExpr>(
          uint32_t{0}, LogicalType{TypeId::INT4}));
      std::vector<PhysicalAggSpec> aggs;
      {
        PhysicalAggSpec s;
        s.func = sum_fn;
        s.return_type = sum_ret_type;
        s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(
            uint32_t{1}, LogicalType{TypeId::INT4}));
        aggs.push_back(std::move(s));
      }

      Pipeline build_pipe(std::make_unique<PairSource>(agg_input), {},
                          std::make_unique<HashAggSink>(
                              agg_state, std::move(gb), std::move(aggs),
                              &run_ctx));
      build_pipe.SetExecContext(&run_ctx);
      ASSERT_TRUE(build_pipe.Execute().ok());
      if (force_spill) {
        EXPECT_TRUE(agg_state->spilled);
      }

      detail::PipelineTelemetryTable tel;
      PhysicalSeqScanNode dummy_node(nullptr, {}, {});
      auto qrs = std::make_unique<QueryResultSink>();
      QueryResultSink* qrs_ptr = qrs.get();

      Pipeline read_pipe(
          std::make_unique<HashAggSource>(agg_state, agg_state->output_types),
          {}, std::move(qrs), &dummy_node, {}, nullptr, &tel, &run_ctx);
      ASSERT_TRUE(read_pipe.Execute().ok());

      auto rows = qrs_ptr->TakeRows();
      EXPECT_EQ(rows.size(), 1500u);
      int64_t total_sum = 0;
      for (const auto& r : rows) {
        EXPECT_EQ(r[1].GetInt8(), 4);
        total_sum += r[1].GetInt8();
      }
      EXPECT_EQ(total_sum, 6000);
      EXPECT_GT(tel.records[0].workers_used, 1u);
      EXPECT_EQ(mem_mgr.QueryCurrentBytes(), 0u);
    }
  }

  // 2. Parallel `DistinctSource` (in-memory AND spilled).
  {
    for (bool force_spill : {false, true}) {
      ExecContext run_ctx = ctx;
      if (force_spill) {
        run_ctx.config.work_mem_bytes = 32 * 1024;
      }

      std::vector<std::pair<int32_t, int32_t>> dist_input;
      dist_input.reserve(6000);
      for (int32_t i = 0; i < 6000; ++i) {
        dist_input.emplace_back(i % 2000, i % 2000);
      }

      auto dist_state =
          std::make_shared<DistinctState>(&run_ctx, nullptr, nullptr);
      Pipeline build_pipe(
          std::make_unique<PairSource>(dist_input), {},
          std::make_unique<DistinctSink>(dist_state, two_int4, &run_ctx));
      build_pipe.SetExecContext(&run_ctx);
      ASSERT_TRUE(build_pipe.Execute().ok());

      detail::PipelineTelemetryTable tel;
      PhysicalSeqScanNode dummy_node(nullptr, {}, {});
      auto qrs = std::make_unique<QueryResultSink>();
      QueryResultSink* qrs_ptr = qrs.get();

      Pipeline read_pipe(std::make_unique<DistinctSource>(dist_state, two_int4),
                         {}, std::move(qrs), &dummy_node, {}, nullptr, &tel,
                         &run_ctx);
      ASSERT_TRUE(read_pipe.Execute().ok());

      auto rows = qrs_ptr->TakeRows();
      EXPECT_EQ(rows.size(), 2000u);
      EXPECT_GT(tel.records[0].workers_used, 1u);
      EXPECT_EQ(mem_mgr.QueryCurrentBytes(), 0u);
    }
  }

  // 3. Parallel `UnionSink` + `UnionSource`.
  {
    auto ustate = std::make_shared<UnionState>();
    ustate->output_types = two_int4;

    Pipeline u1(std::make_unique<PairSource>(input_pairs), {},
                std::make_unique<UnionSink>(ustate, /*mark_finalized=*/false));
    u1.SetExecContext(&ctx);
    ASSERT_TRUE(u1.Execute().ok());

    Pipeline u2(std::make_unique<PairSource>(input_pairs), {},
                std::make_unique<UnionSink>(ustate, /*mark_finalized=*/true));
    u2.SetExecContext(&ctx);
    ASSERT_TRUE(u2.Execute().ok());
    EXPECT_EQ(ustate->ActualOutputRows().value_or(0u), 8192u);

    detail::PipelineTelemetryTable tel;
    PhysicalSeqScanNode dummy_node(nullptr, {}, {});
    auto qrs = std::make_unique<QueryResultSink>();
    QueryResultSink* qrs_ptr = qrs.get();
    Pipeline uread(std::make_unique<UnionSource>(ustate, two_int4), {},
                   std::move(qrs), &dummy_node, {}, nullptr, &tel, &ctx);
    ASSERT_TRUE(uread.Execute().ok());
    EXPECT_EQ(qrs_ptr->TakeRows().size(), 8192u);
    EXPECT_GT(tel.records[0].workers_used, 1u);
  }

  // 4. Parallel `CteMaterializeSink` (both in-memory and spilled).
  {
    for (bool force_spill : {false, true}) {
      ExecContext run_ctx = ctx;
      if (force_spill) {
        run_ctx.config.work_mem_bytes = 16 * 1024;
      }
      auto reg = std::make_shared<CteExecRegistry>();
      run_ctx.state.cte_registry = reg;

      auto cstate = std::make_shared<CteMaterializeState>(two_int4, &run_ctx);
      (*reg)[1] = cstate;

      detail::PipelineTelemetryTable tel;
      PhysicalSeqScanNode dummy_node(nullptr, {}, {});
      Pipeline cbuild(std::make_unique<PairSource>(input_pairs), {},
                      std::make_unique<CteMaterializeSink>(cstate, &run_ctx),
                      &dummy_node, {}, &dummy_node, &tel, &run_ctx);
      ASSERT_TRUE(cbuild.Execute().ok());
      EXPECT_EQ(cstate->total_rows, 4096u);
      EXPECT_GT(tel.records[0].workers_used, 1u);

      auto qrs = std::make_unique<QueryResultSink>();
      QueryResultSink* qrs_ptr = qrs.get();
      Pipeline cread(std::make_unique<CteScanSource>(1, two_int4, &run_ctx), {},
                     std::move(qrs));
      cread.SetExecContext(&run_ctx);
      ASSERT_TRUE(cread.Execute().ok());
      EXPECT_EQ(qrs_ptr->TakeRows().size(), 4096u);

      cstate->Cleanup();
      EXPECT_EQ(mem_mgr.QueryCurrentBytes(), 0u);
    }
  }

  // 5. Parallel `SortSource` preserving exact `ORDER BY` + Partition-aligned
  //    `SortSource` -> `PhysicalWindowOperator` (multi-partition parallel vs
  //    1-giant-partition sequential collapse).
  {
    auto build_sort_state = [&](const std::vector<std::pair<int32_t, int32_t>>&
                                    rows) {
      auto sstate = std::make_shared<SortState>(&ctx, nullptr, nullptr);
      std::vector<PhysicalOrderByItem> ob;
      ob.push_back(PhysicalOrderByItem{
          std::make_unique<PhysicalColumnRefExpr>(uint32_t{0},
                                                  LogicalType{TypeId::INT4}),
          /*is_desc=*/false, /*nulls_first=*/false});
      ob.push_back(PhysicalOrderByItem{
          std::make_unique<PhysicalColumnRefExpr>(uint32_t{1},
                                                  LogicalType{TypeId::INT4}),
          /*is_desc=*/false, /*nulls_first=*/false});
      Pipeline sp(std::make_unique<PairSource>(rows), {},
                  std::make_unique<SortSink>(sstate, std::move(ob), two_int4,
                                             &ctx));
      sp.SetExecContext(&ctx);
      EXPECT_TRUE(sp.Execute().ok());
      return sstate;
    };

    // 5a. Ordered parallel `SortSource` -> `QueryResultSink` preserves exact order.
    {
      auto sstate = build_sort_state(input_pairs);
      detail::PipelineTelemetryTable tel;
      PhysicalSeqScanNode dummy_node(nullptr, {}, {});
      auto qrs = std::make_unique<QueryResultSink>();
      QueryResultSink* qrs_ptr = qrs.get();
      Pipeline sp_read(std::make_unique<SortSource>(sstate, two_int4), {},
                       std::move(qrs), &dummy_node, {}, nullptr, &tel, &ctx);
      ASSERT_TRUE(sp_read.Execute().ok());

      auto out = qrs_ptr->TakeRows();
      ASSERT_EQ(out.size(), 4096u);
      EXPECT_GT(tel.records[0].workers_used, 1u);
      for (size_t i = 1; i < out.size(); ++i) {
        const auto prev = std::make_pair(out[i - 1][0].GetInt4(),
                                         out[i - 1][1].GetInt4());
        const auto cur =
            std::make_pair(out[i][0].GetInt4(), out[i][1].GetInt4());
        EXPECT_LE(prev, cur);
      }
      EXPECT_EQ(mem_mgr.QueryCurrentBytes(), 0u);
    }

    // 5b. Partition-aligned `SortSource` -> `PhysicalWindowOperator` (`ROW_NUMBER`).
    auto make_window_op = [&]() {
      std::vector<std::unique_ptr<PhysicalExpr>> pby;
      pby.push_back(std::make_unique<PhysicalColumnRefExpr>(
          uint32_t{0}, LogicalType{TypeId::INT4}));
      std::vector<PhysicalOrderByItem> wob;
      wob.push_back(PhysicalOrderByItem{
          std::make_unique<PhysicalColumnRefExpr>(uint32_t{1},
                                                  LogicalType{TypeId::INT4}),
          false, false});

      PhysicalWindowSpec wspec;
      wspec.win_kind = WindowFuncKind::ROW_NUMBER;
      wspec.return_type = LogicalType{TypeId::INT8};
      std::vector<PhysicalWindowSpec> wins;
      wins.push_back(std::move(wspec));

      std::vector<LogicalType> out_types = two_int4;
      out_types.push_back(LogicalType{TypeId::INT8});
      return std::make_unique<PhysicalWindowOperator>(
          std::move(pby), std::move(wob), std::move(wins), two_int4, out_types,
          &ctx);
    };

    {
      auto sstate = build_sort_state(input_pairs);
      auto sort_src = std::make_unique<SortSource>(sstate, two_int4);
      sort_src->SetWindowPartitionKeyCount(1);

      detail::PipelineTelemetryTable tel;
      PhysicalSeqScanNode dummy_node(nullptr, {}, {});
      std::vector<std::unique_ptr<PhysicalOperator>> ops;
      ops.push_back(make_window_op());
      auto qrs = std::make_unique<QueryResultSink>();
      QueryResultSink* qrs_ptr = qrs.get();

      Pipeline wp(std::move(sort_src), std::move(ops), std::move(qrs),
                  &dummy_node, {&dummy_node}, nullptr, &tel, &ctx);
      ASSERT_TRUE(wp.Execute().ok());

      auto out = qrs_ptr->TakeRows();
      ASSERT_EQ(out.size(), 4096u);
      EXPECT_GT(tel.records[0].workers_used, 1u);
      for (const auto& r : out) {
        // v is 1..16 per partition, so ROW_NUMBER() == v!
        EXPECT_EQ(r[2].GetInt8(), static_cast<int64_t>(r[1].GetInt4()));
      }
      EXPECT_EQ(mem_mgr.QueryCurrentBytes(), 0u);
    }

    // 5c. 1 giant partition collapses to `EffectiveWorkers == 1` sequential.
    {
      std::vector<std::pair<int32_t, int32_t>> single_part;
      single_part.reserve(1024);
      for (int32_t i = 0; i < 1024; ++i) {
        single_part.emplace_back(7, i + 1);
      }
      auto sstate = build_sort_state(single_part);
      auto sort_src = std::make_unique<SortSource>(sstate, two_int4);
      sort_src->SetWindowPartitionKeyCount(1);

      detail::PipelineTelemetryTable tel;
      PhysicalSeqScanNode dummy_node(nullptr, {}, {});
      std::vector<std::unique_ptr<PhysicalOperator>> ops;
      ops.push_back(make_window_op());
      auto qrs = std::make_unique<QueryResultSink>();
      QueryResultSink* qrs_ptr = qrs.get();

      Pipeline wp(std::move(sort_src), std::move(ops), std::move(qrs),
                  &dummy_node, {&dummy_node}, nullptr, &tel, &ctx);
      ASSERT_TRUE(wp.Execute().ok());

      auto out = qrs_ptr->TakeRows();
      ASSERT_EQ(out.size(), 1024u);
      EXPECT_EQ(tel.records[0].workers_used, 0u);
      for (const auto& r : out) {
        EXPECT_EQ(r[2].GetInt8(), static_cast<int64_t>(r[1].GetInt4()));
      }
      EXPECT_EQ(mem_mgr.QueryCurrentBytes(), 0u);
    }
  }
}

// =============================================================================
// Task 4: Spilled `HashJoin` Partition-Parallel Probe & Concurrent Drain
// =============================================================================

namespace {

// Parallel source emitting `(k_nullable, payload)` rows where `k == INT32_MIN`
// encodes SQL `NULL` so all 8 join types test NULL-key build & probe rows too.
struct JoinTestRow {
  std::optional<int32_t> key;
  int32_t val = 0;
};

struct JoinRowsGlobalState final : public GlobalSourceState {
  std::vector<JoinTestRow> rows;
  std::atomic<size_t> cursor{0};
};

class JoinRowsWorkerSource final : public PhysicalSource {
 public:
  explicit JoinRowsWorkerSource(std::shared_ptr<JoinRowsGlobalState> gs)
      : gs_(std::move(gs)),
        types_{LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4}} {}

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override {
    const size_t start = gs_->cursor.fetch_add(256, std::memory_order_relaxed);
    if (start >= gs_->rows.size()) {
      return SourceResult::FINISHED;
    }
    const size_t end = std::min(start + 256, gs_->rows.size());
    chunk->Reset();
    for (size_t i = start; i < end; ++i) {
      if (gs_->rows[i].key.has_value()) {
        chunk->data(0).SetValue(i - start, Value::MakeInt4(*gs_->rows[i].key));
      } else {
        chunk->data(0).SetNull(i - start);
      }
      chunk->data(1).SetValue(i - start, Value::MakeInt4(gs_->rows[i].val));
    }
    chunk->SetCardinality(end - start);
    return SourceResult::HAVE_MORE_OUTPUT;
  }

 private:
  std::shared_ptr<JoinRowsGlobalState> gs_;
  std::vector<LogicalType> types_;
};

class JoinRowsSource final : public PhysicalSource {
 public:
  explicit JoinRowsSource(std::vector<JoinTestRow> rows)
      : rows_(std::move(rows)),
        types_{LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4}} {}

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override {
    if (pos_ >= rows_.size()) {
      return SourceResult::FINISHED;
    }
    const size_t end = std::min(pos_ + 256, rows_.size());
    chunk->Reset();
    for (size_t i = pos_; i < end; ++i) {
      if (rows_[i].key.has_value()) {
        chunk->data(0).SetValue(i - pos_, Value::MakeInt4(*rows_[i].key));
      } else {
        chunk->data(0).SetNull(i - pos_);
      }
      chunk->data(1).SetValue(i - pos_, Value::MakeInt4(rows_[i].val));
    }
    chunk->SetCardinality(end - pos_);
    pos_ = end;
    return SourceResult::HAVE_MORE_OUTPUT;
  }

  [[nodiscard]] bool SupportsParallel() const noexcept override { return true; }

  [[nodiscard]] Result<std::shared_ptr<GlobalSourceState>>
  CreateGlobalSourceState(const ParallelSourceRequest&) override {
    auto gs = std::make_shared<JoinRowsGlobalState>();
    gs->rows = rows_;
    return gs;
  }

  [[nodiscard]] std::unique_ptr<PhysicalSource> CreateWorkerSource(
      std::shared_ptr<GlobalSourceState> gs, uint32_t) const override {
    return std::make_unique<JoinRowsWorkerSource>(
        std::static_pointer_cast<JoinRowsGlobalState>(std::move(gs)));
  }

 private:
  std::vector<JoinTestRow> rows_;
  std::vector<LogicalType> types_;
  size_t pos_ = 0;
};

std::string CanonicalRowKey(const std::vector<Value>& row) {
  std::string s;
  for (size_t i = 0; i < row.size(); ++i) {
    if (i > 0) {
      s.push_back('|');
    }
    if (row[i].IsNull()) {
      s += "NULL";
    } else if (row[i].Type().id == TypeId::BOOLEAN) {
      s += row[i].GetBool() ? "T" : "F";
    } else {
      s += std::to_string(row[i].GetInt4());
    }
  }
  return s;
}

}  // namespace

TEST(NativeParallelExecTest, SpilledHashJoinPartitionParallelProbeAndDrainAllEightTypes) {
  ScopedTestTempDir spill_tmp("task4_hj_spills");
  CooperativeScheduler par_exec(CooperativeSchedulerConfig{
      .compute_cores = 4, .olap_max_cores = 4, .lazy_start = false});
  RootMemoryPool mem_mgr;

  const std::vector<LogicalType> side_types{LogicalType{TypeId::INT4},
                                            LogicalType{TypeId::INT4}};

  // Build side: 2000 rows (unique keys 0..1799 + 100 unmatched keys 5000..5099
  // + 100 NULL keys), small enough to be fast yet forces 16-way spill under
  // `work_mem_bytes = 24 * 1024`.
  std::vector<JoinTestRow> build_rows;
  build_rows.reserve(2000);
  for (int32_t i = 0; i < 1800; ++i) {
    build_rows.push_back(JoinTestRow{i, i * 10});
  }
  for (int32_t i = 0; i < 100; ++i) {
    build_rows.push_back(JoinTestRow{5000 + i, 50000 + i});
  }
  for (int32_t i = 0; i < 100; ++i) {
    build_rows.push_back(JoinTestRow{std::nullopt, -i});
  }

  // Probe side: 2200 rows (keys 200..2199 overlapping 200..1799 + 200 NULLs).
  std::vector<JoinTestRow> probe_rows;
  probe_rows.reserve(2200);
  for (int32_t i = 200; i < 2200; ++i) {
    probe_rows.push_back(JoinTestRow{i, i * 3});
  }
  for (int32_t i = 0; i < 200; ++i) {
    probe_rows.push_back(JoinTestRow{std::nullopt, -1000 - i});
  }

  auto run_join = [&](JoinType jt, uint32_t workers, uint32_t* out_probe_w) {
    ExecContext ctx;
    ctx.services.scheduler = &par_exec;
    ctx.config.max_parallel_workers = workers;
    ctx.config.enable_aqe = false;
    ctx.services.memory_pool = &mem_mgr;
    ctx.config.work_mem_bytes = 24 * 1024;  // force Grace-Hash build spill!
    ctx.config.spill_dir = spill_tmp.path();

    auto st = std::make_shared<HashJoinState>(&ctx, nullptr, nullptr);
    st->join_type = jt;
    st->build_outer = (jt == JoinType::LEFT || jt == JoinType::FULL);
    st->probe_outer = (jt == JoinType::RIGHT || jt == JoinType::FULL);
    st->build_types = side_types;
    st->probe_types = side_types;
    st->null_safe_keys = {false};

    if (jt == JoinType::SEMI || jt == JoinType::ANTI) {
      st->output_build_first = false;
      st->output_types = side_types;
    } else if (jt == JoinType::MARK) {
      st->output_build_first = false;
      st->mark_uncorrelated_equi = true;
      st->output_types = {LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4},
                          LogicalType{TypeId::BOOLEAN}};
    } else if (jt == JoinType::SINGLE) {
      st->output_build_first = false;
      st->output_types = {LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4},
                          LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4}};
    } else {
      st->output_build_first = true;
      st->output_types = {LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4},
                          LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4}};
    }

    std::vector<std::unique_ptr<PhysicalExpr>> bkeys;
    bkeys.push_back(std::make_unique<PhysicalColumnRefExpr>(
        uint32_t{0}, LogicalType{TypeId::INT4}));
    Pipeline build_pipe(
        std::make_unique<JoinRowsSource>(build_rows), {},
        std::make_unique<HashJoinBuildSink>(st, std::move(bkeys), &ctx));
    build_pipe.SetExecContext(&ctx);
    Status bst = build_pipe.Execute();
    EXPECT_TRUE(bst.ok()) << bst.message();
    EXPECT_TRUE(st->spilled);

    detail::PipelineTelemetryTable tel;
    PhysicalSeqScanNode dummy_node(nullptr, {}, {});
    std::vector<std::unique_ptr<PhysicalExpr>> pkeys;
    pkeys.push_back(std::make_unique<PhysicalColumnRefExpr>(
        uint32_t{0}, LogicalType{TypeId::INT4}));
    std::vector<std::unique_ptr<PhysicalOperator>> ops;
    ops.push_back(std::make_unique<HashJoinProbeOp>(
        st, std::move(pkeys), /*residual_condition=*/nullptr, &ctx));
    auto qrs = std::make_unique<QueryResultSink>();
    QueryResultSink* qrs_ptr = qrs.get();

    Pipeline probe_pipe(std::make_unique<JoinRowsSource>(probe_rows),
                        std::move(ops), std::move(qrs), &dummy_node,
                        {&dummy_node}, nullptr, &tel, &ctx);
    Status pst = probe_pipe.Execute();
    EXPECT_TRUE(pst.ok()) << pst.message();

    if (out_probe_w != nullptr) {
      *out_probe_w = tel.records.empty() ? 0u : tel.records[0].workers_used;
    }

    std::vector<std::string> canonical;
    auto rows = qrs_ptr->TakeRows();
    canonical.reserve(rows.size());
    for (const auto& r : rows) {
      canonical.push_back(CanonicalRowKey(r));
    }
    std::sort(canonical.begin(), canonical.end());
    return canonical;
  };

  for (JoinType jt : {JoinType::INNER, JoinType::LEFT, JoinType::RIGHT,
                      JoinType::FULL, JoinType::SEMI, JoinType::ANTI,
                      JoinType::MARK, JoinType::SINGLE}) {
    uint32_t par_w = 0;
    auto seq_out = run_join(jt, /*workers=*/1, nullptr);
    auto par_out = run_join(jt, /*workers=*/4, &par_w);
    EXPECT_GT(par_w, 1u) << "JoinType=" << static_cast<int>(jt);
    EXPECT_EQ(par_out, seq_out) << "JoinType=" << static_cast<int>(jt);
    EXPECT_EQ(mem_mgr.QueryCurrentBytes(), 0u);
  }

  // Zero leftover `.spill` files on disk after all 8 join types complete.
  size_t spill_files = 0;
  for (const auto& entry : fs::directory_iterator(spill_tmp.path())) {
    if (entry.path().extension() == ".spill") {
      ++spill_files;
    }
  }
  EXPECT_EQ(spill_files, 0u);
}

TEST(NativeParallelExecTest, DynamicRangeQueueResetsSplitsDoneOnClaimRange) {
  DynamicRangeQueue q;
  // Range 1: adjacent unsplittable keys ("a0", "a1") -> saturates splits_done.
  // Range 2: wide splittable range ("b000", "b999") -> must be splittable
  //          again as soon as worker 0 claims it!
  q.Init({KeyRange{"a0", "a1"}, KeyRange{"b000", "b999"}},
         /*effective_workers=*/2, /*allow_wait=*/true);

  KeyRange r1;
  ASSERT_TRUE(q.ClaimRange(0, &r1));
  EXPECT_EQ(r1.start_key, "a0");
  EXPECT_EQ(r1.end_key, "a1");

  // Trigger adjacent-key split failure, which caps worker 0's `splits_done`.
  q.MaybeSplitActive(0, "a0", &r1.end_key,
                     DynamicRangeQueue::kMinRowsBeforeSteal);
  EXPECT_EQ(r1.end_key, "a1");
  EXPECT_EQ(q.PendingSize(), 1u);

  // Worker 0 finishes Range 1 and claims Range 2. `ClaimRange()` MUST reset
  // `splits_done = 0` so proactive splitting and stealing work again!
  q.MarkWorkerInactive(0);
  KeyRange r2;
  ASSERT_TRUE(q.ClaimRange(0, &r2));
  EXPECT_EQ(r2.start_key, "b000");
  EXPECT_EQ(r2.end_key, "b999");
  EXPECT_EQ(q.PendingSize(), 0u);

  // Concurrent thief (worker 1) steals from worker 0 on Range 2.
  KeyRange stolen;
  bool thief_got_range = false;
  std::thread thief([&]() { thief_got_range = q.ClaimRange(1, &stolen); });

  // Wait briefly for thief to request a steal (or proactive split triggers).
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  const std::string orig_end = r2.end_key;
  q.MaybeSplitActive(0, "b000", &r2.end_key,
                     DynamicRangeQueue::kMinRowsBeforeSteal);
  thief.join();

  EXPECT_TRUE(thief_got_range);
  EXPECT_LT(r2.end_key, orig_end);
  EXPECT_EQ(stolen.start_key, r2.end_key);
  EXPECT_EQ(stolen.end_key, orig_end);
  q.MarkWorkerInactive(0);
  q.MarkWorkerInactive(1);
}

TEST(NativeParallelExecTest,
     ByteWeightedSplitKeysAndSingleSstModeAPreservesLastAndRyowRows) {
  // 1. Byte-weighted `RocksEngine::CollectTableSplitKeys()`:
  //    Create 6 tiny flushed SSTs (keys 1..6, 1 small row each) followed by
  //    4 large flushed SSTs (keys 1000..1799, 200 wide rows each). Requesting
  //    4 splits (3 interior keys) MUST place splits in the heavy byte region
  //    rather than clustering them in the 6-row tiny L0 prefix!
  {
    ScopedTestTempDir tmp("byte_weighted_splits");
    auto eng_res = RocksEngine::Open(tmp.path());
    ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
    auto engine = std::move(eng_res).value();
    TxnManager txn_mgr(engine.get());

    auto flush_data = [&]() {
      rocksdb::FlushOptions flush_opts;
      flush_opts.wait = true;
      ASSERT_TRUE(RocksEngineTestAccess::Db(engine.get())
                      ->Flush(flush_opts,
                              RocksEngineTestAccess::CfData(engine.get()))
                      .ok());
    };

    const uint32_t tid = 901;
    // 6 tiny SSTs: 1 small row each.
    for (int32_t k = 1; k <= 6; ++k) {
      auto wtxn = txn_mgr.Begin();
      const std::vector<Value> pk{Value::MakeInt4(k)};
      const std::vector<Value> row{Value::MakeInt4(k), Value::MakeText("s")};
      ASSERT_TRUE(
          wtxn->BufferPut(KeyCodec::EncodeTableLogicalKey(tid, pk),
                          RowCodec::EncodeLiveRow(1, row), WriteIntent::INSERT)
              .ok());
      ASSERT_TRUE(wtxn->CommitStatement().ok());
      ASSERT_TRUE(txn_mgr.Commit(wtxn.get()).ok());
      flush_data();
    }

    // 4 heavy SSTs: 200 rows x 1 KiB payload each (~200 KiB per SST).
    const std::string heavy_payload(1024, 'H');
    for (int32_t s = 0; s < 4; ++s) {
      auto wtxn = txn_mgr.Begin();
      const int32_t base = 1000 + s * 200;
      for (int32_t i = 0; i < 200; ++i) {
        const int32_t k = base + i;
        const std::vector<Value> pk{Value::MakeInt4(k)};
        const std::vector<Value> row{Value::MakeInt4(k),
                                     Value::MakeText(heavy_payload)};
        ASSERT_TRUE(wtxn->BufferPut(KeyCodec::EncodeTableLogicalKey(tid, pk),
                                    RowCodec::EncodeLiveRow(1, row),
                                    WriteIntent::INSERT)
                        .ok());
      }
      ASSERT_TRUE(wtxn->CommitStatement().ok());
      ASSERT_TRUE(txn_mgr.Commit(wtxn.get()).ok());
      flush_data();
    }

    const std::vector<std::string> splits =
        engine->CollectTableSplitKeys(tid, /*max_splits=*/4);
    ASSERT_FALSE(splits.empty());
    ASSERT_LE(splits.size(), 3u);

    const std::vector<Value> heavy_pk{Value::MakeInt4(1000)};
    const std::string heavy_start =
        KeyCodec::EncodeTableLogicalKey(tid, heavy_pk);
    size_t in_heavy_region = 0;
    for (const std::string& sk : splits) {
      if (sk >= heavy_start) {
        ++in_heavy_region;
      }
    }
    EXPECT_GE(in_heavy_region, 2u)
        << "Byte-weighted downsampling must place splits in the heavy SSTs "
           "instead of the tiny 1-row SST prefix";
  }

  // 2. Single-SST / MemTable Mode A activation (when estimated_rows >= 8192)
  //    preserving the exact last committed row AND uncommitted RYOW rows at
  //    both extremes, while small tables (< 8192) remain on Mode B.
  {
    ScopedTestTempDir tmp("single_sst_mode_a_ryow");
    auto eng_res = RocksEngine::Open(tmp.path());
    ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
    auto engine = std::move(eng_res).value();
    TxnManager txn_mgr(engine.get());

    auto tbl = std::make_shared<TableCatalogEntry>();
    tbl->table_id = 902;
    tbl->schema_name = "public";
    tbl->table_name = "mem_mode_a_tbl";
    tbl->columns = {
        ColumnDef(0, "id", LogicalType{TypeId::INT4}, false),
        ColumnDef(1, "val", LogicalType{TypeId::INT4}, false),
    };
    tbl->pk_col_indices = {0};
    tbl->has_hidden_rowid = false;

    // Insert 9,000 rows into MemTable (zero FlushAll -> CollectTableSplitKeys
    // returns empty!).
    constexpr int32_t kCommittedRows = 9000;
    {
      auto wtxn = txn_mgr.Begin();
      for (int32_t id = 1; id <= kCommittedRows; ++id) {
        const std::vector<Value> pk{Value::MakeInt4(id)};
        const std::vector<Value> row{Value::MakeInt4(id),
                                     Value::MakeInt4(id * 2)};
        ASSERT_TRUE(wtxn->BufferPut(
                            KeyCodec::EncodeTableLogicalKey(tbl->table_id, pk),
                            RowCodec::EncodeLiveRow(1, row),
                            WriteIntent::INSERT)
                        .ok());
      }
      ASSERT_TRUE(wtxn->CommitStatement().ok());
      ASSERT_TRUE(txn_mgr.Commit(wtxn.get()).ok());
    }
    EXPECT_TRUE(engine->CollectTableSplitKeys(tbl->table_id, 16).empty());

    // Open a read-write transaction with uncommitted RYOW puts at BOTH extremes
    // (id=0 before first committed row, id=999999 after last committed row)
    // plus an in-place overwrite at id=4500.
    auto rw_txn = txn_mgr.Begin();
    const std::vector<Value> pk0{Value::MakeInt4(0)};
    const std::vector<Value> row0{Value::MakeInt4(0), Value::MakeInt4(777)};
    ASSERT_TRUE(rw_txn
                    ->BufferPut(
                        KeyCodec::EncodeTableLogicalKey(tbl->table_id, pk0),
                        RowCodec::EncodeLiveRow(1, row0), WriteIntent::INSERT)
                    .ok());
    const std::vector<Value> pk_hi{Value::MakeInt4(999999)};
    const std::vector<Value> row_hi{Value::MakeInt4(999999),
                                    Value::MakeInt4(888)};
    ASSERT_TRUE(rw_txn
                    ->BufferPut(
                        KeyCodec::EncodeTableLogicalKey(tbl->table_id, pk_hi),
                        RowCodec::EncodeLiveRow(1, row_hi), WriteIntent::INSERT)
                    .ok());
    const std::vector<Value> pk_mid{Value::MakeInt4(4500)};
    const std::vector<Value> row_mid{Value::MakeInt4(4500),
                                     Value::MakeInt4(-4500)};
    ASSERT_TRUE(
        rw_txn
            ->BufferPut(KeyCodec::EncodeTableLogicalKey(tbl->table_id, pk_mid),
                        RowCodec::EncodeLiveRow(1, row_mid),
                        WriteIntent::UPDATE_OR_DELETE)
            .ok());
    ASSERT_TRUE(rw_txn->CommitStatement().ok());

    ExecContext ctx;
    ctx.config.max_parallel_workers = 4;
    ctx.config.min_parallel_rows = 1000.0;

    // 2a. Small table estimate (< 8192) keeps low-overhead Mode B.
    {
      PhysicalSeqScanNode small_node(
          tbl, {0u, 1u},
          {ColumnSchema{"id", LogicalType{TypeId::INT4}},
           ColumnSchema{"val", LogicalType{TypeId::INT4}}});
      small_node.estimated_rows = 2000.0;
      PhysicalSeqScan small_scan(tbl, {0u, 1u}, rw_txn.get(), {}, &ctx, nullptr,
                                 &small_node);
      auto gs_res = small_scan.CreateGlobalState(4);
      ASSERT_TRUE(gs_res.ok()) << gs_res.status().message();
      ASSERT_NE(gs_res.value()->row_store_session, nullptr);
      EXPECT_FALSE(gs_res.value()->row_store_session->UsingRangeMorsels());
      gs_res.value()->Close();
    }

    // 2b. Large single-SST/MemTable estimate (>= 8192) activates Mode A and
    //     scans ALL 9,002 rows (including id=0, updated id=4500, last committed
    //     id=9000, and RYOW tail id=999999) with zero drops and zero dupes!
    {
      PhysicalSeqScanNode large_node(
          tbl, {0u, 1u},
          {ColumnSchema{"id", LogicalType{TypeId::INT4}},
           ColumnSchema{"val", LogicalType{TypeId::INT4}}});
      large_node.estimated_rows = static_cast<double>(kCommittedRows);
      PhysicalSeqScan large_scan(tbl, {0u, 1u}, rw_txn.get(), {}, &ctx, nullptr,
                                 &large_node);
      auto gs_res = large_scan.CreateGlobalState(4);
      ASSERT_TRUE(gs_res.ok()) << gs_res.status().message();
      auto gs = gs_res.value();
      ASSERT_NE(gs->row_store_session, nullptr);
      ASSERT_TRUE(gs->row_store_session->UsingRangeMorsels());
      EXPECT_GE(gs->row_store_session->PendingRangeCount(), 4u);

      std::mutex out_mu;
      std::vector<std::pair<int32_t, int32_t>> all_rows;
      std::vector<std::thread> workers;
      for (uint32_t w = 0; w < 4; ++w) {
        workers.emplace_back([&, w]() {
          auto src = large_scan.CreateWorkerSource(gs, w);
          DataChunk chunk;
          chunk.Initialize(src->OutputTypes(), kStandardVectorSize);
          std::vector<std::pair<int32_t, int32_t>> local;
          while (true) {
            auto r = src->GetData(&chunk);
            EXPECT_TRUE(r.ok()) << r.status().message();
            if (!r.ok()) {
              break;
            }
            for (size_t i = 0; i < chunk.size(); ++i) {
              local.emplace_back(chunk.data(0).GetInt4(i),
                                 chunk.data(1).GetInt4(i));
            }
            if (r.value() == SourceResult::FINISHED) {
              break;
            }
          }
          src->Close();
          std::lock_guard<std::mutex> lk(out_mu);
          all_rows.insert(all_rows.end(), local.begin(), local.end());
        });
      }
      for (auto& t : workers) {
        t.join();
      }
      gs->Close();

      std::sort(all_rows.begin(), all_rows.end());
      ASSERT_EQ(all_rows.size(), static_cast<size_t>(kCommittedRows) + 2u);
      EXPECT_EQ(all_rows.front(), std::make_pair(0, 777));
      EXPECT_EQ(all_rows.back(), std::make_pair(999999, 888));
      EXPECT_EQ(all_rows[kCommittedRows],
                std::make_pair(kCommittedRows, kCommittedRows * 2));
      EXPECT_EQ(all_rows[4500], std::make_pair(4500, -4500));
    }

    txn_mgr.Abort(rw_txn.get());
  }
}

}  // namespace
}  // namespace rocksql
