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
#include <filesystem>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

#include <rocksdb/options.h>

#include "binder/bound_expr.hpp"
#include "catalog/catalog_types.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/operator_base.hpp"
#include "execution/operators/scan_operators.hpp"
#include "execution/parallel_executor.hpp"
#include "execution/pipeline.hpp"
#include "execution/runtime_filter.hpp"
#include "planner/physical_plan.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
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

TEST(Phase54aTest,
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
  ASSERT_TRUE(engine->db()
                  ->SetOptions(engine->cf_data(),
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
    ASSERT_TRUE(engine->db()->Flush(flush_opts, engine->cf_data()).ok());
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
    ASSERT_TRUE(engine->db()->Flush(flush_opts, engine->cf_data()).ok());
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

  ParallelExecutor par_exec(/*num_threads=*/4);
  ExecContext par_ctx;
  par_ctx.parallel_executor = &par_exec;
  par_ctx.max_parallel_workers = 4;

  ExecContext seq_ctx;
  seq_ctx.max_parallel_workers = 1;

  auto run_scan = [&](const Transaction* txn, const IndexScanSpec& spec,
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
    IndexScanSpec spec;
    IndexScanRange r;
    r.is_point_lookup = true;
    r.eq_prefix_exprs.push_back(
        std::make_unique<BoundConstantExpr>(Value::MakeInt4(42)));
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
    IndexScanSpec pk_in_spec;
    IndexScanSpec idx_in_spec;
    idx_in_spec.index = tbl->indexes[1];
    idx_in_spec.is_covering = false;
    for (int32_t i = 0; i < 400; ++i) {
      const int32_t id = i * 3;  // includes existing & missing keys
      IndexScanRange pr;
      pr.is_point_lookup = true;
      pr.eq_prefix_exprs.push_back(
          std::make_unique<BoundConstantExpr>(Value::MakeInt4(id)));
      pk_in_spec.ranges.push_back(std::move(pr));

      IndexScanRange ir;
      ir.is_point_lookup = true;
      ir.eq_prefix_exprs.push_back(
          std::make_unique<BoundConstantExpr>(Value::MakeInt4(id * 10)));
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
    IndexScanSpec rng_spec;
    rng_spec.index = tbl->indexes[0];
    rng_spec.is_covering = false;
    IndexScanRange r;
    r.range_low = IndexKeyBound{
        std::make_unique<BoundConstantExpr>(Value::MakeInt4(100)), true};
    r.range_high = IndexKeyBound{
        std::make_unique<BoundConstantExpr>(Value::MakeInt4(1499)), true};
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
    IndexScanSpec narrow_spec;
    narrow_spec.index = tbl->indexes[0];
    narrow_spec.is_covering = true;
    IndexScanRange nr;
    nr.range_low = IndexKeyBound{
        std::make_unique<BoundConstantExpr>(Value::MakeInt4(10)), true};
    nr.range_high = IndexKeyBound{
        std::make_unique<BoundConstantExpr>(Value::MakeInt4(50)), true};
    narrow_spec.ranges.push_back(std::move(nr));

    uint32_t narrow_w = 99;
    auto narrow_rows =
        run_scan(read_txn.get(), narrow_spec, {0, 1}, false, par_ctx,
                 &narrow_w);
    EXPECT_EQ(narrow_rows.size(), 41u);
    EXPECT_EQ(narrow_w, 0u);

    IndexScanSpec multi_spec;
    multi_spec.index = tbl->indexes[0];
    multi_spec.is_covering = true;
    for (int32_t base : {10, 500, 900, 1300}) {
      IndexScanRange mr;
      mr.range_low = IndexKeyBound{
          std::make_unique<BoundConstantExpr>(Value::MakeInt4(base)), true};
      mr.range_high = IndexKeyBound{
          std::make_unique<BoundConstantExpr>(Value::MakeInt4(base + 29)),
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
  PhysicalIndexScanNode default_node(tbl, IndexScanSpec{}, {0}, {});
  EXPECT_FALSE(default_node.preserve_order);

  ASSERT_TRUE(txn_mgr.Commit(read_txn.get()).ok());
}

}  // namespace
}  // namespace rocksql
