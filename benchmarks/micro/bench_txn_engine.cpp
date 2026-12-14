// =============================================================================
// benchmarks/micro/bench_txn_engine.cpp — Txn, LockManager, PointExecutor &
//                                         PlanCache Microbenchmarks
// =============================================================================
//
// Layer 1 Google Benchmark suite measuring RockSQL's transactional buffering,
// striped locking, zero-pipeline point execution, and prepared plan caching:
//   - `TxnWriteBuffer/*`: `BufferPut` + `CommitStatement` write-set staging
//     and committed-tier `FindCommitted` lookups across 100 and 10,000 keys.
//   - `LockManager/*`: multi-threaded (`1`, `4`, `8` threads) fast-path weak
//     `RELATION` MDL + disjoint per-thread `TUPLE` row-lock acquire and
//     `ReleaseAll` cycles across the 64-shard `LockManager`.
//   - `PointExecutor/*`: hot RocksDB `BlockCache` primary-key point lookups
//     (`10,000`-row `kv` table) comparing the zero-pipeline `PointPlan` /
//     `ExecutePointSelect` fast path (`SELECT val FROM kv WHERE id = $1`)
//     against the full `PipelineBuilder` / `PipelineExecutor` `IndexScan` path
//     (`SELECT DISTINCT val FROM kv WHERE id = $1`, where `PointPlanner`
//     rejects `DISTINCT` while `ConstraintRewrites` elides `LogicalDistinct`
//     via PK `max_one_row`).
//   - `PlanCache/*` & `Optimizer/*`: cached Generic Plan execution
//     (`plan_cache_mode = force_generic_plan`) versus cold `Binder` + 4-stage
//     `Optimizer` planning + execution (`plan_cache_mode = force_custom_plan`)
//     on a 4-table PK-joined query.
// =============================================================================

#include <benchmark/benchmark.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/sql_enums.hpp"
#include "common/base/status.hpp"
#include "common/obs/logging.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "txn/lock_manager.hpp"
#include "txn/lock_mode.hpp"
#include "txn/txn_write_buffer.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

constexpr uint32_t kKvTableRows = 10'000;
constexpr uint32_t kJoinTableRows = 200;

void EnsureErrorLoggingOnce() {
  static std::once_flag once;
  std::call_once(once, []() {
    LogConfig log_cfg;
    log_cfg.level = "error";
    (void)InitLogging(log_cfg);
  });
}

// Shared Google Benchmark fixture owning a temporary RockSQL `Database` and
// `Session` with quiet deterministic defaults (`log_level = "error"`,
// background GC and `AUTO-ANALYZE` disabled) and guaranteed `TearDown` +
// destructor cleanup.
class TempDbFixtureBase : public benchmark::Fixture {
 protected:
  bool InitTempDb(std::string_view tag,
                  std::span<const std::string_view> setup_sql) {
    EnsureErrorLoggingOnce();

    static std::atomic<uint64_t> dir_seq{0};
    temp_dir_ = fs::temp_directory_path() /
                ("rocksql_bench_te_" + std::string(tag) + "_" +
                 std::to_string(++dir_seq) + "_" +
                 std::to_string(static_cast<uint64_t>(::getpid())));
    std::error_code ec;
    fs::remove_all(temp_dir_, ec);

    DbConfig cfg;
    cfg.data_dir = temp_dir_.string();
    cfg.sync_wal = false;
    cfg.log_level = "error";
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;
    cfg.block_cache_bytes = 64ULL * 1024ULL * 1024ULL;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      setup_error_ = std::string(db_res.status().message());
      return false;
    }
    db_ = std::move(db_res).value();
    sess_ = db_->CreateSession();

    for (std::string_view sql : setup_sql) {
      if (auto res = sess_->Execute(sql); !res.ok()) {
        setup_error_ = std::string(res.status().message());
        return false;
      }
    }
    return true;
  }

  void TearDown(const benchmark::State& state) override {
    (void)state;
    CleanupDb();
  }

  ~TempDbFixtureBase() override { CleanupDb(); }

  void CleanupDb() noexcept {
    sess_.reset();
    db_.reset();
    setup_error_.clear();
    if (!temp_dir_.empty()) {
      std::error_code ec;
      fs::remove_all(temp_dir_, ec);
      temp_dir_.clear();
    }
  }

  fs::path temp_dir_;
  std::unique_ptr<Database> db_;
  std::unique_ptr<Session> sess_;
  std::string setup_error_;
};

// -----------------------------------------------------------------------------
// 1. TxnWriteBuffer Benchmarks (`TxnWriteBuffer/*`)
// -----------------------------------------------------------------------------

struct WriteBufferDataset {
  std::vector<std::string> put_keys;
  std::vector<std::string> put_vals;
  std::vector<std::string> lookup_keys;
  size_t total_bytes = 0;
};

WriteBufferDataset MakeWriteBufferDataset(size_t n) {
  WriteBufferDataset ds;
  ds.put_keys.reserve(n);
  ds.put_vals.reserve(n);
  ds.lookup_keys.reserve(n);

  std::vector<size_t> put_perm(n);
  std::iota(put_perm.begin(), put_perm.end(), size_t{0});
  std::mt19937_64 put_rng(0x74786E5F707574ULL);
  std::shuffle(put_perm.begin(), put_perm.end(), put_rng);

  std::vector<size_t> lookup_perm(n);
  std::iota(lookup_perm.begin(), lookup_perm.end(), size_t{0});
  std::mt19937_64 lookup_rng(0x74786E5F6C6B70ULL);
  std::shuffle(lookup_perm.begin(), lookup_perm.end(), lookup_rng);

  for (size_t i = 0; i < n; ++i) {
    const int64_t pk = static_cast<int64_t>(put_perm[i]) + 1LL;
    const std::array<Value, 1> pk_vals = {Value::MakeInt8(pk)};
    std::string key =
        KeyCodec::EncodeTableLogicalKey(/*table_id=*/100, pk_vals);

    std::string text = "txn_payload_" + std::to_string(pk) + "_";
    text.append(32u, static_cast<char>('a' + (pk % 26)));
    const std::array<Value, 2> row_vals = {
        Value::MakeInt8(pk),
        Value::MakeText(text),
    };
    std::string val = RowCodec::EncodeLiveRow(/*schema_version=*/1, row_vals);

    ds.total_bytes += key.size() + val.size();
    ds.put_keys.push_back(std::move(key));
    ds.put_vals.push_back(std::move(val));
  }

  for (size_t i = 0; i < n; ++i) {
    ds.lookup_keys.push_back(ds.put_keys[lookup_perm[i]]);
  }

  return ds;
}

Status PopulateAndCommitWriteBuffer(const WriteBufferDataset& ds,
                                    TxnWriteBuffer* buf) {
  for (size_t i = 0; i < ds.put_keys.size(); ++i) {
    if (Status st =
            buf->BufferPut(ds.put_keys[i], ds.put_vals[i], WriteIntent::INSERT);
        !st.ok()) {
      return st;
    }
  }
  return buf->CommitStatement(/*stmt_read_ts=*/1,
                              IsolationLevel::REPEATABLE_READ);
}

// Measures `TxnWriteBuffer::BufferPut` + `CommitStatement` promotion across
// 100 and 10,000 keys in deterministic shuffled key order without spilling.
void BM_TxnWriteBuffer_Put(benchmark::State& state) {
  const size_t n = static_cast<size_t>(state.range(0));
  const WriteBufferDataset ds = MakeWriteBufferDataset(n);

  TxnBufferConfig cfg;
  cfg.spill_bytes = 0;  // Isolate pure in-memory staging and promotion cost.

  size_t committed_total = 0;
  for (auto _ : state) {
    // Pool must outlive `TxnWriteBuffer` so `~TxnWriteBuffer()` unregisters
    // resident bytes cleanly.
    RootMemoryPool root_pool;
    TxnWriteBuffer buf(/*txn_id=*/1, cfg, &root_pool);

    if (const Status st = PopulateAndCommitWriteBuffer(ds, &buf); !st.ok()) {
      state.SkipWithError(std::string(st.message()));
      return;
    }

    const size_t committed = buf.CommittedCount();
    if (committed != n) {
      state.SkipWithError("Unexpected committed count in TxnWriteBuffer/Put");
      return;
    }
    committed_total += committed;
  }

  benchmark::DoNotOptimize(committed_total);
  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(n));
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(ds.total_bytes));
}

// Measures committed-tier `TxnWriteBuffer::FindCommitted` point lookup
// throughput across 100-entry and 10,000-entry write sets in shuffled order.
void BM_TxnWriteBuffer_Lookup(benchmark::State& state) {
  const size_t n = static_cast<size_t>(state.range(0));
  const WriteBufferDataset ds = MakeWriteBufferDataset(n);

  TxnBufferConfig cfg;
  cfg.spill_bytes = 0;

  RootMemoryPool root_pool;
  TxnWriteBuffer buf(/*txn_id=*/1, cfg, &root_pool);
  if (const Status st = PopulateAndCommitWriteBuffer(ds, &buf); !st.ok()) {
    state.SkipWithError(std::string(st.message()));
    return;
  }

  size_t found_bytes = 0;
  for (auto _ : state) {
    for (size_t i = 0; i < n; ++i) {
      auto res = buf.FindCommitted(ds.lookup_keys[i]);
      if (!res.ok() || !res.value().has_value()) {
        state.SkipWithError("TxnWriteBuffer/Lookup missing committed key");
        return;
      }
      found_bytes += res.value()->value.size();
    }
  }

  benchmark::DoNotOptimize(found_bytes);
  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(n));
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(ds.total_bytes));
}

// -----------------------------------------------------------------------------
// 2. LockManager Benchmarks (`LockManager/*`)
// -----------------------------------------------------------------------------

// Shares one 64-shard `LockManager` instance safely across `Threads(1/4/8)`.
// Each iteration calls `ReleaseAll(txn_id)` cleanly, leaving zero held locks or
// per-run state between concurrent threads or benchmark repetitions.
class LockManagerFixture : public benchmark::Fixture {
 protected:
  LockManager lock_mgr_;
};

// Measures multi-threaded scaling (`1`, `4`, `8` threads) of fast-path weak
// `RELATION` MDL + disjoint per-thread `TUPLE` row-lock acquire and
// `ReleaseAll` cycles across `LockManager`'s 64 `TxnShard`s and 64 `KeyShard`s.
BENCHMARK_DEFINE_F(LockManagerFixture, WeakMdlAndRowLock)
(benchmark::State& state) {
  constexpr uint32_t kTableId = 100;
  constexpr uint32_t kBaseSessionPid = 1001;
  constexpr size_t kKeysPerThread = 256;
  constexpr size_t kKeyMask = kKeysPerThread - 1u;

  const uint64_t tid_idx = static_cast<uint64_t>(state.thread_index());
  if (tid_idx >= 63ULL) {
    state.SkipWithError("Thread count exceeds 6-bit thread-index encoding");
    return;
  }

  const std::string mdl_key = LockManager::EncodeTableMdlKey("public", "kv");

  // Assign each worker thread strictly disjoint primary keys (`tid * 10000 + i`)
  // spreading across all 64 `KeyShard`s so workers exercise 64-shard lock
  // scaling with zero row-level blocking.
  std::vector<std::string> row_keys;
  row_keys.reserve(kKeysPerThread);
  for (size_t i = 0; i < kKeysPerThread; ++i) {
    const int64_t pk =
        static_cast<int64_t>(tid_idx * 10'000ULL + static_cast<uint64_t>(i));
    const std::array<Value, 1> pk_val = {Value::MakeInt8(pk)};
    row_keys.push_back(KeyCodec::EncodeTableLogicalKey(kTableId, pk_val));
  }

  const uint32_t session_pid = kBaseSessionPid + static_cast<uint32_t>(tid_idx);
  uint64_t seq = 0;
  size_t key_idx = 0;
  size_t cycles_done = 0;

  for (auto _ : state) {
    // Low 6 bits identify the worker thread (`[1..63]`), while upper bits
    // increment monotonically so `(txn_id ^ (txn_id >> 6)) & 63` spreads evenly
    // across all 64 `TxnShard`s with zero cross-thread `txn_id` collisions.
    const uint64_t txn_id = (seq << 6u) | (tid_idx + 1ULL);

    auto mdl_res = lock_mgr_.Acquire(
        txn_id, session_pid, kTableId, mdl_key, RowLockMode::ROW_EXCLUSIVE,
        LockWaitPolicy::BLOCK, /*activity=*/nullptr, /*lock_timeout_ms=*/0,
        LockResourceKind::RELATION);
    if (!mdl_res.ok()) {
      lock_mgr_.ReleaseAll(txn_id);
      state.SkipWithError(std::string(mdl_res.status().message()));
      return;
    }

    auto row_res = lock_mgr_.Acquire(
        txn_id, session_pid, kTableId, row_keys[key_idx],
        RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK, /*activity=*/nullptr,
        /*lock_timeout_ms=*/0, LockResourceKind::TUPLE);
    if (!row_res.ok()) {
      lock_mgr_.ReleaseAll(txn_id);
      state.SkipWithError(std::string(row_res.status().message()));
      return;
    }

    lock_mgr_.ReleaseAll(txn_id);

    ++cycles_done;
    ++seq;
    key_idx = (key_idx + 1u) & kKeyMask;
  }

  benchmark::DoNotOptimize(cycles_done);
  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()));
}

// -----------------------------------------------------------------------------
// 3. PointExecutor Hot PK Lookup Benchmarks (`PointExecutor/*`)
// -----------------------------------------------------------------------------

// Fixture seeding a 10,000-row `kv` table, compacting via `RunVacuum()` into
// SSTs, and warming RocksDB's `BlockCache` so benchmarks isolate `PointExecutor`
// vs `PipelineExecutor` execution cost.
class PointExecutorFixture : public TempDbFixtureBase {
 public:
  void SetUp(const benchmark::State& state) override {
    (void)state;
    constexpr std::array<std::string_view, 4> kSetupSql = {
        "CREATE TABLE kv (id INT PRIMARY KEY, val TEXT NOT NULL)",
        "INSERT INTO kv "
        "SELECT g, 'val_' || g::TEXT || '_payload_0123456789abcdef' "
        "FROM generate_series(1, 10000) AS g",
        "ANALYZE kv",
        "SET plan_cache_mode = force_generic_plan",
    };
    if (!InitTempDb("point_exec", kSetupSql)) {
      return;
    }

    // Flush MemTable into SST files so subsequent OLTP lookups exercise
    // RocksDB's Bloom filters and `BlockCache` rather than MemTable-only reads.
    if (auto vac = db_->RunVacuum(); !vac.ok()) {
      setup_error_ = std::string(vac.status().message());
      return;
    }

    if (Status st =
            sess_->Parse("pk_fast", "SELECT val FROM kv WHERE id = $1", {});
        !st.ok()) {
      setup_error_ = std::string(st.message());
      return;
    }
    if (Status st = sess_->Parse(
            "pk_pipe", "SELECT DISTINCT val FROM kv WHERE id = $1", {});
        !st.ok()) {
      setup_error_ = std::string(st.message());
      return;
    }

    // Verify `pk_pipe` bypasses `PointPlanner` (`point_plan_executions == 0`)
    // and collapses `LogicalDistinct` via PK `max_one_row` into a bare
    // `IndexScan` (no `Distinct`, no `SeqScan`) for an exact `PipelineExecutor`
    // comparison.
    auto explain_res =
        sess_->Execute("EXPLAIN SELECT DISTINCT val FROM kv WHERE id = 1");
    if (!explain_res.ok() || explain_res.value().empty()) {
      setup_error_ = "EXPLAIN verification failed for pk_pipe";
      return;
    }
    std::string explain_text;
    for (const auto& row : explain_res.value()[0].rows) {
      if (!row.empty() && !row[0].IsNull()) {
        explain_text += row[0].GetText();
        explain_text.push_back('\n');
      }
    }
    if (explain_text.find("IndexScan") == std::string::npos ||
        explain_text.find("Distinct") != std::string::npos ||
        explain_text.find("SeqScan") != std::string::npos) {
      setup_error_ =
          "Unexpected pk_pipe plan (expected bare IndexScan): " + explain_text;
      return;
    }

    // Warm up every key via `pk_fast` (`kOltpScanReadOptions`, `fill_cache =
    // true`) so all SST data, index, and filter blocks are resident in
    // RocksDB's `BlockCache`, and prime both cached plans.
    for (uint32_t id = 1; id <= kKvTableRows; ++id) {
      if (Status st = sess_->BindValues(
              "", "pk_fast", {Value::MakeInt4(static_cast<int32_t>(id))});
          !st.ok()) {
        setup_error_ = std::string(st.message());
        return;
      }
      auto res = sess_->ExecutePortal("", /*max_rows=*/0);
      if (!res.ok() || res.value().rows.size() != 1u) {
        setup_error_ = "BlockCache warmup failed on pk_fast";
        return;
      }
    }

    if (Status st = sess_->BindValues("", "pk_pipe", {Value::MakeInt4(1)});
        !st.ok()) {
      setup_error_ = std::string(st.message());
      return;
    }
    if (auto res = sess_->ExecutePortal("", /*max_rows=*/0);
        !res.ok() || res.value().rows.size() != 1u) {
      setup_error_ = "Warmup failed on pk_pipe";
      return;
    }

    const auto fast_stats = sess_->GetPreparedStatementStats("pk_fast");
    const auto pipe_stats = sess_->GetPreparedStatementStats("pk_pipe");
    if (!fast_stats.has_value() || !fast_stats->has_cached_generic_plan ||
        fast_stats->point_plan_executions != kKvTableRows) {
      setup_error_ = "pk_fast failed to engage cached PointPlan";
      return;
    }
    if (!pipe_stats.has_value() || !pipe_stats->has_cached_generic_plan ||
        pipe_stats->point_plan_executions != 0u ||
        pipe_stats->generic_plan_executions != 1u) {
      setup_error_ = "pk_pipe failed to engage cached non-PointPlan pipeline";
      return;
    }

    probe_ids_.resize(kKvTableRows);
    std::iota(probe_ids_.begin(), probe_ids_.end(), int32_t{1});
    std::mt19937_64 rng(0x504B5F4C4B50ULL);
    std::shuffle(probe_ids_.begin(), probe_ids_.end(), rng);
  }

  void TearDown(const benchmark::State& state) override {
    probe_ids_.clear();
    TempDbFixtureBase::TearDown(state);
  }

  void RunPkLookupLoop(benchmark::State& state, const std::string& stmt_name) {
    if (!setup_error_.empty() || sess_ == nullptr) {
      state.SkipWithError(setup_error_.empty() ? "PointExecutorFixture failed"
                                               : setup_error_);
      return;
    }

    size_t idx = 0;
    int64_t total_bytes = 0;
    size_t checksum = 0;

    for (auto _ : state) {
      if (Status st = sess_->BindValues("", stmt_name,
                                        {Value::MakeInt4(probe_ids_[idx])});
          !st.ok()) {
        state.SkipWithError(std::string(st.message()));
        return;
      }

      auto res = sess_->ExecutePortal("", /*max_rows=*/0);
      if (!res.ok() || res.value().rows.size() != 1u) {
        state.SkipWithError(res.ok()
                                ? "Expected 1 row in PointExecutor PK lookup"
                                : std::string(res.status().message()));
        return;
      }

      const std::string_view val_sv = res.value().rows[0][0].GetText();
      total_bytes += static_cast<int64_t>(val_sv.size());
      checksum += val_sv.size();
      idx = (idx + 1u == probe_ids_.size()) ? 0u : (idx + 1u);
    }

    benchmark::DoNotOptimize(checksum);
    state.SetItemsProcessed(static_cast<int64_t>(state.iterations()));
    state.SetBytesProcessed(total_bytes);
  }

 protected:
  std::vector<int32_t> probe_ids_;
};

// Measures zero-pipeline `PointPlan` / `ExecutePointSelect` PK lookups from a
// hot RocksDB `BlockCache`.
BENCHMARK_DEFINE_F(PointExecutorFixture, PkLookupFastPath)
(benchmark::State& state) {
  RunPkLookupLoop(state, "pk_fast");
}

// Measures equivalent cached PK `PhysicalIndexScanNode` execution through the
// full `PipelineBuilder` / `PipelineExecutor` / `DataChunk` pipeline.
BENCHMARK_DEFINE_F(PointExecutorFixture, PkLookupPipeline)
(benchmark::State& state) {
  RunPkLookupLoop(state, "pk_pipe");
  if (sess_ != nullptr) {
    const auto after = sess_->GetPreparedStatementStats("pk_pipe");
    if (!after.has_value() || after->point_plan_executions != 0u ||
        after->generic_plan_executions <
            static_cast<uint64_t>(state.iterations()) + 1u) {
      state.SkipWithError("pk_pipe unexpectedly bypassed full pipeline");
    }
  }
}

// -----------------------------------------------------------------------------
// 4. PlanCache & Cold Optimizer Join Planning (`PlanCache/*`, `Optimizer/*`)
// -----------------------------------------------------------------------------

// Fixture creating 4 `ANALYZE`d PK-indexed tables (`t1..t4`, 200 rows each)
// and preparing a 4-table join query `WHERE t1.id = $1` to isolate PlanCache
// Generic Plan hits against cold `Binder` + 4-stage `Optimizer` join planning.
class PlanCacheJoinFixture : public TempDbFixtureBase {
 public:
  void SetUp(const benchmark::State& state) override {
    (void)state;
    constexpr std::array<std::string_view, 12> kSetupSql = {
        "CREATE TABLE t1 (id INT PRIMARY KEY, k2 INT NOT NULL, val INT NOT "
        "NULL)",
        "CREATE TABLE t2 (id INT PRIMARY KEY, k3 INT NOT NULL, val INT NOT "
        "NULL)",
        "CREATE TABLE t3 (id INT PRIMARY KEY, k4 INT NOT NULL, val INT NOT "
        "NULL)",
        "CREATE TABLE t4 (id INT PRIMARY KEY, val INT NOT NULL)",
        "INSERT INTO t1 SELECT g, g, g * 10 FROM generate_series(1, 200) AS g",
        "INSERT INTO t2 SELECT g, g, g * 20 FROM generate_series(1, 200) AS g",
        "INSERT INTO t3 SELECT g, g, g * 30 FROM generate_series(1, 200) AS g",
        "INSERT INTO t4 SELECT g, g * 40 FROM generate_series(1, 200) AS g",
        "ANALYZE t1",
        "ANALYZE t2",
        "ANALYZE t3",
        "ANALYZE t4",
    };
    if (!InitTempDb("plan_cache", kSetupSql)) {
      return;
    }

    constexpr std::string_view kJoinSql =
        "SELECT t1.val, t2.val, t3.val, t4.val "
        "FROM t1 "
        "JOIN t2 ON t1.k2 = t2.id "
        "JOIN t3 ON t2.k3 = t3.id "
        "JOIN t4 ON t3.k4 = t4.id "
        "WHERE t1.id = $1";

    if (Status st = sess_->Parse("join_q", kJoinSql, {}); !st.ok()) {
      setup_error_ = std::string(st.message());
      return;
    }

    probe_ids_.resize(kJoinTableRows);
    std::iota(probe_ids_.begin(), probe_ids_.end(), int32_t{1});
    std::mt19937_64 rng(0x4A4F494E5F51ULL);
    std::shuffle(probe_ids_.begin(), probe_ids_.end(), rng);
  }

  void TearDown(const benchmark::State& state) override {
    probe_ids_.clear();
    TempDbFixtureBase::TearDown(state);
  }

  void RunJoinLoop(benchmark::State& state) {
    size_t idx = 0;
    int64_t checksum = 0;

    for (auto _ : state) {
      if (Status st = sess_->BindValues("", "join_q",
                                        {Value::MakeInt4(probe_ids_[idx])});
          !st.ok()) {
        state.SkipWithError(std::string(st.message()));
        return;
      }

      auto res = sess_->ExecutePortal("", /*max_rows=*/0);
      if (!res.ok() || res.value().rows.size() != 1u) {
        state.SkipWithError(res.ok() ? "Expected 1 row from 4-table join lookup"
                                     : std::string(res.status().message()));
        return;
      }

      checksum += static_cast<int64_t>(res.value().rows[0][0].GetInt4()) +
                  static_cast<int64_t>(res.value().rows[0][3].GetInt4());
      idx = (idx + 1u == probe_ids_.size()) ? 0u : (idx + 1u);
    }

    benchmark::DoNotOptimize(checksum);
    state.SetItemsProcessed(static_cast<int64_t>(state.iterations()));
    state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                            static_cast<int64_t>(4u * sizeof(int32_t)));
  }

 protected:
  std::vector<int32_t> probe_ids_;
};

// Measures prepared 4-table join throughput hitting the cached Generic Plan
// (`SET plan_cache_mode = force_generic_plan`) and cached statement MDL.
BENCHMARK_DEFINE_F(PlanCacheJoinFixture, PreparedHit)
(benchmark::State& state) {
  if (!setup_error_.empty() || sess_ == nullptr) {
    state.SkipWithError(setup_error_.empty() ? "PlanCacheJoinFixture failed"
                                             : setup_error_);
    return;
  }

  if (auto r = sess_->Execute("SET plan_cache_mode = force_generic_plan");
      !r.ok()) {
    state.SkipWithError(std::string(r.status().message()));
    return;
  }

  // Prime the Generic Plan and cached statement MDL once before timing.
  if (Status st = sess_->BindValues("", "join_q", {Value::MakeInt4(1)});
      !st.ok()) {
    state.SkipWithError(std::string(st.message()));
    return;
  }
  if (auto r = sess_->ExecutePortal("", /*max_rows=*/0);
      !r.ok() || r.value().rows.size() != 1u) {
    state.SkipWithError("Warmup failed on PlanCache/PreparedHit");
    return;
  }

  const auto pre_stats = sess_->GetPreparedStatementStats("join_q");
  if (!pre_stats.has_value() || !pre_stats->has_cached_generic_plan ||
      pre_stats->generic_plan_executions != 1u) {
    state.SkipWithError("PlanCache/PreparedHit failed to cache generic plan");
    return;
  }

  RunJoinLoop(state);

  const auto post_stats = sess_->GetPreparedStatementStats("join_q");
  if (!post_stats.has_value() || post_stats->cache_invalidations != 0u ||
      post_stats->custom_plan_executions != 0u) {
    state.SkipWithError(
        "Unexpected invalidation or custom plan in PreparedHit");
  }
}

// Measures cold 4-table join planning + execution (`SET plan_cache_mode =
// force_custom_plan`), bypassing `generic_plan` on every invocation to run full
// `Binder` + 4-stage `Optimizer` (including join reordering) + `PhysicalOptimizer`.
BENCHMARK_DEFINE_F(PlanCacheJoinFixture, ColdJoinPlan)
(benchmark::State& state) {
  if (!setup_error_.empty() || sess_ == nullptr) {
    state.SkipWithError(setup_error_.empty() ? "PlanCacheJoinFixture failed"
                                             : setup_error_);
    return;
  }

  if (auto r = sess_->Execute("SET plan_cache_mode = force_custom_plan");
      !r.ok()) {
    state.SkipWithError(std::string(r.status().message()));
    return;
  }

  RunJoinLoop(state);

  const auto post_stats = sess_->GetPreparedStatementStats("join_q");
  if (!post_stats.has_value() || post_stats->generic_plan_executions != 0u ||
      post_stats->custom_plan_executions <
          static_cast<uint64_t>(state.iterations())) {
    state.SkipWithError("ColdJoinPlan failed to force custom planning");
  }
}

// -----------------------------------------------------------------------------
// Benchmark Registration
// -----------------------------------------------------------------------------

BENCHMARK(BM_TxnWriteBuffer_Put)
    ->Name("TxnWriteBuffer/Put")
    ->Arg(100)
    ->Arg(10000);

BENCHMARK(BM_TxnWriteBuffer_Lookup)
    ->Name("TxnWriteBuffer/Lookup")
    ->Arg(100)
    ->Arg(10000);

BENCHMARK_REGISTER_F(LockManagerFixture, WeakMdlAndRowLock)
    ->Name("LockManager/WeakMdlAndRowLock")
    ->Threads(1)
    ->Threads(4)
    ->Threads(8);

BENCHMARK_REGISTER_F(PointExecutorFixture, PkLookupFastPath)
    ->Name("PointExecutor/PkLookupFastPath");

BENCHMARK_REGISTER_F(PointExecutorFixture, PkLookupPipeline)
    ->Name("PointExecutor/PkLookupPipeline");

BENCHMARK_REGISTER_F(PlanCacheJoinFixture, PreparedHit)
    ->Name("PlanCache/PreparedHit");

BENCHMARK_REGISTER_F(PlanCacheJoinFixture, ColdJoinPlan)
    ->Name("Optimizer/ColdJoinPlan");

}  // namespace
}  // namespace rocksql
