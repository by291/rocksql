// =============================================================================
// tests/integration/htap_p99_isolation_test.cpp — Mixed-Workload OLTP P95/P99
//                                                 Latency Isolation Gate
// =============================================================================
//
// Empirical HTAP isolation benchmark gate validating that heavy concurrent
// analytical workloads dispatched through the unified `CooperativeScheduler`
// cannot starve OLTP tail latency (`sync_wal = true`), cannot hijack the
// `L0_TXN_CONTROL` lane, cannot evict hot OLTP pages from the RocksDB
// BlockCache, and never leak `QueryMemoryPool` accounting or fail mid-stream
// with `53300`.
//
// Workload Coverage (all four formerly blind-spotted analytical classes run
// concurrently during the Mixed OLAP Storm phase):
//   1. Intentionally unanalyzed large table (`olap_orders`, 70,000 rows) full
//      scan + aggregation (verified via `Catalog::GetTableStats() == nullopt`
//      both before and after the storm).
//   2. Explicit transaction analytical query:
//      `BEGIN; SELECT ... FROM olap_orders JOIN olap_items ... GROUP BY ...; COMMIT;`
//      dispatched on `WorkloadTier::L0_TXN_CONTROL` for `IN_TXN` statements
//      (matching wire `PgConnection` dispatch) to verify mid-flight runtime
//      demotion out of `L0`.
//   3. Zero-table analytical generators & fixpoint queries alternating between
//      `generate_series(1, 120000)` and a 75,000-row `WITH RECURSIVE` CTE.
//   4. Concurrent background `AUTO-ANALYZE` (`L2_OLAP` sampling on a separate
//      table so `olap_orders` stays unanalyzed) and MVCC GC watermark ticks.
//
// Both OLTP (`SELECT` + `UPDATE` with `sync_wal = true`) and OLAP operations
// execute exclusively via `Database::scheduler()->TrySubmit(...)` so real MLFQ
// compute tokens, `olap_max_cores` caps, `QueryExecutionBudget` demotions, and
// `2ms` cooperative yields are exercised end-to-end.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <rocksdb/db.h>
#include <rocksdb/options.h>

#include "catalog/catalog.hpp"
#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/obs/engine_telemetry.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/resource_scheduler.hpp"
#include "server/session.hpp"
#include "storage/rocks_engine_test_access.hpp"

namespace rocksql {
namespace {

// Detect ASan/TSan instrumentation so the test keeps deterministic >65,536-row
// demotion coverage while staying well within sanitizer time budgets.
#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__)
constexpr bool kUnderSanitizer = true;
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer) || __has_feature(address_sanitizer)
constexpr bool kUnderSanitizer = true;
#else
constexpr bool kUnderSanitizer = false;
#endif
#else
constexpr bool kUnderSanitizer = false;
#endif

// Scoped temporary database directory cleaned up automatically on exit.
class TempDbDir {
 public:
  explicit TempDbDir(std::string_view prefix) {
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = std::filesystem::temp_directory_path() /
            (std::string(prefix) + "_" + std::to_string(stamp));
    std::filesystem::remove_all(path_);
    std::filesystem::create_directories(path_);
  }

  ~TempDbDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  [[nodiscard]] std::string PathString() const { return path_.string(); }

 private:
  std::filesystem::path path_;
};

// Percentile summary computed from end-to-end microsecond latencies.
struct LatencySummary {
  size_t count = 0;
  double min_ms = 0.0;
  double mean_ms = 0.0;
  double p50_ms = 0.0;
  double p95_ms = 0.0;
  double p99_ms = 0.0;
  double max_ms = 0.0;
};

[[nodiscard]] LatencySummary ComputeLatencySummary(
    std::vector<int64_t> samples_us) {
  LatencySummary out;
  if (samples_us.empty()) {
    return out;
  }

  std::sort(samples_us.begin(), samples_us.end());
  const size_t n = samples_us.size();
  out.count = n;

  auto pct = [&](double quantile) -> double {
    const size_t rank = static_cast<size_t>(std::ceil(quantile * n));
    const size_t idx = (rank == 0) ? 0u : std::min(n - 1u, rank - 1u);
    return static_cast<double>(samples_us[idx]) / 1000.0;
  };

  const double sum_us =
      std::accumulate(samples_us.begin(), samples_us.end(), 0.0);
  out.min_ms = static_cast<double>(samples_us.front()) / 1000.0;
  out.mean_ms = (sum_us / static_cast<double>(n)) / 1000.0;
  out.p50_ms = pct(0.50);
  out.p95_ms = pct(0.95);
  out.p99_ms = pct(0.99);
  out.max_ms = static_cast<double>(samples_us.back()) / 1000.0;
  return out;
}

[[nodiscard]] std::string FormatDouble(double val, int precision = 2) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(precision) << val;
  return oss.str();
}

// Heap-owned completion state captured by `CooperativeScheduler` tasks so an
// early assertion failure or unwind can never trigger stack-use-after-scope.
struct ScheduledExecCompletion {
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  Status status = Status::Ok();
  uint64_t result_rows = 0;
};

struct ScheduledExecResult {
  Status status = Status::Ok();
  int64_t elapsed_us = 0;
  uint64_t result_rows = 0;
};

// Dispatches `sql` onto `scheduler` at `tier` on `session` and waits for
// completion, measuring full end-to-end latency (queue wait + scheduling +
// execution + WAL sync).
[[nodiscard]] ScheduledExecResult ExecuteScheduled(
    CooperativeScheduler* scheduler, const std::shared_ptr<Session>& session,
    WorkloadTier tier, std::string sql, uint64_t fair_key = 0) {
  auto state = std::make_shared<ScheduledExecCompletion>();
  const auto t0 = std::chrono::steady_clock::now();

  const auto submit_st = scheduler->TrySubmit(
      tier,
      [session, sql = std::move(sql), state]() {
        auto res = session->Execute(sql);
        Status st = Status::Ok();
        uint64_t rows = 0;
        if (!res.ok()) {
          st = res.status();
        } else if (!res.value().empty()) {
          rows = static_cast<uint64_t>(res.value().back().rows.size());
        }

        {
          std::lock_guard<std::mutex> lk(state->mu);
          state->status = std::move(st);
          state->result_rows = rows;
          state->done = true;
        }
        state->cv.notify_one();
      },
      fair_key);

  if (submit_st != CooperativeScheduler::SubmitStatus::ACCEPTED) {
    const auto t1 = std::chrono::steady_clock::now();
    const int64_t us =
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    return ScheduledExecResult{
        .status = Status::Error(
            SqlState::TOO_MANY_CONNECTIONS,
            "scheduler rejected task submission during benchmark"),
        .elapsed_us = us,
        .result_rows = 0,
    };
  }

  {
    std::unique_lock<std::mutex> lk(state->mu);
    state->cv.wait(lk, [&]() { return state->done; });
  }

  const auto t1 = std::chrono::steady_clock::now();
  const int64_t us =
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
  return ScheduledExecResult{
      .status = std::move(state->status),
      .elapsed_us = us,
      .result_rows = state->result_rows,
  };
}

// Reads cumulative RocksDB BlockCache `(hits, misses)` via the live SQL
// telemetry view `pg_catalog.rocksql_storage_stats`.
[[nodiscard]] std::pair<int64_t, int64_t> QueryBlockCacheCounters(
    Session* sess) {
  auto res = sess->Execute(
      "SELECT block_cache_hits, block_cache_misses "
      "FROM pg_catalog.rocksql_storage_stats");
  EXPECT_TRUE(res.ok()) << (res.ok() ? "" : res.status().message());
  if (!res.ok() || res.value().empty() || res.value()[0].rows.empty()) {
    return {0, 0};
  }
  return {res.value()[0].rows[0][0].GetInt8(),
          res.value()[0].rows[0][1].GetInt8()};
}

struct CacheProbeResult {
  int64_t delta_hits = 0;
  int64_t delta_misses = 0;
  double hit_ratio = 0.0;
};

// Executes point `SELECT` lookups across the hot read-only slice
// (`id = 1..probe_keys`) of `oltp_accounts` and measures the BlockCache hit
// ratio strictly across that probe window.
[[nodiscard]] CacheProbeResult ProbeHotOltpBlockCache(Session* sess,
                                                      int probe_keys) {
  const auto [hits_before, misses_before] = QueryBlockCacheCounters(sess);
  for (int id = 1; id <= probe_keys; ++id) {
    auto r = sess->Execute("SELECT bal, tag FROM oltp_accounts WHERE id = " +
                           std::to_string(id));
    EXPECT_TRUE(r.ok()) << (r.ok() ? "" : r.status().message());
    if (r.ok() && !r.value().empty()) {
      EXPECT_EQ(r.value()[0].rows.size(), 1u);
    }
  }
  const auto [hits_after, misses_after] = QueryBlockCacheCounters(sess);

  CacheProbeResult out;
  out.delta_hits = std::max<int64_t>(0, hits_after - hits_before);
  out.delta_misses = std::max<int64_t>(0, misses_after - misses_before);
  const int64_t total = out.delta_hits + out.delta_misses;
  out.hit_ratio =
      (total > 0) ? (static_cast<double>(out.delta_hits) / total) : 0.0;
  return out;
}

// Shared error recorder owned via `std::shared_ptr` so background storm and
// driver threads never touch stack-local storage on early test return.
struct SharedErrorLog {
  std::mutex mu;
  std::vector<std::string> oltp_errors;
  std::vector<std::string> olap_errors;
  std::atomic<uint64_t> olap_53300_errors{0};

  void RecordOltp(std::string msg) {
    std::lock_guard<std::mutex> lk(mu);
    oltp_errors.push_back(std::move(msg));
  }

  void RecordOlap(const Status& st, std::string context) {
    if (st.sql_state() == SqlState::TOO_MANY_CONNECTIONS) {
      olap_53300_errors.fetch_add(1, std::memory_order_relaxed);
    }
    std::lock_guard<std::mutex> lk(mu);
    olap_errors.push_back(std::move(context) + ": [" +
                          std::string(SqlStateCode(st.sql_state())) + "] " +
                          st.message());
  }
};

// RAII thread joiner ensuring all spawned benchmark driver threads stop and
// join cleanly BEFORE `Database` destructs, even on early `ASSERT_*` failures.
class StormThreadGroup {
 public:
  explicit StormThreadGroup(std::shared_ptr<std::atomic<bool>> stop_flag)
      : stop_flag_(std::move(stop_flag)) {}

  ~StormThreadGroup() { StopAndJoinAll(); }

  StormThreadGroup(const StormThreadGroup&) = delete;
  StormThreadGroup& operator=(const StormThreadGroup&) = delete;

  template <typename Fn>
  void Emplace(Fn&& fn) {
    threads_.emplace_back(std::forward<Fn>(fn));
  }

  void StopAndJoinAll() {
    if (stop_flag_ != nullptr) {
      stop_flag_->store(true, std::memory_order_release);
    }
    for (auto& t : threads_) {
      if (t.joinable()) {
        t.join();
      }
    }
    threads_.clear();
  }

 private:
  std::shared_ptr<std::atomic<bool>> stop_flag_;
  std::vector<std::thread> threads_;
};

// Executes the fixed-count 2-session OLTP workload (alternating hot point
// `SELECT` and durable `sync_wal = true` point `UPDATE` on disjoint PK stripes)
// through `db->scheduler()->TrySubmit(WorkloadTier::L0_OLTP, ...)`.
[[nodiscard]] LatencySummary RunOltpWorkloadPhase(
    Database* db, int ops_per_session, int hot_read_keys,
    const std::shared_ptr<SharedErrorLog>& errors) {
  constexpr int kOltpSessions = 2;
  std::vector<std::vector<int64_t>> per_session_us(kOltpSessions);
  std::vector<std::thread> drivers;
  drivers.reserve(kOltpSessions);

  for (int s_idx = 0; s_idx < kOltpSessions; ++s_idx) {
    per_session_us[s_idx].reserve(static_cast<size_t>(ops_per_session));
    std::shared_ptr<Session> sess = db->CreateSession();
    drivers.emplace_back([db, sess = std::move(sess), s_idx, ops_per_session,
                          hot_read_keys, errors,
                          &samples = per_session_us[s_idx]]() {
      for (int op = 0; op < ops_per_session; ++op) {
        std::string sql;
        if ((op & 1) == 0) {
          // Hot read-only partition (`1..hot_read_keys`) served from SST +
          // RocksDB BlockCache.
          const int read_id = 1 + ((s_idx * 97 + op * 13) % hot_read_keys);
          sql = "SELECT bal, tag FROM oltp_accounts WHERE id = " +
                std::to_string(read_id);
        } else {
          // Disjoint read-write PK stripe per OLTP session (`1001..1500` vs
          // `1501..2000`) so concurrent durable updates never collide on 40001.
          const int upd_id = 1001 + s_idx * 500 + ((op / 2) % 450);
          sql = "UPDATE oltp_accounts SET bal = bal + 1 WHERE id = " +
                std::to_string(upd_id);
        }

        const ScheduledExecResult res = ExecuteScheduled(
            db->scheduler(), sess, WorkloadTier::L0_OLTP, std::move(sql));
        if (!res.status.ok()) {
          errors->RecordOltp("session=" + std::to_string(s_idx) +
                             " op=" + std::to_string(op) + " -> " +
                             res.status.message());
          return;
        }
        if ((op & 1) == 0 && res.result_rows != 1u) {
          errors->RecordOltp(
              "session=" + std::to_string(s_idx) + " op=" + std::to_string(op) +
              " expected 1 row, got " + std::to_string(res.result_rows));
          return;
        }
        samples.push_back(res.elapsed_us);
      }
    });
  }

  for (auto& t : drivers) {
    t.join();
  }

  std::vector<int64_t> all_samples;
  all_samples.reserve(static_cast<size_t>(kOltpSessions * ops_per_session));
  for (const auto& vec : per_session_us) {
    all_samples.insert(all_samples.end(), vec.begin(), vec.end());
  }
  return ComputeLatencySummary(std::move(all_samples));
}

TEST(HtapP99IsolationTest,
     MixedOlapStormPreservesOltpTailLatencyAndCacheResidency) {
  TempDbDir tmp("rocksql_htap_p99_isolation");

  // Realistic HTAP configuration:
  //   - `sync_wal = true` for durable OLTP commits;
  //   - `worker_threads = 4`, `olap_max_cores = 2` so OLAP cannot starve L0;
  //   - Tight 4 MiB shared BlockCache (< ~15+ MiB analytical SST working set)
  //     so un-bypassed OLAP scans would evict hot OLTP pages;
  //   - 64 MiB query memory pool ceiling exercising `OLTP_SHIELDED` -> `OLAP`
  //     reparenting on runtime demotion;
  //   - Background GC loop active every 100ms; `AUTO-ANALYZE` driven explicitly
  //     during the storm via `RunAutoAnalyzeNow()` after clearing pending
  //     mutations on `olap_orders` so `olap_orders` stays 100% unanalyzed.
  DbConfig cfg;
  cfg.data_dir = tmp.PathString();
  cfg.sync_wal = true;
  cfg.worker_threads = 4;
  cfg.olap_max_cores = 2;
  cfg.max_parallel_workers_per_gather = 4;
  cfg.block_cache_bytes = 4ULL * 1024ULL * 1024ULL;
  cfg.rocksdb_write_buffer_bytes = 8ULL * 1024ULL * 1024ULL;
  cfg.max_query_memory_bytes = 64ULL * 1024ULL * 1024ULL;
  cfg.work_mem_bytes = 4ULL * 1024ULL * 1024ULL;
  cfg.rocksdb_max_background_jobs = 2;
  cfg.gc_interval_ms = 100;
  cfg.auto_analyze_interval_ms = 0;
  cfg.auto_analyze_threshold = 25;
  cfg.auto_analyze_scale_factor = 0.05;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  // Keep `olap_orders` and `olap_items` strictly above the 65,536-row L1->L2
  // demotion threshold in every build configuration, while scaling OLTP op
  // count slightly under sanitizers to keep sanitizer wall time crisp.
  constexpr int kOltpAccountRows = 2000;
  constexpr int kHotReadKeys = 400;
  constexpr int kOlapRows = 70000;
  constexpr int kAnalyzeTargetRows = 6000;
  constexpr int kOltpOpsPerSession = kUnderSanitizer ? 120 : 200;

  uint32_t olap_orders_tid = 0;
  uint32_t analyze_target_tid = 0;

  // ---------------------------------------------------------------------------
  // Phase 0: Populate OLTP & OLAP Tables, Flush SSTs, and Warm Hot BlockCache
  // ---------------------------------------------------------------------------
  {
    auto setup = db->CreateSession();

    ASSERT_TRUE(
        setup
            ->Execute(
                "CREATE TABLE oltp_accounts ("
                "id INT PRIMARY KEY, bal INT NOT NULL, tag TEXT NOT NULL)")
            .ok());
    ASSERT_TRUE(
        setup
            ->Execute("INSERT INTO oltp_accounts "
                      "SELECT g, 1000, 'acct_' || CAST(g AS TEXT) || '_' || "
                      "       REPEAT(CAST((g * 31) % 997 AS TEXT), 16) "
                      "FROM generate_series(1, " +
                      std::to_string(kOltpAccountRows) + ") AS g")
            .ok());
    ASSERT_TRUE(setup->Execute("ANALYZE oltp_accounts").ok());

    // Intentionally unanalyzed large analytical table (> 65,536 rows, varied
    // per-row payload so SST blocks comfortably exceed the 4 MiB BlockCache).
    ASSERT_TRUE(setup
                    ->Execute("CREATE TABLE olap_orders ("
                              "id INT PRIMARY KEY, grp INT NOT NULL, "
                              "amt INT NOT NULL, payload TEXT NOT NULL)")
                    .ok());
    {
      auto ins_orders = setup->Execute(
          "INSERT INTO olap_orders "
          "SELECT g, g % 32, (g % 199) + 1, "
          "       CAST((g * 7919) % 999983 AS TEXT) || '_' || "
          "       CAST((g * 15013) % 999979 AS TEXT) || '_' || "
          "       REPEAT(CAST((g * 17) % 89 AS TEXT) || 'x', 40) "
          "FROM generate_series(1, " +
          std::to_string(kOlapRows) + ") AS g");
      ASSERT_TRUE(ins_orders.ok()) << ins_orders.status().message();
    }

    // Second large analytical table joined against unanalyzed `olap_orders`.
    ASSERT_TRUE(setup
                    ->Execute("CREATE TABLE olap_items ("
                              "id INT PRIMARY KEY, order_id INT NOT NULL, "
                              "qty INT NOT NULL, payload TEXT NOT NULL)")
                    .ok());
    {
      auto ins_items = setup->Execute(
          "INSERT INTO olap_items "
          "SELECT g, ((g - 1) % " +
          std::to_string(kOlapRows) +
          ") + 1, (g % 19) + 1, "
          "       CAST((g * 19997) % 999961 AS TEXT) || '_' || "
          "       REPEAT(CAST((g * 23) % 83 AS TEXT) || 'y', 40) "
          "FROM generate_series(1, " +
          std::to_string(kOlapRows) + ") AS g");
      ASSERT_TRUE(ins_items.ok()) << ins_items.status().message();
    }
    ASSERT_TRUE(setup->Execute("ANALYZE olap_items").ok());

    // Separate table targeted by background `AUTO-ANALYZE` ticks during the
    // storm so `AUTO-ANALYZE` runs real `L2_OLAP` sampling passes without ever
    // analyzing `olap_orders`.
    ASSERT_TRUE(
        setup
            ->Execute(
                "CREATE TABLE olap_analyze_target ("
                "id INT PRIMARY KEY, grp INT NOT NULL, pad TEXT NOT NULL)")
            .ok());
    ASSERT_TRUE(
        setup
            ->Execute("INSERT INTO olap_analyze_target "
                      "SELECT g, g % 50, "
                      "       CAST((g * 40503) % 65521 AS TEXT) || '_' || "
                      "       REPEAT('z', 64) "
                      "FROM generate_series(1, " +
                      std::to_string(kAnalyzeTargetRows) + ") AS g")
            .ok());

    auto orders_tbl = db->catalog()->GetTable("public", "olap_orders");
    ASSERT_TRUE(orders_tbl.ok()) << orders_tbl.status().message();
    olap_orders_tid = orders_tbl.value()->table_id;

    auto analyze_tbl = db->catalog()->GetTable("public", "olap_analyze_target");
    ASSERT_TRUE(analyze_tbl.ok()) << analyze_tbl.status().message();
    analyze_target_tid = analyze_tbl.value()->table_id;

    // Clear pending mutations on `olap_orders` so `RunAutoAnalyzeNow()` never
    // auto-analyzes it and `olap_orders` remains unanalyzed throughout.
    db->catalog()->EraseTableMutations(olap_orders_tid);
    ASSERT_EQ(db->catalog()->GetTableStats(olap_orders_tid), nullptr);

    // Flush `cf_data` and `cf_index` to SST files so BlockCache residency and
    // cold OLAP `fill_cache = false` bypass are exercised on real SST blocks.
    rocksdb::FlushOptions flush_opts;
    flush_opts.wait = true;
    auto* raw_db = RocksEngineTestAccess::Db(db->engine());
    ASSERT_TRUE(
        raw_db->Flush(flush_opts, RocksEngineTestAccess::CfData(db->engine()))
            .ok());
    ASSERT_TRUE(
        raw_db->Flush(flush_opts, RocksEngineTestAccess::CfIndex(db->engine()))
            .ok());

    const StorageStatsSnapshot sst_snap = db->SnapshotStorageStats();
    ASSERT_GT(sst_snap.total_sst_bytes, cfg.block_cache_bytes)
        << "Analytical SST footprint (" << sst_snap.total_sst_bytes
        << " B) must exceed BlockCache (" << cfg.block_cache_bytes
        << " B) so un-bypassed scans would evict hot OLTP pages";

    // Warm the hot OLTP read slice (`id = 1..kHotReadKeys`) into BlockCache.
    for (int id = 1; id <= kHotReadKeys; ++id) {
      auto r = setup->Execute("SELECT bal, tag FROM oltp_accounts WHERE id = " +
                              std::to_string(id));
      ASSERT_TRUE(r.ok()) << r.status().message();
      ASSERT_EQ(r.value()[0].rows.size(), 1u);
    }
  }

  // Start `CooperativeScheduler` core threads upfront so lazy thread launch
  // overhead does not skew baseline op #1.
  db->scheduler()->EnsureStarted();

  auto observer_sess = db->CreateSession();
  const CacheProbeResult pre_storm_cache =
      ProbeHotOltpBlockCache(observer_sess.get(), kHotReadKeys);
  ASSERT_GT(pre_storm_cache.delta_hits, 0);
  ASSERT_GE(pre_storm_cache.hit_ratio, 0.95)
      << "Hot OLTP BlockCache failed to warm cleanly: hits="
      << pre_storm_cache.delta_hits
      << " misses=" << pre_storm_cache.delta_misses;

  auto errors = std::make_shared<SharedErrorLog>();

  // ---------------------------------------------------------------------------
  // Phase 1: Baseline OLTP Phase (`sync_wal = true`, zero concurrent OLAP)
  // ---------------------------------------------------------------------------
  const LatencySummary baseline =
      RunOltpWorkloadPhase(db.get(), kOltpOpsPerSession, kHotReadKeys, errors);
  ASSERT_TRUE(errors->oltp_errors.empty()) << errors->oltp_errors[0];
  ASSERT_EQ(baseline.count, static_cast<size_t>(2 * kOltpOpsPerSession));

  // ---------------------------------------------------------------------------
  // Phase 2: Mixed OLAP Storm Phase (all 4 formerly blind-spotted OLAP classes
  //          + background AUTO-ANALYZE & GC running concurrently with OLTP)
  // ---------------------------------------------------------------------------
  auto storm_stop = std::make_shared<std::atomic<bool>>(false);
  auto storm_active_workers = std::make_shared<std::atomic<int>>(0);
  auto olap_iters_unanalyzed_agg = std::make_shared<std::atomic<uint64_t>>(0);
  auto olap_iters_in_txn_join = std::make_shared<std::atomic<uint64_t>>(0);
  auto olap_iters_zero_table = std::make_shared<std::atomic<uint64_t>>(0);
  auto olap_iters_unanalyzed_sort = std::make_shared<std::atomic<uint64_t>>(0);
  auto auto_analyze_ticks = std::make_shared<std::atomic<uint64_t>>(0);
  auto gc_ticks = std::make_shared<std::atomic<uint64_t>>(0);

  const uint64_t demotions_l1_before_storm =
      db->scheduler()->GetStats().demotions_l0_to_l1;
  const uint64_t bypass_iters_before_storm =
      RocksEngineTestAccess::BypassCacheIteratorCalls(db->engine());

  LatencySummary mixed;
  {
    StormThreadGroup storm_threads(storm_stop);

    // OLAP Class 1: Unanalyzed `olap_orders` full scan + aggregation.
    {
      std::shared_ptr<Session> sess = db->CreateSession();
      storm_threads.Emplace([db_ptr = db.get(), sess = std::move(sess),
                             storm_stop, storm_active_workers,
                             olap_iters_unanalyzed_agg, errors]() {
        storm_active_workers->fetch_add(1, std::memory_order_release);
        while (!storm_stop->load(std::memory_order_acquire)) {
          const ScheduledExecResult res =
              ExecuteScheduled(db_ptr->scheduler(), sess, WorkloadTier::L0_OLTP,
                               "SELECT grp, COUNT(*), SUM(amt) "
                               "FROM olap_orders GROUP BY grp");
          if (!res.status.ok()) {
            errors->RecordOlap(res.status, "unanalyzed_agg");
            return;
          }
          olap_iters_unanalyzed_agg->fetch_add(1, std::memory_order_relaxed);
        }
      });
    }

    // OLAP Class 2: Explicit `BEGIN; <heavy HashJoin+Agg>; COMMIT;` where
    // `IN_TXN` statements enter on `L0_TXN_CONTROL` (matching wire
    // `PgConnection`) and must dynamically demote out of `L0`.
    {
      std::shared_ptr<Session> sess = db->CreateSession();
      storm_threads.Emplace([db_ptr = db.get(), sess = std::move(sess),
                             storm_stop, storm_active_workers,
                             olap_iters_in_txn_join, errors]() {
        storm_active_workers->fetch_add(1, std::memory_order_release);
        while (!storm_stop->load(std::memory_order_acquire)) {
          const ScheduledExecResult begin_res = ExecuteScheduled(
              db_ptr->scheduler(), sess, WorkloadTier::L0_OLTP, "BEGIN");
          if (!begin_res.status.ok()) {
            errors->RecordOlap(begin_res.status, "in_txn_join BEGIN");
            return;
          }

          const ScheduledExecResult join_res = ExecuteScheduled(
              db_ptr->scheduler(), sess, WorkloadTier::L0_TXN_CONTROL,
              "SELECT o.grp, COUNT(*), SUM(o.amt + i.qty) "
              "FROM olap_orders o JOIN olap_items i ON o.id = i.order_id "
              "GROUP BY o.grp");
          if (!join_res.status.ok()) {
            (void)ExecuteScheduled(db_ptr->scheduler(), sess,
                                   WorkloadTier::L0_TXN_CONTROL, "ROLLBACK");
            errors->RecordOlap(join_res.status, "in_txn_join SELECT");
            return;
          }

          const ScheduledExecResult commit_res =
              ExecuteScheduled(db_ptr->scheduler(), sess,
                               WorkloadTier::L0_TXN_CONTROL, "COMMIT");
          if (!commit_res.status.ok()) {
            errors->RecordOlap(commit_res.status, "in_txn_join COMMIT");
            return;
          }

          olap_iters_in_txn_join->fetch_add(1, std::memory_order_relaxed);
        }
      });
    }

    // OLAP Class 3: Zero-table `generate_series(1, 120000)` alternating with a
    // 75,000-row `WITH RECURSIVE` fixpoint query. Ensures both query shapes
    // execute at least once even on slower instrumented builds.
    {
      std::shared_ptr<Session> sess = db->CreateSession();
      storm_threads.Emplace([db_ptr = db.get(), sess = std::move(sess),
                             storm_stop, storm_active_workers,
                             olap_iters_zero_table, errors]() {
        storm_active_workers->fetch_add(1, std::memory_order_release);
        uint64_t iter = 0;
        while (!storm_stop->load(std::memory_order_acquire) || iter < 2u) {
          std::string sql =
              ((iter & 1u) == 0u)
                  ? "SELECT COUNT(*), SUM(x) "
                    "FROM generate_series(1, 120000) AS g(x)"
                  : "WITH RECURSIVE r(depth, x) AS ("
                    "  SELECT 1, g FROM generate_series(1, 5000) AS g "
                    "  UNION ALL "
                    "  SELECT depth + 1, x + depth FROM r WHERE depth < 15"
                    ") SELECT COUNT(*), SUM(x) FROM r";

          const ScheduledExecResult res = ExecuteScheduled(
              db_ptr->scheduler(), sess, WorkloadTier::L0_OLTP, std::move(sql));
          if (!res.status.ok()) {
            errors->RecordOlap(res.status, ((iter & 1u) == 0u)
                                               ? "generate_series"
                                               : "recursive_cte");
            return;
          }
          ++iter;
          olap_iters_zero_table->fetch_add(1, std::memory_order_relaxed);
        }
      });
    }

    // OLAP Class 4 (pressure amplifier): Second concurrent unanalyzed
    // `olap_orders` scan + filter + sort saturating `olap_max_cores = 2`.
    {
      std::shared_ptr<Session> sess = db->CreateSession();
      storm_threads.Emplace([db_ptr = db.get(), sess = std::move(sess),
                             storm_stop, storm_active_workers,
                             olap_iters_unanalyzed_sort, errors]() {
        storm_active_workers->fetch_add(1, std::memory_order_release);
        while (!storm_stop->load(std::memory_order_acquire)) {
          const ScheduledExecResult res =
              ExecuteScheduled(db_ptr->scheduler(), sess, WorkloadTier::L0_OLTP,
                               "SELECT grp, COUNT(*), MAX(amt) "
                               "FROM olap_orders WHERE amt > 10 "
                               "GROUP BY grp ORDER BY grp");
          if (!res.status.ok()) {
            errors->RecordOlap(res.status, "unanalyzed_sort");
            return;
          }
          olap_iters_unanalyzed_sort->fetch_add(1, std::memory_order_relaxed);
        }
      });
    }

    // Background Maintenance Driver: Concurrent `AUTO-ANALYZE` (`L2_OLAP`
    // sampling on `olap_analyze_target` + modified `oltp_accounts`, never
    // touching unanalyzed `olap_orders`) and MVCC GC watermark ticks.
    storm_threads.Emplace([db_ptr = db.get(), storm_stop, storm_active_workers,
                           analyze_target_tid, auto_analyze_ticks, gc_ticks]() {
      storm_active_workers->fetch_add(1, std::memory_order_release);
      while (!storm_stop->load(std::memory_order_acquire)) {
        // Keep `olap_analyze_target` eligible for periodic `AUTO-ANALYZE`
        // sampling passes so `L2_OLAP` maintenance runs repeatedly throughout
        // the storm window.
        TableCommitStatsDelta synth_delta;
        synth_delta.total_modifications = 1000u;
        db_ptr->catalog()->RecordCommittedTableMutations(
            {{analyze_target_tid, synth_delta}});
        db_ptr->resource_scheduler()->RunAutoAnalyzeNow();
        auto_analyze_ticks->fetch_add(1, std::memory_order_relaxed);

        db_ptr->resource_scheduler()->RunGcNow();
        gc_ticks->fetch_add(1, std::memory_order_relaxed);

        if (!storm_stop->load(std::memory_order_acquire)) {
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
      }
    });

    // Wait until all 4 OLAP drivers and the maintenance driver have entered
    // active execution AND at least one runtime demotion has occurred so OLTP
    // measurements genuinely overlap active heavy OLAP saturation.
    const auto warmup_deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < warmup_deadline) {
      const bool all_entered =
          storm_active_workers->load(std::memory_order_acquire) >= 5;
      const bool demoted_yet = db->scheduler()->GetStats().demotions_l0_to_l1 >
                               demotions_l1_before_storm;
      if (all_entered && demoted_yet) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    // Execute the exact same OLTP workload (`sync_wal = true`) while the OLAP
    // storm and background maintenance are actively saturating the scheduler.
    mixed = RunOltpWorkloadPhase(db.get(), kOltpOpsPerSession, kHotReadKeys,
                                 errors);

    // Signal clean storm shutdown and wait for every in-flight OLAP query to
    // finish without mid-stream aborts.
    storm_threads.StopAndJoinAll();
  }

  // ---------------------------------------------------------------------------
  // Phase 3: Post-Storm BlockCache Residency, Telemetry, & Gate Assertions
  // ---------------------------------------------------------------------------
  const CacheProbeResult post_storm_cache =
      ProbeHotOltpBlockCache(observer_sess.get(), kHotReadKeys);

  const CooperativeSchedulerStats sched_stats = db->scheduler()->GetStats();

  // Verify `pg_catalog.rocksql_scheduler_stats` SQL view matches live stats.
  auto sql_sched_res = observer_sess->Execute(
      "SELECT compute_cores, olap_max_cores, demotions_l0_to_l1, "
      "       demotions_l1_to_l2, cooperative_yields, rejected_submissions "
      "FROM pg_catalog.rocksql_scheduler_stats");
  ASSERT_TRUE(sql_sched_res.ok()) << sql_sched_res.status().message();
  ASSERT_EQ(sql_sched_res.value()[0].rows.size(), 1u);
  const auto& sql_row = sql_sched_res.value()[0].rows[0];

  const int32_t sql_compute_cores = sql_row[0].GetInt4();
  const int32_t sql_olap_max_cores = sql_row[1].GetInt4();
  const int64_t sql_demotions_l0_to_l1 = sql_row[2].GetInt8();
  const int64_t sql_demotions_l1_to_l2 = sql_row[3].GetInt8();
  const int64_t sql_cooperative_yields = sql_row[4].GetInt8();
  const int64_t sql_rejected_submissions = sql_row[5].GetInt8();

  const uint64_t total_olap_iters =
      olap_iters_unanalyzed_agg->load(std::memory_order_relaxed) +
      olap_iters_in_txn_join->load(std::memory_order_relaxed) +
      olap_iters_zero_table->load(std::memory_order_relaxed) +
      olap_iters_unanalyzed_sort->load(std::memory_order_relaxed);
  const uint64_t idle_query_mem_bytes = db->memory_pool()->QueryCurrentBytes();
  const uint64_t bypass_iters_delta =
      RocksEngineTestAccess::BypassCacheIteratorCalls(db->engine()) -
      bypass_iters_before_storm;

  // Emit structured empirical benchmark report to stdout and GTest properties.
  std::cout << "\n=== HTAP Mixed-Workload OLTP P95/P99 Isolation Report ===\n"
            << "  Config: sync_wal=true worker_threads=" << sql_compute_cores
            << " olap_max_cores=" << sql_olap_max_cores << " block_cache_mb="
            << (cfg.block_cache_bytes / (1024ULL * 1024ULL))
            << " sanitizer=" << (kUnderSanitizer ? "true" : "false") << "\n"
            << "  Baseline OLTP (" << baseline.count << " ops): "
            << "P50=" << FormatDouble(baseline.p50_ms) << "ms "
            << "P95=" << FormatDouble(baseline.p95_ms) << "ms "
            << "P99=" << FormatDouble(baseline.p99_ms) << "ms "
            << "Max=" << FormatDouble(baseline.max_ms) << "ms "
            << "Mean=" << FormatDouble(baseline.mean_ms) << "ms\n"
            << "  Mixed    OLTP (" << mixed.count << " ops): "
            << "P50=" << FormatDouble(mixed.p50_ms) << "ms "
            << "P95=" << FormatDouble(mixed.p95_ms) << "ms "
            << "P99=" << FormatDouble(mixed.p99_ms) << "ms "
            << "Max=" << FormatDouble(mixed.max_ms) << "ms "
            << "Mean=" << FormatDouble(mixed.mean_ms) << "ms\n"
            << "  OLAP Storm Completions: total=" << total_olap_iters
            << " (unanalyzed_agg="
            << olap_iters_unanalyzed_agg->load(std::memory_order_relaxed)
            << ", in_txn_join="
            << olap_iters_in_txn_join->load(std::memory_order_relaxed)
            << ", zero_table="
            << olap_iters_zero_table->load(std::memory_order_relaxed)
            << ", unanalyzed_sort="
            << olap_iters_unanalyzed_sort->load(std::memory_order_relaxed)
            << ", auto_analyze_ticks="
            << auto_analyze_ticks->load(std::memory_order_relaxed)
            << ", gc_ticks=" << gc_ticks->load(std::memory_order_relaxed)
            << ")\n"
            << "  Scheduler Stats: demotions_l0_to_l1="
            << sql_demotions_l0_to_l1
            << " demotions_l1_to_l2=" << sql_demotions_l1_to_l2
            << " cooperative_yields=" << sql_cooperative_yields
            << " rejected_submissions=" << sql_rejected_submissions << "\n"
            << "  BlockCache Hot OLTP Hit Ratio: pre="
            << FormatDouble(pre_storm_cache.hit_ratio * 100.0) << "% ("
            << pre_storm_cache.delta_hits << "/"
            << (pre_storm_cache.delta_hits + pre_storm_cache.delta_misses)
            << ") post=" << FormatDouble(post_storm_cache.hit_ratio * 100.0)
            << "% (" << post_storm_cache.delta_hits << "/"
            << (post_storm_cache.delta_hits + post_storm_cache.delta_misses)
            << ") bypass_cache_iters=" << bypass_iters_delta << "\n"
            << "  Idle QueryMemoryPool Bytes: " << idle_query_mem_bytes << "\n"
            << "=========================================================\n"
            << std::flush;

  RecordProperty("baseline_p50_ms", FormatDouble(baseline.p50_ms));
  RecordProperty("baseline_p95_ms", FormatDouble(baseline.p95_ms));
  RecordProperty("baseline_p99_ms", FormatDouble(baseline.p99_ms));
  RecordProperty("mixed_p50_ms", FormatDouble(mixed.p50_ms));
  RecordProperty("mixed_p95_ms", FormatDouble(mixed.p95_ms));
  RecordProperty("mixed_p99_ms", FormatDouble(mixed.p99_ms));
  RecordProperty("demotions_l0_to_l1", std::to_string(sql_demotions_l0_to_l1));
  RecordProperty("demotions_l1_to_l2", std::to_string(sql_demotions_l1_to_l2));
  RecordProperty("cooperative_yields", std::to_string(sql_cooperative_yields));
  RecordProperty("pre_storm_cache_hit_ratio",
                 FormatDouble(pre_storm_cache.hit_ratio, 4));
  RecordProperty("post_storm_cache_hit_ratio",
                 FormatDouble(post_storm_cache.hit_ratio, 4));

  // 1. Zero OLTP errors and zero OLAP / mid-stream `53300` errors.
  EXPECT_TRUE(errors->oltp_errors.empty())
      << (errors->oltp_errors.empty() ? "" : errors->oltp_errors[0]);
  EXPECT_TRUE(errors->olap_errors.empty())
      << (errors->olap_errors.empty() ? "" : errors->olap_errors[0]);
  EXPECT_EQ(errors->olap_53300_errors.load(std::memory_order_relaxed), 0u);

  // 2. Every OLAP class and maintenance tick executed real work, while
  //    `olap_orders` stayed genuinely unanalyzed throughout the storm.
  EXPECT_EQ(mixed.count, static_cast<size_t>(2 * kOltpOpsPerSession));
  EXPECT_GT(olap_iters_unanalyzed_agg->load(std::memory_order_relaxed), 0u);
  EXPECT_GT(olap_iters_in_txn_join->load(std::memory_order_relaxed), 0u);
  EXPECT_GE(olap_iters_zero_table->load(std::memory_order_relaxed), 2u);
  EXPECT_GT(olap_iters_unanalyzed_sort->load(std::memory_order_relaxed), 0u);
  EXPECT_GT(auto_analyze_ticks->load(std::memory_order_relaxed), 0u);
  EXPECT_GT(gc_ticks->load(std::memory_order_relaxed), 0u);
  EXPECT_EQ(db->catalog()->GetTableStats(olap_orders_tid), nullptr)
      << "olap_orders must remain unanalyzed during the isolation gate";
  EXPECT_NE(db->catalog()->GetTableStats(analyze_target_tid), nullptr)
      << "background AUTO-ANALYZE must have analyzed olap_analyze_target";
  EXPECT_GT(bypass_iters_delta, 0u)
      << "dynamic fill_cache=false bypass must have fired during OLAP scans";

  // 3. Bounded OLTP tail latency: catches starvation / queue-head blocking
  //    without brittle wall-clock assumptions across debug & sanitizer builds.
  const double p99_ceiling_ms = std::max(500.0, baseline.p99_ms * 15.0);
  EXPECT_LT(mixed.p99_ms, p99_ceiling_ms)
      << "OLTP P99 degraded excessively under OLAP storm: mixed_p99_ms="
      << mixed.p99_ms << " baseline_p99_ms=" << baseline.p99_ms
      << " ceiling_ms=" << p99_ceiling_ms;

  // 4. Runtime MLFQ demotion & cooperative yielding telemetry verified via both
  //    C++ scheduler stats and `pg_catalog.rocksql_scheduler_stats`.
  EXPECT_EQ(sql_compute_cores, 4);
  EXPECT_EQ(sql_olap_max_cores, 2);
  EXPECT_GT(sched_stats.demotions_l0_to_l1, 0u);
  EXPECT_GT(sched_stats.demotions_l1_to_l2, 0u);
  EXPECT_GT(sched_stats.cooperative_yields, 0u);
  EXPECT_EQ(sched_stats.rejected_submissions, 0u);
  EXPECT_GE(sql_demotions_l0_to_l1, 1);
  EXPECT_GE(sql_demotions_l1_to_l2, 1);
  EXPECT_GE(sql_cooperative_yields, 1);
  EXPECT_EQ(sql_rejected_submissions, 0);

  // 5. Zero leaked query memory once all sessions return to idle.
  EXPECT_EQ(idle_query_mem_bytes, 0u);

  // 6. High OLTP BlockCache residency preserved across the >4 MiB OLAP storm
  //    via dynamic `fill_cache = false` cache bypass.
  EXPECT_GT(post_storm_cache.delta_hits, 0);
  EXPECT_GE(post_storm_cache.hit_ratio, 0.90)
      << "OLAP storm evicted hot OLTP pages from BlockCache: hits="
      << post_storm_cache.delta_hits
      << " misses=" << post_storm_cache.delta_misses;
}

}  // namespace
}  // namespace rocksql
