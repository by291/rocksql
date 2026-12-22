// =============================================================================
// tests/integration/htap_columnar_benchmark_test.cpp
//   50-Column Wide-Table Mixed HTAP Columnar Benchmark & Isolation Gate
// =============================================================================
//
// Empirical wide-table HTAP benchmark gate validating that RockSQL's native
// PAX columnar replica delivers:
//   1. Selective wide-table AP aggregation (`50 columns`: 4 narrow typed
//      columns + 46 wide `TEXT` payload columns) routing cleanly to
//      `ColumnarScan`, achieving > 5x I/O reduction (`pax_bytes_read` vs
//      RowStore logical bytes read) and multi-fold wall-time speedup over
//      RowStore `SeqScan` (`enable_columnar_scan = off`), with bit-for-bit
//      identical results — both with ZoneMap pruning (`WHERE grp BETWEEN ...`)
//      and on unfiltered full-table narrow projection scans.
//   2. Concurrent OLTP PK point reads & durable `sync_wal = true` updates
//      dispatched through `CooperativeScheduler` alongside repeated wide-table
//      `ColumnarScan` AP aggregations preserving bounded OLTP P99 latency with
//      zero errors.
//   3. Zero resident query-memory or `COLUMNAR_CACHE` leaks
//      (`QueryCurrentBytes() == 0`, `ColumnarCacheBytes() == 0`, and
//      `TotalTrackedBytes() == 0` after table teardown).
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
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
#include "columnar/columnar_manager.hpp"
#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/rocks_engine_test_access.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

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

// Scoped temporary database directory cleaned up automatically on teardown.
class ScopedTempDir {
 public:
  explicit ScopedTempDir(std::string_view prefix) {
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = fs::temp_directory_path() /
            (std::string(prefix) + "_" + std::to_string(stamp));
    std::error_code ec;
    fs::remove_all(path_, ec);
    fs::create_directories(path_, ec);
  }

  ~ScopedTempDir() {
    std::error_code ec;
    fs::remove_all(path_, ec);
  }

  [[nodiscard]] std::string PathString() const { return path_.string(); }

 private:
  fs::path path_;
};

QueryResult MustExec(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n  ["
                        << SqlStateCode(res.status().sql_state()) << "] "
                        << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

std::string ExplainText(Session* sess, std::string_view sql) {
  QueryResult qr = MustExec(sess, sql);
  std::string out;
  for (const auto& row : qr.rows) {
    if (!out.empty()) {
      out.push_back('\n');
    }
    if (!row.empty()) {
      out.append(row[0].ToPgText());
    }
  }
  return out;
}

void ExpectResultsIdentical(const QueryResult& lhs, const QueryResult& rhs,
                            std::string_view label) {
  ASSERT_EQ(lhs.rows.size(), rhs.rows.size()) << label;
  for (size_t r = 0; r < lhs.rows.size(); ++r) {
    ASSERT_EQ(lhs.rows[r].size(), rhs.rows[r].size()) << label << " row=" << r;
    for (size_t c = 0; c < lhs.rows[r].size(); ++c) {
      EXPECT_EQ(lhs.rows[r][c], rhs.rows[r][c])
          << label << " row=" << r << " col=" << c;
    }
  }
}

// Parses `pax_bytes=<uint64>` emitted by `EXPLAIN (ANALYZE, BUFFERS)` on a
// `ColumnarScan` operator line.
uint64_t ParsePaxBytesRead(std::string_view explain) {
  constexpr std::string_view kKey = "pax_bytes=";
  const size_t pos = explain.find(kKey);
  if (pos == std::string_view::npos) {
    return 0;
  }
  size_t cur = pos + kKey.size();
  uint64_t val = 0;
  while (cur < explain.size() && explain[cur] >= '0' && explain[cur] <= '9') {
    val = val * 10u + static_cast<uint64_t>(explain[cur] - '0');
    ++cur;
  }
  return val;
}

// Parses `(storage: ... read=<value><unit>)` formatted by
// `FormatTelemetryBytes` (`GB`, `MB`, `kB`, or `B`) into raw bytes.
uint64_t ParseStorageBytesRead(std::string_view explain) {
  const size_t stg_pos = explain.find("(storage:");
  if (stg_pos == std::string_view::npos) {
    return 0;
  }
  constexpr std::string_view kKey = "read=";
  const size_t pos = explain.find(kKey, stg_pos);
  if (pos == std::string_view::npos) {
    return 0;
  }
  const size_t num_start = pos + kKey.size();
  size_t cur = num_start;
  while (
      cur < explain.size() &&
      ((explain[cur] >= '0' && explain[cur] <= '9') || explain[cur] == '.')) {
    ++cur;
  }
  if (cur == num_start) {
    return 0;
  }

  const double num = std::strtod(
      std::string(explain.substr(num_start, cur - num_start)).c_str(), nullptr);
  const std::string_view tail = explain.substr(cur);
  double mult = 1.0;
  if (tail.starts_with("GB")) {
    mult = 1024.0 * 1024.0 * 1024.0;
  } else if (tail.starts_with("MB")) {
    mult = 1024.0 * 1024.0;
  } else if (tail.starts_with("kB")) {
    mult = 1024.0;
  }
  return static_cast<uint64_t>(std::llround(num * mult));
}

struct LatencySummary {
  size_t count = 0;
  double mean_ms = 0.0;
  double p50_ms = 0.0;
  double p95_ms = 0.0;
  double p99_ms = 0.0;
  double max_ms = 0.0;
};

LatencySummary ComputeLatencySummary(std::vector<int64_t> samples_us) {
  LatencySummary out;
  if (samples_us.empty()) {
    return out;
  }
  std::sort(samples_us.begin(), samples_us.end());
  const size_t n = samples_us.size();
  out.count = n;

  auto pct = [&](double q) -> double {
    const size_t rank = static_cast<size_t>(std::ceil(q * n));
    const size_t idx = (rank == 0) ? 0u : std::min(n - 1u, rank - 1u);
    return static_cast<double>(samples_us[idx]) / 1000.0;
  };

  const double sum = std::accumulate(samples_us.begin(), samples_us.end(), 0.0);
  out.mean_ms = (sum / static_cast<double>(n)) / 1000.0;
  out.p50_ms = pct(0.50);
  out.p95_ms = pct(0.95);
  out.p99_ms = pct(0.99);
  out.max_ms = static_cast<double>(samples_us.back()) / 1000.0;
  return out;
}

// Measures median wall-clock duration in milliseconds over `runs` executions
// after 1 warmup run.
double MeasureMedianQueryMs(Session* sess, std::string_view sql, int runs,
                            QueryResult* last_result) {
  (void)MustExec(sess, sql);  // Warmup (plan + cache steady state).

  std::vector<double> durations_ms;
  durations_ms.reserve(static_cast<size_t>(runs));
  for (int i = 0; i < runs; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    QueryResult qr = MustExec(sess, sql);
    const auto t1 = std::chrono::steady_clock::now();
    durations_ms.push_back(
        std::chrono::duration<double, std::milli>(t1 - t0).count());
    if (last_result != nullptr && i + 1 == runs) {
      *last_result = std::move(qr);
    }
  }

  std::sort(durations_ms.begin(), durations_ms.end());
  return durations_ms[durations_ms.size() / 2];
}

// Heap-owned completion state for `CooperativeScheduler::TrySubmit(...)`.
struct ScheduledCompletion {
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  Status status = Status::Ok();
  size_t rows = 0;
};

struct ScheduledOutcome {
  Status status = Status::Ok();
  int64_t elapsed_us = 0;
  size_t rows = 0;
};

ScheduledOutcome ExecuteScheduled(CooperativeScheduler* scheduler,
                                  const std::shared_ptr<Session>& sess,
                                  WorkloadTier tier, std::string sql) {
  auto state = std::make_shared<ScheduledCompletion>();
  const auto t0 = std::chrono::steady_clock::now();

  const auto sub =
      scheduler->TrySubmit(tier, [sess, sql = std::move(sql), state]() {
        auto res = sess->Execute(sql);
        Status st = res.ok() ? Status::Ok() : res.status();
        const size_t nrows = (res.ok() && !res.value().empty())
                                 ? res.value().back().rows.size()
                                 : 0u;
        {
          std::lock_guard<std::mutex> lk(state->mu);
          state->status = std::move(st);
          state->rows = nrows;
          state->done = true;
        }
        state->cv.notify_one();
      });

  if (sub != CooperativeScheduler::SubmitStatus::ACCEPTED) {
    const auto t1 = std::chrono::steady_clock::now();
    return ScheduledOutcome{
        .status = Status::Error(SqlState::TOO_MANY_CONNECTIONS,
                                "scheduler rejected task"),
        .elapsed_us =
            std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0)
                .count(),
        .rows = 0,
    };
  }

  {
    std::unique_lock<std::mutex> lk(state->mu);
    state->cv.wait(lk, [&]() { return state->done; });
  }

  const auto t1 = std::chrono::steady_clock::now();
  return ScheduledOutcome{
      .status = std::move(state->status),
      .elapsed_us =
          std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0)
              .count(),
      .rows = state->rows,
  };
}

// Builds `CREATE TABLE wide_htap (...)` with exactly 50 columns:
// 4 narrow typed columns (`id`, `grp`, `val`, `dt`) + 46 wide `TEXT` payload
// columns (`p01`..`p46`) and an active ZSTD PAX columnar replica.
std::string BuildCreateWideTableSql() {
  std::ostringstream oss;
  oss << "CREATE TABLE wide_htap ("
      << "id INT PRIMARY KEY, "
      << "grp INT NOT NULL, "
      << "val BIGINT NOT NULL, "
      << "dt DATE NOT NULL";
  for (int c = 1; c <= 46; ++c) {
    oss << ", p" << (c < 10 ? "0" : "") << c << " TEXT NOT NULL";
  }
  oss << ") WITH (columnar_mode = 'replica', columnar_compression = 'zstd', "
      << "columnar_row_group_rows = 4096)";
  return oss.str();
}

// Builds `INSERT INTO wide_htap SELECT ... FROM generate_series(start_id, end_id)`
// populating 46 wide `TEXT` columns (~48 B each, ~2.4 KiB/row in RowStore).
std::string BuildPopulateWideTableSql(int start_id, int end_id) {
  std::ostringstream oss;
  oss << "INSERT INTO wide_htap "
      << "SELECT g, (g - 1) / 512, CAST((g * 37) % 1000 + 1 AS BIGINT), "
      << "DATE '2025-01-01' + (g % 365)";
  for (int c = 1; c <= 46; ++c) {
    const char ch = static_cast<char>('a' + ((c - 1) % 26));
    oss << ", 'c" << c << "_' || CAST(g AS TEXT) || '_' || repeat('" << ch
        << "', 40)";
  }
  oss << " FROM generate_series(" << start_id << ", " << end_id << ") AS g";
  return oss.str();
}

}  // namespace

TEST(HtapColumnarBenchmarkTest,
     WideTableSelectiveAggregationSpeedupIoReductionAndOltpP99Isolation) {
  ScopedTempDir tmp("rocksql_htap_columnar_bench");

  DbConfig cfg;
  cfg.data_dir = tmp.PathString();
  cfg.sync_wal = true;
  cfg.worker_threads = 4;
  cfg.olap_max_cores = 2;
  cfg.max_parallel_workers_per_gather = 4;
  cfg.block_cache_bytes = 8ULL * 1024ULL * 1024ULL;
  cfg.rocksdb_write_buffer_bytes = 16ULL * 1024ULL * 1024ULL;
  cfg.max_query_memory_bytes = 128ULL * 1024ULL * 1024ULL;
  cfg.work_mem_bytes = 8ULL * 1024ULL * 1024ULL;
  cfg.rocksdb_max_background_jobs = 2;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  // 20,480 rows = 5 full 4,096-row PAX RowGroups across 50 columns (~50 MiB
  // RowStore footprint), staying crisp even under ASan/TSan instrumentation.
  constexpr int kWideRows = 20480;
  constexpr int kOltpRows = 2000;
  constexpr int kOltpOpsPerSession = kUnderSanitizer ? 60 : 120;

  // ---------------------------------------------------------------------------
  // Phase 0: Populate 50-Column Wide Table & OLTP Table, Flush PAX + SSTs
  // ---------------------------------------------------------------------------
  {
    auto setup = db->CreateSession();
    MustExec(setup.get(), BuildCreateWideTableSql());

    // Populate in 4 batches of 5,120 rows so per-statement write buffers stay
    // compact and fast.
    constexpr int kBatchSize = 5120;
    for (int start = 1; start <= kWideRows; start += kBatchSize) {
      const int end = std::min(kWideRows, start + kBatchSize - 1);
      MustExec(setup.get(), BuildPopulateWideTableSql(start, end));
    }

    MustExec(setup.get(),
             "CREATE TABLE oltp_accounts ("
             "  id INT PRIMARY KEY, bal INT NOT NULL, tag TEXT NOT NULL)");
    MustExec(setup.get(),
             "INSERT INTO oltp_accounts "
             "SELECT g, 1000, 'acct_' || CAST(g AS TEXT) || '_' || "
             "       repeat('x', 48) "
             "FROM generate_series(1, " +
                 std::to_string(kOltpRows) + ") AS g");

    MustExec(setup.get(), "ANALYZE wide_htap");
    MustExec(setup.get(), "ANALYZE oltp_accounts");

    // Flush `wide_htap` columnar replica to immutable `.pax` RowGroups and
    // flush RocksDB `cf_data` to SSTs so both engines read persistent blocks.
    ASSERT_TRUE(db->RunVacuum().ok());
    rocksdb::FlushOptions flush_opts;
    flush_opts.wait = true;
    auto* raw_db = RocksEngineTestAccess::Db(db->engine());
    ASSERT_TRUE(
        raw_db->Flush(flush_opts, RocksEngineTestAccess::CfData(db->engine()))
            .ok());
  }

  // Confirm 50 columns and READY columnar replica telemetry (`lag_ts == 0`).
  {
    auto tbl_res = db->catalog()->GetTable("public", "wide_htap");
    ASSERT_TRUE(tbl_res.ok());
    ASSERT_EQ(tbl_res.value()->columns.size(), 50u);
    ASSERT_TRUE(tbl_res.value()->HasReadyColumnarReplica());
  }

  // ---------------------------------------------------------------------------
  // Phase 1: Wide-Table AP I/O Reduction & Wall-Time Speedup Gate
  // ---------------------------------------------------------------------------
  auto ap_sess = db->CreateSession();

  // Query A: Selective wide-table aggregation (`grp BETWEEN 8 AND 15` matches
  // RowGroup 1 / 5 -> exercises both ZoneMap pruning AND 46-column skipping!).
  const std::string kSelectiveApSql =
      "SELECT grp, COUNT(*), SUM(val) FROM wide_htap "
      "WHERE grp BETWEEN 8 AND 15 GROUP BY grp ORDER BY grp";

  // Query B: Full-table narrow projection aggregation (0 RowGroups pruned ->
  // isolates pure PAX columnar projection pushdown across all 20,480 rows!).
  const std::string kFullApSql =
      "SELECT grp, COUNT(*), SUM(val) FROM wide_htap GROUP BY grp ORDER BY grp";

  auto run_ap_comparison = [&](std::string_view label, const std::string& sql) {
    MustExec(ap_sess.get(), "SET enable_columnar_scan = on");
    const std::string ex_col =
        ExplainText(ap_sess.get(), "EXPLAIN (ANALYZE, BUFFERS) " + sql);
    EXPECT_NE(ex_col.find("ColumnarScan on wide_htap [columnar_replica]"),
              std::string::npos)
        << label << ":\n"
        << ex_col;
    EXPECT_EQ(ex_col.find("fallback=row_store"), std::string::npos)
        << label << ":\n"
        << ex_col;
    const uint64_t pax_bytes = ParsePaxBytesRead(ex_col);
    EXPECT_GT(pax_bytes, 0u) << label << ":\n" << ex_col;

    QueryResult col_qr;
    const double col_ms = MeasureMedianQueryMs(
        ap_sess.get(), sql, kUnderSanitizer ? 3 : 5, &col_qr);

    MustExec(ap_sess.get(), "SET enable_columnar_scan = off");
    const std::string ex_row =
        ExplainText(ap_sess.get(), "EXPLAIN (ANALYZE, BUFFERS) " + sql);
    EXPECT_EQ(ex_row.find("ColumnarScan"), std::string::npos) << label << ":\n"
                                                              << ex_row;
    EXPECT_NE(ex_row.find("SeqScan on wide_htap"), std::string::npos)
        << label << ":\n"
        << ex_row;
    const uint64_t row_bytes = ParseStorageBytesRead(ex_row);
    EXPECT_GT(row_bytes, 0u) << label << ":\n" << ex_row;

    QueryResult row_qr;
    const double row_ms = MeasureMedianQueryMs(
        ap_sess.get(), sql, kUnderSanitizer ? 2 : 3, &row_qr);

    MustExec(ap_sess.get(), "SET enable_columnar_scan = on");

    // Bit-for-bit identical analytical results!
    ExpectResultsIdentical(col_qr, row_qr, label);

    const double io_reduction =
        (pax_bytes > 0)
            ? static_cast<double>(row_bytes) / static_cast<double>(pax_bytes)
            : 0.0;
    const double speedup = (col_ms > 0.0) ? (row_ms / col_ms) : 0.0;
    return std::tuple<uint64_t, uint64_t, double, double, double, double>{
        pax_bytes, row_bytes, io_reduction, col_ms, row_ms, speedup};
  };

  const auto [sel_pax_bytes, sel_row_bytes, sel_io_ratio, sel_col_ms,
              sel_row_ms, sel_speedup] =
      run_ap_comparison("selective_wide_ap", kSelectiveApSql);

  const auto [full_pax_bytes, full_row_bytes, full_io_ratio, full_col_ms,
              full_row_ms, full_speedup] =
      run_ap_comparison("full_wide_ap", kFullApSql);

  // Empirical I/O reduction & speedup gates (resilient under `-j2` / sanitizers).
  EXPECT_GT(sel_io_ratio, 5.0)
      << "Selective wide-table AP must achieve > 5x I/O reduction: "
      << "row_bytes=" << sel_row_bytes << " pax_bytes=" << sel_pax_bytes;
  EXPECT_GT(full_io_ratio, 5.0)
      << "Full wide-table AP must achieve > 5x I/O reduction: "
      << "row_bytes=" << full_row_bytes << " pax_bytes=" << full_pax_bytes;
  EXPECT_GT(sel_speedup, kUnderSanitizer ? 1.5 : 2.0)
      << "Selective wide-table AP speedup too low: col_ms=" << sel_col_ms
      << " row_ms=" << sel_row_ms;
  EXPECT_GT(full_speedup, kUnderSanitizer ? 1.2 : 1.5)
      << "Full wide-table AP speedup too low: col_ms=" << full_col_ms
      << " row_ms=" << full_row_ms;

  // ---------------------------------------------------------------------------
  // Phase 2: Concurrent Mixed HTAP (`sync_wal = true` OLTP + Repeated Columnar
  //          AP Aggregations on `wide_htap`)
  // ---------------------------------------------------------------------------
  db->scheduler()->EnsureStarted();

  std::atomic<bool> stop_ap{false};
  std::atomic<uint64_t> ap_completed{0};
  std::mutex err_mu;
  std::vector<std::string> errors;

  auto record_error = [&](std::string msg) {
    std::lock_guard<std::mutex> lk(err_mu);
    errors.push_back(std::move(msg));
  };

  // Start 2 concurrent AP driver threads repeatedly running selective & full
  // wide-table `ColumnarScan` aggregations through `CooperativeScheduler`.
  std::vector<std::thread> ap_threads;
  ap_threads.reserve(2);
  for (int w = 0; w < 2; ++w) {
    std::shared_ptr<Session> sess = db->CreateSession();
    ap_threads.emplace_back([&, w, sess = std::move(sess)]() {
      uint64_t iter = 0;
      while (!stop_ap.load(std::memory_order_acquire) || iter < 2u) {
        const std::string& sql = ((iter + static_cast<uint64_t>(w)) % 2 == 0)
                                     ? kSelectiveApSql
                                     : kFullApSql;
        const ScheduledOutcome res =
            ExecuteScheduled(db->scheduler(), sess, WorkloadTier::L2_OLAP, sql);
        if (!res.status.ok()) {
          record_error("AP worker " + std::to_string(w) + ": " +
                       res.status.message());
          return;
        }
        ++iter;
        ap_completed.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }

  // Concurrently run 2 OLTP sessions executing hot PK point reads & durable
  // `sync_wal = true` point updates on disjoint PK stripes!
  std::vector<std::vector<int64_t>> oltp_samples(2);
  std::vector<std::thread> oltp_threads;
  oltp_threads.reserve(2);
  for (int s_idx = 0; s_idx < 2; ++s_idx) {
    oltp_samples[s_idx].reserve(static_cast<size_t>(kOltpOpsPerSession));
    std::shared_ptr<Session> sess = db->CreateSession();
    oltp_threads.emplace_back([&, s_idx, sess = std::move(sess)]() {
      for (int op = 0; op < kOltpOpsPerSession; ++op) {
        std::string sql;
        if ((op & 1) == 0) {
          const int read_id = 1 + ((s_idx * 71 + op * 17) % 500);
          sql = "SELECT bal, tag FROM oltp_accounts WHERE id = " +
                std::to_string(read_id);
        } else {
          const int upd_id = 1001 + s_idx * 500 + ((op / 2) % 450);
          sql = "UPDATE oltp_accounts SET bal = bal + 1 WHERE id = " +
                std::to_string(upd_id);
        }

        const ScheduledOutcome res = ExecuteScheduled(
            db->scheduler(), sess, WorkloadTier::L0_OLTP, std::move(sql));
        if (!res.status.ok()) {
          record_error("OLTP session " + std::to_string(s_idx) + ": " +
                       res.status.message());
          return;
        }
        oltp_samples[s_idx].push_back(res.elapsed_us);
      }
    });
  }

  for (auto& t : oltp_threads) {
    t.join();
  }
  stop_ap.store(true, std::memory_order_release);
  for (auto& t : ap_threads) {
    t.join();
  }

  ASSERT_TRUE(errors.empty()) << errors[0];
  EXPECT_GE(ap_completed.load(std::memory_order_acquire), 4u);

  std::vector<int64_t> all_oltp_us;
  all_oltp_us.reserve(static_cast<size_t>(2 * kOltpOpsPerSession));
  for (const auto& v : oltp_samples) {
    all_oltp_us.insert(all_oltp_us.end(), v.begin(), v.end());
  }
  const LatencySummary oltp_lat = ComputeLatencySummary(std::move(all_oltp_us));

  // Bounded OLTP P99 latency gate (no multi-second stalls even under heavy
  // concurrent wide-table AP queries and `sync_wal = true`).
  const double max_p99_ms = kUnderSanitizer ? 2000.0 : 500.0;
  EXPECT_LT(oltp_lat.p99_ms, max_p99_ms)
      << "OLTP P99 latency exceeded bound: p99=" << oltp_lat.p99_ms
      << "ms max=" << oltp_lat.max_ms << "ms";

  // Print clean empirical benchmark summary for test reports.
  std::cout << std::fixed << std::setprecision(2)
            << "\n=== Wide-Table Mixed HTAP Columnar Benchmark Summary ===\n"
            << "  Table: 50 cols (4 narrow + 46 wide TEXT), " << kWideRows
            << " rows, row_group_rows=4096, zstd\n"
            << "  Selective AP (WHERE grp BETWEEN 8 AND 15):\n"
            << "    RowStore bytes=" << sel_row_bytes
            << " | PAX bytes=" << sel_pax_bytes
            << " | I/O reduction=" << sel_io_ratio << "x\n"
            << "    RowStore median=" << sel_row_ms
            << " ms | ColumnarScan median=" << sel_col_ms
            << " ms | Speedup=" << sel_speedup << "x\n"
            << "  Full-Table Narrow Projection AP:\n"
            << "    RowStore bytes=" << full_row_bytes
            << " | PAX bytes=" << full_pax_bytes
            << " | I/O reduction=" << full_io_ratio << "x\n"
            << "    RowStore median=" << full_row_ms
            << " ms | ColumnarScan median=" << full_col_ms
            << " ms | Speedup=" << full_speedup << "x\n"
            << "  Concurrent Mixed HTAP (sync_wal=true OLTP + "
            << ap_completed.load() << " AP queries):\n"
            << "    OLTP ops=" << oltp_lat.count << " | P50=" << oltp_lat.p50_ms
            << " ms | P95=" << oltp_lat.p95_ms
            << " ms | P99=" << oltp_lat.p99_ms
            << " ms | Max=" << oltp_lat.max_ms << " ms\n"
            << "=========================================================\n";

  // ---------------------------------------------------------------------------
  // Phase 3: Zero Memory / `COLUMNAR_CACHE` Leak Verification on Teardown
  // ---------------------------------------------------------------------------
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

  MustExec(ap_sess.get(), "DROP TABLE wide_htap");
  MustExec(ap_sess.get(), "DROP TABLE oltp_accounts");
  ap_sess.reset();
  ASSERT_TRUE(db->RunVacuum().ok());

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_EQ(db->memory_pool()->ColumnarCacheBytes(), 0u);
  EXPECT_EQ(db->memory_pool()->TotalTrackedBytes(), 0u);
}

}  // namespace rocksql
