// =============================================================================
// benchmarks/macro/workload_htap.cpp — Embedded Layer 2 HTAP Isolation Suite
// =============================================================================
//
// Measures end-to-end mixed-workload HTAP isolation through `CooperativeScheduler`:
//   - `htap_accounts` (50K / 200K / 500K rows): durable `sync_wal = true`
//     `L0_OLTP` PK lookups and disjoint-stripe updates across 4 OLTP drivers.
//   - `htap_wide` (50-column ZSTD PAX columnar replica, flushed & analyzed):
//     continuous `ColumnarScan` analytical aggregations on `L2_OLAP`.
//   - `htap_unanalyzed` (> 65,536 rows, intentionally unanalyzed with cleared
//     pending mutation counters): continuous unanalyzed RowStore aggregations
//     on `L2_OLAP`.
//
// Phase 1 records isolated OLTP baseline P99 latency (`htap/oltp_baseline_p99_ms`).
// Phase 2 runs the same OLTP workload concurrently with 2 continuous `L2_OLAP`
// analytical drivers and reports:
//   - `htap/oltp_under_load_p99_ms` (lower is better; `p50_ms`/`p95_ms`/`max_ms`)
//   - `htap/oltp_p99_overhead_ratio` (`under_load_p99 / max(0.01, baseline_p99)`)
//   - `htap/oltp_under_load_ops_per_sec` (higher is better)
//   - `htap/olap_qpm` (analytical queries per minute, higher is better)
//
// Verifies `error_count == 0` and `db->memory_pool()->QueryCurrentBytes() == 0`
// after storm teardown.
// =============================================================================

#include "macro_harness.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/obs/engine_telemetry.hpp"
#include "common/types/value.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view kHtapSchemaVersion = "htap_schema_v1";

struct HtapScaleSpec {
  uint64_t account_rows = 0;
  uint64_t wide_rows = 0;
  uint64_t unanalyzed_rows = 0;
  double phase_duration_sec = 0.0;
};

HtapScaleSpec GetHtapScaleSpec(BenchScale scale) noexcept {
  switch (scale) {
    case BenchScale::QUICK:
      return HtapScaleSpec{
          .account_rows = 50'000,
          .wide_rows = 20'480,
          .unanalyzed_rows = 70'000,
          .phase_duration_sec = 3.0,
      };
    case BenchScale::STANDARD:
      return HtapScaleSpec{
          .account_rows = 200'000,
          .wide_rows = 65'536,
          .unanalyzed_rows = 150'000,
          .phase_duration_sec = 10.0,
      };
    case BenchScale::LARGE:
      return HtapScaleSpec{
          .account_rows = 500'000,
          .wide_rows = 262'144,
          .unanalyzed_rows = 300'000,
          .phase_duration_sec = 30.0,
      };
  }
  return GetHtapScaleSpec(BenchScale::STANDARD);
}

// Reusable per-driver-thread completion state for `CooperativeScheduler::TrySubmit`.
struct ScheduledTaskSlot {
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  Status status = Status::Ok();
};

Status ExecuteOnScheduler(CooperativeScheduler* scheduler, WorkloadTier tier,
                          const std::shared_ptr<ScheduledTaskSlot>& slot,
                          const std::function<Status()>& fn, uint64_t fair_key,
                          bool* out_stopped) {
  *out_stopped = false;
  {
    std::lock_guard<std::mutex> lk(slot->mu);
    slot->done = false;
    slot->status = Status::Ok();
  }

  const auto sub = scheduler->TrySubmit(
      tier,
      [slot, &fn]() {
        Status st = fn();
        {
          std::lock_guard<std::mutex> lk(slot->mu);
          slot->status = std::move(st);
          slot->done = true;
        }
        slot->cv.notify_one();
      },
      fair_key);

  if (sub != CooperativeScheduler::SubmitStatus::ACCEPTED) {
    if (sub == CooperativeScheduler::SubmitStatus::STOPPING ||
        IsStopRequested()) {
      *out_stopped = true;
      return Status::Ok();
    }
    return Status::Error(SqlState::TOO_MANY_CONNECTIONS,
                         "CooperativeScheduler queue full during HTAP suite");
  }

  std::unique_lock<std::mutex> lk(slot->mu);
  slot->cv.wait(lk, [&]() { return slot->done; });
  return std::move(slot->status);
}

void ExecSqlOrThrow(Session* sess, std::string_view sql,
                    std::string_view context) {
  auto res = sess->Execute(sql);
  if (!res.ok()) {
    throw std::runtime_error(
        std::string(context) + ": [" +
        std::string(SqlStateCode(res.status().sql_state())) + "] " +
        std::string(res.status().message()));
  }
}

std::string BuildCreateHtapWideSql() {
  std::ostringstream oss;
  oss << "CREATE TABLE htap_wide ("
      << "id BIGINT PRIMARY KEY, "
      << "grp INT NOT NULL, "
      << "amount BIGINT NOT NULL, "
      << "tag INT NOT NULL";
  for (int c = 1; c <= 46; ++c) {
    oss << ", pad" << (c < 10 ? "0" : "") << c << " TEXT NOT NULL";
  }
  oss << ") WITH (columnar_mode = 'replica', columnar_compression = 'zstd', "
      << "columnar_row_group_rows = 4096)";
  return oss.str();
}

std::string BuildInsertHtapWideBatchSql(uint64_t start_id, uint64_t end_id) {
  std::ostringstream oss;
  oss << "INSERT INTO htap_wide "
      << "SELECT CAST(g AS BIGINT), "
      << "       CAST((g - 1) / 512 AS INT), "
      << "       CAST(((g * 37) % 10000) + 1 AS BIGINT), "
      << "       CAST((g * 13) % 100 AS INT)";
  for (int c = 1; c <= 46; ++c) {
    const char ch = static_cast<char>('a' + ((c - 1) % 26));
    oss << ", 'hw" << c << "_' || CAST(g AS TEXT) || '_' || repeat('" << ch
        << "', 40)";
  }
  oss << " FROM generate_series(CAST(" << start_id << " AS BIGINT), CAST("
      << end_id << " AS BIGINT)) AS g";
  return oss.str();
}

std::string ComputeHtapFingerprint(BenchScale scale,
                                   const HtapScaleSpec& spec) {
  std::ostringstream fp;
  fp << kHtapSchemaVersion << ":scale=" << BenchScaleName(scale)
     << ":accounts=" << spec.account_rows << ":wide=" << spec.wide_rows
     << ":unanalyzed=" << spec.unanalyzed_rows;
  return fp.str();
}

void PopulateHtapDataset(Database* db, const HtapScaleSpec& spec) {
  auto sess = db->CreateSession();

  ExecSqlOrThrow(sess.get(),
                 "CREATE TABLE htap_accounts ("
                 "  id       BIGINT PRIMARY KEY,"
                 "  group_id INT NOT NULL,"
                 "  balance  BIGINT NOT NULL,"
                 "  payload  TEXT NOT NULL"
                 ")",
                 "HTAP CREATE TABLE htap_accounts");

  constexpr uint64_t kAcctBatch = 25'000;
  for (uint64_t start = 1; start <= spec.account_rows; start += kAcctBatch) {
    if (IsStopRequested()) {
      return;
    }
    const uint64_t end =
        std::min<uint64_t>(spec.account_rows, start + kAcctBatch - 1u);
    const std::string sql =
        "INSERT INTO htap_accounts "
        "SELECT CAST(g AS BIGINT), "
        "       CAST((g - 1) % 1000 AS INT), "
        "       CAST(10000 AS BIGINT), "
        "       'htap_acct_' || CAST(g AS TEXT) || '_' || repeat('x', 48) "
        "FROM generate_series(CAST(" +
        std::to_string(start) + " AS BIGINT), CAST(" + std::to_string(end) +
        " AS BIGINT)) AS g";
    ExecSqlOrThrow(sess.get(), sql, "HTAP INSERT htap_accounts");
  }

  ExecSqlOrThrow(sess.get(), BuildCreateHtapWideSql(),
                 "HTAP CREATE TABLE htap_wide");
  constexpr uint64_t kWideBatch = 4'096;
  for (uint64_t start = 1; start <= spec.wide_rows; start += kWideBatch) {
    if (IsStopRequested()) {
      return;
    }
    const uint64_t end =
        std::min<uint64_t>(spec.wide_rows, start + kWideBatch - 1u);
    ExecSqlOrThrow(sess.get(), BuildInsertHtapWideBatchSql(start, end),
                   "HTAP INSERT htap_wide");
  }

  ExecSqlOrThrow(sess.get(),
                 "CREATE TABLE htap_unanalyzed ("
                 "  id      INT PRIMARY KEY,"
                 "  grp     INT NOT NULL,"
                 "  amt     INT NOT NULL,"
                 "  payload TEXT NOT NULL"
                 ")",
                 "HTAP CREATE TABLE htap_unanalyzed");

  for (uint64_t start = 1; start <= spec.unanalyzed_rows; start += kAcctBatch) {
    if (IsStopRequested()) {
      return;
    }
    const uint64_t end =
        std::min<uint64_t>(spec.unanalyzed_rows, start + kAcctBatch - 1u);
    const std::string sql =
        "INSERT INTO htap_unanalyzed "
        "SELECT CAST(g AS INT), "
        "       CAST(g % 32 AS INT), "
        "       CAST((g % 199) + 1 AS INT), "
        "       CAST((g * 7919) % 999983 AS TEXT) || '_' || "
        "         repeat('u', 40) "
        "FROM generate_series(CAST(" +
        std::to_string(start) + " AS BIGINT), CAST(" + std::to_string(end) +
        " AS BIGINT)) AS g";
    ExecSqlOrThrow(sess.get(), sql, "HTAP INSERT htap_unanalyzed");
  }

  if (IsStopRequested()) {
    return;
  }

  if (Status st = db->FlushSidecar(SidecarKind::COLUMNAR_REPLICA); !st.ok()) {
    throw std::runtime_error("HTAP FlushSidecar(COLUMNAR_REPLICA) failed: " +
                             std::string(st.message()));
  }
  if (auto vac = db->RunVacuum(); !vac.ok()) {
    throw std::runtime_error("HTAP RunVacuum failed: " +
                             std::string(vac.status().message()));
  }

  ExecSqlOrThrow(sess.get(), "ANALYZE htap_accounts",
                 "HTAP ANALYZE htap_accounts");
  ExecSqlOrThrow(sess.get(), "ANALYZE htap_wide", "HTAP ANALYZE htap_wide");

  // Keep `htap_unanalyzed` genuinely unanalyzed (with zero pending mutation
  // records) to exercise runtime L1->L2 demotion under concurrent OLAP.
  auto unanalyzed_tbl = db->catalog()->GetTable("public", "htap_unanalyzed");
  if (unanalyzed_tbl.ok()) {
    db->catalog()->EraseTableMutations(unanalyzed_tbl.value()->table_id);
  }
}

struct alignas(64) HtapOltpWorkerStats {
  std::atomic<uint64_t> measured_ops{0};
  std::atomic<uint64_t> errors{0};
  std::vector<std::vector<int64_t>> epoch_latencies_us;
};

struct LatencyPercentiles {
  double p50_ms = 0.0;
  double p95_ms = 0.0;
  double p99_ms = 0.0;
  double max_ms = 0.0;
};

LatencyPercentiles ComputePercentiles(std::vector<int64_t> samples_us) {
  LatencyPercentiles out;
  if (samples_us.empty()) {
    return out;
  }
  std::sort(samples_us.begin(), samples_us.end());
  const size_t n = samples_us.size();
  auto pct = [&](double q) -> double {
    const size_t rank =
        static_cast<size_t>(std::ceil(q * static_cast<double>(n)));
    const size_t idx = (rank == 0u) ? 0u : std::min(n - 1u, rank - 1u);
    return static_cast<double>(samples_us[idx]) / 1000.0;
  };
  out.p50_ms = pct(0.50);
  out.p95_ms = pct(0.95);
  out.p99_ms = pct(0.99);
  out.max_ms = static_cast<double>(samples_us.back()) / 1000.0;
  return out;
}

struct WarmupBarrier {
  std::mutex mu;
  std::condition_variable cv;
  uint32_t arrived = 0;
  bool released = false;
};

struct OltpPhaseOutput {
  LatencyPercentiles overall_lat;
  std::vector<double> epoch_p99_ms;
  std::vector<double> epoch_ops_per_sec;
  std::vector<double> epoch_olap_qpm;
  uint64_t total_oltp_ops = 0;
  uint64_t total_oltp_errors = 0;
  uint64_t total_olap_queries = 0;
  uint64_t total_olap_errors = 0;
  double block_cache_hit_ratio = 0.0;
  double total_measure_sec = 0.0;
};

uint32_t ResolveOltpThreads(const MacroOptions& opts) noexcept {
  uint32_t t = (opts.threads > 0u) ? opts.threads : 4u;
  const uint32_t cap = EffectiveMaxCores(opts);
  if (cap > 0u) {
    t = std::min(t, cap);
  }
  return std::max<uint32_t>(1u, t);
}

uint32_t ResolveOlapThreads(const MacroOptions& opts) noexcept {
  uint32_t t = 2u;
  const uint32_t cap = EffectiveMaxCores(opts);
  if (cap > 0u) {
    t = std::min(t, cap);
  }
  return std::max<uint32_t>(1u, t);
}

OltpPhaseOutput RunHtapPhase(Database* db, const MacroOptions& opts,
                             const HtapScaleSpec& spec, bool with_olap_storm) {
  const uint32_t oltp_threads = ResolveOltpThreads(opts);
  const uint32_t olap_threads = with_olap_storm ? ResolveOlapThreads(opts) : 0u;
  const int num_epochs = EffectiveRuns(opts);
  const double total_duration_sec = (opts.steady_seconds > 0.0)
                                        ? opts.steady_seconds
                                        : spec.phase_duration_sec;

  const uint64_t stride = std::max<uint64_t>(
      1u, spec.account_rows / static_cast<uint64_t>(oltp_threads));

  std::vector<std::shared_ptr<Session>> oltp_sessions;
  oltp_sessions.reserve(oltp_threads);
  for (uint32_t tid = 0; tid < oltp_threads; ++tid) {
    std::shared_ptr<Session> sess = db->CreateSession();
    if (Status st = sess->Parse(
            "htap_sel",
            "SELECT balance, payload FROM htap_accounts WHERE id = $1", {});
        !st.ok()) {
      throw std::runtime_error("HTAP Prepare SELECT failed: " +
                               std::string(st.message()));
    }
    if (Status st = sess->Parse(
            "htap_upd",
            "UPDATE htap_accounts SET balance = balance + $1 WHERE id = $2",
            {});
        !st.ok()) {
      throw std::runtime_error("HTAP Prepare UPDATE failed: " +
                               std::string(st.message()));
    }
    oltp_sessions.push_back(std::move(sess));
  }

  std::vector<std::shared_ptr<Session>> olap_sessions;
  olap_sessions.reserve(olap_threads);
  for (uint32_t w = 0; w < olap_threads; ++w) {
    olap_sessions.push_back(db->CreateSession());
  }

  db->scheduler()->EnsureStarted();

  std::vector<HtapOltpWorkerStats> oltp_stats(oltp_threads);
  for (auto& ws : oltp_stats) {
    ws.epoch_latencies_us.resize(static_cast<size_t>(num_epochs));
  }

  std::atomic<bool> stop_storm{false};
  std::atomic<uint32_t> olap_active{0};
  std::atomic<uint64_t> olap_completed{0};
  std::atomic<uint64_t> olap_errors{0};
  std::atomic<uint64_t> logged_errors{0};
  std::mutex err_mu;

  auto log_err = [&](std::string_view tag, const Status& st) {
    if (logged_errors.fetch_add(1, std::memory_order_relaxed) < 5u) {
      std::lock_guard<std::mutex> lk(err_mu);
      std::cerr << "[" << tag << "] error: [" << SqlStateCode(st.sql_state())
                << "] " << st.message() << "\n";
    }
  };

  static constexpr std::string_view kWideColSql =
      "SELECT grp, COUNT(*), SUM(amount) "
      "FROM htap_wide GROUP BY grp ORDER BY grp";
  static constexpr std::string_view kUnanalyzedSql =
      "SELECT grp, COUNT(*), SUM(amt) "
      "FROM htap_unanalyzed GROUP BY grp ORDER BY grp";

  // Start `L2_OLAP` analytical storm workers first in Phase 2 so OLTP
  // measurements genuinely overlap active mixed-engine saturation.
  std::vector<std::thread> olap_workers;
  if (with_olap_storm) {
    olap_workers.reserve(olap_threads);

    for (uint32_t w = 0; w < olap_threads; ++w) {
      olap_workers.emplace_back([&, w]() {
        std::shared_ptr<Session> sess = olap_sessions[w];
        auto slot = std::make_shared<ScheduledTaskSlot>();
        CooperativeScheduler* scheduler = db->scheduler();
        olap_active.fetch_add(1u, std::memory_order_release);

        uint64_t iter = 0;
        while (!stop_storm.load(std::memory_order_acquire) &&
               !IsStopRequested()) {
          const std::string_view sql =
              (((iter + static_cast<uint64_t>(w)) & 1u) == 0u) ? kWideColSql
                                                               : kUnanalyzedSql;
          bool stopped = false;
          Status st = ExecuteOnScheduler(
              scheduler, WorkloadTier::L2_OLAP, slot,
              [&sess, sql]() -> Status {
                auto res = sess->Execute(sql);
                return res.ok() ? Status::Ok() : res.status();
              },
              /*fair_key=*/static_cast<uint64_t>(w) + 1u, &stopped);
          if (stopped || IsStopRequested()) {
            break;
          }
          if (!st.ok()) {
            olap_errors.fetch_add(1, std::memory_order_relaxed);
            log_err("htap/olap", st);
            break;
          }
          ++iter;
          olap_completed.fetch_add(1, std::memory_order_relaxed);
        }
      });
    }

    const auto olap_ready_deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (!IsStopRequested() &&
           std::chrono::steady_clock::now() < olap_ready_deadline) {
      if (olap_active.load(std::memory_order_acquire) >= olap_threads &&
          olap_completed.load(std::memory_order_acquire) >= 1u) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  }

  WarmupBarrier barrier;
  std::atomic<bool> stop_measuring{false};
  std::atomic<int> active_epoch{0};

  const int warmup_cfg = EffectiveWarmup(opts);
  const double warmup_sec =
      (warmup_cfg > 0)
          ? std::min<double>(0.4, 0.15 * static_cast<double>(warmup_cfg))
          : 0.0;
  const auto warmup_deadline =
      std::chrono::steady_clock::now() +
      std::chrono::duration_cast<std::chrono::steady_clock::duration>(
          std::chrono::duration<double>(warmup_sec));

  std::vector<std::thread> oltp_workers;
  oltp_workers.reserve(oltp_threads);
  for (uint32_t tid = 0; tid < oltp_threads; ++tid) {
    const uint64_t stripe_start = 1u + static_cast<uint64_t>(tid) * stride;
    const uint64_t stripe_len = stride;

    oltp_workers.emplace_back([&, tid, stripe_start, stripe_len]() {
      std::shared_ptr<Session> sess = oltp_sessions[tid];
      auto slot = std::make_shared<ScheduledTaskSlot>();
      CooperativeScheduler* scheduler = db->scheduler();
      std::mt19937_64 rng(
          0x485441505F4F4C54ULL ^
          (static_cast<uint64_t>(tid + 1u) * 0x9E3779B97F4A7C15ULL));

      auto run_one_oltp_op = [&](uint64_t seq) -> Status {
        if ((seq & 1u) == 0u) {
          const int64_t read_id = static_cast<int64_t>(
              1u + (rng() % std::min<uint64_t>(spec.account_rows, 4'000u)));
          if (Status st =
                  sess->BindValues("", "htap_sel", {Value::MakeInt8(read_id)});
              !st.ok()) {
            return st;
          }
          auto res = sess->ExecutePortal("", /*max_rows=*/0);
          if (!res.ok()) {
            return res.status();
          }
          if (res.value().rows.size() != 1u) {
            return Status::Errorf(SqlState::INTERNAL_ERROR,
                                  "htap_sel expected 1 row, got {}",
                                  res.value().rows.size());
          }
          return Status::Ok();
        }

        const int64_t upd_id =
            static_cast<int64_t>(stripe_start + (rng() % stripe_len));
        if (Status st = sess->BindValues(
                "", "htap_upd", {Value::MakeInt8(1), Value::MakeInt8(upd_id)});
            !st.ok()) {
          return st;
        }
        auto res = sess->ExecutePortal("", /*max_rows=*/0);
        if (!res.ok()) {
          return res.status();
        }
        if (res.value().command_tag != "UPDATE 1") {
          return Status::Errorf(SqlState::INTERNAL_ERROR,
                                "htap_upd expected UPDATE 1, got {}",
                                res.value().command_tag);
        }
        return Status::Ok();
      };

      uint64_t seq = 0;
      while (warmup_sec > 0.0 && !IsStopRequested() &&
             std::chrono::steady_clock::now() < warmup_deadline) {
        bool stopped = false;
        Status st = ExecuteOnScheduler(
            scheduler, WorkloadTier::L0_OLTP, slot,
            [&]() { return run_one_oltp_op(seq++); },
            /*fair_key=*/0u, &stopped);
        if (stopped || IsStopRequested()) {
          break;
        }
        if (!st.ok()) {
          oltp_stats[tid].errors.fetch_add(1, std::memory_order_relaxed);
          log_err("htap/oltp_warmup", st);
          break;
        }
      }

      {
        std::unique_lock<std::mutex> lk(barrier.mu);
        if (++barrier.arrived == oltp_threads) {
          barrier.cv.notify_all();
        }
        barrier.cv.wait(lk, [&]() { return barrier.released; });
      }

      while (!stop_measuring.load(std::memory_order_acquire) &&
             !IsStopRequested()) {
        const int ep = active_epoch.load(std::memory_order_acquire);
        const auto op_t0 = std::chrono::steady_clock::now();
        bool stopped = false;
        Status st = ExecuteOnScheduler(
            scheduler, WorkloadTier::L0_OLTP, slot,
            [&]() { return run_one_oltp_op(seq++); },
            /*fair_key=*/0u, &stopped);
        const auto op_t1 = std::chrono::steady_clock::now();

        if (stopped || IsStopRequested()) {
          break;
        }
        if (!st.ok()) {
          oltp_stats[tid].errors.fetch_add(1, std::memory_order_relaxed);
          log_err("htap/oltp", st);
          break;
        }

        const int64_t us =
            std::chrono::duration_cast<std::chrono::microseconds>(op_t1 - op_t0)
                .count();
        if (ep >= 0 && ep < num_epochs) {
          auto& vec =
              oltp_stats[tid].epoch_latencies_us[static_cast<size_t>(ep)];
          if (vec.size() < 500'000u) {
            vec.push_back(std::max<int64_t>(0, us));
          }
        }
        oltp_stats[tid].measured_ops.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }

  {
    std::unique_lock<std::mutex> lk(barrier.mu);
    barrier.cv.wait(lk, [&]() { return barrier.arrived == oltp_threads; });
  }

  const StorageStatsSnapshot stg_before = db->SnapshotStorageStats();
  auto measure_start = std::chrono::steady_clock::now();
  auto epoch_start = measure_start;
  uint64_t prev_olap = olap_completed.load(std::memory_order_acquire);
  const uint64_t start_olap = prev_olap;
  uint64_t prev_ops = 0;

  {
    std::lock_guard<std::mutex> lk(barrier.mu);
    barrier.released = true;
    barrier.cv.notify_all();
  }

  auto sum_oltp_ops = [&]() -> uint64_t {
    uint64_t total = 0;
    for (const auto& ws : oltp_stats) {
      total += ws.measured_ops.load(std::memory_order_relaxed);
    }
    return total;
  };

  OltpPhaseOutput out;
  out.epoch_ops_per_sec.reserve(static_cast<size_t>(num_epochs));
  out.epoch_olap_qpm.reserve(static_cast<size_t>(num_epochs));

  const double epoch_sec =
      std::max(0.1, total_duration_sec / static_cast<double>(num_epochs));

  for (int ep = 0; ep < num_epochs; ++ep) {
    active_epoch.store(ep, std::memory_order_release);
    const auto ep_deadline =
        epoch_start +
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(epoch_sec));
    while (!IsStopRequested()) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= ep_deadline) {
        break;
      }
      const auto step = std::min<std::chrono::steady_clock::duration>(
          ep_deadline - now, std::chrono::milliseconds(10));
      std::this_thread::sleep_for(step);
    }
    if (IsStopRequested()) {
      break;
    }

    const auto now = std::chrono::steady_clock::now();
    const double dt = std::chrono::duration<double>(now - epoch_start).count();
    const uint64_t cur_ops = sum_oltp_ops();
    const uint64_t cur_olap = olap_completed.load(std::memory_order_acquire);

    if (dt > 0.0) {
      out.epoch_ops_per_sec.push_back(static_cast<double>(cur_ops - prev_ops) /
                                      dt);
      out.epoch_olap_qpm.push_back(
          (static_cast<double>(cur_olap - prev_olap) / dt) * 60.0);
    }
    prev_ops = cur_ops;
    prev_olap = cur_olap;
    epoch_start = now;
  }

  const auto measure_end = std::chrono::steady_clock::now();
  const uint64_t end_olap = olap_completed.load(std::memory_order_acquire);
  out.total_measure_sec =
      std::chrono::duration<double>(measure_end - measure_start).count();

  stop_measuring.store(true, std::memory_order_release);
  stop_storm.store(true, std::memory_order_release);

  for (auto& t : oltp_workers) {
    if (t.joinable()) {
      t.join();
    }
  }
  for (auto& t : olap_workers) {
    if (t.joinable()) {
      t.join();
    }
  }

  if (IsStopRequested()) {
    return out;
  }

  const StorageStatsSnapshot stg_after = db->SnapshotStorageStats();

  for (const auto& ws : oltp_stats) {
    out.total_oltp_ops += ws.measured_ops.load(std::memory_order_relaxed);
    out.total_oltp_errors += ws.errors.load(std::memory_order_relaxed);
  }
  out.total_olap_queries =
      (end_olap >= start_olap) ? (end_olap - start_olap) : 0u;
  out.total_olap_errors = olap_errors.load(std::memory_order_relaxed);

  std::vector<int64_t> all_samples_us;
  out.epoch_p99_ms.reserve(static_cast<size_t>(num_epochs));
  bool all_epochs_populated = true;
  for (int ep = 0; ep < num_epochs; ++ep) {
    std::vector<int64_t> ep_us;
    for (const auto& ws : oltp_stats) {
      const auto& v = ws.epoch_latencies_us[static_cast<size_t>(ep)];
      ep_us.insert(ep_us.end(), v.begin(), v.end());
      all_samples_us.insert(all_samples_us.end(), v.begin(), v.end());
    }
    if (ep_us.size() < 20u) {
      all_epochs_populated = false;
    } else {
      out.epoch_p99_ms.push_back(ComputePercentiles(std::move(ep_us)).p99_ms);
    }
  }

  out.overall_lat = ComputePercentiles(std::move(all_samples_us));
  if (!all_epochs_populated || out.epoch_p99_ms.empty()) {
    out.epoch_p99_ms = {out.overall_lat.p99_ms};
  }

  const uint64_t delta_hits =
      (stg_after.block_cache_hits >= stg_before.block_cache_hits)
          ? (stg_after.block_cache_hits - stg_before.block_cache_hits)
          : 0u;
  const uint64_t delta_misses =
      (stg_after.block_cache_misses >= stg_before.block_cache_misses)
          ? (stg_after.block_cache_misses - stg_before.block_cache_misses)
          : 0u;
  const uint64_t total_bc = delta_hits + delta_misses;
  out.block_cache_hit_ratio =
      (total_bc > 0u)
          ? (static_cast<double>(delta_hits) / static_cast<double>(total_bc))
          : 0.0;

  return out;
}

}  // namespace

void RunHtapSuite(const MacroOptions& opts,
                  std::vector<MacroBenchResult>* out) {
  if (out == nullptr || IsStopRequested()) {
    return;
  }

  constexpr std::string_view kBaselineP99Id = "htap/oltp_baseline_p99_ms";
  constexpr std::string_view kUnderLoadP99Id = "htap/oltp_under_load_p99_ms";
  constexpr std::string_view kOverheadRatioId = "htap/oltp_p99_overhead_ratio";
  constexpr std::string_view kUnderLoadOpsId =
      "htap/oltp_under_load_ops_per_sec";
  constexpr std::string_view kOlapQpmId = "htap/olap_qpm";

  const bool want_baseline = MatchesFilter(kBaselineP99Id, opts.filter);
  const bool want_under_load_p99 = MatchesFilter(kUnderLoadP99Id, opts.filter);
  const bool want_ratio = MatchesFilter(kOverheadRatioId, opts.filter);
  const bool want_ops = MatchesFilter(kUnderLoadOpsId, opts.filter);
  const bool want_qpm = MatchesFilter(kOlapQpmId, opts.filter);

  if (!want_baseline && !want_under_load_p99 && !want_ratio && !want_ops &&
      !want_qpm) {
    return;
  }

  const bool run_phase1 = want_baseline || want_ratio;
  const bool run_phase2 =
      want_under_load_p99 || want_ratio || want_ops || want_qpm;

  const HtapScaleSpec spec = GetHtapScaleSpec(opts.scale);
  std::unique_ptr<ScopedTempDir> owned_temp;
  const std::string suite_dir = ResolveSuiteDataDir(opts, "htap", &owned_temp);
  const std::string fingerprint = ComputeHtapFingerprint(opts.scale, spec);

  bool reused = false;
  if (opts.reuse_data && !opts.data_dir.empty()) {
    reused = CheckOrInitDataFingerprint(suite_dir, fingerprint);
  } else {
    std::error_code ec;
    fs::remove_all(suite_dir, ec);
    fs::create_directories(suite_dir, ec);
  }

  const DbConfig cfg = BuildBenchDbConfig(opts, suite_dir, /*sync_wal=*/true);
  auto db_res = Database::Open(cfg);
  if (!db_res.ok()) {
    throw std::runtime_error("Database::Open (HTAP) failed: " +
                             std::string(db_res.status().message()));
  }
  std::unique_ptr<Database> db = std::move(db_res).value();
  ScopedSignalCancelGuard sig_guard(db.get());

  if (!reused) {
    PopulateHtapDataset(db.get(), spec);
    if (IsStopRequested()) {
      return;
    }
    WriteDataFingerprint(suite_dir, fingerprint);
  } else {
    auto unanalyzed_tbl = db->catalog()->GetTable("public", "htap_unanalyzed");
    if (unanalyzed_tbl.ok()) {
      db->catalog()->EraseTableMutations(unanalyzed_tbl.value()->table_id);
      if (db->catalog()->GetTableStats(unanalyzed_tbl.value()->table_id) !=
          nullptr) {
        throw std::runtime_error(
            "Cached htap_unanalyzed unexpectedly has table statistics");
      }
    }
  }

  const uint32_t oltp_threads = ResolveOltpThreads(opts);
  const uint32_t olap_threads = ResolveOlapThreads(opts);

  OltpPhaseOutput baseline;
  if (run_phase1) {
    baseline = RunHtapPhase(db.get(), opts, spec, /*with_olap_storm=*/false);
    if (IsStopRequested()) {
      return;
    }
  }

  OltpPhaseOutput mixed;
  if (run_phase2) {
    mixed = RunHtapPhase(db.get(), opts, spec, /*with_olap_storm=*/true);
    if (IsStopRequested()) {
      return;
    }
  }

  // Verify zero resident query memory leak after all sessions/workers finish.
  const uint64_t resident_query_bytes =
      (db->memory_pool() != nullptr) ? db->memory_pool()->QueryCurrentBytes()
                                     : 0u;
  uint64_t mem_leak_err = 0u;
  if (resident_query_bytes != 0u) {
    std::cerr << "[HTAP LEAK] QueryCurrentBytes() non-zero after storm "
                 "teardown: "
              << resident_query_bytes << " bytes\n";
    mem_leak_err = 1u;
  }

  const CooperativeSchedulerStats sched_stats = db->scheduler()->GetStats();

  if (want_baseline) {
    MacroBenchResult r;
    r.id = std::string(kBaselineP99Id);
    r.suite = "htap";
    r.unit = "ms";
    r.primary_metric = "median";
    r.lower_is_better = true;
    ApplySummaryStats(ComputeStats(baseline.epoch_p99_ms), &r);
    r.counters["p50_ms"] = baseline.overall_lat.p50_ms;
    r.counters["p95_ms"] = baseline.overall_lat.p95_ms;
    r.counters["p99_ms"] = baseline.overall_lat.p99_ms;
    r.counters["max_ms"] = baseline.overall_lat.max_ms;
    r.counters["error_count"] =
        static_cast<double>(baseline.total_oltp_errors + mem_leak_err);
    r.counters["total_ops"] = static_cast<double>(baseline.total_oltp_ops);
    r.counters["threads"] = static_cast<double>(oltp_threads);
    out->push_back(std::move(r));
  }

  if (want_under_load_p99) {
    MacroBenchResult r;
    r.id = std::string(kUnderLoadP99Id);
    r.suite = "htap";
    r.unit = "ms";
    r.primary_metric = "median";
    r.lower_is_better = true;
    ApplySummaryStats(ComputeStats(mixed.epoch_p99_ms), &r);
    r.counters["p50_ms"] = mixed.overall_lat.p50_ms;
    r.counters["p95_ms"] = mixed.overall_lat.p95_ms;
    r.counters["p99_ms"] = mixed.overall_lat.p99_ms;
    r.counters["max_ms"] = mixed.overall_lat.max_ms;
    r.counters["error_count"] = static_cast<double>(
        mixed.total_oltp_errors + mixed.total_olap_errors + mem_leak_err);
    r.counters["total_ops"] = static_cast<double>(mixed.total_oltp_ops);
    r.counters["threads"] = static_cast<double>(oltp_threads);
    r.counters["block_cache_hit_ratio"] = mixed.block_cache_hit_ratio;
    out->push_back(std::move(r));
  }

  if (want_ratio) {
    const double base_p99 = ComputeStats(baseline.epoch_p99_ms).median;
    const double denom = std::max(0.01, base_p99);
    std::vector<double> ratio_samples;
    ratio_samples.reserve(mixed.epoch_p99_ms.size());
    for (double p99 : mixed.epoch_p99_ms) {
      ratio_samples.push_back(p99 / denom);
    }

    MacroBenchResult r;
    r.id = std::string(kOverheadRatioId);
    r.suite = "htap";
    r.unit = "x";
    r.primary_metric = "median";
    r.lower_is_better = true;
    ApplySummaryStats(ComputeStats(std::move(ratio_samples)), &r);
    r.counters["baseline_p99_ms"] = base_p99;
    r.counters["under_load_p99_ms"] = ComputeStats(mixed.epoch_p99_ms).median;
    r.counters["error_count"] = static_cast<double>(
        baseline.total_oltp_errors + mixed.total_oltp_errors +
        mixed.total_olap_errors + mem_leak_err);
    out->push_back(std::move(r));
  }

  if (want_ops) {
    MacroBenchResult r;
    r.id = std::string(kUnderLoadOpsId);
    r.suite = "htap";
    r.unit = "ops/s";
    r.primary_metric = "mean";
    r.lower_is_better = false;
    ApplySummaryStats(ComputeStats(mixed.epoch_ops_per_sec), &r);
    r.counters["p50_ms"] = mixed.overall_lat.p50_ms;
    r.counters["p95_ms"] = mixed.overall_lat.p95_ms;
    r.counters["p99_ms"] = mixed.overall_lat.p99_ms;
    r.counters["max_ms"] = mixed.overall_lat.max_ms;
    r.counters["error_count"] = static_cast<double>(
        mixed.total_oltp_errors + mixed.total_olap_errors + mem_leak_err);
    r.counters["total_ops"] = static_cast<double>(mixed.total_oltp_ops);
    r.counters["threads"] = static_cast<double>(oltp_threads);
    out->push_back(std::move(r));
  }

  if (want_qpm) {
    uint64_t zero_olap_err = 0u;
    if (mixed.total_olap_queries == 0u) {
      std::cerr << "[HTAP ERROR] Zero OLAP queries completed during storm!\n";
      zero_olap_err = 1u;
    }

    const double total_qpm =
        (mixed.total_measure_sec > 0.0)
            ? (static_cast<double>(mixed.total_olap_queries) /
               mixed.total_measure_sec) *
                  60.0
            : 0.0;
    bool all_nonzero_epochs = !mixed.epoch_olap_qpm.empty();
    for (double qpm : mixed.epoch_olap_qpm) {
      if (qpm <= 0.0) {
        all_nonzero_epochs = false;
        break;
      }
    }
    std::vector<double> qpm_samples = all_nonzero_epochs
                                          ? mixed.epoch_olap_qpm
                                          : std::vector<double>{total_qpm};

    MacroBenchResult r;
    r.id = std::string(kOlapQpmId);
    r.suite = "htap";
    r.unit = "qpm";
    r.primary_metric = "mean";
    r.lower_is_better = false;
    ApplySummaryStats(ComputeStats(std::move(qpm_samples)), &r);
    r.counters["olap_queries"] = static_cast<double>(mixed.total_olap_queries);
    r.counters["olap_threads"] = static_cast<double>(olap_threads);
    r.counters["demotions_l0_to_l1"] =
        static_cast<double>(sched_stats.demotions_l0_to_l1);
    r.counters["demotions_l1_to_l2"] =
        static_cast<double>(sched_stats.demotions_l1_to_l2);
    r.counters["cooperative_yields"] =
        static_cast<double>(sched_stats.cooperative_yields);
    r.counters["resident_query_bytes"] =
        static_cast<double>(resident_query_bytes);
    r.counters["error_count"] =
        static_cast<double>(mixed.total_oltp_errors + mixed.total_olap_errors +
                            mem_leak_err + zero_olap_err);
    out->push_back(std::move(r));
  }
}

}  // namespace rocksql
