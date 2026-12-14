// =============================================================================
// benchmarks/macro/workload_oltp.cpp — Embedded Layer 2 OLTP Benchmark Suite
// =============================================================================
//
// Measures end-to-end embedded RockSQL OLTP throughput (`ops/s`) and operation
// latency percentiles (`p50_ms`, `p95_ms`, `p99_ms`, `max_ms`) dispatched
// through `CooperativeScheduler` at `WorkloadTier::L0_OLTP`:
//   - `oltp/pk_point_select_{1,4,8}t`: Prepared PK point lookup via
//     `Session::Parse`/`BindValues`/`ExecutePortal` (`PointExecutor` +
//     `PlanCache`).
//   - `oltp/secondary_index_range_4t`: Selective secondary-index scan
//     (`WHERE group_id = $1 LIMIT 20`).
//   - `oltp/pk_update_sync_wal_{1,8}t`: Durable `sync_wal = true` PK updates
//     on disjoint per-thread ID stripes (exercising 3-stage group commit).
//   - `oltp/pk_update_async_wal_8t`: `sync_wal = false` PK updates isolating
//     CPU/MVCC write overhead from WAL fsync.
//   - `oltp/txn_transfer_{rc,ssi}_4t`: Explicit multi-statement transfers
//     (`BEGIN ISOLATION LEVEL READ COMMITTED` vs `SERIALIZABLE`) over disjoint
//     per-thread account stripes with canonical `a < b` ordering (`error_count
//     == 0`).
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
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/obs/engine_telemetry.hpp"
#include "common/types/value.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

struct OltpScaleSpec {
  uint64_t rows = 0;
  uint32_t num_groups = 0;
  double duration_sec = 0.0;
  uint64_t load_batch_size = 0;
};

OltpScaleSpec GetOltpScaleSpec(BenchScale scale) noexcept {
  switch (scale) {
    case BenchScale::QUICK:
      return OltpScaleSpec{
          .rows = 50'000,
          .num_groups = 1'000,  // 50 rows per group_id
          .duration_sec = 2.0,
          .load_batch_size = 25'000,
      };
    case BenchScale::STANDARD:
      return OltpScaleSpec{
          .rows = 200'000,
          .num_groups = 4'000,  // 50 rows per group_id
          .duration_sec = 5.0,
          .load_batch_size = 25'000,
      };
    case BenchScale::LARGE:
      return OltpScaleSpec{
          .rows = 1'000'000,
          .num_groups = 20'000,  // 50 rows per group_id
          .duration_sec = 10.0,
          .load_batch_size = 50'000,
      };
  }
  return GetOltpScaleSpec(BenchScale::STANDARD);
}

// Reusable per-driver-thread completion state for `CooperativeScheduler::TrySubmit`.
struct ScheduledTaskSlot {
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  Status status = Status::Ok();
};

// Executes `fn` on `scheduler` at `WorkloadTier::L0_OLTP` and waits for
// completion. Returns `std::nullopt` if `scheduler` is stopping or stop was
// requested; otherwise returns the execution `Status`.
Status ExecuteOnScheduler(CooperativeScheduler* scheduler,
                          const std::shared_ptr<ScheduledTaskSlot>& slot,
                          const std::function<Status()>& fn,
                          bool* out_stopped) {
  *out_stopped = false;
  {
    std::lock_guard<std::mutex> lk(slot->mu);
    slot->done = false;
    slot->status = Status::Ok();
  }

  const auto sub = scheduler->TrySubmit(
      WorkloadTier::L0_OLTP,
      [slot, &fn]() {
        Status st = fn();
        {
          std::lock_guard<std::mutex> lk(slot->mu);
          slot->status = std::move(st);
          slot->done = true;
        }
        slot->cv.notify_one();
      },
      /*fair_key=*/0);

  if (sub != CooperativeScheduler::SubmitStatus::ACCEPTED) {
    if (sub == CooperativeScheduler::SubmitStatus::STOPPING ||
        IsStopRequested()) {
      *out_stopped = true;
      return Status::Ok();
    }
    return Status::Error(SqlState::TOO_MANY_CONNECTIONS,
                         "CooperativeScheduler queue full during OLTP case");
  }

  {
    std::unique_lock<std::mutex> lk(slot->mu);
    slot->cv.wait(lk, [&]() { return slot->done; });
    return std::move(slot->status);
  }
}

// Cache-line-isolated per-thread counters updated by OLTP worker threads.
struct alignas(64) WorkerStats {
  std::atomic<uint64_t> measured_ops{0};
  std::atomic<uint64_t> errors{0};
  std::vector<int64_t> latencies_us;
};

// Coordinates simultaneous transition from warmup to measurement across workers.
struct WarmupBarrier {
  std::mutex mu;
  std::condition_variable cv;
  uint32_t arrived = 0;
  bool released = false;
};

// Captures `EXPLAIN (ANALYZE, BUFFERS)` text on an isolated session without
// mutating durable state (`wrap_in_rollback` runs inside `BEGIN ... ROLLBACK`).
std::string RunExplainCapture(Database* db, std::string_view sql,
                              bool wrap_in_rollback) {
  auto sess = db->CreateSession();
  if (wrap_in_rollback) {
    if (!sess->Execute("BEGIN").ok()) {
      return {};
    }
  }

  const std::string ex_sql = "EXPLAIN (ANALYZE, BUFFERS) " + std::string(sql);
  auto res = sess->Execute(ex_sql);
  std::string out;
  if (res.ok() && !res.value().empty()) {
    for (const auto& row : res.value().back().rows) {
      if (!out.empty()) {
        out.push_back('\n');
      }
      if (!row.empty()) {
        out.append(row[0].ToPgText());
      }
    }
  }

  if (wrap_in_rollback) {
    (void)sess->Execute("ROLLBACK");
  }
  return out;
}

Status ExecSqlOrThrow(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  if (!res.ok()) {
    return res.status();
  }
  return Status::Ok();
}

void PopulateOltpDataset(Database* db, const OltpScaleSpec& spec) {
  auto sess = db->CreateSession();

  if (Status st = ExecSqlOrThrow(sess.get(),
                                 "CREATE TABLE accounts ("
                                 "  id BIGINT PRIMARY KEY,"
                                 "  group_id INT NOT NULL,"
                                 "  balance BIGINT NOT NULL,"
                                 "  payload TEXT NOT NULL"
                                 ")");
      !st.ok()) {
    throw std::runtime_error("OLTP CREATE TABLE failed: " +
                             std::string(st.message()));
  }

  for (uint64_t start = 1; start <= spec.rows; start += spec.load_batch_size) {
    if (IsStopRequested()) {
      return;
    }
    const uint64_t end =
        std::min<uint64_t>(spec.rows, start + spec.load_batch_size - 1u);
    const std::string insert_sql =
        "INSERT INTO accounts "
        "SELECT CAST(g AS BIGINT), "
        "       CAST((g - 1) % " +
        std::to_string(spec.num_groups) +
        " AS INT), "
        "       CAST(10000 AS BIGINT), "
        "       'acct_' || CAST(g AS TEXT) || '_' || repeat('x', 48) "
        "FROM generate_series(" +
        std::to_string(start) + ", " + std::to_string(end) + ") AS g";
    if (Status st = ExecSqlOrThrow(sess.get(), insert_sql); !st.ok()) {
      throw std::runtime_error("OLTP batch INSERT failed: " +
                               std::string(st.message()));
    }
  }

  if (IsStopRequested()) {
    return;
  }

  if (Status st = ExecSqlOrThrow(
          sess.get(), "CREATE INDEX idx_accounts_group ON accounts (group_id)");
      !st.ok()) {
    throw std::runtime_error("OLTP CREATE INDEX failed: " +
                             std::string(st.message()));
  }

  if (Status st = ExecSqlOrThrow(sess.get(), "ANALYZE accounts"); !st.ok()) {
    throw std::runtime_error("OLTP ANALYZE failed: " +
                             std::string(st.message()));
  }

  if (auto vac = db->RunVacuum(); !vac.ok()) {
    throw std::runtime_error("OLTP RunVacuum failed: " +
                             std::string(vac.status().message()));
  }
}

struct OltpCaseSpec {
  std::string id;
  uint32_t nominal_threads = 1;
  bool sync_wal = false;
  std::string explain_sql;
  bool explain_rollback = false;
  std::function<Status(Session*)> setup_session;
  std::function<Status(Session*, uint64_t stripe_start, uint64_t stripe_len,
                       std::mt19937_64& rng)>
      run_op;
};

uint32_t ResolveCaseThreads(const MacroOptions& opts,
                            uint32_t nominal_threads) noexcept {
  uint32_t t = (opts.threads > 0) ? opts.threads : nominal_threads;
  const uint32_t cap = EffectiveMaxCores(opts);
  if (cap > 0) {
    t = std::min(t, cap);
  }
  return std::max<uint32_t>(1u, t);
}

void ComputeLatencyPercentiles(std::vector<int64_t> samples_us,
                               std::map<std::string, double>* counters) {
  if (samples_us.empty()) {
    (*counters)["p50_ms"] = 0.0;
    (*counters)["p95_ms"] = 0.0;
    (*counters)["p99_ms"] = 0.0;
    (*counters)["max_ms"] = 0.0;
    return;
  }

  std::sort(samples_us.begin(), samples_us.end());
  const size_t n = samples_us.size();
  auto pct = [&](double q) -> double {
    const size_t rank =
        static_cast<size_t>(std::ceil(q * static_cast<double>(n)));
    const size_t idx = (rank == 0u) ? 0u : std::min(n - 1u, rank - 1u);
    return static_cast<double>(samples_us[idx]) / 1000.0;
  };

  (*counters)["p50_ms"] = pct(0.50);
  (*counters)["p95_ms"] = pct(0.95);
  (*counters)["p99_ms"] = pct(0.99);
  (*counters)["max_ms"] = static_cast<double>(samples_us.back()) / 1000.0;
}

void RunOltpCase(Database* db, const MacroOptions& opts,
                 const OltpScaleSpec& scale_spec, const OltpCaseSpec& case_spec,
                 std::vector<MacroBenchResult>* out) {
  if (IsStopRequested() || !MatchesFilter(case_spec.id, opts.filter)) {
    return;
  }

  const uint32_t threads = ResolveCaseThreads(opts, case_spec.nominal_threads);
  const uint64_t stride =
      std::max<uint64_t>(1u, scale_spec.rows / static_cast<uint64_t>(threads));

  std::vector<std::shared_ptr<Session>> sessions;
  sessions.reserve(threads);
  for (uint32_t tid = 0; tid < threads; ++tid) {
    std::shared_ptr<Session> sess = db->CreateSession();
    if (Status st = case_spec.setup_session(sess.get()); !st.ok()) {
      throw std::runtime_error("Session setup failed for " + case_spec.id +
                               ": " + std::string(st.message()));
    }
    sessions.push_back(std::move(sess));
  }

  db->scheduler()->EnsureStarted();

  const int warmup_cfg = EffectiveWarmup(opts);
  const double warmup_sec =
      (opts.steady_seconds > 0.0)
          ? 0.2
          : (warmup_cfg > 0
                 ? std::min<double>(0.5, 0.15 * static_cast<double>(warmup_cfg))
                 : 0.0);
  const double total_measure_sec = (opts.steady_seconds > 0.0)
                                       ? opts.steady_seconds
                                       : scale_spec.duration_sec;
  const int num_epochs = EffectiveRuns(opts);

  std::vector<WorkerStats> worker_stats(threads);
  for (auto& ws : worker_stats) {
    ws.latencies_us.reserve(case_spec.sync_wal ? 8192u : 131072u);
  }

  WarmupBarrier barrier;
  std::atomic<bool> stop_measuring{false};
  std::atomic<uint64_t> logged_errors{0};
  std::mutex err_log_mu;

  const auto warmup_deadline =
      std::chrono::steady_clock::now() +
      std::chrono::duration_cast<std::chrono::steady_clock::duration>(
          std::chrono::duration<double>(warmup_sec));

  std::vector<std::thread> workers;
  workers.reserve(threads);
  for (uint32_t tid = 0; tid < threads; ++tid) {
    const uint64_t stripe_start = 1u + static_cast<uint64_t>(tid) * stride;
    const uint64_t stripe_len = stride;

    workers.emplace_back([&, tid, stripe_start, stripe_len]() {
      std::shared_ptr<Session> sess = sessions[tid];
      auto slot = std::make_shared<ScheduledTaskSlot>();
      std::mt19937_64 rng(
          0x524F434B53514C00ULL ^
          (static_cast<uint64_t>(tid + 1u) * 0x9E3779B97F4A7C15ULL));
      CooperativeScheduler* scheduler = db->scheduler();

      // 1. Warmup phase (primes PlanCache, MdlCache, and RocksDB BlockCache).
      while (warmup_sec > 0.0 && !IsStopRequested() &&
             std::chrono::steady_clock::now() < warmup_deadline) {
        bool stopped = false;
        Status st = ExecuteOnScheduler(
            scheduler, slot,
            [&]() {
              return case_spec.run_op(sess.get(), stripe_start, stripe_len,
                                      rng);
            },
            &stopped);
        if (stopped || IsStopRequested()) {
          break;
        }
        if (!st.ok()) {
          worker_stats[tid].errors.fetch_add(1, std::memory_order_relaxed);
          if (logged_errors.fetch_add(1, std::memory_order_relaxed) < 5u) {
            std::lock_guard<std::mutex> elk(err_log_mu);
            std::cerr << "[" << case_spec.id
                      << "] warmup error: " << st.message() << "\n";
          }
          break;
        }
      }

      // 2. Synchronize before measurement window begins.
      {
        std::unique_lock<std::mutex> lk(barrier.mu);
        if (++barrier.arrived == threads) {
          barrier.cv.notify_all();
        }
        barrier.cv.wait(lk, [&]() { return barrier.released; });
      }

      // 3. Steady-state measured phase.
      while (!stop_measuring.load(std::memory_order_acquire) &&
             !IsStopRequested()) {
        const auto op_t0 = std::chrono::steady_clock::now();
        bool stopped = false;
        Status st = ExecuteOnScheduler(
            scheduler, slot,
            [&]() {
              return case_spec.run_op(sess.get(), stripe_start, stripe_len,
                                      rng);
            },
            &stopped);
        const auto op_t1 = std::chrono::steady_clock::now();

        if (stopped || IsStopRequested()) {
          break;
        }
        if (!st.ok()) {
          worker_stats[tid].errors.fetch_add(1, std::memory_order_relaxed);
          if (logged_errors.fetch_add(1, std::memory_order_relaxed) < 5u) {
            std::lock_guard<std::mutex> elk(err_log_mu);
            std::cerr << "[" << case_spec.id << "] error: " << st.message()
                      << "\n";
          }
          break;
        }

        const int64_t us =
            std::chrono::duration_cast<std::chrono::microseconds>(op_t1 - op_t0)
                .count();
        if (worker_stats[tid].latencies_us.size() < 2'000'000u) {
          worker_stats[tid].latencies_us.push_back(std::max<int64_t>(0, us));
        }
        worker_stats[tid].measured_ops.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }

  // Wait for all workers to finish warmup, snapshot BlockCache baseline, then
  // release measurement simultaneously.
  {
    std::unique_lock<std::mutex> lk(barrier.mu);
    barrier.cv.wait(lk, [&]() { return barrier.arrived == threads; });
  }
  const StorageStatsSnapshot stg_before = db->SnapshotStorageStats();
  auto epoch_start = std::chrono::steady_clock::now();
  {
    std::lock_guard<std::mutex> lk(barrier.mu);
    barrier.released = true;
    barrier.cv.notify_all();
  }

  auto sum_ops = [&]() -> uint64_t {
    uint64_t total = 0;
    for (const auto& ws : worker_stats) {
      total += ws.measured_ops.load(std::memory_order_relaxed);
    }
    return total;
  };

  std::vector<double> epoch_ops_per_sec;
  epoch_ops_per_sec.reserve(static_cast<size_t>(num_epochs));
  uint64_t prev_ops = 0;
  const double epoch_sec =
      std::max(0.05, total_measure_sec / static_cast<double>(num_epochs));

  for (int ep = 0; ep < num_epochs; ++ep) {
    const auto ep_deadline =
        epoch_start +
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(epoch_sec));
    while (!IsStopRequested()) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= ep_deadline) {
        break;
      }
      const auto rem = ep_deadline - now;
      const auto step = std::min<std::chrono::steady_clock::duration>(
          rem, std::chrono::milliseconds(10));
      std::this_thread::sleep_for(step);
    }
    if (IsStopRequested()) {
      break;
    }

    const auto now = std::chrono::steady_clock::now();
    const uint64_t cur_ops = sum_ops();
    const uint64_t delta_ops = cur_ops - prev_ops;
    const double dt = std::chrono::duration<double>(now - epoch_start).count();
    if (dt > 0.0) {
      epoch_ops_per_sec.push_back(static_cast<double>(delta_ops) / dt);
    }
    prev_ops = cur_ops;
    epoch_start = now;
  }

  stop_measuring.store(true, std::memory_order_release);
  for (auto& w : workers) {
    if (w.joinable()) {
      w.join();
    }
  }

  if (IsStopRequested()) {
    return;
  }

  const StorageStatsSnapshot stg_after = db->SnapshotStorageStats();

  // Aggregate latency samples, total ops, errors, and cache hit ratio.
  uint64_t total_ops = 0;
  uint64_t total_errors = 0;
  size_t total_samples = 0;
  for (const auto& ws : worker_stats) {
    total_ops += ws.measured_ops.load(std::memory_order_relaxed);
    total_errors += ws.errors.load(std::memory_order_relaxed);
    total_samples += ws.latencies_us.size();
  }

  std::vector<int64_t> all_latencies_us;
  all_latencies_us.reserve(total_samples);
  for (const auto& ws : worker_stats) {
    all_latencies_us.insert(all_latencies_us.end(), ws.latencies_us.begin(),
                            ws.latencies_us.end());
  }

  MacroBenchResult res;
  res.id = case_spec.id;
  res.suite = "oltp";
  res.unit = "ops/s";
  res.primary_metric = "mean";
  res.lower_is_better = false;
  ApplySummaryStats(ComputeStats(std::move(epoch_ops_per_sec)), &res);

  ComputeLatencyPercentiles(std::move(all_latencies_us), &res.counters);
  res.counters["error_count"] = static_cast<double>(total_errors);
  res.counters["total_ops"] = static_cast<double>(total_ops);
  res.counters["threads"] = static_cast<double>(threads);

  const uint64_t delta_hits =
      (stg_after.block_cache_hits >= stg_before.block_cache_hits)
          ? (stg_after.block_cache_hits - stg_before.block_cache_hits)
          : 0u;
  const uint64_t delta_misses =
      (stg_after.block_cache_misses >= stg_before.block_cache_misses)
          ? (stg_after.block_cache_misses - stg_before.block_cache_misses)
          : 0u;
  const uint64_t total_bc = delta_hits + delta_misses;
  res.counters["block_cache_hit_ratio"] =
      (total_bc > 0)
          ? (static_cast<double>(delta_hits) / static_cast<double>(total_bc))
          : 0.0;

  if (opts.explain && !case_spec.explain_sql.empty()) {
    const std::string ex_text = RunExplainCapture(db, case_spec.explain_sql,
                                                  case_spec.explain_rollback);
    if (!ex_text.empty()) {
      ParseExplainTelemetry(ex_text, /*counters=*/nullptr,
                            &res.explain_top_ops);
    }
  }

  out->push_back(std::move(res));
}

// -----------------------------------------------------------------------------
// OLTP Workload Definitions
// -----------------------------------------------------------------------------

OltpCaseSpec MakePkSelectCase(std::string id, uint32_t threads,
                              uint64_t total_rows) {
  return OltpCaseSpec{
      .id = std::move(id),
      .nominal_threads = threads,
      .sync_wal = false,
      .explain_sql = "SELECT balance FROM accounts WHERE id = 1",
      .explain_rollback = false,
      .setup_session = [](Session* sess) -> Status {
        return sess->Parse("pk_sel",
                           "SELECT balance FROM accounts WHERE id = $1", {});
      },
      .run_op = [total_rows](Session* sess, uint64_t /*stripe_start*/,
                             uint64_t /*stripe_len*/,
                             std::mt19937_64& rng) -> Status {
        const int64_t key = static_cast<int64_t>(1u + (rng() % total_rows));
        if (Status st = sess->BindValues("", "pk_sel", {Value::MakeInt8(key)});
            !st.ok()) {
          return st;
        }
        auto res = sess->ExecutePortal("", /*max_rows=*/0);
        if (!res.ok()) {
          return res.status();
        }
        if (res.value().rows.size() != 1u) {
          return Status::Errorf(SqlState::INTERNAL_ERROR,
                                "pk_sel expected 1 row for id={}, got {}", key,
                                res.value().rows.size());
        }
        return Status::Ok();
      },
  };
}

OltpCaseSpec MakeSecondaryIndexRangeCase(uint32_t threads,
                                         uint32_t num_groups) {
  return OltpCaseSpec{
      .id = "oltp/secondary_index_range_4t",
      .nominal_threads = threads,
      .sync_wal = false,
      .explain_sql =
          "SELECT id, balance FROM accounts WHERE group_id = 1 LIMIT 20",
      .explain_rollback = false,
      .setup_session = [](Session* sess) -> Status {
        return sess->Parse(
            "sec_rng",
            "SELECT id, balance FROM accounts WHERE group_id = $1 LIMIT 20",
            {});
      },
      .run_op = [num_groups](Session* sess, uint64_t /*stripe_start*/,
                             uint64_t /*stripe_len*/,
                             std::mt19937_64& rng) -> Status {
        const int32_t grp =
            static_cast<int32_t>(rng() % static_cast<uint64_t>(num_groups));
        if (Status st = sess->BindValues("", "sec_rng", {Value::MakeInt4(grp)});
            !st.ok()) {
          return st;
        }
        auto res = sess->ExecutePortal("", /*max_rows=*/0);
        if (!res.ok()) {
          return res.status();
        }
        if (res.value().rows.size() != 20u) {
          return Status::Errorf(SqlState::INTERNAL_ERROR,
                                "sec_rng expected 20 rows for group_id={}, "
                                "got {}",
                                grp, res.value().rows.size());
        }
        return Status::Ok();
      },
  };
}

OltpCaseSpec MakePkUpdateCase(std::string id, uint32_t threads, bool sync_wal) {
  return OltpCaseSpec{
      .id = std::move(id),
      .nominal_threads = threads,
      .sync_wal = sync_wal,
      .explain_sql = "UPDATE accounts SET balance = balance + 1 WHERE id = 1",
      .explain_rollback = true,
      .setup_session = [](Session* sess) -> Status {
        return sess->Parse(
            "pk_upd",
            "UPDATE accounts SET balance = balance + $1 WHERE id = $2", {});
      },
      .run_op = [](Session* sess, uint64_t stripe_start, uint64_t stripe_len,
                   std::mt19937_64& rng) -> Status {
        const int64_t id_val =
            static_cast<int64_t>(stripe_start + (rng() % stripe_len));
        if (Status st = sess->BindValues(
                "", "pk_upd", {Value::MakeInt8(1), Value::MakeInt8(id_val)});
            !st.ok()) {
          return st;
        }
        auto res = sess->ExecutePortal("", /*max_rows=*/0);
        if (!res.ok()) {
          return res.status();
        }
        if (res.value().command_tag != "UPDATE 1") {
          return Status::Errorf(SqlState::INTERNAL_ERROR,
                                "pk_upd expected UPDATE 1, got {}",
                                res.value().command_tag);
        }
        return Status::Ok();
      },
  };
}

OltpCaseSpec MakeTxnTransferCase(std::string id, uint32_t threads,
                                 std::string begin_sql) {
  return OltpCaseSpec{
      .id = std::move(id),
      .nominal_threads = threads,
      .sync_wal = false,
      .explain_sql = "UPDATE accounts SET balance = balance + 1 WHERE id = 1",
      .explain_rollback = true,
      .setup_session = [](Session* sess) -> Status {
        if (Status st = sess->Parse(
                "tx_sel", "SELECT balance FROM accounts WHERE id = $1", {});
            !st.ok()) {
          return st;
        }
        return sess->Parse(
            "tx_upd",
            "UPDATE accounts SET balance = balance + $1 WHERE id = $2", {});
      },
      .run_op = [begin_sql = std::move(begin_sql)](
                    Session* sess, uint64_t stripe_start, uint64_t stripe_len,
                    std::mt19937_64& rng) -> Status {
        // Pick two distinct IDs strictly within this worker's disjoint stripe
        // and lock/update them in canonical ascending order (`id_a < id_b`).
        const uint64_t off1 = rng() % stripe_len;
        const uint64_t off2 =
            (stripe_len > 1u)
                ? (off1 + 1u + (rng() % (stripe_len - 1u))) % stripe_len
                : off1;
        const int64_t id_a =
            static_cast<int64_t>(stripe_start + std::min(off1, off2));
        const int64_t id_b =
            static_cast<int64_t>(stripe_start + std::max(off1, off2));

        auto abort_if_needed = [&](Status err) -> Status {
          if (sess->txn_state() != Session::TxnState::IDLE) {
            (void)sess->Execute("ROLLBACK");
          }
          return err;
        };

        if (auto r = sess->Execute(begin_sql); !r.ok()) {
          return abort_if_needed(r.status());
        }

        if (Status st = sess->BindValues("", "tx_sel", {Value::MakeInt8(id_a)});
            !st.ok()) {
          return abort_if_needed(std::move(st));
        }
        if (auto r = sess->ExecutePortal("", /*max_rows=*/0);
            !r.ok() || r.value().rows.size() != 1u) {
          return abort_if_needed(
              r.ok() ? Status::Error(SqlState::INTERNAL_ERROR,
                                     "transfer SELECT expected 1 row")
                     : r.status());
        }

        if (Status st = sess->BindValues(
                "", "tx_upd", {Value::MakeInt8(-1), Value::MakeInt8(id_a)});
            !st.ok()) {
          return abort_if_needed(std::move(st));
        }
        if (auto r = sess->ExecutePortal("", /*max_rows=*/0);
            !r.ok() || r.value().command_tag != "UPDATE 1") {
          return abort_if_needed(
              r.ok() ? Status::Error(SqlState::INTERNAL_ERROR,
                                     "transfer debit expected UPDATE 1")
                     : r.status());
        }

        if (Status st = sess->BindValues(
                "", "tx_upd", {Value::MakeInt8(1), Value::MakeInt8(id_b)});
            !st.ok()) {
          return abort_if_needed(std::move(st));
        }
        if (auto r = sess->ExecutePortal("", /*max_rows=*/0);
            !r.ok() || r.value().command_tag != "UPDATE 1") {
          return abort_if_needed(
              r.ok() ? Status::Error(SqlState::INTERNAL_ERROR,
                                     "transfer credit expected UPDATE 1")
                     : r.status());
        }

        if (auto r = sess->Execute("COMMIT"); !r.ok()) {
          return abort_if_needed(r.status());
        }
        return Status::Ok();
      },
  };
}

}  // namespace

void RunOltpSuite(const MacroOptions& opts,
                  std::vector<MacroBenchResult>* out) {
  if (out == nullptr || IsStopRequested()) {
    return;
  }

  const OltpScaleSpec spec = GetOltpScaleSpec(opts.scale);
  std::vector<OltpCaseSpec> phase_a_cases;
  phase_a_cases.push_back(
      MakePkSelectCase("oltp/pk_point_select_1t", 1u, spec.rows));
  phase_a_cases.push_back(
      MakePkSelectCase("oltp/pk_point_select_4t", 4u, spec.rows));
  phase_a_cases.push_back(
      MakePkSelectCase("oltp/pk_point_select_8t", 8u, spec.rows));
  phase_a_cases.push_back(MakeSecondaryIndexRangeCase(4u, spec.num_groups));
  phase_a_cases.push_back(
      MakePkUpdateCase("oltp/pk_update_async_wal_8t", 8u, /*sync_wal=*/false));
  phase_a_cases.push_back(MakeTxnTransferCase(
      "oltp/txn_transfer_rc_4t", 4u, "BEGIN ISOLATION LEVEL READ COMMITTED"));
  phase_a_cases.push_back(MakeTxnTransferCase(
      "oltp/txn_transfer_ssi_4t", 4u, "BEGIN ISOLATION LEVEL SERIALIZABLE"));

  std::vector<OltpCaseSpec> phase_b_cases;
  phase_b_cases.push_back(
      MakePkUpdateCase("oltp/pk_update_sync_wal_1t", 1u, /*sync_wal=*/true));
  phase_b_cases.push_back(
      MakePkUpdateCase("oltp/pk_update_sync_wal_8t", 8u, /*sync_wal=*/true));

  auto any_matches = [&](const std::vector<OltpCaseSpec>& cases) {
    for (const auto& c : cases) {
      if (MatchesFilter(c.id, opts.filter)) {
        return true;
      }
    }
    return false;
  };

  const bool run_phase_a = any_matches(phase_a_cases);
  const bool run_phase_b = any_matches(phase_b_cases);
  if (!run_phase_a && !run_phase_b) {
    return;
  }

  std::unique_ptr<ScopedTempDir> owned_temp;
  const std::string suite_dir = ResolveSuiteDataDir(opts, "oltp", &owned_temp);
  const std::string fingerprint =
      "oltp_v1:scale=" + BenchScaleName(opts.scale) +
      ":rows=" + std::to_string(spec.rows) +
      ":groups=" + std::to_string(spec.num_groups);

  bool reused = false;
  if (opts.reuse_data && !opts.data_dir.empty()) {
    reused = CheckOrInitDataFingerprint(suite_dir, fingerprint);
  } else {
    std::error_code ec;
    fs::remove_all(suite_dir, ec);
    fs::create_directories(suite_dir, ec);
  }

  // Phase A (`sync_wal = false`): loads fresh dataset if needed and executes
  // all read-only, async-WAL, and RC/SSI transaction isolation benchmarks.
  if (!reused || run_phase_a) {
    const DbConfig cfg =
        BuildBenchDbConfig(opts, suite_dir, /*sync_wal=*/false);
    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      throw std::runtime_error("Database::Open (OLTP Phase A) failed: " +
                               std::string(db_res.status().message()));
    }
    std::unique_ptr<Database> db = std::move(db_res).value();
    ScopedSignalCancelGuard sig_guard(db.get());

    if (!reused) {
      PopulateOltpDataset(db.get(), spec);
      if (IsStopRequested()) {
        return;
      }
      WriteDataFingerprint(suite_dir, fingerprint);
    }

    if (run_phase_a) {
      for (const auto& c : phase_a_cases) {
        if (IsStopRequested()) {
          return;
        }
        RunOltpCase(db.get(), opts, spec, c, out);
      }
    }
  }

  if (IsStopRequested() || !run_phase_b) {
    return;
  }

  // Phase B (`sync_wal = true`): reopens the same preloaded DB directory with
  // strict WAL fsync enabled to measure durable single/group-commit throughput.
  {
    const DbConfig cfg = BuildBenchDbConfig(opts, suite_dir, /*sync_wal=*/true);
    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      throw std::runtime_error("Database::Open (OLTP Phase B) failed: " +
                               std::string(db_res.status().message()));
    }
    std::unique_ptr<Database> db = std::move(db_res).value();
    ScopedSignalCancelGuard sig_guard(db.get());

    for (const auto& c : phase_b_cases) {
      if (IsStopRequested()) {
        return;
      }
      RunOltpCase(db.get(), opts, spec, c, out);
    }
  }
}

}  // namespace rocksql
