// =============================================================================
// benchmarks/micro/bench_timeseries.cpp — Stage 3A/3B/3C Time-Series Benchmark
// =============================================================================
//
// End-to-end Google Benchmark suite comparing:
//   1. `BM_TimeSeries_RawAppendOnlyPax_HourlyAgg_100K`:
//      Hourly `time_bucket('1 hour', ts)` aggregation directly over 100,000 raw
//      `APPEND_ONLY` (`USING pax`) telemetry rows compressed with Stage 3B
//      `DELTA_OF_DELTA` + `ALP`.
//   2. `BM_TimeSeries_CaggMaterialized_HourlyAgg_100K`:
//      Identical hourly dashboard query served from a `TIERED` Continuous
//      Aggregate (`WHERE bucket < W`, dead-branch folded directly to backing).
//   3. `BM_TimeSeries_CaggRealtimeFusion_100KPlus1KLive`:
//      `realtime = on` fusion spanning 100,000 materialized historical rows
//      plus 1,000 live unmaterialized tail rows (`ts >= W`).
//   4. `BM_TimeSeries_CaggIncrementalRefresh_1KDirty`:
//      Incremental `REFRESH MATERIALIZED VIEW CONCURRENTLY` latency when 1,000
//      new telemetry rows land across 2 dirty hourly buckets.
//   5. `BM_TimeSeries_GapfillLocfInterpolate_10K`:
//      Streaming `time_bucket_gapfill` + `locf()` + `interpolate()` over
//      10,000 sparse readings.
// =============================================================================

#include <benchmark/benchmark.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>

#include "common/base/config.hpp"
#include "common/obs/logging.hpp"
#include "common/types/value.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

void MustExec(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  if (!res.ok()) {
    std::fprintf(stderr, "Benchmark SQL failed: %.*s\n  error: %s\n",
                 static_cast<int>(sql.size()), sql.data(),
                 res.status().message().c_str());
    std::abort();
  }
}

int64_t ParseTs(std::string_view iso) {
  auto res = Value::ParseFromText(TypeId::TIMESTAMP, iso);
  if (!res.ok()) {
    std::abort();
  }
  return res.value().GetTimestamp();
}

struct TimeSeriesBenchFixture {
  fs::path dir;
  std::unique_ptr<Database> db;
  std::unique_ptr<Session> sess;
  std::atomic<int64_t> fake_clock{0};
  double pax_compression_ratio = 1.0;

  TimeSeriesBenchFixture() {
    LogConfig log_cfg;
    log_cfg.level = "error";
    (void)InitLogging(log_cfg);

    dir = fs::temp_directory_path() /
          ("rocksql_bench_ts_" + std::to_string(getpid()));
    std::error_code ec;
    fs::remove_all(dir, ec);

    DbConfig cfg;
    cfg.data_dir = dir.string();
    cfg.sync_wal = false;
    cfg.pax_enable_ts_codecs = true;
    cfg.pax_direct_write_min_rows = 1000;
    auto open_res = Database::Open(cfg);
    if (!open_res.ok()) {
      std::fprintf(stderr, "Database::Open failed: %s\n",
                   open_res.status().message().c_str());
      std::abort();
    }
    db = std::move(open_res).value();
    sess = db->CreateSession();

    // Pin clock at end of the 100-hour historical window so `W` lands cleanly
    // at `2025-01-05 04:00:00`, leaving `[2025-01-05 04:00, 05:00)` live.
    fake_clock.store(ParseTs("2025-01-05 03:30:00"), std::memory_order_release);
    db->SetPartitionClockForTest(
        [this]() { return fake_clock.load(std::memory_order_acquire); });

    // Create `APPEND_ONLY USING pax` raw table and seed 100,000 rows spanning
    // 100 hours (`2025-01-01 00:00:00` .. `2025-01-05 03:59:59`, 1,000 rows/hr,
    // 10 devices -> 1,000 rollup rows in CAGG).
    MustExec(sess.get(),
             "CREATE TABLE telemetry ("
             "  ts TIMESTAMP NOT NULL,"
             "  device_id INT NOT NULL,"
             "  temp_c DOUBLE PRECISION NOT NULL,"
             "  cpu_pct DOUBLE PRECISION NOT NULL"
             ") USING pax WITH (columnar_order_by = 'device_id, ts')");

    MustExec(sess.get(),
             "INSERT INTO telemetry "
             "SELECT "
             "  '2025-01-01 00:00:00'::timestamp + "
             "    (((g * 3600) / 1000)::text || ' seconds')::interval, "
             "  (g % 10) + 1, "
             "  20.0 + ((g % 40) * 0.25), "
             "  10.0 + ((g % 80) * 0.5) "
             "FROM generate_series(0, 99999) AS g");

    // Flush & compact into Stage 3B PAX segments before measuring compression.
    (void)db->RunAppendOnlyMaintenanceNow(/*force_flush=*/true,
                                          /*force_compact=*/true);

    // Measure Stage 3B PAX compression ratio from `rocksql_pax_encoding_stats`.
    auto stats_res = sess->Execute(
        "SELECT CAST(SUM(row_count * 8) AS DOUBLE PRECISION) / "
        "       CAST(SUM(compressed_bytes) AS DOUBLE PRECISION) "
        "FROM pg_catalog.rocksql_pax_encoding_stats "
        "WHERE table_name = 'telemetry'");
    if (stats_res.ok() && !stats_res.value().empty() &&
        !stats_res.value().back().rows.empty()) {
      const auto& r = stats_res.value().back().rows[0];
      if (!r[0].IsNull() && r[0].Type().id == TypeId::FLOAT8) {
        pax_compression_ratio = r[0].GetFloat8();
      }
    }

    // Create Continuous Aggregate and materialize the 100 historical hours.
    MustExec(sess.get(),
             "CREATE MATERIALIZED VIEW mv_telemetry_hourly WITH ("
             "  continuous = on, realtime = on, refresh_lag = '0 seconds',"
             "  partition_interval = '1 day'"
             ") AS SELECT "
             "  time_bucket('1 hour', ts) AS bucket, "
             "  device_id, "
             "  COUNT(*) AS cnt, "
             "  AVG(temp_c) AS avg_temp, "
             "  MAX(cpu_pct) AS max_cpu "
             "FROM telemetry GROUP BY 1, 2");

    // Append 1,000 live tail rows into hour 100 (`>= W = 2025-01-05 04:00:00`)
    // for real-time fusion benchmarks.
    MustExec(sess.get(),
             "INSERT INTO telemetry "
             "SELECT "
             "  '2025-01-05 04:00:00'::timestamp + "
             "    (((g * 3600) / 1000)::text || ' seconds')::interval, "
             "  (g % 10) + 1, "
             "  22.5 + ((g % 20) * 0.25), "
             "  15.0 + ((g % 50) * 0.5) "
             "FROM generate_series(0, 999) AS g");
  }

  ~TimeSeriesBenchFixture() {
    if (db != nullptr) {
      db->SetPartitionClockForTest(nullptr);
    }
    sess.reset();
    db.reset();
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

TimeSeriesBenchFixture& SharedFixture() {
  static TimeSeriesBenchFixture fixture;
  return fixture;
}

void BM_TimeSeries_RawAppendOnlyPax_HourlyAgg_100K(benchmark::State& state) {
  auto& fx = SharedFixture();
  for (auto _ : state) {
    auto res = fx.sess->Execute(
        "SELECT time_bucket('1 hour', ts) AS bucket, device_id, COUNT(*), "
        "AVG(temp_c), MAX(cpu_pct) "
        "FROM telemetry "
        "WHERE ts < '2025-01-05 04:00:00' "
        "GROUP BY 1, 2");
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations() * 100000);
  state.counters["pax_compression_x"] = fx.pax_compression_ratio;
}

void BM_TimeSeries_CaggMaterialized_HourlyAgg_100K(benchmark::State& state) {
  auto& fx = SharedFixture();
  for (auto _ : state) {
    auto res = fx.sess->Execute(
        "SELECT bucket, device_id, cnt, avg_temp, max_cpu "
        "FROM mv_telemetry_hourly "
        "WHERE bucket < '2025-01-05 04:00:00'");
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations() * 100000);
}

void BM_TimeSeries_CaggRealtimeFusion_100KPlus1KLive(benchmark::State& state) {
  auto& fx = SharedFixture();
  for (auto _ : state) {
    auto res = fx.sess->Execute(
        "SELECT bucket, device_id, cnt, avg_temp, max_cpu "
        "FROM mv_telemetry_hourly");
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations() * 101000);
}

void BM_TimeSeries_CaggIncrementalRefresh_1KDirty(benchmark::State& state) {
  auto& fx = SharedFixture();
  int iter = 0;
  for (auto _ : state) {
    state.PauseTiming();
    // Touch 1,000 rows in a single existing dirty bucket (`2025-01-05 03:00`).
    const int offset = (iter++ % 5);
    MustExec(fx.sess.get(),
             "INSERT INTO telemetry "
             "SELECT "
             "  '2025-01-05 03:00:00'::timestamp + "
             "    ((g * 3)::text || ' seconds')::interval, "
             "  (g % 10) + 1, "
             "  21.0 + " +
                 std::to_string(offset) +
                 ", 30.0 "
                 "FROM generate_series(0, 999) AS g");
    state.ResumeTiming();

    MustExec(fx.sess.get(),
             "REFRESH MATERIALIZED VIEW CONCURRENTLY mv_telemetry_hourly");
  }
  state.SetItemsProcessed(state.iterations() * 1000);
}

void BM_TimeSeries_GapfillLocfInterpolate_10K(benchmark::State& state) {
  auto& fx = SharedFixture();
  for (auto _ : state) {
    auto res = fx.sess->Execute(
        "SELECT "
        "  time_bucket_gapfill('1 minute', ts, "
        "    '2025-01-01 00:00:00'::timestamp, "
        "    '2025-01-01 10:00:00'::timestamp) AS b, "
        "  locf(AVG(temp_c)), interpolate(AVG(cpu_pct)) "
        "FROM telemetry "
        "WHERE device_id = 1 "
        "  AND ts >= '2025-01-01 00:00:00' "
        "  AND ts <  '2025-01-01 10:00:00' "
        "GROUP BY 1 ORDER BY 1");
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations() * 600);
}

BENCHMARK(BM_TimeSeries_RawAppendOnlyPax_HourlyAgg_100K)
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_TimeSeries_CaggMaterialized_HourlyAgg_100K)
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_TimeSeries_CaggRealtimeFusion_100KPlus1KLive)
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_TimeSeries_CaggIncrementalRefresh_1KDirty)
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_TimeSeries_GapfillLocfInterpolate_10K)
    ->Unit(benchmark::kMillisecond);

}  // namespace
}  // namespace rocksql
