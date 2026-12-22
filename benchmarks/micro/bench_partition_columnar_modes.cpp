// =============================================================================
// benchmarks/micro/bench_partition_columnar_modes.cpp
// Full-Stack Declarative Partitioning & Three-Mode Columnar Storage Benchmark
// =============================================================================
//
// Layer 1 Google Benchmark suite covering Stages 1A–2C of RockSQL's native
// Declarative Partitioning and Three-Mode Columnar (`REPLICA` / `TIERED` /
// `APPEND_ONLY USING pax`) engine with apples-to-apples embedded SQL A/B pairs:
//
//   Stage 1A / 1B — Declarative Partitioning & Static Pruning (12 Months, 48K):
//     - `BM_PartitionScan_PrunedSingleMonth` vs.
//       `BM_PartitionScan_UnprunedAll12Months`: Static range partition pruning
//       (`1/12` partition touched vs. all 12 partitions scanned).
//     - `BM_PartitionRouting_BulkInsert_12Parts`: Multi-partition tuple routing
//       throughput (`4,800` rows/iter across 12 `RANGE` partitions).
//
//   Stage 2A — `columnar_order_by` Sort-Key Clustering & ZoneMap Pruning (64K):
//     - `BM_ColumnarOrderBy_SortedZoneMapPruned` vs.
//       `BM_ColumnarOrderBy_UnsortedPaxScan` vs.
//       `BM_ColumnarOrderBy_RowStoreSeqScan`: Selective ~1.5% time-window
//       aggregation over 65,536 rows (8 RowGroups / 16 Mini-Blocks) comparing
//       clustered `columnar_order_by = 'ts, host_id'` PAX vs. unclustered PAX
//       vs. RocksDB row store (`enable_columnar_scan = off`).
//
//   Stage 2B — `TIERED` Hot/Cold Storage (40K Rows):
//     - `BM_TieredCold_AnalyticalScan_Pax` vs.
//       `BM_TieredHot_AnalyticalScan_RowStore`: Analytical aggregation on a
//       sealed authoritative `COLD` PAX partition vs. an identical `HOT`
//       RocksDB row-store partition.
//     - `BM_TieredCold_PointLookup_PkBloom`: Point PK lookup against a sealed
//       `COLD` partition accelerated by lazy `PaxPkBloomFilter`.
//     - `BM_TieredCold_OverlayScan_With500Patches`: Cold PAX scan transparently
//       merging 500 live `UPDATE`/`DELETE` patches from `S_patch`.
//
//   Stage 2C — `APPEND_ONLY` (`USING pax`) Ingest & Three-Layer Scan (16K–64K):
//     - `BM_Ingest_AppendOnly_DirectPax_16K` vs.
//       `BM_Ingest_HeapWithReplica_16K`: Bulk 16,384-row `INSERT ... SELECT`
//       direct to `.pax` (zero `cf_data` write) vs. Heap + `columnar_mode = 'replica'`.
//     - `BM_Ingest_AppendOnly_OltpStage_10Rows`: Low-latency 10-row OLTP
//       micro-batch insert into `APPEND_ONLY` `S_stage`.
//     - `BM_Scan_AppendOnly_PurePax_64K` vs.
//       `BM_Scan_AppendOnly_ThreeLayerWithStage_64K`: Analytical `GROUP BY`
//       scan over 65,536 compacted PAX rows vs. 65,536 PAX + 1,000 `S_stage`
//       rows fused via three-layer `ColumnarScanSession::OpenAppendOnly()`.
// =============================================================================

#include <benchmark/benchmark.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>

#include <fmt/format.h>

#include "catalog/catalog.hpp"
#include "common/base/config.hpp"
#include "common/obs/logging.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

constexpr int kPartMonths = 12;
constexpr int kPartRowsPerMonth = 4000;  // 48,000 total rows across 12 months
constexpr int kPartRouteBatchRows = 4800;
constexpr int kOrderByRowCount = 65536;  // 8 RowGroups (8,192) = 16 Mini-Blocks
constexpr int kTieredRowCount = 40000;
constexpr int kTieredPatchCount = 500;
constexpr int kBulkIngestRows = 16384;
constexpr int kAppendOnlyScanRows = 65536;
constexpr int kAppendOnlyStageRows = 1000;

void EnsureErrorLoggingOnce() {
  static const bool kInit = []() {
    LogConfig log_cfg;
    log_cfg.level = "error";
    (void)InitLogging(log_cfg);
    return true;
  }();
  (void)kInit;
}

void MustExec(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  if (!res.ok()) {
    std::fprintf(stderr,
                 "[bench_partition_columnar] SQL failed: %s\n  error: %s\n",
                 std::string(sql).c_str(), res.status().message().c_str());
    std::abort();
  }
}

[[nodiscard]] int64_t QueryScalarInt8(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  if (!res.ok() || res.value().empty() || res.value().back().rows.empty()) {
    std::fprintf(stderr, "[bench_partition_columnar] query failed: %s\n",
                 std::string(sql).c_str());
    std::abort();
  }
  return res.value().back().rows[0][0].GetInt8();
}

[[nodiscard]] std::string ExplainText(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  if (!res.ok() || res.value().empty()) {
    std::fprintf(stderr, "[bench_partition_columnar] EXPLAIN failed: %s\n",
                 std::string(sql).c_str());
    std::abort();
  }
  std::string out;
  for (const auto& row : res.value().back().rows) {
    if (!row.empty()) {
      out += row[0].GetText();
      out.push_back('\n');
    }
  }
  return out;
}

void AssertPlanContains(Session* sess, std::string_view explain_sql,
                        std::string_view needle) {
  const std::string plan = ExplainText(sess, explain_sql);
  if (plan.find(needle) == std::string::npos) {
    std::fprintf(stderr,
                 "[bench_partition_columnar] expected '%.*s' in plan for:\n"
                 "%.*s\nActual plan:\n%s\n",
                 static_cast<int>(needle.size()), needle.data(),
                 static_cast<int>(explain_sql.size()), explain_sql.data(),
                 plan.c_str());
    std::abort();
  }
}

// =============================================================================
// Shared Embedded Benchmark Fixture (Constructed Once Across All Suites)
// =============================================================================

struct PartitionColumnarBenchEnv {
  fs::path data_dir;
  std::unique_ptr<Database> db;

  // Verified reference counts checked during setup to catch silent regressions.
  int64_t expected_part_single_month_cnt = 0;
  int64_t expected_part_all_months_cnt = 0;
  int64_t expected_orderby_window_cnt = 0;
  int64_t expected_tiered_cold_cnt = 0;
  int64_t expected_tiered_patched_cnt = 0;
  int64_t expected_ao_pure_cnt = 0;
  int64_t expected_ao_stage_cnt = 0;

  // Disk-footprint counters sampled during setup for benchmark reporting.
  int64_t tiered_cold_pax_bytes = 0;
  int64_t ao_pure_pax_bytes = 0;

  PartitionColumnarBenchEnv() {
    EnsureErrorLoggingOnce();

    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    data_dir = fs::temp_directory_path() /
               ("rocksql_bench_partition_columnar_" + std::to_string(nonce));
    std::error_code ec;
    fs::remove_all(data_dir, ec);

    DbConfig cfg;
    cfg.data_dir = data_dir.string();
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;
    cfg.partition_maintenance_interval_ms = 0;
    cfg.append_only_maintenance_interval_ms = 0;
    cfg.block_cache_bytes = 128ULL * 1024ULL * 1024ULL;

    auto open_res = Database::Open(cfg);
    if (!open_res.ok()) {
      std::fprintf(stderr,
                   "[bench_partition_columnar] Database::Open failed: %s\n",
                   open_res.status().message().c_str());
      std::abort();
    }
    db = std::move(open_res).value();
    auto sess = db->CreateSession();

    // -------------------------------------------------------------------------
    // 1. Stage 1A / 1B: 12-Month Range-Partitioned Tables (Scan & Routing)
    // -------------------------------------------------------------------------
    MustExec(sess.get(),
             "CREATE TABLE orders_12m ("
             "  order_id BIGINT NOT NULL,"
             "  day_idx  INT    NOT NULL,"
             "  region   INT    NOT NULL,"
             "  amount   DOUBLE PRECISION NOT NULL,"
             "  PRIMARY KEY (order_id, day_idx)"
             ") PARTITION BY RANGE (day_idx)");
    for (int m = 0; m < kPartMonths; ++m) {
      MustExec(sess.get(),
               fmt::format("CREATE TABLE orders_12m_p{:02d} PARTITION OF "
                           "orders_12m FOR VALUES FROM ({}) TO ({})",
                           m, m * 30, (m + 1) * 30));
    }
    MustExec(sess.get(),
             fmt::format("INSERT INTO orders_12m "
                         "SELECT g, (g % 360), (g % 8), ((g % 1000) * 1.25) "
                         "FROM generate_series(1, {}) AS g",
                         kPartMonths * kPartRowsPerMonth));

    // Separate partitioned sink for routing throughput benchmark (`TRUNCATE`d
    // between iterations).
    MustExec(sess.get(),
             "CREATE TABLE route_sink ("
             "  id      BIGINT NOT NULL,"
             "  day_idx INT    NOT NULL,"
             "  val     DOUBLE PRECISION NOT NULL"
             ") PARTITION BY RANGE (day_idx)");
    for (int m = 0; m < kPartMonths; ++m) {
      MustExec(sess.get(),
               fmt::format("CREATE TABLE route_sink_p{:02d} PARTITION OF "
                           "route_sink FOR VALUES FROM ({}) TO ({})",
                           m, m * 30, (m + 1) * 30));
    }

    // -------------------------------------------------------------------------
    // 2. Stage 2A: `columnar_order_by` Sort-Key Clustering & ZoneMap Pruning
    // -------------------------------------------------------------------------
    MustExec(sess.get(),
             "CREATE TABLE events_unsorted ("
             "  id      INT PRIMARY KEY,"
             "  ts      BIGINT NOT NULL,"
             "  host_id INT    NOT NULL,"
             "  latency DOUBLE PRECISION NOT NULL,"
             "  code    INT    NOT NULL,"
             "  tag     TEXT   NOT NULL"
             ") WITH (columnar_mode = 'replica')");
    MustExec(sess.get(),
             "CREATE TABLE events_sorted ("
             "  id      INT PRIMARY KEY,"
             "  ts      BIGINT NOT NULL,"
             "  host_id INT    NOT NULL,"
             "  latency DOUBLE PRECISION NOT NULL,"
             "  code    INT    NOT NULL,"
             "  tag     TEXT   NOT NULL"
             ") WITH (columnar_mode = 'replica', columnar_order_by = 'ts, "
             "host_id')");

    // Insert 65,536 rows in scrambled timestamp order (`(g * 19997) % 65536`)
    // so unclustered segments span the full `[0, 65535]` range in every block
    // while `columnar_order_by = 'ts, host_id'` clusters timestamps cleanly.
    MustExec(sess.get(),
             fmt::format("INSERT INTO events_unsorted "
                         "SELECT g, ((g * 19997) % {})::BIGINT, (g % 64), "
                         "       ((g % 500) / 10.0), (g % 5), "
                         "       'svc_' || (g % 32)::TEXT "
                         "FROM generate_series(1, {}) AS g",
                         kOrderByRowCount, kOrderByRowCount));
    MustExec(sess.get(),
             "INSERT INTO events_sorted SELECT * FROM events_unsorted");

    // -------------------------------------------------------------------------
    // 3. Stage 2B: `TIERED` Hot vs. Cold Partition, PK Bloom & Patch Overlay
    // -------------------------------------------------------------------------
    MustExec(sess.get(),
             "CREATE TABLE tiered_bench ("
             "  id      BIGINT NOT NULL,"
             "  bucket  INT    NOT NULL,"
             "  metric  DOUBLE PRECISION NOT NULL,"
             "  host_id INT    NOT NULL,"
             "  PRIMARY KEY (id, bucket)"
             ") PARTITION BY RANGE (bucket) "
             "WITH (columnar_mode = 'tiered', columnar_order_by = 'id')");
    MustExec(sess.get(),
             "CREATE TABLE tiered_cold_clean PARTITION OF tiered_bench "
             "FOR VALUES FROM (0) TO (10)");
    MustExec(sess.get(),
             "CREATE TABLE tiered_hot_clean PARTITION OF tiered_bench "
             "FOR VALUES FROM (10) TO (20)");
    MustExec(sess.get(),
             "CREATE TABLE tiered_cold_patched PARTITION OF tiered_bench "
             "FOR VALUES FROM (20) TO (30)");

    MustExec(sess.get(),
             fmt::format("INSERT INTO tiered_bench "
                         "SELECT g, 5, ((g % 1000) * 0.5), (g % 32) "
                         "FROM generate_series(1, {}) AS g",
                         kTieredRowCount));
    MustExec(sess.get(),
             fmt::format("INSERT INTO tiered_bench "
                         "SELECT g, 15, ((g % 1000) * 0.5), (g % 32) "
                         "FROM generate_series(1, {}) AS g",
                         kTieredRowCount));
    MustExec(sess.get(),
             fmt::format("INSERT INTO tiered_bench "
                         "SELECT g, 25, ((g % 1000) * 0.5), (g % 32) "
                         "FROM generate_series(1, {}) AS g",
                         kTieredRowCount));

    // Seal `tiered_cold_clean` and `tiered_cold_patched` to authoritative PAX.
    MustExec(sess.get(),
             "ALTER TABLE tiered_cold_clean SET (columnar_tier = 'cold')");
    MustExec(sess.get(),
             "ALTER TABLE tiered_cold_patched SET (columnar_tier = 'cold')");

    // Inject 500 live OLTP mutations (`250 UPDATE + 250 DELETE`) into
    // `tiered_cold_patched`'s `S_patch` overlay.
    MustExec(
        sess.get(),
        fmt::format("UPDATE tiered_cold_patched SET metric = metric + 10.0 "
                    "WHERE id <= {}",
                    kTieredPatchCount / 2));
    MustExec(sess.get(), fmt::format("DELETE FROM tiered_cold_patched "
                                     "WHERE id > {} AND id <= {}",
                                     kTieredPatchCount / 2, kTieredPatchCount));

    // Warm lazy `PaxPkBloomFilter` once outside timed PK-lookup iterations.
    (void)QueryScalarInt8(sess.get(),
                          "SELECT COUNT(*) FROM tiered_cold_clean WHERE id = "
                          "12345 AND bucket = 5");

    // -------------------------------------------------------------------------
    // 4. Stage 2C: `APPEND_ONLY` (`USING pax`) Scan & Dual-Path Ingest Tables
    // -------------------------------------------------------------------------
    MustExec(sess.get(),
             "CREATE TABLE ao_scan_pure ("
             "  ts      BIGINT NOT NULL,"
             "  host_id INT    NOT NULL,"
             "  status  INT    NOT NULL,"
             "  bytes   BIGINT NOT NULL,"
             "  msg     TEXT   NOT NULL"
             ") USING pax WITH (columnar_order_by = 'ts, host_id')");
    MustExec(sess.get(),
             fmt::format("INSERT INTO ao_scan_pure "
                         "SELECT g, (g % 64), (g % 5), ((g % 4096) * 8), "
                         "       'ao_msg_' || (g % 32)::TEXT "
                         "FROM generate_series(1, {}) AS g",
                         kAppendOnlyScanRows));

    MustExec(sess.get(),
             "CREATE TABLE ao_scan_with_stage ("
             "  ts      BIGINT NOT NULL,"
             "  host_id INT    NOT NULL,"
             "  status  INT    NOT NULL,"
             "  bytes   BIGINT NOT NULL,"
             "  msg     TEXT   NOT NULL"
             ") USING pax WITH (columnar_order_by = 'ts, host_id')");
    // Direct-to-PAX bulk load (65,536 rows -> `L_pax`).
    MustExec(sess.get(),
             "INSERT INTO ao_scan_with_stage SELECT * FROM ao_scan_pure");
    // Small OLTP insert (1,000 rows < 4,096 -> stays in `S_stage`).
    MustExec(sess.get(),
             fmt::format("INSERT INTO ao_scan_with_stage "
                         "SELECT {} + g, (g % 64), (g % 5), ((g % 4096) * 8), "
                         "       'stage_msg_' || (g % 32)::TEXT "
                         "FROM generate_series(1, {}) AS g",
                         kAppendOnlyScanRows, kAppendOnlyStageRows));

    // Dedicated ingest-sink tables (`TRUNCATE`d outside benchmark timing).
    MustExec(sess.get(),
             "CREATE TABLE ingest_ao_sink ("
             "  ts      BIGINT NOT NULL,"
             "  host_id INT    NOT NULL,"
             "  val     DOUBLE PRECISION NOT NULL,"
             "  tag     TEXT   NOT NULL"
             ") USING pax WITH (columnar_order_by = 'ts')");
    MustExec(sess.get(),
             "CREATE TABLE ingest_replica_sink ("
             "  id      BIGINT PRIMARY KEY,"
             "  ts      BIGINT NOT NULL,"
             "  host_id INT    NOT NULL,"
             "  val     DOUBLE PRECISION NOT NULL,"
             "  tag     TEXT   NOT NULL"
             ") WITH (columnar_mode = 'replica', columnar_order_by = 'ts')");
    MustExec(sess.get(),
             "CREATE TABLE ingest_stage_sink ("
             "  ts      BIGINT NOT NULL,"
             "  host_id INT    NOT NULL,"
             "  val     DOUBLE PRECISION NOT NULL"
             ") USING pax");

    // Flush `REPLICA` tables & run `ANALYZE` so CBO stats are exact.
    if (Status st = db->FlushSidecar(SidecarKind::COLUMNAR_REPLICA); !st.ok()) {
      std::fprintf(stderr,
                   "[bench_partition_columnar] FlushSidecar(COLUMNAR_REPLICA) "
                   "failed: %s\n",
                   st.message().c_str());
      std::abort();
    }
    MustExec(sess.get(), "VACUUM events_unsorted");
    MustExec(sess.get(), "VACUUM events_sorted");
    MustExec(sess.get(), "VACUUM ao_scan_pure");
    MustExec(sess.get(), "ANALYZE");

    // -------------------------------------------------------------------------
    // Verify Physical Plans & Expected Row Counts Once at Startup
    // -------------------------------------------------------------------------
    AssertPlanContains(sess.get(),
                       "EXPLAIN SELECT COUNT(*), SUM(amount) FROM orders_12m "
                       "WHERE day_idx >= 120 AND day_idx < 150",
                       "orders_12m_p04");
    AssertPlanContains(sess.get(),
                       "EXPLAIN SELECT COUNT(*), SUM(amount) FROM orders_12m "
                       "WHERE region = 3",
                       "PartitionAppend");
    AssertPlanContains(
        sess.get(),
        "EXPLAIN SELECT COUNT(*), AVG(latency) FROM events_sorted "
        "WHERE ts >= 20000 AND ts < 21000",
        "ColumnarScan");
    AssertPlanContains(
        sess.get(),
        "EXPLAIN SELECT COUNT(*), SUM(metric) FROM tiered_cold_clean",
        "ColumnarScan");
    AssertPlanContains(
        sess.get(),
        "EXPLAIN SELECT COUNT(*), SUM(metric) FROM tiered_hot_clean",
        "SeqScan");
    AssertPlanContains(
        sess.get(),
        "EXPLAIN SELECT status, COUNT(*), SUM(bytes) FROM ao_scan_with_stage "
        "GROUP BY status",
        "ColumnarScan");

    expected_part_single_month_cnt =
        QueryScalarInt8(sess.get(),
                        "SELECT COUNT(*) FROM orders_12m WHERE day_idx >= 120 "
                        "AND day_idx < 150");
    expected_part_all_months_cnt = QueryScalarInt8(
        sess.get(), "SELECT COUNT(*) FROM orders_12m WHERE region = 3");
    expected_orderby_window_cnt = QueryScalarInt8(
        sess.get(),
        "SELECT COUNT(*) FROM events_sorted WHERE ts >= 20000 AND ts < 21000");
    expected_tiered_cold_cnt =
        QueryScalarInt8(sess.get(), "SELECT COUNT(*) FROM tiered_cold_clean");
    expected_tiered_patched_cnt =
        QueryScalarInt8(sess.get(), "SELECT COUNT(*) FROM tiered_cold_patched");
    expected_ao_pure_cnt =
        QueryScalarInt8(sess.get(), "SELECT COUNT(*) FROM ao_scan_pure");
    expected_ao_stage_cnt =
        QueryScalarInt8(sess.get(), "SELECT COUNT(*) FROM ao_scan_with_stage");

    tiered_cold_pax_bytes = QueryScalarInt8(
        sess.get(),
        "SELECT pax_disk_bytes FROM pg_catalog.rocksql_columnar_tables "
        "WHERE table_name = 'tiered_cold_clean'");
    ao_pure_pax_bytes = QueryScalarInt8(
        sess.get(),
        "SELECT pax_disk_bytes FROM pg_catalog.rocksql_columnar_tables "
        "WHERE table_name = 'ao_scan_pure'");
  }

  ~PartitionColumnarBenchEnv() {
    db.reset();
    std::error_code ec;
    fs::remove_all(data_dir, ec);
  }
};

PartitionColumnarBenchEnv& GetEnv() {
  static std::unique_ptr<PartitionColumnarBenchEnv> env = []() {
    auto ptr = std::make_unique<PartitionColumnarBenchEnv>();
    std::atexit([]() { env.reset(); });
    return ptr;
  }();
  return *env;
}

// =============================================================================
// Stage 1A / 1B Benchmarks: Partition Pruning & Multi-Partition Routing
// =============================================================================

void BM_PartitionScan_PrunedSingleMonth(benchmark::State& state) {
  auto& env = GetEnv();
  auto sess = env.db->CreateSession();

  constexpr std::string_view kSql =
      "SELECT COUNT(*), SUM(amount) FROM orders_12m "
      "WHERE day_idx >= 120 AND day_idx < 150";

  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    if (cnt != env.expected_part_single_month_cnt) {
      state.SkipWithError("unexpected single-month count");
      break;
    }
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations() *
                          env.expected_part_single_month_cnt);
}
BENCHMARK(BM_PartitionScan_PrunedSingleMonth);

void BM_PartitionScan_UnprunedAll12Months(benchmark::State& state) {
  auto& env = GetEnv();
  auto sess = env.db->CreateSession();

  constexpr std::string_view kSql =
      "SELECT COUNT(*), SUM(amount) FROM orders_12m WHERE region = 3";

  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    if (cnt != env.expected_part_all_months_cnt) {
      state.SkipWithError("unexpected 12-month count");
      break;
    }
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations() * kPartMonths * kPartRowsPerMonth);
}
BENCHMARK(BM_PartitionScan_UnprunedAll12Months);

void BM_PartitionRouting_BulkInsert_12Parts(benchmark::State& state) {
  auto& env = GetEnv();
  auto sess = env.db->CreateSession();

  const std::string insert_sql = fmt::format(
      "INSERT INTO route_sink "
      "SELECT g, (g % 360), (g * 0.5) FROM generate_series(1, {}) AS g",
      kPartRouteBatchRows);

  for (auto _ : state) {
    state.PauseTiming();
    MustExec(sess.get(), "TRUNCATE TABLE route_sink");
    state.ResumeTiming();

    MustExec(sess.get(), insert_sql);
  }
  state.SetItemsProcessed(state.iterations() * kPartRouteBatchRows);
}
BENCHMARK(BM_PartitionRouting_BulkInsert_12Parts);

// =============================================================================
// Stage 2A Benchmarks: `columnar_order_by` Sort-Key ZoneMap Pruning (64K Rows)
// =============================================================================

void BM_ColumnarOrderBy_SortedZoneMapPruned(benchmark::State& state) {
  auto& env = GetEnv();
  auto sess = env.db->CreateSession();
  MustExec(sess.get(), "SET enable_columnar_scan = on");

  constexpr std::string_view kSql =
      "SELECT COUNT(*), AVG(latency) FROM events_sorted "
      "WHERE ts >= 20000 AND ts < 21000";

  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    if (cnt != env.expected_orderby_window_cnt) {
      state.SkipWithError("unexpected sorted window count");
      break;
    }
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations() * kOrderByRowCount);
}
BENCHMARK(BM_ColumnarOrderBy_SortedZoneMapPruned);

void BM_ColumnarOrderBy_UnsortedPaxScan(benchmark::State& state) {
  auto& env = GetEnv();
  auto sess = env.db->CreateSession();
  MustExec(sess.get(), "SET enable_columnar_scan = on");

  constexpr std::string_view kSql =
      "SELECT COUNT(*), AVG(latency) FROM events_unsorted "
      "WHERE ts >= 20000 AND ts < 21000";

  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    if (cnt != env.expected_orderby_window_cnt) {
      state.SkipWithError("unexpected unsorted window count");
      break;
    }
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations() * kOrderByRowCount);
}
BENCHMARK(BM_ColumnarOrderBy_UnsortedPaxScan);

void BM_ColumnarOrderBy_RowStoreSeqScan(benchmark::State& state) {
  auto& env = GetEnv();
  auto sess = env.db->CreateSession();
  MustExec(sess.get(), "SET enable_columnar_scan = off");

  constexpr std::string_view kSql =
      "SELECT COUNT(*), AVG(latency) FROM events_sorted "
      "WHERE ts >= 20000 AND ts < 21000";

  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    if (cnt != env.expected_orderby_window_cnt) {
      state.SkipWithError("unexpected row-store window count");
      break;
    }
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations() * kOrderByRowCount);
}
BENCHMARK(BM_ColumnarOrderBy_RowStoreSeqScan);

// =============================================================================
// Stage 2B Benchmarks: `TIERED` Cold PAX vs. Hot RowStore & PK Bloom / Patch
// =============================================================================

void BM_TieredCold_AnalyticalScan_Pax(benchmark::State& state) {
  auto& env = GetEnv();
  auto sess = env.db->CreateSession();

  constexpr std::string_view kSql =
      "SELECT COUNT(*), SUM(metric) FROM tiered_cold_clean";

  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    if (cnt != env.expected_tiered_cold_cnt) {
      state.SkipWithError("unexpected cold count");
      break;
    }
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations() * kTieredRowCount);
  state.counters["pax_disk_bytes"] =
      static_cast<double>(env.tiered_cold_pax_bytes);
}
BENCHMARK(BM_TieredCold_AnalyticalScan_Pax);

void BM_TieredHot_AnalyticalScan_RowStore(benchmark::State& state) {
  auto& env = GetEnv();
  auto sess = env.db->CreateSession();

  constexpr std::string_view kSql =
      "SELECT COUNT(*), SUM(metric) FROM tiered_hot_clean";

  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    if (cnt != env.expected_tiered_cold_cnt) {
      state.SkipWithError("unexpected hot count");
      break;
    }
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations() * kTieredRowCount);
}
BENCHMARK(BM_TieredHot_AnalyticalScan_RowStore);

void BM_TieredCold_PointLookup_PkBloom(benchmark::State& state) {
  auto& env = GetEnv();
  auto sess = env.db->CreateSession();

  uint64_t seq = 0;
  for (auto _ : state) {
    const int64_t target_id =
        static_cast<int64_t>((seq * 997ULL) % kTieredRowCount) + 1;
    ++seq;
    int64_t cnt = QueryScalarInt8(
        sess.get(), fmt::format("SELECT COUNT(*) FROM tiered_cold_clean "
                                "WHERE id = {} AND bucket = 5",
                                target_id));
    if (cnt != 1) {
      state.SkipWithError("unexpected PK lookup count");
      break;
    }
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_TieredCold_PointLookup_PkBloom);

void BM_TieredCold_OverlayScan_With500Patches(benchmark::State& state) {
  auto& env = GetEnv();
  auto sess = env.db->CreateSession();

  constexpr std::string_view kSql =
      "SELECT COUNT(*), SUM(metric) FROM tiered_cold_patched";

  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    if (cnt != env.expected_tiered_patched_cnt) {
      state.SkipWithError("unexpected patched cold count");
      break;
    }
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations() * kTieredRowCount);
}
BENCHMARK(BM_TieredCold_OverlayScan_With500Patches);

// =============================================================================
// Stage 2C Benchmarks: `APPEND_ONLY` (`USING pax`) Ingest & Three-Layer Scan
// =============================================================================

void BM_Ingest_AppendOnly_DirectPax_16K(benchmark::State& state) {
  auto& env = GetEnv();
  auto sess = env.db->CreateSession();

  const std::string insert_sql = fmt::format(
      "INSERT INTO ingest_ao_sink "
      "SELECT g, (g % 64), ((g % 1000) * 0.25), 'row_' || (g % 32)::TEXT "
      "FROM generate_series(1, {}) AS g",
      kBulkIngestRows);

  for (auto _ : state) {
    state.PauseTiming();
    MustExec(sess.get(), "TRUNCATE TABLE ingest_ao_sink");
    state.ResumeTiming();

    MustExec(sess.get(), insert_sql);
  }
  state.SetItemsProcessed(state.iterations() * kBulkIngestRows);
}
BENCHMARK(BM_Ingest_AppendOnly_DirectPax_16K);

void BM_Ingest_HeapWithReplica_16K(benchmark::State& state) {
  auto& env = GetEnv();
  auto sess = env.db->CreateSession();

  const std::string insert_sql = fmt::format(
      "INSERT INTO ingest_replica_sink "
      "SELECT g, g, (g % 64), ((g % 1000) * 0.25), 'row_' || (g % 32)::TEXT "
      "FROM generate_series(1, {}) AS g",
      kBulkIngestRows);

  for (auto _ : state) {
    state.PauseTiming();
    MustExec(sess.get(), "TRUNCATE TABLE ingest_replica_sink");
    state.ResumeTiming();

    MustExec(sess.get(), insert_sql);
    if (Status st = env.db->FlushSidecar(SidecarKind::COLUMNAR_REPLICA);
        !st.ok()) {
      state.SkipWithError("FlushSidecar(COLUMNAR_REPLICA) failed");
      break;
    }
  }
  state.SetItemsProcessed(state.iterations() * kBulkIngestRows);
}
BENCHMARK(BM_Ingest_HeapWithReplica_16K);

void BM_Ingest_AppendOnly_OltpStage_10Rows(benchmark::State& state) {
  auto& env = GetEnv();
  auto sess = env.db->CreateSession();
  MustExec(sess.get(), "TRUNCATE TABLE ingest_stage_sink");

  constexpr std::string_view kSql =
      "INSERT INTO ingest_stage_sink VALUES "
      "(1, 1, 1.0), (2, 2, 2.0), (3, 3, 3.0), (4, 4, 4.0), (5, 5, 5.0), "
      "(6, 6, 6.0), (7, 7, 7.0), (8, 8, 8.0), (9, 9, 9.0), (10, 10, 10.0)";

  uint64_t iter_count = 0;
  for (auto _ : state) {
    if ((iter_count % 500u) == 0u && iter_count > 0u) {
      state.PauseTiming();
      MustExec(sess.get(), "TRUNCATE TABLE ingest_stage_sink");
      state.ResumeTiming();
    }
    ++iter_count;
    MustExec(sess.get(), kSql);
  }
  state.SetItemsProcessed(state.iterations() * 10);
}
BENCHMARK(BM_Ingest_AppendOnly_OltpStage_10Rows);

void BM_Scan_AppendOnly_PurePax_64K(benchmark::State& state) {
  auto& env = GetEnv();
  auto sess = env.db->CreateSession();

  constexpr std::string_view kSql =
      "SELECT COUNT(*), SUM(bytes) FROM ao_scan_pure";

  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    if (cnt != env.expected_ao_pure_cnt) {
      state.SkipWithError("unexpected pure PAX count");
      break;
    }
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations() * kAppendOnlyScanRows);
  state.counters["pax_disk_bytes"] = static_cast<double>(env.ao_pure_pax_bytes);
}
BENCHMARK(BM_Scan_AppendOnly_PurePax_64K);

void BM_Scan_AppendOnly_ThreeLayerWithStage_64K(benchmark::State& state) {
  auto& env = GetEnv();
  auto sess = env.db->CreateSession();

  constexpr std::string_view kSql =
      "SELECT COUNT(*), SUM(bytes) FROM ao_scan_with_stage";

  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    if (cnt != env.expected_ao_stage_cnt) {
      state.SkipWithError("unexpected three-layer scan count");
      break;
    }
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations() *
                          (kAppendOnlyScanRows + kAppendOnlyStageRows));
}
BENCHMARK(BM_Scan_AppendOnly_ThreeLayerWithStage_64K);

}  // namespace
}  // namespace rocksql
