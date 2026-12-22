// =============================================================================
// benchmarks/micro/bench_kv.cpp — Low-Latency Embedded & Unified-PG KV Bench
// =============================================================================
//
// End-to-end Google Benchmark suite measuring RockSQL's non-MVCC `cf_kv` KV
// engine across embedded C++ calls, Extended Protocol cached `KvDirectPlan`,
// Simple Query post-parse `KvDirectPlan`, and an apples-to-apples MVCC SQL
// `PointExecutor` PK lookup baseline:
//   1. `BM_Kv_Embedded_Get_Hot`                  — warm block-cache point Get
//   2. `BM_Kv_Embedded_Get_Miss_Bloom`           — 14-bit Bloom negative Get
//   3. `BM_Kv_Embedded_Put_NoSync`               — non-fsync Put
//   4. `BM_Kv_Embedded_Put_SyncWal`              — WAL-fsync durable Put
//   5. `BM_Kv_Embedded_MultiGet_64`              — batched 64-key MultiGet
//   6. `BM_Kv_Embedded_IncrBy`                   — stripe-locked atomic RMW
//   7. `BM_Kv_Embedded_Cas`                      — stripe-locked atomic CAS
//   8. `BM_Kv_PgExtended_DirectGet`              — Extended cached KvDirectPlan
//   9. `BM_Kv_PgSimple_DirectGet`                — Simple Query KvDirectPlan
//  10. `BM_Kv_PgExtended_SqlPointSelect_Baseline`— MVCC SQL PK lookup baseline
// =============================================================================

#include <benchmark/benchmark.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/config.hpp"
#include "common/obs/logging.hpp"
#include "common/types/value.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/kv_store.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

constexpr size_t kNumHotKeys = 10000;

void MustExec(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  if (!res.ok()) {
    std::fprintf(stderr, "Benchmark SQL failed: %.*s\n  error: %s\n",
                 static_cast<int>(sql.size()), sql.data(),
                 res.status().message().c_str());
    std::abort();
  }
}

struct KvBenchFixture {
  fs::path dir;
  std::unique_ptr<Database> db;
  std::unique_ptr<Session> sess;
  std::vector<std::string> hot_keys;
  std::vector<std::string> miss_keys;
  std::vector<std::string_view> mget_batch_64;
  std::vector<Value> hot_key_vals;
  Value ns_val = Value::MakeText("bench");
  std::string payload_64b;

  KvBenchFixture() {
    LogConfig log_cfg;
    log_cfg.level = "error";
    (void)InitLogging(log_cfg);

    dir = fs::temp_directory_path() /
          ("rocksql_bench_kv_" + std::to_string(getpid()));
    std::error_code ec;
    fs::remove_all(dir, ec);

    DbConfig cfg;
    cfg.data_dir = dir.string();
    cfg.sync_wal = false;
    cfg.kv_sync_wal = false;
    cfg.gc_interval_ms = 0;

    auto open_res = Database::Open(cfg);
    if (!open_res.ok()) {
      std::fprintf(stderr, "Database::Open failed: %s\n",
                   open_res.status().message().c_str());
      std::abort();
    }
    db = std::move(open_res).value();
    sess = db->CreateSession();

    payload_64b.assign(64, 'v');
    hot_keys.reserve(kNumHotKeys);
    miss_keys.reserve(kNumHotKeys);
    hot_key_vals.reserve(kNumHotKeys);

    // Seed 10,000 hot keys in `cf_kv` and compact into an SST so Bloom filters
    // and 4 KiB data blocks reflect realistic steady-state serving.
    std::vector<std::pair<std::string_view, std::string_view>> batch;
    batch.reserve(1000);
    for (size_t i = 0; i < kNumHotKeys; ++i) {
      char kbuf[32];
      std::snprintf(kbuf, sizeof(kbuf), "k%06zu", i);
      hot_keys.emplace_back(kbuf);
      hot_key_vals.push_back(Value::MakeText(hot_keys.back()));

      char mbuf[32];
      std::snprintf(mbuf, sizeof(mbuf), "miss%06zu", i);
      miss_keys.emplace_back(mbuf);
    }

    for (size_t i = 0; i < kNumHotKeys; ++i) {
      batch.emplace_back(hot_keys[i], payload_64b);
      if (batch.size() == 1000u) {
        auto st = db->kv()->MultiPut("bench", batch);
        if (!st.ok()) {
          std::abort();
        }
        batch.clear();
      }
    }
    (void)db->kv()->Compact();

    // Pre-warm the block cache across all 10,000 hot keys.
    for (const std::string& k : hot_keys) {
      auto r = db->kv()->Get("bench", k);
      if (!r.ok() || !r.value().has_value()) {
        std::abort();
      }
    }

    mget_batch_64.reserve(64);
    for (size_t i = 0; i < 64u; ++i) {
      mget_batch_64.emplace_back(hot_keys[i * 150u]);
    }

    // Initialize counter and CAS keys.
    (void)db->kv()->Put("bench", "cas_key", "v0");

    // Seed an identical 10,000-row SQL PK table for apples-to-apples baseline.
    MustExec(sess.get(),
             "CREATE TABLE kv_sql_baseline ("
             "  k TEXT PRIMARY KEY,"
             "  v TEXT NOT NULL"
             ")");
    MustExec(sess.get(),
             "INSERT INTO kv_sql_baseline "
             "SELECT 'k' || lpad(g::text, 6, '0'), repeat('v', 64) "
             "FROM generate_series(0, 9999) AS g");

    // Pre-parse Extended Protocol statements (both KV Direct and SQL PK).
    if (!sess->Parse("ext_kv_get", "SELECT rocksql_kv_get($1, $2)", {}).ok()) {
      std::abort();
    }
    if (!sess->Parse("ext_sql_get",
                     "SELECT v FROM kv_sql_baseline WHERE k = $1", {})
             .ok()) {
      std::abort();
    }

    // Warm up both prepared statements once before timing.
    for (int i = 0; i < 8; ++i) {
      (void)sess->BindValues("", "ext_kv_get", {ns_val, hot_key_vals[i]});
      (void)sess->ExecutePortal("", 0);
      (void)sess->ClosePortal("");

      (void)sess->BindValues("", "ext_sql_get", {hot_key_vals[i]});
      (void)sess->ExecutePortal("", 0);
      (void)sess->ClosePortal("");
    }
  }

  ~KvBenchFixture() {
    sess.reset();
    db.reset();
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

KvBenchFixture& GetFixture() {
  static KvBenchFixture fixture;
  return fixture;
}

void BM_Kv_Embedded_Get_Hot(benchmark::State& state) {
  auto& fx = GetFixture();
  KvStore* kv = fx.db->kv();
  size_t idx = 0;
  for (auto _ : state) {
    auto res = kv->Get("bench", fx.hot_keys[idx % kNumHotKeys]);
    benchmark::DoNotOptimize(res);
    ++idx;
  }
  state.SetItemsProcessed(state.iterations());
}

void BM_Kv_Embedded_Get_Miss_Bloom(benchmark::State& state) {
  auto& fx = GetFixture();
  KvStore* kv = fx.db->kv();
  size_t idx = 0;
  for (auto _ : state) {
    auto res = kv->Get("bench", fx.miss_keys[idx % kNumHotKeys]);
    benchmark::DoNotOptimize(res);
    ++idx;
  }
  state.SetItemsProcessed(state.iterations());
}

void BM_Kv_Embedded_Put_NoSync(benchmark::State& state) {
  auto& fx = GetFixture();
  KvStore* kv = fx.db->kv();
  KvWriteOptions opts;
  opts.sync_wal = false;
  size_t idx = 0;
  for (auto _ : state) {
    auto res = kv->Put("bench_w", fx.hot_keys[idx % kNumHotKeys],
                       fx.payload_64b, opts);
    benchmark::DoNotOptimize(res);
    ++idx;
  }
  state.SetItemsProcessed(state.iterations());
}

void BM_Kv_Embedded_Put_SyncWal(benchmark::State& state) {
  auto& fx = GetFixture();
  KvStore* kv = fx.db->kv();
  KvWriteOptions opts;
  opts.sync_wal = true;
  size_t idx = 0;
  for (auto _ : state) {
    auto res = kv->Put("bench_sync", fx.hot_keys[idx % kNumHotKeys],
                       fx.payload_64b, opts);
    benchmark::DoNotOptimize(res);
    ++idx;
  }
  state.SetItemsProcessed(state.iterations());
}

void BM_Kv_Embedded_MultiGet_64(benchmark::State& state) {
  auto& fx = GetFixture();
  KvStore* kv = fx.db->kv();
  for (auto _ : state) {
    auto res = kv->MultiGet("bench", fx.mget_batch_64);
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations() * 64);
}

void BM_Kv_Embedded_IncrBy(benchmark::State& state) {
  auto& fx = GetFixture();
  KvStore* kv = fx.db->kv();
  for (auto _ : state) {
    auto res = kv->IncrBy("bench", "hot_counter", 1);
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations());
}

void BM_Kv_Embedded_Cas(benchmark::State& state) {
  auto& fx = GetFixture();
  KvStore* kv = fx.db->kv();
  std::string cur = "v0";
  std::string next = "v1";
  (void)kv->Put("bench", "cas_key", cur);
  for (auto _ : state) {
    auto res = kv->CompareAndSwap("bench", "cas_key", cur, next);
    benchmark::DoNotOptimize(res);
    std::swap(cur, next);
  }
  state.SetItemsProcessed(state.iterations());
}

void BM_Kv_PgExtended_DirectGet(benchmark::State& state) {
  auto& fx = GetFixture();
  Session* sess = fx.sess.get();
  std::vector<Value> params(2);
  params[0] = fx.ns_val;
  size_t idx = 0;
  for (auto _ : state) {
    params[1] = fx.hot_key_vals[idx % kNumHotKeys];
    auto b = sess->BindValues("", "ext_kv_get", params);
    auto r = sess->ExecutePortal("", 0);
    (void)sess->ClosePortal("");
    benchmark::DoNotOptimize(b);
    benchmark::DoNotOptimize(r);
    ++idx;
  }
  state.SetItemsProcessed(state.iterations());
}

void BM_Kv_PgSimple_DirectGet(benchmark::State& state) {
  auto& fx = GetFixture();
  Session* sess = fx.sess.get();
  static constexpr std::string_view kSql =
      "SELECT rocksql_kv_get('bench', 'k000042')";
  for (auto _ : state) {
    auto res = sess->Execute(kSql);
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations());
}

void BM_Kv_PgExtended_SqlPointSelect_Baseline(benchmark::State& state) {
  auto& fx = GetFixture();
  Session* sess = fx.sess.get();
  std::vector<Value> params(1);
  size_t idx = 0;
  for (auto _ : state) {
    params[0] = fx.hot_key_vals[idx % kNumHotKeys];
    auto b = sess->BindValues("", "ext_sql_get", params);
    auto r = sess->ExecutePortal("", 0);
    (void)sess->ClosePortal("");
    benchmark::DoNotOptimize(b);
    benchmark::DoNotOptimize(r);
    ++idx;
  }
  state.SetItemsProcessed(state.iterations());
}

BENCHMARK(BM_Kv_Embedded_Get_Hot)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Kv_Embedded_Get_Miss_Bloom)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Kv_Embedded_Put_NoSync)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Kv_Embedded_Put_SyncWal)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Kv_Embedded_MultiGet_64)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Kv_Embedded_IncrBy)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Kv_Embedded_Cas)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Kv_PgExtended_DirectGet)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Kv_PgSimple_DirectGet)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Kv_PgExtended_SqlPointSelect_Baseline)
    ->Unit(benchmark::kMicrosecond);

}  // namespace
}  // namespace rocksql
