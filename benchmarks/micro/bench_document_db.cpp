// =============================================================================
// benchmarks/micro/bench_document_db.cpp — Full-Stack Document DB & TOAST Bench
// =============================================================================
//
// Layer 1 Google Benchmark suite covering all five stages of RockSQL's native
// SQL document database stack (both direct engine kernels and apples-to-apples
// embedded SQL A/B comparisons):
//
//   Stage 1 — Native Binary JSONB Kernels:
//     - `BM_JsonbParseTextToBinary_1KB` / `BM_JsonbParseTextToBinary_16KB`:
//       `simdjson` On-Demand RFC 8259 ingestion into canonical Binary JSONB.
//     - `BM_JsonbBinaryGetFieldAndExtractPath`: Zero-DOM O(log N) key lookup
//       and nested path extraction.
//     - `BM_JsonbBinaryContains`: Zero-DOM `@>` containment check.
//     - `BM_JsonbBinarySetPatch`: Zero-DOM O(depth) `jsonb_set` subtree patch.
//
//   Stage 2 — Inline GIN Inverted Index (`jsonb_ops` & `jsonb_path_ops`):
//     - `BM_GinExtractKeys_JsonbOps` / `BM_GinExtractKeys_PathOps`: Zero-DOM
//       prefix-free GIN term extraction throughput.
//     - `BM_SqlGinContains_Selective_JsonbOps` vs.
//       `BM_SqlGinContains_Selective_PathOps` vs.
//       `BM_SqlSeqScanContains_Selective`: 10K-doc `@>` containment speedup.
//     - `BM_SqlGinExistsKey_JsonbOps` vs. `BM_SqlSeqScanExistsKey`: 10K-doc
//       top-level `?` key-existence speedup.
//
//   Stage 3 — SQL/JSON Path (`JSONPath`) Engine & GIN Pushdown:
//     - `BM_JsonPathCompile`: `ParseJsonPath` compilation latency.
//     - `BM_JsonPathEvalMatchDirect`: Zero-DOM `EvalJsonPathMatch` over Binary
//       JSONB with array filter predicates.
//     - `BM_SqlJsonPathMatch_GinPushdown` vs. `BM_SqlJsonPathMatch_SeqScan`:
//       End-to-end SQL `@@` predicate with GIN index pushdown vs. SeqScan.
//
//   Stage 4 — SQL/JSON Query Functions & `JSON_TABLE`:
//     - `BM_SqlJsonValueAndQuery_Batch1K`: Vectorized `JSON_VALUE`,
//       `JSON_QUERY`, and `JSON_EXISTS` extraction across 1,000 documents.
//     - `BM_SqlJsonTableLateralExpand`: `LATERAL JSON_TABLE` expanding 500
//       documents x 4 nested items (2,000 relational rows) + aggregation.
//
//   Stage 5 — TOAST + `cf_blob` Integrated BlobDB (Separation vs. Inline):
//     - `BM_ToastCodecRoundTrip_LZ4_24KB` / `BM_ToastCodecRoundTrip_ZSTD_24KB`:
//       Direct `ToastCodec` compress + decompress round-trip throughput.
//     - `BM_SqlToastMetadataScan_Toasted` vs. `BM_SqlToastMetadataScan_Inline`:
//       Projection pruning over 2,000 x 24 KB documents (zero `cf_blob` I/O).
//     - `BM_SqlToastLateMatSelective_Toasted` vs.
//       `BM_SqlToastLateMatSelective_Inline`: Two-stage late materialization
//       with batched `MultiGetBlobs` at 1% selectivity.
//     - `BM_SqlToastZeroAmpPointUpdate_Toasted` vs.
//       `BM_SqlToastZeroAmpPointUpdate_Inline`: Zero-amplification metadata
//       `UPDATE` preserving 28B external pointers verbatim vs. 24 KB rewrite.
// =============================================================================

#include <benchmark/benchmark.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "common/base/config.hpp"
#include "common/base/index_enums.hpp"
#include "common/obs/logging.hpp"
#include "common/types/jsonb_gin.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/jsonpath.hpp"
#include "common/types/value.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/toast_codec.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

constexpr int kGinDocCount = 10000;
constexpr int kToastDocCount = 2000;
constexpr size_t kToastBodyPadBytes = 24000;

constexpr std::array<std::string_view, 8> kRegions = {
    "us-east", "us-west",  "eu-west", "eu-central",
    "ap-east", "ap-south", "sa-east", "me-central",
};

constexpr std::array<std::string_view, 4> kTiers = {
    "free",
    "standard",
    "pro",
    "vip",
};

constexpr std::array<std::string_view, 6> kCities = {
    "San Francisco", "Tokyo", "Singapore", "Frankfurt", "London", "Shanghai",
};

void EnsureErrorLoggingOnce() {
  static const bool kInit = []() {
    LogConfig log_cfg;
    log_cfg.level = "error";
    (void)InitLogging(log_cfg);
    return true;
  }();
  (void)kInit;
}

// Builds a deterministic semi-compressible payload resembling realistic
// document text (repeated technical vocabulary mixed with per-row entropy) so
// LZ4/ZSTD compression ratios reflect real production JSON/TEXT workloads
// while still remaining large enough to externalize to `cf_blob` at 2 KiB.
std::string MakeRealisticLargePayload(size_t target_len, uint64_t seed) {
  static constexpr std::array<std::string_view, 16> kWords = {
      "rocksql",     "document",    "inverted",   "storage",
      "transaction", "snapshot",    "vectorized", "compaction",
      "analytics",   "checkpoint",  "projection", "predicate",
      "telemetry",   "replication", "partition",  "throughput",
  };
  static constexpr char kAlpha[] =
      "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

  std::string out;
  out.reserve(target_len + 64);
  uint64_t x = seed ^ 0x9E3779B97F4A7C15ULL;
  while (out.size() < target_len) {
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    const uint64_t h = x * 2685821657736338717ULL;
    if ((h & 3u) == 0u) {
      out.append(kWords[(h >> 4) & 15u]);
      out.push_back(' ');
    } else {
      for (int k = 0; k < 8 && out.size() < target_len; ++k) {
        out.push_back(kAlpha[(h >> (k * 6)) % 62u]);
      }
      out.push_back(' ');
    }
  }
  out.resize(target_len);
  return out;
}

// Builds a ~1 KB realistic e-commerce JSON order document.
std::string MakeOrderJsonText(int id) {
  const std::string_view region =
      kRegions[static_cast<size_t>(id) % kRegions.size()];
  const std::string_view tier =
      ((id % 20) == 0) ? "vip" : kTiers[static_cast<size_t>(id) % 3u];
  const std::string_view city =
      kCities[static_cast<size_t>(id) % kCities.size()];
  const int sku_bucket = id % 100;
  const bool has_vip_code = (id % 100) == 0;
  const int p1 = 20 + (id % 90);
  const int p2 = 50 + ((id * 7) % 120);
  const int p3 = 10 + ((id * 13) % 70);
  const int p4 = 80 + ((id * 17) % 140);
  const int total = p1 * 2 + p2 + p3 * 3 + p4;

  std::string doc = fmt::format(
      "{{\"order_id\":{},\"region\":\"{}\",\"tier\":\"{}\","
      "\"sku\":\"SKU-{:04d}\",\"total\":{}.50,"
      "\"tags\":[\"retail\",\"{}\",\"batch-{}\"],"
      "\"shipping\":{{\"carrier\":\"express\",\"address\":{{\"city\":\"{}\","
      "\"zip\":\"{:05d}\"}}}},\"items\":["
      "{{\"sku\":\"SKU-{:04d}\",\"qty\":2,\"price\":{},\"tag\":\"core\"}},"
      "{{\"sku\":\"SKU-{:04d}\",\"qty\":1,\"price\":{},\"tag\":\"flash\"}},"
      "{{\"sku\":\"SKU-{:04d}\",\"qty\":3,\"price\":{},\"tag\":\"bundle\"}},"
      "{{\"sku\":\"SKU-{:04d}\",\"qty\":1,\"price\":{},\"tag\":\"promo\"}}"
      "]",
      id, region, tier, sku_bucket, total, region, id % 25, city,
      10000 + (id % 89999), sku_bucket, p1, (sku_bucket + 1) % 100, p2,
      (sku_bucket + 2) % 100, p3, (sku_bucket + 3) % 100, p4);
  if (has_vip_code) {
    doc += fmt::format(",\"vip_code\":\"VIP-{:04d}\"", id);
  }
  doc.push_back('}');
  return doc;
}

void MustExec(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  if (!res.ok()) {
    std::fprintf(stderr, "[bench_document_db] SQL failed: %s\n  error: %s\n",
                 std::string(sql).c_str(), res.status().message().c_str());
    std::abort();
  }
}

int64_t QueryScalarInt8(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  if (!res.ok() || res.value().empty() || res.value().back().rows.empty()) {
    std::fprintf(stderr, "[bench_document_db] query failed: %s\n",
                 std::string(sql).c_str());
    std::abort();
  }
  return res.value().back().rows[0][0].GetInt8();
}

// =============================================================================
// Shared Embedded Benchmark Database Fixture (Built Once Across All Suites)
// =============================================================================

struct DocumentBenchEnv {
  fs::path data_dir;
  std::unique_ptr<Database> db;

  // Pre-encoded payloads for pure Stage 1 / Stage 2 / Stage 3 / Stage 5 kernel
  // microbenchmarks.
  std::string json_text_1kb;
  std::string json_text_16kb;
  std::string jsonb_bin_1kb;
  std::string jsonb_bin_16kb;
  std::string needle_contains_bin;
  std::string patch_val_bin;
  std::shared_ptr<const jsonpath::CompiledJsonPath> compiled_match_path;
  std::string toast_raw_24kb;

  DocumentBenchEnv() {
    EnsureErrorLoggingOnce();

    // 1. Pre-build kernel inputs.
    json_text_1kb = MakeOrderJsonText(42);
    json_text_16kb = fmt::format(
        "{{\"tag\":\"doc-16k\",\"region\":\"ap-east\",\"tier\":\"vip\","
        "\"body\":\"{}\"}}",
        MakeRealisticLargePayload(16000, 12345));

    jsonb_bin_1kb = jsonb::ParseTextToBinary(json_text_1kb).value();
    jsonb_bin_16kb = jsonb::ParseTextToBinary(json_text_16kb).value();
    needle_contains_bin =
        jsonb::ParseTextToBinary(
            R"({"region":"ap-east","shipping":{"address":{"city":"San Francisco"}}})")
            .value();
    patch_val_bin = jsonb::ParseTextToBinary(R"("priority-overnight")").value();
    compiled_match_path =
        jsonpath::ParseJsonPath(
            R"($.items[*] ? (@.price > 80 && @.tag == "flash"))")
            .value();
    toast_raw_24kb = MakeRealisticLargePayload(kToastBodyPadBytes, 98765);

    // 2. Open an isolated temporary embedded `Database` (`sync_wal = false`,
    //    `gc_interval_ms = 0`) for reproducible embedded SQL benchmarks.
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    data_dir = fs::temp_directory_path() /
               ("rocksql_bench_document_db_" + std::to_string(nonce));
    std::error_code ec;
    fs::remove_all(data_dir, ec);

    DbConfig cfg;
    cfg.data_dir = data_dir.string();
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;
    cfg.blob_file_size_bytes = 4u * 1024u * 1024u;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      std::fprintf(stderr, "[bench_document_db] Database::Open failed: %s\n",
                   db_res.status().message().c_str());
      std::abort();
    }
    db = std::move(db_res).value();

    auto sess = db->CreateSession();

    // --- Dataset A: 10,000 JSONB order docs for GIN / JSONPath / SQL/JSON ---
    MustExec(
        sess.get(),
        "CREATE TABLE orders_gin_ops (id INT PRIMARY KEY, doc JSONB NOT NULL)");
    MustExec(sess.get(),
             "CREATE TABLE orders_gin_path (id INT PRIMARY KEY, doc JSONB NOT "
             "NULL)");
    MustExec(
        sess.get(),
        "CREATE TABLE orders_no_gin (id INT PRIMARY KEY, doc JSONB NOT NULL)");

    constexpr int kBatch = 250;
    for (int base = 1; base <= kGinDocCount; base += kBatch) {
      const int end = std::min(base + kBatch - 1, kGinDocCount);
      std::string values_sql;
      values_sql.reserve(static_cast<size_t>(kBatch) * 768u);
      for (int id = base; id <= end; ++id) {
        if (id > base) {
          values_sql += ',';
        }
        values_sql +=
            fmt::format("({},'{}'::jsonb)", id, MakeOrderJsonText(id));
      }
      MustExec(sess.get(), "INSERT INTO orders_gin_ops VALUES " + values_sql);
      MustExec(sess.get(), "INSERT INTO orders_gin_path VALUES " + values_sql);
      MustExec(sess.get(), "INSERT INTO orders_no_gin VALUES " + values_sql);
    }

    MustExec(
        sess.get(),
        "CREATE INDEX idx_orders_gin_ops ON orders_gin_ops USING gin (doc)");
    MustExec(sess.get(),
             "CREATE INDEX idx_orders_gin_path ON orders_gin_path "
             "USING gin (doc jsonb_path_ops)");
    MustExec(sess.get(), "ANALYZE orders_gin_ops");
    MustExec(sess.get(), "ANALYZE orders_gin_path");
    MustExec(sess.get(), "ANALYZE orders_no_gin");

    // --- Dataset B: 2,000 x 24 KB large JSONB docs (TOAST vs. Inline) -------
    MustExec(sess.get(),
             "CREATE TABLE docs_toast_lz4 ("
             "  id INT PRIMARY KEY,"
             "  status TEXT NOT NULL,"
             "  score INT NOT NULL,"
             "  doc JSONB NOT NULL"
             ") WITH (toast_threshold = 2048, toast_compression = 'lz4')");
    MustExec(sess.get(),
             "CREATE TABLE docs_inline ("
             "  id INT PRIMARY KEY,"
             "  status TEXT NOT NULL,"
             "  score INT NOT NULL,"
             "  doc JSONB NOT NULL"
             ") WITH (toast_threshold = 0, toast_compression = 'none')");

    // Reuse 16 distinct realistic 24 KB bodies across 2,000 rows so setup
    // finishes in < 1 second while exercising real externalization + LZ4.
    std::array<std::string, 16> large_bodies;
    for (size_t k = 0; k < large_bodies.size(); ++k) {
      large_bodies[k] = MakeRealisticLargePayload(kToastBodyPadBytes, 5000 + k);
    }

    constexpr int kToastBatch = 50;
    for (int base = 1; base <= kToastDocCount; base += kToastBatch) {
      const int end = std::min(base + kToastBatch - 1, kToastDocCount);
      std::string values_sql;
      values_sql.reserve(static_cast<size_t>(kToastBatch) *
                         (kToastBodyPadBytes + 128u));
      for (int id = base; id <= end; ++id) {
        if (id > base) {
          values_sql += ',';
        }
        const std::string_view status =
            ((id % 100) == 0) ? "rare" : (((id % 4) == 0) ? "hot" : "warm");
        values_sql += fmt::format(
            "({},'{}',{},'{{\"tag\":\"doc-{}\",\"body\":\"{}\"}}'::jsonb)", id,
            status, id % 1000, id, large_bodies[static_cast<size_t>(id) & 15u]);
      }
      MustExec(sess.get(), "INSERT INTO docs_toast_lz4 VALUES " + values_sql);
      MustExec(sess.get(), "INSERT INTO docs_inline VALUES " + values_sql);
    }

    MustExec(sess.get(), "ANALYZE docs_toast_lz4");
    MustExec(sess.get(), "ANALYZE docs_inline");
  }

  ~DocumentBenchEnv() {
    db.reset();
    std::error_code ec;
    fs::remove_all(data_dir, ec);
  }
};

DocumentBenchEnv& Env() {
  static DocumentBenchEnv env;
  return env;
}

// =============================================================================
// Stage 1: Native Binary JSONB Kernels
// =============================================================================

void BM_JsonbParseTextToBinary_1KB(benchmark::State& state) {
  const std::string& src = Env().json_text_1kb;
  for (auto _ : state) {
    auto res = jsonb::ParseTextToBinary(src);
    benchmark::DoNotOptimize(res);
  }
  state.SetBytesProcessed(state.iterations() *
                          static_cast<int64_t>(src.size()));
}
BENCHMARK(BM_JsonbParseTextToBinary_1KB);

void BM_JsonbParseTextToBinary_16KB(benchmark::State& state) {
  const std::string& src = Env().json_text_16kb;
  for (auto _ : state) {
    auto res = jsonb::ParseTextToBinary(src);
    benchmark::DoNotOptimize(res);
  }
  state.SetBytesProcessed(state.iterations() *
                          static_cast<int64_t>(src.size()));
}
BENCHMARK(BM_JsonbParseTextToBinary_16KB);

void BM_JsonbBinaryGetFieldAndExtractPath(benchmark::State& state) {
  const std::string& bin = Env().jsonb_bin_1kb;
  const std::vector<std::string> path = {"shipping", "address", "city"};
  for (auto _ : state) {
    auto top = jsonb::BinaryGetField(bin, "tier");
    auto nested = jsonb::BinaryExtractPath(bin, path);
    benchmark::DoNotOptimize(top);
    benchmark::DoNotOptimize(nested);
  }
  state.SetItemsProcessed(state.iterations() * 2);
}
BENCHMARK(BM_JsonbBinaryGetFieldAndExtractPath);

void BM_JsonbBinaryContains(benchmark::State& state) {
  const std::string& lhs = Env().jsonb_bin_1kb;
  const std::string& rhs = Env().needle_contains_bin;
  for (auto _ : state) {
    bool ok = jsonb::BinaryContains(lhs, rhs);
    benchmark::DoNotOptimize(ok);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_JsonbBinaryContains);

void BM_JsonbBinarySetPatch(benchmark::State& state) {
  const std::string& bin = Env().jsonb_bin_1kb;
  const std::vector<std::string> path = {"shipping", "carrier"};
  const std::string& val = Env().patch_val_bin;
  for (auto _ : state) {
    auto patched = jsonb::BinaryJsonbSet(bin, path, val, /*create=*/true);
    benchmark::DoNotOptimize(patched);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_JsonbBinarySetPatch);

// =============================================================================
// Stage 2: GIN Inverted Index (`jsonb_ops` & `jsonb_path_ops`) vs. SeqScan
// =============================================================================

void BM_GinExtractKeys_JsonbOps(benchmark::State& state) {
  const std::string& bin = Env().jsonb_bin_1kb;
  std::vector<std::string> keys;
  for (auto _ : state) {
    keys.clear();
    jsonb::ExtractGinKeys(GinOpClassKind::JSONB_OPS, bin, &keys);
    benchmark::DoNotOptimize(keys.size());
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_GinExtractKeys_JsonbOps);

void BM_GinExtractKeys_PathOps(benchmark::State& state) {
  const std::string& bin = Env().jsonb_bin_1kb;
  std::vector<std::string> keys;
  for (auto _ : state) {
    keys.clear();
    jsonb::ExtractGinKeys(GinOpClassKind::JSONB_PATH_OPS, bin, &keys);
    benchmark::DoNotOptimize(keys.size());
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_GinExtractKeys_PathOps);

void BM_SqlGinContains_Selective_JsonbOps(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  constexpr std::string_view kSql =
      "SELECT COUNT(*) FROM orders_gin_ops "
      "WHERE doc @> '{\"region\":\"ap-east\",\"tier\":\"vip\","
      "\"sku\":\"SKU-0020\"}'";
  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlGinContains_Selective_JsonbOps);

void BM_SqlGinContains_Selective_PathOps(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  constexpr std::string_view kSql =
      "SELECT COUNT(*) FROM orders_gin_path "
      "WHERE doc @> '{\"region\":\"ap-east\",\"tier\":\"vip\","
      "\"sku\":\"SKU-0020\"}'";
  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlGinContains_Selective_PathOps);

void BM_SqlSeqScanContains_Selective(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  constexpr std::string_view kSql =
      "SELECT COUNT(*) FROM orders_no_gin "
      "WHERE doc @> '{\"region\":\"ap-east\",\"tier\":\"vip\","
      "\"sku\":\"SKU-0020\"}'";
  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlSeqScanContains_Selective);

void BM_SqlGinExistsKey_JsonbOps(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  constexpr std::string_view kSql =
      "SELECT COUNT(*) FROM orders_gin_ops WHERE doc ? 'vip_code'";
  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlGinExistsKey_JsonbOps);

void BM_SqlGinContains_Prepared_JsonbOps(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  constexpr std::string_view kSql =
      "SELECT COUNT(*) FROM orders_gin_ops WHERE doc @> $1";
  const Value needle = Value::MakeJsonb(
      jsonb::ParseTextToBinary(
          R"({"region":"ap-east","tier":"vip","sku":"SKU-0020"})")
          .value());
  if (!sess->Parse("gin_ops_q", kSql, {}).ok()) {
    state.SkipWithError("ParseStatement failed");
    return;
  }
  // Warm up generic plan cache (6 executions triggers PG-style generic plan).
  for (int w = 0; w < 6; ++w) {
    (void)sess->BindValues("", "gin_ops_q", {needle});
    (void)sess->ExecutePortal("", 0);
  }
  for (auto _ : state) {
    (void)sess->BindValues("", "gin_ops_q", {needle});
    auto res = sess->ExecutePortal("", 0);
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlGinContains_Prepared_JsonbOps);

void BM_SqlGinContains_Prepared_PathOps(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  constexpr std::string_view kSql =
      "SELECT COUNT(*) FROM orders_gin_path WHERE doc @> $1";
  const Value needle = Value::MakeJsonb(
      jsonb::ParseTextToBinary(
          R"({"region":"ap-east","tier":"vip","sku":"SKU-0020"})")
          .value());
  if (!sess->Parse("gin_path_q", kSql, {}).ok()) {
    state.SkipWithError("ParseStatement failed");
    return;
  }
  for (int w = 0; w < 6; ++w) {
    (void)sess->BindValues("", "gin_path_q", {needle});
    (void)sess->ExecutePortal("", 0);
  }
  for (auto _ : state) {
    (void)sess->BindValues("", "gin_path_q", {needle});
    auto res = sess->ExecutePortal("", 0);
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlGinContains_Prepared_PathOps);

void BM_SqlGinExistsKey_Prepared_JsonbOps(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  constexpr std::string_view kSql =
      "SELECT COUNT(*) FROM orders_gin_ops WHERE doc ? $1";
  const Value key_val = Value::MakeText("vip_code");
  if (!sess->Parse("gin_key_q", kSql, {}).ok()) {
    state.SkipWithError("ParseStatement failed");
    return;
  }
  for (int w = 0; w < 6; ++w) {
    (void)sess->BindValues("", "gin_key_q", {key_val});
    (void)sess->ExecutePortal("", 0);
  }
  for (auto _ : state) {
    (void)sess->BindValues("", "gin_key_q", {key_val});
    auto res = sess->ExecutePortal("", 0);
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlGinExistsKey_Prepared_JsonbOps);

void BM_SqlSeqScanExistsKey(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  constexpr std::string_view kSql =
      "SELECT COUNT(*) FROM orders_no_gin WHERE doc ? 'vip_code'";
  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlSeqScanExistsKey);

// =============================================================================
// Stage 3: SQL/JSON Path (`JSONPath`) Engine & GIN Pushdown
// =============================================================================

void BM_JsonPathCompile(benchmark::State& state) {
  constexpr std::string_view kPath =
      R"($.items[*] ? (@.price > 80 && @.tag == "flash"))";
  for (auto _ : state) {
    auto res = jsonpath::ParseJsonPath(kPath);
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_JsonPathCompile);

void BM_JsonPathEvalMatchDirect(benchmark::State& state) {
  const std::string& bin = Env().jsonb_bin_1kb;
  const jsonpath::CompiledJsonPath& path = *Env().compiled_match_path;
  const jsonpath::JsonPathEvalOptions opts;
  for (auto _ : state) {
    auto matched = jsonpath::EvalJsonPathExists(bin, path, opts);
    benchmark::DoNotOptimize(matched);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_JsonPathEvalMatchDirect);

void BM_SqlJsonPathMatch_GinPushdown(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  constexpr std::string_view kSql =
      "SELECT COUNT(*) FROM orders_gin_path "
      "WHERE doc @@ '$.region == \"ap-east\" && $.tier == \"vip\" && "
      "$.sku == \"SKU-0020\"'";
  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlJsonPathMatch_GinPushdown);

void BM_SqlJsonPathMatch_SeqScan(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  constexpr std::string_view kSql =
      "SELECT COUNT(*) FROM orders_no_gin "
      "WHERE doc @@ '$.region == \"ap-east\" && $.tier == \"vip\" && "
      "$.sku == \"SKU-0020\"'";
  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlJsonPathMatch_SeqScan);

// =============================================================================
// Stage 4: SQL/JSON Query Functions & `JSON_TABLE`
// =============================================================================

void BM_SqlJsonValueAndQuery_Batch1K(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  constexpr std::string_view kSql =
      "SELECT COUNT(*), "
      "       SUM(JSON_VALUE(doc, '$.total' RETURNING NUMERIC)), "
      "       COUNT(JSON_QUERY(doc, '$.tags' WITH CONDITIONAL WRAPPER)) "
      "FROM orders_no_gin WHERE id <= 1000";
  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations() * 1000);
}
BENCHMARK(BM_SqlJsonValueAndQuery_Batch1K);

void BM_SqlJsonTableLateralExpand(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  constexpr std::string_view kSql =
      "SELECT COUNT(*), SUM(jt.qty * jt.price) "
      "FROM orders_no_gin o, "
      "JSON_TABLE(o.doc, '$.items[*]' COLUMNS ("
      "  ord FOR ORDINALITY, "
      "  sku TEXT, "
      "  qty INT, "
      "  price INT"
      ")) jt "
      "WHERE o.id <= 500";
  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations() * 2000);
}
BENCHMARK(BM_SqlJsonTableLateralExpand);

// =============================================================================
// Stage 5: TOAST + `cf_blob` Integrated BlobDB (Toasted vs. Inline)
// =============================================================================

void BM_ToastCodecRoundTrip_LZ4_24KB(benchmark::State& state) {
  const std::string& raw = Env().toast_raw_24kb;
  for (auto _ : state) {
    auto comp =
        ToastCodec::CompressBounded(raw, ToastCompression::LZ4, raw.size());
    auto restored =
        ToastCodec::DecompressPayload(*comp.value(), ToastCompression::LZ4,
                                      static_cast<uint32_t>(raw.size()));
    benchmark::DoNotOptimize(restored);
  }
  state.SetBytesProcessed(state.iterations() *
                          static_cast<int64_t>(raw.size()));
}
BENCHMARK(BM_ToastCodecRoundTrip_LZ4_24KB);

void BM_ToastCodecRoundTrip_ZSTD_24KB(benchmark::State& state) {
  const std::string& raw = Env().toast_raw_24kb;
  for (auto _ : state) {
    auto comp =
        ToastCodec::CompressBounded(raw, ToastCompression::ZSTD, raw.size());
    auto restored =
        ToastCodec::DecompressPayload(*comp.value(), ToastCompression::ZSTD,
                                      static_cast<uint32_t>(raw.size()));
    benchmark::DoNotOptimize(restored);
  }
  state.SetBytesProcessed(state.iterations() *
                          static_cast<int64_t>(raw.size()));
}
BENCHMARK(BM_ToastCodecRoundTrip_ZSTD_24KB);

void BM_SqlToastMetadataScan_Toasted(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  constexpr std::string_view kSql =
      "SELECT COUNT(*), SUM(score) FROM docs_toast_lz4 WHERE status = 'hot'";
  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations() * kToastDocCount);
}
BENCHMARK(BM_SqlToastMetadataScan_Toasted);

void BM_SqlToastMetadataScan_Inline(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  constexpr std::string_view kSql =
      "SELECT COUNT(*), SUM(score) FROM docs_inline WHERE status = 'hot'";
  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations() * kToastDocCount);
}
BENCHMARK(BM_SqlToastMetadataScan_Inline);

void BM_SqlToastLateMatSelective_Toasted(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  constexpr std::string_view kSql =
      "SELECT COUNT(doc->>'tag') FROM docs_toast_lz4 WHERE status = 'rare'";
  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations() * kToastDocCount);
}
BENCHMARK(BM_SqlToastLateMatSelective_Toasted);

void BM_SqlToastLateMatSelective_Inline(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  constexpr std::string_view kSql =
      "SELECT COUNT(doc->>'tag') FROM docs_inline WHERE status = 'rare'";
  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations() * kToastDocCount);
}
BENCHMARK(BM_SqlToastLateMatSelective_Inline);

void BM_SqlToastZeroAmpPointUpdate_Toasted(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  int next_id = 1;
  for (auto _ : state) {
    const std::string sql = fmt::format(
        "UPDATE docs_toast_lz4 SET score = score + 1 WHERE id = {}", next_id);
    MustExec(sess.get(), sql);
    next_id = (next_id % kToastDocCount) + 1;
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlToastZeroAmpPointUpdate_Toasted);

void BM_SqlToastZeroAmpPointUpdate_Inline(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  int next_id = 1;
  for (auto _ : state) {
    const std::string sql = fmt::format(
        "UPDATE docs_inline SET score = score + 1 WHERE id = {}", next_id);
    MustExec(sess.get(), sql);
    next_id = (next_id % kToastDocCount) + 1;
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlToastZeroAmpPointUpdate_Inline);

}  // namespace
}  // namespace rocksql
