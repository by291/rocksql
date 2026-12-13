// =============================================================================
// benchmarks/micro/bench_vector_hnsw.cpp — SIMD, HNSW & 3-Way Hybrid SQL Bench
// =============================================================================
//
// Layer 1 Google Benchmark suite measuring RockSQL's native vector search stack:
//   - `SimdDistance/*`: NEON/AVX2 SIMD kernel latency across L2 / Cosine / IP
//     at `dim = 128` and `dim = 768`.
//   - `HnswBuild/*`: `HnswGraph` construction throughput (`N = 2000`, `d = 128`).
//   - `HnswSearchEf/*`: `HnswSearchCursor` QPS and `recall_at_10` across
//     `ef_search in {20, 40, 80, 128}`.
//   - `SqlThreeWayHybrid/*`: End-to-end SQL Top-10 hybrid vector search across
//     100%, 10%, 1%, and 0.1% filter selectivities demonstrating CBO switching
//     between `VectorIndexScan`, `IndexScan + TopN`, and `SeqScan + TopN`.
// =============================================================================

#include <benchmark/benchmark.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "catalog/catalog_types.hpp"
#include "common/types/vector_ops.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "vector_index/hnsw_graph.hpp"

namespace rocksql {
namespace {

std::vector<float> MakeUnitVector(std::mt19937& rng, size_t dim) {
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> v(dim);
  float norm_sq = 0.0f;
  for (float& x : v) {
    x = dist(rng);
    norm_sq += x * x;
  }
  const float inv = 1.0f / std::sqrt(std::max(norm_sq, 1e-6f));
  for (float& x : v) {
    x *= inv;
  }
  return v;
}

std::string FormatVec(const std::vector<float>& v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i) {
    if (i > 0) {
      s.push_back(',');
    }
    fmt::format_to(std::back_inserter(s), "{:.5g}", v[i]);
  }
  s.push_back(']');
  return s;
}

// -----------------------------------------------------------------------------
// 1. SIMD Kernel Throughput (`L2`, `Cosine`, `IP`)
// -----------------------------------------------------------------------------

void BM_SimdL2(benchmark::State& state) {
  const size_t dim = static_cast<size_t>(state.range(0));
  std::mt19937 rng(42);
  const auto a = MakeUnitVector(rng, dim);
  const auto b = MakeUnitVector(rng, dim);
  double sink = 0.0;
  for (auto _ : state) {
    sink += vector_ops::L2DistanceSq(a.data(), b.data(), dim);
  }
  benchmark::DoNotOptimize(sink);
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SimdL2)->Arg(128)->Arg(768);

void BM_SimdCosine(benchmark::State& state) {
  const size_t dim = static_cast<size_t>(state.range(0));
  std::mt19937 rng(43);
  const auto a = MakeUnitVector(rng, dim);
  const auto b = MakeUnitVector(rng, dim);
  double sink = 0.0;
  for (auto _ : state) {
    sink += vector_ops::CosineDistance(a.data(), b.data(), dim);
  }
  benchmark::DoNotOptimize(sink);
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SimdCosine)->Arg(128)->Arg(768);

void BM_SimdIp(benchmark::State& state) {
  const size_t dim = static_cast<size_t>(state.range(0));
  std::mt19937 rng(44);
  const auto a = MakeUnitVector(rng, dim);
  const auto b = MakeUnitVector(rng, dim);
  double sink = 0.0;
  for (auto _ : state) {
    sink += vector_ops::NegInnerProduct(a.data(), b.data(), dim);
  }
  benchmark::DoNotOptimize(sink);
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SimdIp)->Arg(128)->Arg(768);

// -----------------------------------------------------------------------------
// 2. HNSW Build Throughput & Search QPS / Recall@10 vs `ef_search`
// -----------------------------------------------------------------------------

struct SharedGraphFixture {
  static constexpr uint16_t kDim = 128;
  static constexpr size_t kNumRows = 2000;
  static constexpr size_t kNumQueries = 32;
  static constexpr size_t kTopK = 10;

  std::unique_ptr<HnswGraph> graph;
  std::vector<std::vector<float>> vectors;
  std::vector<std::vector<float>> queries;
  std::vector<std::set<std::string>> exact_top10;

  SharedGraphFixture() {
    std::mt19937 rng(1337);
    graph = std::make_unique<HnswGraph>(kDim, VectorDistanceMetric::COSINE,
                                        /*m=*/16, /*ef_construction=*/64);
    vectors.reserve(kNumRows);
    for (size_t i = 0; i < kNumRows; ++i) {
      vectors.push_back(MakeUnitVector(rng, kDim));
      const std::string pk = std::to_string(i);
      (void)graph->Insert(pk, vectors.back(), /*insert_ts=*/1);
    }

    queries.reserve(kNumQueries);
    exact_top10.reserve(kNumQueries);
    for (size_t q = 0; q < kNumQueries; ++q) {
      queries.push_back(MakeUnitVector(rng, kDim));
      std::vector<std::pair<double, size_t>> scored;
      scored.reserve(kNumRows);
      for (size_t i = 0; i < kNumRows; ++i) {
        scored.emplace_back(vector_ops::CosineDistance(
                                vectors[i].data(), queries.back().data(), kDim),
                            i);
      }
      std::partial_sort(scored.begin(), scored.begin() + kTopK, scored.end());
      std::set<std::string> top;
      for (size_t k = 0; k < kTopK; ++k) {
        top.insert(std::to_string(scored[k].second));
      }
      exact_top10.push_back(std::move(top));
    }
  }
};

const SharedGraphFixture& GetGraphFixture() {
  static const SharedGraphFixture kFix;
  return kFix;
}

void BM_HnswBuild(benchmark::State& state) {
  const auto& fix = GetGraphFixture();
  for (auto _ : state) {
    HnswGraph g(SharedGraphFixture::kDim, VectorDistanceMetric::COSINE,
                /*m=*/16, /*ef_construction=*/64);
    for (size_t i = 0; i < SharedGraphFixture::kNumRows; ++i) {
      (void)g.Insert(std::to_string(i), fix.vectors[i], /*insert_ts=*/1);
    }
    benchmark::DoNotOptimize(g.num_nodes());
  }
  state.SetItemsProcessed(state.iterations() *
                          static_cast<int64_t>(SharedGraphFixture::kNumRows));
}
BENCHMARK(BM_HnswBuild)->Iterations(3);

void BM_HnswSearchEf(benchmark::State& state) {
  const auto& fix = GetGraphFixture();
  const uint32_t ef = static_cast<uint32_t>(state.range(0));
  std::vector<HnswCandidate> batch;
  size_t q_idx = 0;
  size_t total_hits = 0;
  size_t total_queries = 0;

  for (auto _ : state) {
    const size_t qi = q_idx++ % SharedGraphFixture::kNumQueries;
    HnswSearchCursor cur;
    (void)cur.Init(fix.graph.get(), fix.queries[qi], /*read_ts=*/10, ef,
                   /*max_scan_tuples=*/20000);
    batch.clear();
    (void)cur.NextBatch(SharedGraphFixture::kTopK, &batch);
    size_t hits = 0;
    for (const auto& c : batch) {
      if (fix.exact_top10[qi].contains(std::string(c.logical_pk))) {
        ++hits;
      }
    }
    total_hits += hits;
    ++total_queries;
    benchmark::DoNotOptimize(batch.size());
  }

  const double recall =
      total_queries > 0
          ? static_cast<double>(total_hits) /
                static_cast<double>(total_queries * SharedGraphFixture::kTopK)
          : 0.0;
  state.counters["recall@10"] = recall;
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_HnswSearchEf)->Arg(20)->Arg(40)->Arg(80)->Arg(128);

// -----------------------------------------------------------------------------
// 3. End-to-End SQL 3-Way Filtered Hybrid Top-10 Across Selectivities
// -----------------------------------------------------------------------------

struct SharedSqlFixture {
  static constexpr int kRows = 2000;
  static constexpr uint16_t kDim = 32;

  std::filesystem::path dir;
  std::unique_ptr<Database> db;
  std::string query_vec;

  SharedSqlFixture() {
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    dir = std::filesystem::temp_directory_path() /
          ("rocksql_bench_vec_sql_" + std::to_string(nonce));
    std::filesystem::remove_all(dir);

    DbConfig cfg;
    cfg.data_dir = dir.string();
    cfg.sync_wal = false;
    db = Database::Open(cfg).value();

    Session sess(db.get());
    (void)sess.Execute(
        "CREATE TABLE docs ("
        "  id INT PRIMARY KEY,"
        "  g10 INT NOT NULL,"    // 10 buckets -> 10% selectivity
        "  g100 INT NOT NULL,"   // 100 buckets -> 1% selectivity
        "  g1000 INT NOT NULL,"  // 1000 buckets -> 0.1% selectivity
        "  emb VECTOR(32) NOT NULL"
        ")");

    std::mt19937 rng(2026);
    for (int base = 0; base < kRows; base += 200) {
      std::string sql = "INSERT INTO docs VALUES ";
      for (int i = base; i < std::min(base + 200, kRows); ++i) {
        if (i > base) {
          sql += ",";
        }
        fmt::format_to(std::back_inserter(sql), "({}, {}, {}, {}, '{}')", i,
                       i % 10, i % 100, i % 1000,
                       FormatVec(MakeUnitVector(rng, kDim)));
      }
      (void)sess.Execute(sql);
    }

    (void)sess.Execute("CREATE INDEX idx_docs_g1000 ON docs (g1000)");
    (void)sess.Execute("CREATE INDEX idx_docs_g100 ON docs (g100)");
    (void)sess.Execute(
        "CREATE INDEX idx_docs_hnsw ON docs USING hnsw "
        "(emb vector_cosine_ops) WITH (m = 16, ef_construction = 64)");
    (void)sess.Execute("ANALYZE docs");
    query_vec = FormatVec(MakeUnitVector(rng, kDim));
  }

  ~SharedSqlFixture() {
    db.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
};

const SharedSqlFixture& GetSqlFixture() {
  static const SharedSqlFixture kFix;
  return kFix;
}

void BM_SqlThreeWayHybrid(benchmark::State& state) {
  const auto& fix = GetSqlFixture();
  const int sel_permille = static_cast<int>(state.range(0));
  std::string sql;
  if (sel_permille >= 1000) {
    sql = fmt::format("SELECT id FROM docs ORDER BY emb <=> '{}' LIMIT 10",
                      fix.query_vec);
  } else if (sel_permille >= 100) {
    sql = fmt::format(
        "SELECT id FROM docs WHERE g10 = 3 ORDER BY emb <=> '{}' LIMIT 10",
        fix.query_vec);
  } else if (sel_permille >= 10) {
    sql = fmt::format(
        "SELECT id FROM docs WHERE g100 = 7 ORDER BY emb <=> '{}' LIMIT 10",
        fix.query_vec);
  } else {
    sql = fmt::format(
        "SELECT id FROM docs WHERE g1000 = 42 ORDER BY emb <=> '{}' LIMIT 10",
        fix.query_vec);
  }

  Session sess(fix.db.get());
  for (auto _ : state) {
    auto res = sess.Execute(sql);
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations());
}
// Selectivities in per-mille: 1000 (100%), 100 (10%), 10 (1%), 1 (0.1%).
BENCHMARK(BM_SqlThreeWayHybrid)->Arg(1000)->Arg(100)->Arg(10)->Arg(1);

// -----------------------------------------------------------------------------
// 4. Quantized HNSW Comparison (`NONE` vs `FP16` vs `SQ8` vs `BQ`)
// -----------------------------------------------------------------------------

struct SharedQuantFixture {
  static constexpr uint16_t kDim = 128;
  static constexpr size_t kNumRows = 2000;
  static constexpr size_t kNumQueries = 32;
  static constexpr size_t kTopK = 10;

  std::unique_ptr<HnswGraph> graphs[4];
  std::vector<std::vector<float>> vectors;
  std::vector<std::vector<float>> queries;
  std::vector<std::set<std::string>> exact_top10;

  SharedQuantFixture() {
    std::mt19937 rng(8888);
    std::normal_distribution<float> center_dist(0.0f, 1.0f);
    std::normal_distribution<float> noise_dist(0.0f, 0.30f);
    constexpr size_t kClusters = 32;
    std::vector<std::vector<float>> centers(kClusters,
                                            std::vector<float>(kDim));
    for (auto& c : centers) {
      for (float& x : c) {
        x = center_dist(rng);
      }
    }

    const HnswVectorEncoding encodings[4] = {
        HnswVectorEncoding::FLOAT32_RAW,
        HnswVectorEncoding::FLOAT16,
        HnswVectorEncoding::SQ8_PER_VECTOR,
        HnswVectorEncoding::BINARY_1BIT,
    };
    for (int e = 0; e < 4; ++e) {
      graphs[e] = std::make_unique<HnswGraph>(
          kDim, VectorDistanceMetric::COSINE,
          /*m=*/16, /*ef_construction=*/64, encodings[e]);
    }

    vectors.reserve(kNumRows);
    for (size_t i = 0; i < kNumRows; ++i) {
      std::vector<float> v(kDim);
      const auto& c = centers[i % kClusters];
      for (size_t d = 0; d < kDim; ++d) {
        v[d] = c[d] + noise_dist(rng);
      }
      vectors.push_back(std::move(v));
      const std::string pk = std::to_string(i);
      for (int e = 0; e < 4; ++e) {
        (void)graphs[e]->Insert(pk, vectors.back(), /*insert_ts=*/1);
      }
    }

    queries.reserve(kNumQueries);
    exact_top10.reserve(kNumQueries);
    for (size_t q = 0; q < kNumQueries; ++q) {
      std::vector<float> qv(kDim);
      const auto& c = centers[q % kClusters];
      for (size_t d = 0; d < kDim; ++d) {
        qv[d] = c[d] + noise_dist(rng);
      }
      queries.push_back(std::move(qv));

      std::vector<std::pair<double, size_t>> scored;
      scored.reserve(kNumRows);
      for (size_t i = 0; i < kNumRows; ++i) {
        scored.emplace_back(vector_ops::CosineDistance(
                                vectors[i].data(), queries.back().data(), kDim),
                            i);
      }
      std::partial_sort(scored.begin(), scored.begin() + kTopK, scored.end());
      std::set<std::string> top;
      for (size_t k = 0; k < kTopK; ++k) {
        top.insert(std::to_string(scored[k].second));
      }
      exact_top10.push_back(std::move(top));
    }
  }
};

const SharedQuantFixture& GetQuantFixture() {
  static const SharedQuantFixture kFix;
  return kFix;
}

void BM_HnswQuantizedSearch(benchmark::State& state) {
  const auto& fix = GetQuantFixture();
  const int mode = static_cast<int>(state.range(0));  // 0=f32,1=fp16,2=sq8,3=bq
  const size_t rerank_mult[4] = {1u, 1u, 2u, 4u};
  const size_t fetch_k = SharedQuantFixture::kTopK * rerank_mult[mode];
  const uint32_t ef = static_cast<uint32_t>(std::max<size_t>(40u, fetch_k));

  std::vector<HnswCandidate> batch;
  std::vector<std::pair<double, std::string>> reranked;
  size_t q_idx = 0;
  size_t total_hits = 0;
  size_t total_queries = 0;

  for (auto _ : state) {
    const size_t qi = q_idx++ % SharedQuantFixture::kNumQueries;
    HnswSearchCursor cur;
    (void)cur.Init(fix.graphs[mode].get(), fix.queries[qi], /*read_ts=*/10, ef,
                   /*max_scan_tuples=*/20000);
    batch.clear();
    (void)cur.NextBatch(fetch_k, &batch);

    // Exact float32 reranking over fetched candidates.
    reranked.clear();
    reranked.reserve(batch.size());
    for (const auto& c : batch) {
      const size_t idx = std::stoull(std::string(c.logical_pk));
      reranked.emplace_back(vector_ops::CosineDistance(
                                fix.vectors[idx].data(), fix.queries[qi].data(),
                                SharedQuantFixture::kDim),
                            std::string(c.logical_pk));
    }
    const size_t lim = std::min(SharedQuantFixture::kTopK, reranked.size());
    std::partial_sort(reranked.begin(),
                      reranked.begin() + static_cast<ptrdiff_t>(lim),
                      reranked.end());
    for (size_t k = 0; k < lim; ++k) {
      if (fix.exact_top10[qi].contains(reranked[k].second)) {
        ++total_hits;
      }
    }
    ++total_queries;
    benchmark::DoNotOptimize(reranked.size());
  }

  state.counters["graph_bytes"] =
      static_cast<double>(fix.graphs[mode]->EstimatedMemoryBytes());
  state.counters["recall@10"] =
      total_queries > 0
          ? static_cast<double>(total_hits) /
                static_cast<double>(total_queries * SharedQuantFixture::kTopK)
          : 0.0;
  state.SetItemsProcessed(state.iterations());
}
// Mode: 0=NONE(f32), 1=FP16, 2=SQ8(2x rerank), 3=BQ(4x rerank).
BENCHMARK(BM_HnswQuantizedSearch)->Arg(0)->Arg(1)->Arg(2)->Arg(3);

}  // namespace
}  // namespace rocksql
