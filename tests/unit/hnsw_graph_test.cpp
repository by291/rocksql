// =============================================================================
// tests/unit/hnsw_graph_test.cpp
// =============================================================================
//
// Unit tests for the persistent multi-version HNSW vector index engine:
//   1. Recall@10 >= 0.95 across L2, COSINE, and IP metrics against brute-force
//      exact nearest-neighbor ground truth.
//   2. Zero-norm vector safety under COSINE (no NaN poisoning, intact recall).
//   3. Multi-version MVCC visibility (`insert_ts`, `delete_ts`) across active
//      snapshots and `safe_gc_ts`-gated `Compact(safe_gc_ts)`.
//   4. Persistent `.hnsw` + `manifest.bin` round-trip & XXH3 corruption check.
//   5. Stateful iterative filtered search (`HnswSearchCursor::NextBatch`).
//   6. Multi-version `VectorDeltaStore` chains & `PruneAtOrBelow`.
//   7. `VectorIndex` memory sub-cap eviction (`EVICTED` + zero leaked bytes).
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/deferred_drop_queue.hpp"
#include "common/types/vector_ops.hpp"
#include "runtime/memory_pool.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn_manager.hpp"
#include "vector_index/hnsw_format.hpp"
#include "vector_index/hnsw_graph.hpp"
#include "vector_index/vector_delta_store.hpp"
#include "vector_index/vector_index.hpp"
#include "vector_index/vector_index_manager.hpp"

namespace rocksql {
namespace {

std::vector<std::vector<float>> GenerateRandomVectors(size_t count,
                                                      uint16_t dim,
                                                      uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<std::vector<float>> vecs(count, std::vector<float>(dim));
  for (size_t i = 0; i < count; ++i) {
    for (uint16_t d = 0; d < dim; ++d) {
      vecs[i][d] = dist(rng);
    }
  }
  return vecs;
}

float ExactDistance(const std::vector<float>& a, const std::vector<float>& b,
                    VectorDistanceMetric metric) {
  switch (metric) {
    case VectorDistanceMetric::L2:
      return static_cast<float>(
          vector_ops::L2DistanceSq(a.data(), b.data(), a.size()));
    case VectorDistanceMetric::COSINE: {
      const double d = vector_ops::CosineDistance(a.data(), b.data(), a.size());
      return std::isfinite(d) ? static_cast<float>(d)
                              : std::numeric_limits<float>::infinity();
    }
    case VectorDistanceMetric::IP:
      return static_cast<float>(
          -vector_ops::InnerProduct(a.data(), b.data(), a.size()));
  }
  return std::numeric_limits<float>::infinity();
}

std::string MakePk(size_t id) {
  return "pk_" + std::to_string(id);
}

double MeasureRecallAtK(const HnswGraph& graph,
                        const std::vector<std::vector<float>>& dataset,
                        const std::vector<std::vector<float>>& queries,
                        VectorDistanceMetric metric, size_t k,
                        uint32_t ef_search) {
  size_t total_hits = 0;
  for (const auto& q : queries) {
    // Brute-force exact Top-K ground truth.
    std::vector<std::pair<float, std::string>> exact;
    exact.reserve(dataset.size());
    for (size_t i = 0; i < dataset.size(); ++i) {
      exact.emplace_back(ExactDistance(q, dataset[i], metric), MakePk(i));
    }
    std::partial_sort(exact.begin(), exact.begin() + static_cast<ptrdiff_t>(k),
                      exact.end());
    std::unordered_set<std::string> gt;
    for (size_t i = 0; i < k; ++i) {
      gt.insert(exact[i].second);
    }

    HnswSearchCursor cur;
    EXPECT_TRUE(cur.Init(&graph, q, /*read_ts=*/1000, ef_search, 20000).ok());
    std::vector<HnswCandidate> got;
    EXPECT_TRUE(cur.NextBatch(k, &got));
    for (const auto& c : got) {
      if (gt.contains(std::string(c.logical_pk))) {
        ++total_hits;
      }
    }
  }
  return static_cast<double>(total_hits) /
         static_cast<double>(queries.size() * k);
}

TEST(HnswGraphTest, RecallAt10Exceeds95PercentAcrossAllMetrics) {
  constexpr uint16_t kDim = 32;
  constexpr size_t kNumVectors = 800;
  constexpr size_t kNumQueries = 40;
  constexpr size_t kTopK = 10;

  const auto dataset = GenerateRandomVectors(kNumVectors, kDim, 42);
  const auto queries = GenerateRandomVectors(kNumQueries, kDim, 999);

  for (VectorDistanceMetric metric :
       {VectorDistanceMetric::L2, VectorDistanceMetric::COSINE,
        VectorDistanceMetric::IP}) {
    HnswGraph g(kDim, metric, /*m=*/16, /*ef_construction=*/80);
    for (size_t i = 0; i < kNumVectors; ++i) {
      ASSERT_TRUE(g.Insert(MakePk(i), dataset[i], /*insert_ts=*/1).ok());
    }
    EXPECT_EQ(g.num_nodes(), kNumVectors);
    EXPECT_EQ(g.live_count(), kNumVectors);

    const double recall =
        MeasureRecallAtK(g, dataset, queries, metric, kTopK, /*ef_search=*/64);
    EXPECT_GE(recall, 0.95)
        << "metric=" << static_cast<int>(metric) << " recall=" << recall;
  }
}

TEST(HnswGraphTest, ZeroNormCosineGuardDoesNotPoisonRecall) {
  constexpr uint16_t kDim = 16;
  auto dataset = GenerateRandomVectors(300, kDim, 77);
  // Inject 10 zero-norm vectors into the dataset.
  for (size_t i = 0; i < 10; ++i) {
    std::fill(dataset[i * 25].begin(), dataset[i * 25].end(), 0.0f);
  }

  HnswGraph g(kDim, VectorDistanceMetric::COSINE, 16, 64);
  for (size_t i = 0; i < dataset.size(); ++i) {
    ASSERT_TRUE(g.Insert(MakePk(i), dataset[i], 1).ok());
  }

  const auto queries = GenerateRandomVectors(20, kDim, 123);
  const double recall = MeasureRecallAtK(
      g, dataset, queries, VectorDistanceMetric::COSINE, 10, /*ef_search=*/64);
  EXPECT_GE(recall, 0.95);

  // Verify zero-norm nodes never produce NaN graph distances.
  const std::vector<float> unit_q(kDim, 1.0f);
  for (uint32_t id = 0; id < g.num_nodes(); ++id) {
    const float d = g.ComputeGraphDistance(unit_q.data(), false, id);
    EXPECT_FALSE(std::isnan(d));
  }
}

TEST(HnswGraphTest, MultiVersionMvccVisibilityAndGcGatedCompaction) {
  HnswGraph g(/*dim=*/3, VectorDistanceMetric::L2, 8, 32);

  // ts=10: insert pk_1 at [0,0,0], pk_2 at [10,0,0], pk_3 at [100,0,0].
  ASSERT_TRUE(g.Insert("pk_1", std::vector<float>{0, 0, 0}, 10).ok());
  ASSERT_TRUE(g.Insert("pk_2", std::vector<float>{10, 0, 0}, 10).ok());
  ASSERT_TRUE(g.Insert("pk_3", std::vector<float>{100, 0, 0}, 10).ok());

  // ts=20: update pk_1 -> [50,0,0] and delete pk_2.
  ASSERT_TRUE(g.Insert("pk_1", std::vector<float>{50, 0, 0}, 20).ok());
  g.MarkDeleted("pk_2", 20);

  // ts=30: insert pk_4 at [1,0,0].
  ASSERT_TRUE(g.Insert("pk_4", std::vector<float>{1, 0, 0}, 30).ok());

  EXPECT_EQ(g.num_nodes(), 5u);
  EXPECT_EQ(g.live_count(), 3u);
  EXPECT_EQ(g.deleted_count(), 2u);

  const std::vector<float> q = {0, 0, 0};

  // Snapshot T=15 sees old pk_1 ([0,0,0]), pk_2 ([10,0,0]), pk_3 ([100,0,0]).
  {
    HnswSearchCursor cur;
    ASSERT_TRUE(cur.Init(&g, q, /*read_ts=*/15, 32, 1000).ok());
    std::vector<HnswCandidate> out;
    ASSERT_TRUE(cur.NextBatch(10, &out));
    ASSERT_EQ(out.size(), 3u);
    EXPECT_EQ(out[0].logical_pk, "pk_1");
    EXPECT_NEAR(out[0].graph_distance, 0.0f, 1e-6f);
    EXPECT_EQ(out[1].logical_pk, "pk_2");
    EXPECT_EQ(out[2].logical_pk, "pk_3");
  }

  // Snapshot T=25 sees updated pk_1 ([50,0,0]) and pk_3 ([100,0,0]); pk_2 gone,
  // pk_4 not yet visible.
  {
    HnswSearchCursor cur;
    ASSERT_TRUE(cur.Init(&g, q, /*read_ts=*/25, 32, 1000).ok());
    std::vector<HnswCandidate> out;
    ASSERT_TRUE(cur.NextBatch(10, &out));
    ASSERT_EQ(out.size(), 2u);
    EXPECT_EQ(out[0].logical_pk, "pk_1");
    EXPECT_NEAR(out[0].graph_distance, 2500.0f, 1e-3f);
    EXPECT_EQ(out[1].logical_pk, "pk_3");
  }

  // Compact with safe_gc_ts=15: MUST retain old pk_1 & pk_2 (delete_ts=20 > 15)
  // so snapshot T=15 still works!
  auto c_keep = g.Compact(/*safe_gc_ts=*/15);
  ASSERT_TRUE(c_keep.ok()) << c_keep.status().message();
  EXPECT_EQ(c_keep.value().num_nodes(), 5u);
  {
    HnswSearchCursor cur;
    ASSERT_TRUE(cur.Init(&c_keep.value(), q, /*read_ts=*/15, 32, 1000).ok());
    std::vector<HnswCandidate> out;
    ASSERT_TRUE(cur.NextBatch(10, &out));
    ASSERT_EQ(out.size(), 3u);
    EXPECT_EQ(out[0].logical_pk, "pk_1");
    EXPECT_NEAR(out[0].graph_distance, 0.0f, 1e-6f);
  }

  // Compact with safe_gc_ts=25: purges delete_ts=20 nodes physically!
  auto c_purge = g.Compact(/*safe_gc_ts=*/25);
  ASSERT_TRUE(c_purge.ok()) << c_purge.status().message();
  EXPECT_EQ(c_purge.value().num_nodes(), 3u);
  EXPECT_EQ(c_purge.value().live_count(), 3u);
  EXPECT_EQ(c_purge.value().deleted_count(), 0u);

  // Snapshot T=35 on compacted graph sees pk_4, pk_1, pk_3 in exact order.
  {
    HnswSearchCursor cur;
    ASSERT_TRUE(cur.Init(&c_purge.value(), q, /*read_ts=*/35, 32, 1000).ok());
    std::vector<HnswCandidate> out;
    ASSERT_TRUE(cur.NextBatch(10, &out));
    ASSERT_EQ(out.size(), 3u);
    EXPECT_EQ(out[0].logical_pk, "pk_4");
    EXPECT_EQ(out[1].logical_pk, "pk_1");
    EXPECT_EQ(out[2].logical_pk, "pk_3");
  }
}

TEST(HnswGraphTest, PersistenceRoundTripAndCorruptionDetection) {
  const auto nonce =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const auto dir = std::filesystem::temp_directory_path() /
                   ("rocksql_hnsw_fmt_" + std::to_string(nonce));
  std::filesystem::remove_all(dir);

  const auto dataset = GenerateRandomVectors(200, 16, 314);
  HnswGraph orig(16, VectorDistanceMetric::COSINE, 12, 48);
  for (size_t i = 0; i < dataset.size(); ++i) {
    ASSERT_TRUE(orig.Insert(MakePk(i), dataset[i], i + 1).ok());
  }
  orig.MarkDeleted(MakePk(5), 500);

  const auto gpath = hnsw_format::GraphFilePath(dir, 7);
  ASSERT_TRUE(
      hnsw_format::SaveGraphToFile(gpath, orig, /*artifact_id=*/42, 600).ok());

  VectorIndexManifest man;
  man.artifact_id = 42;
  man.active_gen = 7;
  man.applied_ts = 600;
  man.dim = 16;
  man.m = 12;
  man.ef_construction = 48;
  man.metric = VectorDistanceMetric::COSINE;
  ASSERT_TRUE(hnsw_format::SaveManifest(dir, man).ok());

  auto loaded_man = hnsw_format::LoadManifest(dir);
  ASSERT_TRUE(loaded_man.ok()) << loaded_man.status().message();
  EXPECT_EQ(loaded_man.value(), man);

  auto loaded = hnsw_format::LoadGraphFromFile(gpath);
  ASSERT_TRUE(loaded.ok()) << loaded.status().message();
  EXPECT_EQ(loaded.value().artifact_id, 42u);
  EXPECT_EQ(loaded.value().applied_ts, 600u);
  EXPECT_EQ(loaded.value().graph.num_nodes(), orig.num_nodes());
  EXPECT_EQ(loaded.value().graph.live_count(), orig.live_count());
  EXPECT_EQ(loaded.value().graph.deleted_count(), orig.deleted_count());

  // Flip one bit inside the payload and verify XXH3 checksum catches it.
  {
    std::fstream f(gpath, std::ios::in | std::ios::out | std::ios::binary);
    ASSERT_TRUE(f.is_open());
    f.seekg(static_cast<std::streamoff>(hnsw_format::kGraphHeaderBytes + 16));
    char b = 0;
    f.read(&b, 1);
    b ^= 0x01;
    f.seekp(static_cast<std::streamoff>(hnsw_format::kGraphHeaderBytes + 16));
    f.write(&b, 1);
  }
  EXPECT_FALSE(hnsw_format::LoadGraphFromFile(gpath).ok());

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(HnswGraphTest, StatefulIterativeFilteredSearchCursor) {
  constexpr uint16_t kDim = 16;
  const auto dataset = GenerateRandomVectors(500, kDim, 2026);
  HnswGraph g(kDim, VectorDistanceMetric::L2, 16, 64);
  for (size_t i = 0; i < dataset.size(); ++i) {
    ASSERT_TRUE(g.Insert(MakePk(i), dataset[i], 1).ok());
  }

  // Selective filter: only 2% of rows (`id % 50 == 0` -> 10 rows) match.
  HnswSearchCursor cur;
  ASSERT_TRUE(cur.Init(&g, dataset[0], /*read_ts=*/10, /*ef_search=*/16,
                       /*max_scan_tuples=*/5000)
                  .ok());

  std::vector<std::string> matched;
  std::vector<HnswCandidate> batch;
  while (matched.size() < 5 && cur.NextBatch(16, &batch)) {
    for (const auto& c : batch) {
      const size_t id = std::stoull(std::string(c.logical_pk.substr(3)));
      if (id % 50 == 0) {
        matched.emplace_back(c.logical_pk);
        if (matched.size() == 5) {
          break;
        }
      }
    }
  }
  EXPECT_EQ(matched.size(), 5u);
  EXPECT_EQ(matched[0], "pk_0");
}

TEST(HnswGraphTest, DeltaStoreMultiVersionAndVectorIndexEviction) {
  VectorDeltaStore delta;
  delta.ApplyPut("k1", 10, std::vector<float>{1, 0, 0});
  delta.ApplyPut("k1", 20, std::vector<float>{0, 1, 0});
  delta.ApplyDelete("k1", 30);
  delta.ApplyPut("k2", 15, std::nullopt);  // NULL vector

  EXPECT_EQ(delta.ResolveVisible("k1", 5), nullptr);
  ASSERT_NE(delta.ResolveVisible("k1", 15), nullptr);
  EXPECT_EQ(delta.ResolveVisible("k1", 15)->vec[0], 1.0f);
  ASSERT_NE(delta.ResolveVisible("k1", 25), nullptr);
  EXPECT_EQ(delta.ResolveVisible("k1", 25)->vec[1], 1.0f);
  EXPECT_TRUE(delta.ResolveVisible("k1", 35)->is_delete);
  EXPECT_TRUE(delta.IsSupersededAt("k2", 15));

  std::vector<VectorDeltaCandidate> cands;
  VectorDeltaPkSet superseded;
  delta.CollectVisibleCandidates(15, std::vector<float>{1, 0, 0},
                                 VectorDistanceMetric::L2, 3, &cands,
                                 &superseded);
  ASSERT_EQ(cands.size(), 1u);
  EXPECT_EQ(cands[0].logical_pk, "k1");
  EXPECT_TRUE(superseded.contains("k1"));
  EXPECT_TRUE(superseded.contains("k2"));

  delta.PruneAtOrBelow(20);
  EXPECT_EQ(delta.ResolveVisible("k1", 25), nullptr);
  EXPECT_NE(delta.ResolveVisible("k1", 30), nullptr);

  // Verify `VectorIndex` memory reservation + clean eviction releases 100% of
  // `RootMemoryPool::VECTOR_INDEX` bytes.
  RootMemoryPool pool(/*max_query_memory_bytes=*/16ULL << 20,
                      /*oltp_shield_bytes=*/4ULL << 20);
  auto graph = std::make_shared<HnswGraph>(4, VectorDistanceMetric::L2, 8, 32);
  ASSERT_TRUE(graph->Insert("a", std::vector<float>{1, 2, 3, 4}, 1).ok());
  const uint64_t gbytes = graph->EstimatedMemoryBytes();
  ASSERT_TRUE(pool.ReserveVectorIndex(gbytes));

  IndexCatalogEntry idx_entry(
      /*iid=*/1, /*tid=*/1, "public", "idx_v", false,
      {IndexColumnDef{0, false}}, 1, false, IndexAccessMethod::HNSW,
      /*artifact_id=*/1,
      std::make_shared<HnswIndexSpec>(VectorDistanceMetric::L2, 8, 32));
  VectorIndex vidx(/*table=*/nullptr, idx_entry, 4,
                   std::filesystem::temp_directory_path(), &pool, graph, 1, 1,
                   gbytes, ChangeStream::Subscription{},
                   /*initial_min_visible_snapshot_ts=*/5);
  EXPECT_EQ(pool.VectorIndexBytes(), gbytes);

  // `read_ts < min_visible_snapshot_ts` MUST reject index usage so older
  // snapshots fall back to exact scan.
  VectorIndexSearchSnapshot snap;
  EXPECT_FALSE(
      vidx.SnapshotForSearch(4, std::vector<float>{1, 2, 3, 4}, &snap));
  EXPECT_TRUE(vidx.SnapshotForSearch(5, std::vector<float>{1, 2, 3, 4}, &snap));

  ASSERT_TRUE(vidx.TryEvictFromMemory(vidx.residency_epoch()));
  EXPECT_EQ(vidx.state(), SidecarResidencyState::EVICTED);
  EXPECT_EQ(pool.VectorIndexBytes(), 0u);
  EXPECT_FALSE(
      vidx.SnapshotForSearch(10, std::vector<float>{1, 2, 3, 4}, &snap));
}

TEST(HnswGraphTest, QuantizedMemorySavingsPersistenceCompactionAndRecall) {
  constexpr size_t kNum = 600;
  constexpr uint16_t kDim = 128;
  constexpr size_t kQueries = 25;
  constexpr size_t kTopK = 10;

  const auto dataset = GenerateRandomVectors(kNum, kDim, 4242);
  const auto queries = GenerateRandomVectors(kQueries, kDim, 9001);

  // Build graphs for all 4 encodings (`COSINE`) and verify strict monotonic
  // memory savings (`FLOAT32 > FP16 > SQ8 > BQ`).
  HnswGraph g_f32(kDim, VectorDistanceMetric::COSINE, 16, 64,
                  HnswVectorEncoding::FLOAT32_RAW);
  HnswGraph g_fp16(kDim, VectorDistanceMetric::COSINE, 16, 64,
                   HnswVectorEncoding::FLOAT16);
  HnswGraph g_sq8(kDim, VectorDistanceMetric::COSINE, 16, 64,
                  HnswVectorEncoding::SQ8_PER_VECTOR);
  HnswGraph g_bq(kDim, VectorDistanceMetric::COSINE, 16, 64,
                 HnswVectorEncoding::BINARY_1BIT);

  for (size_t i = 0; i < kNum; ++i) {
    const std::string pk = MakePk(i);
    ASSERT_TRUE(g_f32.Insert(pk, dataset[i], 10).ok());
    ASSERT_TRUE(g_fp16.Insert(pk, dataset[i], 10).ok());
    ASSERT_TRUE(g_sq8.Insert(pk, dataset[i], 10).ok());
    ASSERT_TRUE(g_bq.Insert(pk, dataset[i], 10).ok());
  }

  EXPECT_LT(g_fp16.EstimatedMemoryBytes(), g_f32.EstimatedMemoryBytes());
  EXPECT_LT(g_sq8.EstimatedMemoryBytes(), g_fp16.EstimatedMemoryBytes());
  EXPECT_LT(g_bq.EstimatedMemoryBytes(), g_sq8.EstimatedMemoryBytes());

  // Measure Recall@10 with oversampled exact float32 reranking against exact
  // cosine ground truth.
  auto measure_recall = [&](const HnswGraph& g, size_t oversample,
                            uint32_t ef) -> double {
    double hits = 0.0;
    for (const auto& q : queries) {
      // Ground truth top-k exact cosine distance.
      std::vector<std::pair<double, size_t>> exact;
      exact.reserve(kNum);
      for (size_t i = 0; i < kNum; ++i) {
        const double d =
            vector_ops::CosineDistance(q.data(), dataset[i].data(), kDim);
        exact.emplace_back(std::isnan(d) ? 1e30 : d, i);
      }
      std::partial_sort(exact.begin(), exact.begin() + kTopK, exact.end());
      std::unordered_set<std::string> gt;
      for (size_t j = 0; j < kTopK; ++j) {
        gt.insert(MakePk(exact[j].second));
      }

      HnswSearchCursor cur;
      EXPECT_TRUE(cur.Init(&g, q, /*read_ts=*/100, ef, 20000).ok());
      std::vector<HnswCandidate> cands;
      (void)cur.NextBatch(kTopK * oversample, &cands);

      // Rerank fetched candidates using exact float32 cosine distance.
      std::vector<std::pair<double, std::string>> reranked;
      reranked.reserve(cands.size());
      for (const auto& c : cands) {
        const size_t idx = std::stoull(std::string(c.logical_pk.substr(3)));
        const double d =
            vector_ops::CosineDistance(q.data(), dataset[idx].data(), kDim);
        reranked.emplace_back(std::isnan(d) ? 1e30 : d,
                              std::string(c.logical_pk));
      }
      std::sort(reranked.begin(), reranked.end());
      const size_t lim = std::min(kTopK, reranked.size());
      for (size_t j = 0; j < lim; ++j) {
        if (gt.contains(reranked[j].second)) {
          hits += 1.0;
        }
      }
    }
    return hits / static_cast<double>(kQueries * kTopK);
  };

  EXPECT_GE(measure_recall(g_fp16, /*oversample=*/1, /*ef=*/64), 0.94);
  EXPECT_GE(measure_recall(g_sq8, /*oversample=*/2, /*ef=*/64), 0.90);
  // On unstructured i.i.d. 128D Gaussians all points are nearly orthogonal, so
  // verify BQ oversampling monotonically lifts recall; then test BQ on
  // realistic clustered embeddings where true neighbors share directional mass.
  const double bq_r1 = measure_recall(g_bq, /*oversample=*/1, /*ef=*/64);
  const double bq_r8 = measure_recall(g_bq, /*oversample=*/8, /*ef=*/128);
  EXPECT_GT(bq_r8, bq_r1);

  {
    std::mt19937_64 rng(7777);
    std::normal_distribution<float> center_dist(0.0f, 1.0f);
    std::normal_distribution<float> noise_dist(0.0f, 0.35f);
    constexpr size_t kClusters = 20;
    std::vector<std::vector<float>> centers(kClusters,
                                            std::vector<float>(kDim));
    for (auto& c : centers) {
      for (float& x : c) {
        x = center_dist(rng);
      }
    }
    std::vector<std::vector<float>> clustered(kNum, std::vector<float>(kDim));
    HnswGraph g_bq_clustered(kDim, VectorDistanceMetric::COSINE, 16, 64,
                             HnswVectorEncoding::BINARY_1BIT);
    for (size_t i = 0; i < kNum; ++i) {
      const auto& c = centers[i % kClusters];
      for (size_t d = 0; d < kDim; ++d) {
        clustered[i][d] = c[d] + noise_dist(rng);
      }
      ASSERT_TRUE(g_bq_clustered.Insert(MakePk(i), clustered[i], 10).ok());
    }
    double bq_hits = 0.0;
    for (size_t qi = 0; qi < kQueries; ++qi) {
      std::vector<float> q(kDim);
      const auto& c = centers[qi % kClusters];
      for (size_t d = 0; d < kDim; ++d) {
        q[d] = c[d] + noise_dist(rng);
      }
      std::vector<std::pair<double, size_t>> exact;
      exact.reserve(kNum);
      for (size_t i = 0; i < kNum; ++i) {
        exact.emplace_back(
            vector_ops::CosineDistance(q.data(), clustered[i].data(), kDim), i);
      }
      std::partial_sort(exact.begin(), exact.begin() + kTopK, exact.end());
      std::unordered_set<std::string> gt;
      for (size_t j = 0; j < kTopK; ++j) {
        gt.insert(MakePk(exact[j].second));
      }
      HnswSearchCursor cur;
      ASSERT_TRUE(
          cur.Init(&g_bq_clustered, q, /*read_ts=*/100, 64, 20000).ok());
      std::vector<HnswCandidate> cands;
      (void)cur.NextBatch(kTopK * 4u, &cands);
      std::vector<std::pair<double, std::string>> reranked;
      reranked.reserve(cands.size());
      for (const auto& cand : cands) {
        const size_t idx = std::stoull(std::string(cand.logical_pk.substr(3)));
        reranked.emplace_back(
            vector_ops::CosineDistance(q.data(), clustered[idx].data(), kDim),
            std::string(cand.logical_pk));
      }
      std::sort(reranked.begin(), reranked.end());
      for (size_t j = 0; j < std::min(kTopK, reranked.size()); ++j) {
        if (gt.contains(reranked[j].second)) {
          bq_hits += 1.0;
        }
      }
    }
    EXPECT_GE(bq_hits / static_cast<double>(kQueries * kTopK), 0.90);
  }

  // Verify persistence round-trip, manifest byte-13 encoding, corruption catch,
  // and MVCC-safe lossless compaction for every quantized encoding.
  const auto nonce =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const auto base_dir = std::filesystem::temp_directory_path() /
                        ("rocksql_hnsw_quant_" + std::to_string(nonce));
  std::filesystem::remove_all(base_dir);

  for (HnswVectorEncoding enc :
       {HnswVectorEncoding::FLOAT16, HnswVectorEncoding::SQ8_PER_VECTOR,
        HnswVectorEncoding::BINARY_1BIT}) {
    HnswGraph g(33, VectorDistanceMetric::L2, 8, 32, enc);
    const auto vecs = GenerateRandomVectors(60, 33, 777);
    for (size_t i = 0; i < vecs.size(); ++i) {
      ASSERT_TRUE(g.Insert(MakePk(i), vecs[i], 10).ok());
    }
    // Delete pk_0 at ts=20, update pk_1 at ts=25.
    g.MarkDeleted("pk_0", 20);
    ASSERT_TRUE(g.Insert("pk_1", vecs[0], 25).ok());

    const auto dir =
        base_dir / ("enc_" + std::to_string(static_cast<int>(enc)));
    const auto gpath = hnsw_format::GraphFilePath(dir, 3);
    ASSERT_TRUE(hnsw_format::SaveGraphToFile(gpath, g, 99, 25).ok());

    VectorIndexManifest man;
    man.artifact_id = 99;
    man.active_gen = 3;
    man.applied_ts = 25;
    man.dim = 33;
    man.m = 8;
    man.ef_construction = 32;
    man.metric = VectorDistanceMetric::L2;
    man.encoding = enc;
    ASSERT_TRUE(hnsw_format::SaveManifest(dir, man).ok());

    auto loaded_man = hnsw_format::LoadManifest(dir);
    ASSERT_TRUE(loaded_man.ok()) << loaded_man.status().message();
    EXPECT_EQ(loaded_man.value(), man);

    auto loaded_g = hnsw_format::LoadGraphFromFile(gpath);
    ASSERT_TRUE(loaded_g.ok()) << loaded_g.status().message();
    EXPECT_EQ(loaded_g.value().graph.encoding(), enc);
    EXPECT_EQ(loaded_g.value().graph.live_count(), g.live_count());
    EXPECT_EQ(loaded_g.value().graph.deleted_count(), g.deleted_count());

    // Compact at safe_gc_ts=15 (keeps deleted pk_0 & old pk_1 for old snaps).
    auto keep_c = loaded_g.value().graph.Compact(15);
    ASSERT_TRUE(keep_c.ok()) << keep_c.status().message();
    EXPECT_EQ(keep_c.value().encoding(), enc);
    EXPECT_EQ(keep_c.value().num_nodes(), g.num_nodes());

    // Compact at safe_gc_ts=30 (purges both obsolete nodes physically).
    auto purge_c = loaded_g.value().graph.Compact(30);
    ASSERT_TRUE(purge_c.ok()) << purge_c.status().message();
    EXPECT_EQ(purge_c.value().encoding(), enc);
    EXPECT_EQ(purge_c.value().live_count(), 59u);
    EXPECT_EQ(purge_c.value().deleted_count(), 0u);

    // Flip 1 bit in payload and confirm checksum catches corruption.
    {
      std::fstream f(gpath, std::ios::in | std::ios::out | std::ios::binary);
      ASSERT_TRUE(f.is_open());
      f.seekg(static_cast<std::streamoff>(hnsw_format::kGraphHeaderBytes + 8));
      char b = 0;
      f.read(&b, 1);
      b ^= 0x04;
      f.seekp(static_cast<std::streamoff>(hnsw_format::kGraphHeaderBytes + 8));
      f.write(&b, 1);
    }
    EXPECT_FALSE(hnsw_format::LoadGraphFromFile(gpath).ok());
  }

  // Verify extreme finite SQ8 vectors (`1e20f`, `±2e38f`) persist & reload
  // cleanly without triggering `FromDeserialized` non-finite header rejection.
  {
    HnswGraph g_huge(4, VectorDistanceMetric::L2, 8, 32,
                     HnswVectorEncoding::SQ8_PER_VECTOR);
    ASSERT_TRUE(
        g_huge.Insert("huge1", std::vector<float>{1e20f, 0.0f, 0.0f, 0.0f}, 1)
            .ok());
    ASSERT_TRUE(
        g_huge
            .Insert("huge2", std::vector<float>{-2e38f, 2e38f, 0.0f, 1e38f}, 2)
            .ok());
    const auto gpath = hnsw_format::GraphFilePath(base_dir / "sq8_extreme", 1);
    ASSERT_TRUE(hnsw_format::SaveGraphToFile(gpath, g_huge, 101, 2).ok());
    auto loaded = hnsw_format::LoadGraphFromFile(gpath);
    ASSERT_TRUE(loaded.ok()) << loaded.status().message();
    EXPECT_EQ(loaded.value().graph.live_count(), 2u);
  }

  // Verify `TryEvictFromMemory()` rejects stale epochs, does NOT clobber
  // `RELOADING`, and `InstallReloadedGraph()` refuses to resurrect `DROPPING`
  // with zero leaked `VECTOR_INDEX` bytes.
  {
    RootMemoryPool pool(/*max_query_memory_bytes=*/16ULL << 20,
                        /*oltp_shield_bytes=*/4ULL << 20);
    auto g0 = std::make_shared<HnswGraph>(4, VectorDistanceMetric::L2, 8, 32,
                                          HnswVectorEncoding::SQ8_PER_VECTOR);
    ASSERT_TRUE(g0->Insert("k1", std::vector<float>{1, 2, 3, 4}, 1).ok());
    const uint64_t b0 = g0->EstimatedMemoryBytes();
    ASSERT_TRUE(pool.ReserveVectorIndex(b0));

    IndexCatalogEntry idx_entry(
        /*iid=*/7, /*tid=*/1, "public", "idx_state", false,
        {IndexColumnDef{0, false}}, 1, false, IndexAccessMethod::HNSW,
        /*artifact_id=*/7,
        std::make_shared<HnswIndexSpec>(VectorDistanceMetric::L2, 8, 32,
                                        VectorQuantization::SQ8));
    VectorIndex vidx(/*table=*/nullptr, idx_entry, 4,
                     std::filesystem::temp_directory_path(), &pool, g0, 1, 1,
                     b0, ChangeStream::Subscription{});
    const uint64_t cur_epoch = vidx.residency_epoch();
    EXPECT_FALSE(vidx.TryEvictFromMemory(cur_epoch + 99u));
    ASSERT_TRUE(vidx.TryEvictFromMemory(cur_epoch));
    EXPECT_EQ(vidx.state(), SidecarResidencyState::EVICTED);
    uint64_t reload_epoch = 0;
    ASSERT_TRUE(vidx.TryBeginReload(&reload_epoch));
    EXPECT_EQ(vidx.state(), SidecarResidencyState::RELOADING);

    // Concurrent eviction during active reload must be a safe no-op!
    EXPECT_FALSE(vidx.TryEvictFromMemory(reload_epoch));
    EXPECT_EQ(vidx.state(), SidecarResidencyState::RELOADING);

    // Concurrent drop during reload must prevent resurrection and free bytes!
    vidx.MarkDroppingAndClose();
    EXPECT_TRUE(vidx.is_dropping());
    EXPECT_EQ(vidx.state(), SidecarResidencyState::FAILED);
    ASSERT_TRUE(pool.ReserveVectorIndex(b0));
    EXPECT_FALSE(vidx.InstallReloadedGraph(reload_epoch, g0, VectorDeltaStore{},
                                           1, 1, 2, b0, 0,
                                           ChangeStream::Subscription{}, 0));
    EXPECT_TRUE(vidx.is_dropping());
    EXPECT_EQ(vidx.state(), SidecarResidencyState::FAILED);
    EXPECT_EQ(pool.VectorIndexBytes(), 0u);
  }

  std::error_code ec;
  std::filesystem::remove_all(base_dir, ec);
}

TEST(HnswGraphTest, ApplySingleEventDefersVisibleTsToBatchBoundary) {
  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 1;
  tbl->schema_name = "public";
  tbl->table_name = "docs";
  tbl->schema_version = 1;
  tbl->columns = {
      ColumnDef(/*id=*/1, "id", LogicalType{TypeId::INT4},
                /*is_nullable=*/false),
      ColumnDef(/*id=*/2, "emb", LogicalType::Vector(3), /*is_nullable=*/true),
  };

  IndexCatalogEntry idx_entry(
      /*iid=*/11, /*tid=*/1, "public", "idx_docs_vec", false,
      {IndexColumnDef{1, false}}, 1, false, IndexAccessMethod::HNSW,
      /*artifact_id=*/11,
      std::make_shared<HnswIndexSpec>(VectorDistanceMetric::L2, 8, 32,
                                      VectorQuantization::NONE));

  RootMemoryPool pool(/*limit_bytes=*/0);
  auto g0 = std::make_shared<HnswGraph>(3, VectorDistanceMetric::L2, 8, 32);
  VectorIndex vidx(tbl, idx_entry, /*dim=*/3,
                   std::filesystem::temp_directory_path(), &pool, g0,
                   /*initial_applied_ts=*/1, /*initial_gen=*/1,
                   /*initial_tracked_bytes=*/0, ChangeStream::Subscription{});
  ASSERT_EQ(vidx.visible_ts(), 1u);

  auto pack_vec = [](float a, float b, float c) {
    const float v[3] = {a, b, c};
    return Value::MakeVector(
        std::string(reinterpret_cast<const char*>(v), sizeof(v)), 3);
  };
  const std::vector<Value> row1 = {Value::MakeInt4(1),
                                   pack_vec(1.0f, 0.0f, 0.0f)};
  const std::vector<Value> row2 = {Value::MakeInt4(2),
                                   pack_vec(1337.0f, 0.0f, 0.0f)};

  ChangeEvent ev1;
  ev1.table_id = 1;
  ev1.commit_ts = 10;
  ev1.op = ChangeOp::PUT;
  ev1.logical_pk = "pk_1";
  ev1.row_payload = RowCodec::EncodeLiveRow(1, row1);

  ChangeEvent ev2;
  ev2.table_id = 1;
  ev2.commit_ts = 10;
  ev2.op = ChangeOp::PUT;
  ev2.logical_pk = "pk_2";
  ev2.row_payload = RowCodec::EncodeLiveRow(1, row2);

  // Applying individual events of a multi-row transaction MUST NOT advance
  // `visible_ts_` prematurely before the batch boundary completes.
  ASSERT_TRUE(vidx.ApplySingleEvent(ev1).ok());
  EXPECT_EQ(vidx.visible_ts(), 1u);
  ASSERT_TRUE(vidx.ApplySingleEvent(ev2).ok());
  EXPECT_EQ(vidx.visible_ts(), 1u);

  // DELETE and TRUNCATE events must also defer visibility advance to caller.
  ChangeEvent del_ev;
  del_ev.table_id = 1;
  del_ev.commit_ts = 12;
  del_ev.op = ChangeOp::DELETE;
  del_ev.logical_pk = "pk_1";
  ASSERT_TRUE(vidx.ApplySingleEvent(del_ev).ok());
  EXPECT_EQ(vidx.visible_ts(), 1u);

  // Batch-boundary advance makes the full transaction visible atomically.
  vidx.AdvanceVisibleTs(10);
  EXPECT_EQ(vidx.visible_ts(), 10u);

  const float query[3] = {1337.0f, 0.0f, 0.0f};
  VectorIndexSearchSnapshot snap;
  ASSERT_TRUE(vidx.SnapshotForSearch(/*read_ts=*/10, query, &snap));
  ASSERT_EQ(snap.delta_candidates.size(), 2u);
  EXPECT_EQ(snap.delta_candidates[0].logical_pk, "pk_2");

  ChangeEvent trunc_ev;
  trunc_ev.table_id = 1;
  trunc_ev.commit_ts = 20;
  trunc_ev.op = ChangeOp::TRUNCATE;
  ASSERT_TRUE(vidx.ApplySingleEvent(trunc_ev).ok());
  EXPECT_EQ(vidx.visible_ts(), 10u);
}

TEST(HnswGraphTest, VectorIndexManagerGen2Parity) {
  const auto nonce =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const auto db_dir = std::filesystem::temp_directory_path() /
                      ("rocksql_vec_gen2_parity_" + std::to_string(nonce));
  std::error_code ec;
  std::filesystem::remove_all(db_dir, ec);

  RocksEngineOptions opts;
  opts.sync_wal = false;
  auto eng_res = RocksEngine::Open(db_dir.string(), opts);
  ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
  auto engine = std::move(eng_res).value();

  TxnManager txn_mgr(engine.get(), /*sync_wal=*/false);
  auto cat_res = Catalog::Load(engine.get(), /*sync_wal=*/false);
  ASSERT_TRUE(cat_res.ok()) << cat_res.status().message();
  auto cat = std::move(cat_res).value();

  RootMemoryPool pool(/*max_query_memory_bytes=*/16ULL << 20,
                      /*oltp_shield_bytes=*/4ULL << 20);
  VectorIndexManager mgr(engine.get(), &txn_mgr, cat.get(), &pool, nullptr);
  ASSERT_TRUE(mgr.RecoverOnOpen().ok());

  CreateTableRequest req;
  req.table_name = "vec_items";
  req.columns = {
      {0, "id", {TypeId::INT4}, false},
      {1, "emb", LogicalType::Vector(3), true},
  };
  req.pk_column_names = {"id"};
  auto tbl_txn =
      txn_mgr.Begin(IsolationLevel::READ_COMMITTED, AccessMode::READ_WRITE);
  ASSERT_NE(tbl_txn, nullptr);
  auto tbl_res = cat->CreateTableInTxn(req, tbl_txn.get());
  ASSERT_TRUE(tbl_res.ok()) << tbl_res.status().message();
  ASSERT_TRUE(tbl_txn->CommitStatement().ok());
  ASSERT_TRUE(txn_mgr.Commit(tbl_txn.get(), cat.get()).ok());
  auto tbl = tbl_res.value();

  auto pack_vec = [](float a, float b, float c) {
    const float v[3] = {a, b, c};
    return Value::MakeVector(
        std::string(reinterpret_cast<const char*>(v), sizeof(v)), 3);
  };
  auto insert_row = [&](int32_t id, float a, float b, float c) {
    auto txn = txn_mgr.Begin();
    ASSERT_NE(txn, nullptr);
    const Value pk[1] = {Value::MakeInt4(id)};
    const std::string key = KeyCodec::EncodeTableLogicalKey(tbl->table_id, pk);
    const std::vector<Value> row = {Value::MakeInt4(id), pack_vec(a, b, c)};
    const std::string val = RowCodec::EncodeLiveRow(tbl->schema_version, row);
    ASSERT_TRUE(txn->BufferPut(key, val, WriteIntent::INSERT).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(txn.get()).ok());
  };
  insert_row(1, 1.0f, 0.0f, 0.0f);

  const uint64_t aid = cat->AllocateSidecarArtifactId().value();
  CreateIndexRequest ireq;
  ireq.table_name = "vec_items";
  ireq.index_name = "idx_vec_items";
  ireq.key_columns = {{1, false}};
  ireq.access_method = IndexAccessMethod::HNSW;
  ireq.sidecar_artifact_id = aid;
  ireq.am_spec = std::make_shared<HnswIndexSpec>(VectorDistanceMetric::L2, 8,
                                                 32, VectorQuantization::NONE);
  auto idx_txn =
      txn_mgr.Begin(IsolationLevel::READ_COMMITTED, AccessMode::READ_WRITE);
  ASSERT_NE(idx_txn, nullptr);
  auto idx_res = cat->CreateIndexInTxn(ireq, idx_txn.get());
  ASSERT_TRUE(idx_res.ok()) << idx_res.status().message();
  ASSERT_TRUE(idx_txn->CommitStatement().ok());
  ASSERT_TRUE(txn_mgr.Commit(idx_txn.get(), cat.get()).ok());
  tbl = cat->GetTable("public", "vec_items").value();
  ASSERT_EQ(tbl->indexes.size(), 1u);
  const IndexCatalogEntry entry = tbl->indexes[0];

  ChangeStream::Subscription pre_sub =
      txn_mgr.change_stream()->Subscribe({tbl->table_id});
  const uint64_t snap_ts = txn_mgr.CurrentTimestamp();
  ASSERT_TRUE(mgr.PrebuildIndexSnapshotToDir(tbl, entry, snap_ts).ok());
  auto pre_man = hnsw_format::LoadManifest(mgr.ArtifactDirPath(aid));
  ASSERT_TRUE(pre_man.ok()) << pre_man.status().message();
  EXPECT_EQ(pre_man.value().min_visible_snapshot_ts, snap_ts);

  ASSERT_TRUE(mgr.ActivatePrebuiltIndex(tbl, entry, std::move(pre_sub), snap_ts,
                                        snap_ts)
                  .ok());
  auto vidx = mgr.GetIndex(entry.index_id);
  ASSERT_NE(vidx, nullptr);
  const uint64_t durable_ts = vidx->applied_ts();
  EXPECT_EQ(durable_ts, snap_ts);

  // (a) `MinDurableAppliedTs()` MUST pin an `EVICTED` HNSW index.
  ASSERT_TRUE(vidx->TryEvictFromMemory(vidx->residency_epoch()));
  EXPECT_EQ(vidx->state(), SidecarResidencyState::EVICTED);
  EXPECT_EQ(mgr.MinDurableAppliedTs(), durable_ts);

  // (b) `ReclaimRetiredArtifact` blocks behind an active `ArtifactIoGate` write
  //     guard, prevents subsequent forced compaction from recreating the dir,
  //     and fences late `ActivatePrebuiltIndex` resurrection via
  //     `RegisterIndexIfLive`.
  ASSERT_TRUE(
      mgr.WaitForVisibleTs(entry.index_id, aid, snap_ts, /*timeout_ms=*/2000)
          .ok());
  insert_row(2, 0.0f, 1.0f, 0.0f);
  ASSERT_TRUE(mgr.SyncIndexNow(entry.index_id).ok());
  EXPECT_TRUE(vidx->IsDirty());

  {
    auto io_guard = mgr.artifact_io_gate()->TryBeginWrite(aid);
    ASSERT_TRUE(static_cast<bool>(io_guard));
    std::atomic<bool> reclaim_done{false};
    std::thread reclaimer([&]() {
      mgr.ReclaimRetiredArtifact(aid);
      reclaim_done.store(true, std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    EXPECT_FALSE(reclaim_done.load(std::memory_order_acquire));
    io_guard.Release();
    reclaimer.join();
    EXPECT_TRUE(reclaim_done.load(std::memory_order_acquire));
  }
  EXPECT_FALSE(std::filesystem::exists(mgr.ArtifactDirPath(aid), ec));
  ASSERT_TRUE(mgr.CompactIndex(entry.index_id, 0, /*force=*/true).ok());
  EXPECT_FALSE(std::filesystem::exists(mgr.ArtifactDirPath(aid), ec));

  // Re-stage files under the already-retired `aid` and attempt late activation.
  ASSERT_TRUE(mgr.PrebuildIndexSnapshotToDir(tbl, entry, snap_ts).ok());
  mgr.OnIndexDropped(entry.index_id);
  EXPECT_EQ(mgr.GetIndex(entry.index_id), nullptr);
  ChangeStream::Subscription stale_sub =
      txn_mgr.change_stream()->Subscribe({tbl->table_id});
  ASSERT_TRUE(mgr.ActivatePrebuiltIndex(tbl, entry, std::move(stale_sub),
                                        snap_ts, snap_ts)
                  .ok());
  EXPECT_EQ(mgr.GetIndex(entry.index_id), nullptr);

  // (c) `RecoverOnOpen()` sweeps orphan `v_999999` while retaining an artifact
  //     ID pending in `catalog->deferred_drop_queue()`.
  const uint64_t pending_aid = cat->AllocateSidecarArtifactId().value();
  const auto orphan_dir = mgr.ArtifactDirPath(999999u);
  const auto pending_dir = mgr.ArtifactDirPath(pending_aid);
  std::filesystem::create_directories(orphan_dir, ec);
  std::filesystem::create_directories(pending_dir, ec);
  ASSERT_TRUE(std::filesystem::exists(orphan_dir, ec));
  ASSERT_TRUE(std::filesystem::exists(pending_dir, ec));

  DeferredDropEntry dde;
  dde.drop_id = cat->deferred_drop_queue()->AllocateDropId();
  dde.drop_ts = txn_mgr.CurrentTimestamp() + 1000u;
  dde.retired_sidecars.push_back(
      RetiredSidecarArtifact{SidecarKind::VECTOR_INDEX, pending_aid});
  cat->deferred_drop_queue()->OnCommitted(std::move(dde));

  VectorIndexManager mgr2(engine.get(), &txn_mgr, cat.get(), &pool, nullptr);
  ASSERT_TRUE(mgr2.RecoverOnOpen().ok());
  EXPECT_FALSE(std::filesystem::exists(orphan_dir, ec));
  EXPECT_TRUE(std::filesystem::exists(pending_dir, ec));

  mgr2.Stop();
  mgr.Stop();
  cat.reset();
  engine.reset();
  std::filesystem::remove_all(db_dir, ec);
}

TEST(HnswGraphTest, VectorIndexSchemaRefreshWithoutResync) {
  const auto nonce =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const auto db_dir = std::filesystem::temp_directory_path() /
                      ("rocksql_vec_schema_refresh_" + std::to_string(nonce));
  std::error_code ec;
  std::filesystem::remove_all(db_dir, ec);

  RocksEngineOptions opts;
  opts.sync_wal = false;
  auto eng_res = RocksEngine::Open(db_dir.string(), opts);
  ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
  auto engine = std::move(eng_res).value();

  TxnManager txn_mgr(engine.get(), /*sync_wal=*/false);
  auto cat_res = Catalog::Load(engine.get(), /*sync_wal=*/false);
  ASSERT_TRUE(cat_res.ok()) << cat_res.status().message();
  auto cat = std::move(cat_res).value();

  RootMemoryPool pool(/*max_query_memory_bytes=*/16ULL << 20,
                      /*oltp_shield_bytes=*/4ULL << 20);
  VectorIndexManager mgr(engine.get(), &txn_mgr, cat.get(), &pool, nullptr);
  ASSERT_TRUE(mgr.RecoverOnOpen().ok());

  CreateTableRequest req;
  req.table_name = "vec_evo";
  req.columns = {
      {0, "id", {TypeId::INT4}, false},
      {1, "emb", LogicalType::Vector(3), true},
  };
  req.pk_column_names = {"id"};
  auto tbl_txn =
      txn_mgr.Begin(IsolationLevel::READ_COMMITTED, AccessMode::READ_WRITE);
  ASSERT_NE(tbl_txn, nullptr);
  auto tbl_res = cat->CreateTableInTxn(req, tbl_txn.get());
  ASSERT_TRUE(tbl_res.ok()) << tbl_res.status().message();
  ASSERT_TRUE(tbl_txn->CommitStatement().ok());
  ASSERT_TRUE(txn_mgr.Commit(tbl_txn.get(), cat.get()).ok());
  auto tbl_v1 = tbl_res.value();

  const uint64_t aid = cat->AllocateSidecarArtifactId().value();
  CreateIndexRequest ireq;
  ireq.table_name = "vec_evo";
  ireq.index_name = "idx_vec_evo";
  ireq.key_columns = {{1, false}};
  ireq.access_method = IndexAccessMethod::HNSW;
  ireq.sidecar_artifact_id = aid;
  ireq.am_spec = std::make_shared<HnswIndexSpec>(VectorDistanceMetric::L2, 8,
                                                 32, VectorQuantization::NONE);
  auto idx_txn =
      txn_mgr.Begin(IsolationLevel::READ_COMMITTED, AccessMode::READ_WRITE);
  ASSERT_NE(idx_txn, nullptr);
  ASSERT_TRUE(cat->CreateIndexInTxn(ireq, idx_txn.get()).ok());
  ASSERT_TRUE(idx_txn->CommitStatement().ok());
  ASSERT_TRUE(txn_mgr.Commit(idx_txn.get(), cat.get()).ok());
  tbl_v1 = cat->GetTable("public", "vec_evo").value();
  const IndexCatalogEntry entry = tbl_v1->indexes[0];

  ChangeStream::Subscription pre_sub =
      txn_mgr.change_stream()->Subscribe({tbl_v1->table_id});
  const uint64_t snap_ts = txn_mgr.CurrentTimestamp();
  ASSERT_TRUE(mgr.PrebuildIndexSnapshotToDir(tbl_v1, entry, snap_ts).ok());
  ASSERT_TRUE(mgr.ActivatePrebuiltIndex(tbl_v1, entry, std::move(pre_sub),
                                        snap_ts, snap_ts)
                  .ok());
  auto vidx = mgr.GetIndex(entry.index_id);
  ASSERT_NE(vidx, nullptr);
  const uint64_t gen_before = vidx->active_gen();
  EXPECT_EQ(gen_before, 1u);

  // Commit O(1) `ADD COLUMN` in Catalog WITHOUT calling `mgr.OnTableCommitted`.
  {
    auto ddl_txn =
        txn_mgr.Begin(IsolationLevel::READ_COMMITTED, AccessMode::READ_WRITE);
    ASSERT_NE(ddl_txn, nullptr);
    auto cur = cat->GetTableById(tbl_v1->table_id, {ddl_txn.get()}).value();
    auto upd = std::make_shared<TableCatalogEntry>(*cur);
    SchemaVersionEntry old_layout;
    old_layout.schema_version = cur->schema_version;
    old_layout.physical_col_ids = {0u, 1u};
    upd->schema_history.push_back(std::move(old_layout));
    upd->schema_version = static_cast<uint16_t>(cur->schema_version + 1u);
    ColumnDef extra(/*id=*/2u, "note", LogicalType{TypeId::TEXT},
                    /*is_nullable=*/true);
    extra.missing_default_value = Value::Null(LogicalType{TypeId::TEXT});
    upd->columns.push_back(std::move(extra));
    upd->next_col_id = 3u;
    upd->RefreshEvolutionLayouts();
    TableOverlayMutationFlags flags;
    ASSERT_TRUE(
        cat->StageTableMutationInTxn(ddl_txn.get(), upd, flags).ok());
    ASSERT_TRUE(ddl_txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(ddl_txn.get(), cat.get()).ok());
  }

  auto tbl_v2 = cat->GetTable("public", "vec_evo").value();
  ASSERT_EQ(tbl_v2->schema_version, tbl_v1->schema_version + 1u);

  // Insert a row encoded at `tbl_v2->schema_version` with 3 columns.
  const float raw_vec[3] = {5.0f, 0.0f, 0.0f};
  {
    auto dml_txn = txn_mgr.Begin();
    ASSERT_NE(dml_txn, nullptr);
    const Value pk[1] = {Value::MakeInt4(42)};
    const std::string key =
        KeyCodec::EncodeTableLogicalKey(tbl_v2->table_id, pk);
    const std::vector<Value> row = {
        Value::MakeInt4(42),
        Value::MakeVector(
            std::string(reinterpret_cast<const char*>(raw_vec),
                        sizeof(raw_vec)),
            3),
        Value::MakeText("after_add_column"),
    };
    const std::string val =
        RowCodec::EncodeLiveRow(tbl_v2->schema_version, row);
    ASSERT_TRUE(dml_txn->BufferPut(key, val, WriteIntent::INSERT).ok());
    ASSERT_TRUE(dml_txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(dml_txn.get()).ok());
  }

  ASSERT_TRUE(mgr.SyncIndexNow(entry.index_id).ok());
  // Schema refresh MUST apply the event in place without triggering a full
  // snapshot resync (which increments `active_gen_`).
  EXPECT_EQ(vidx->active_gen(), gen_before);
  EXPECT_EQ(vidx->table()->schema_version, tbl_v2->schema_version);

  VectorIndexSearchSnapshot snap;
  ASSERT_TRUE(vidx->SnapshotForSearch(txn_mgr.CurrentTimestamp(), raw_vec,
                                      &snap));
  EXPECT_EQ(snap.delta_candidates.size(), 1u);

  mgr.Stop();
  cat.reset();
  engine.reset();
  std::filesystem::remove_all(db_dir, ec);
}

}  // namespace
}  // namespace rocksql
