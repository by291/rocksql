// =============================================================================
// tests/unit/bm25_segment_test.cpp — BM25F Segment, WAND, Format & Delta Tests
// =============================================================================

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/deferred_drop_queue.hpp"
#include "runtime/memory_pool.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "text/text_query.hpp"
#include "text/text_tokenizer.hpp"
#include "text_index/bm25_format.hpp"
#include "text_index/bm25_segment.hpp"
#include "text_index/text_delta_store.hpp"
#include "text_index/text_index.hpp"
#include "text_index/text_index_manager.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

using text_query::ComputeOkapiIdf;
using text_query::ComputeOkapiTermScore;
using text_query::MatchesBm25Query;
using text_query::ParseBm25Query;
using text_query::ParsedBm25Query;
using text_query::TokenizedDocument;
using text_query::TokenizeDocumentFields;

// Reference brute-force BM25/BM25F ranker used to validate exact score parity
// and deterministic PK tie-breaks against Block-Max WAND.
struct BruteForceDoc {
  std::string pk;
  TokenizedDocument doc;
};

std::vector<std::pair<std::string, double>> BruteForceRank(
    const std::vector<BruteForceDoc>& docs, const ParsedBm25Query& query,
    float k1, float b) {
  uint64_t live_docs = 0;
  double total_len = 0.0;
  std::vector<uint64_t> dfs(query.unique_positive_terms.size(), 0);

  for (const auto& d : docs) {
    if (d.doc.is_all_null) {
      continue;
    }
    ++live_docs;
    total_len += d.doc.weighted_doc_len;
    for (size_t i = 0; i < query.unique_positive_terms.size(); ++i) {
      if (d.doc.postings.contains(query.unique_positive_terms[i])) {
        ++dfs[i];
      }
    }
  }

  const uint64_t n = std::max<uint64_t>(1, live_docs);
  const double avgdl = (live_docs > 0 && total_len > 0.0)
                           ? (total_len / static_cast<double>(live_docs))
                           : 1.0;

  std::vector<double> idfs(query.unique_positive_terms.size(), 0.0);
  for (size_t i = 0; i < dfs.size(); ++i) {
    idfs[i] = ComputeOkapiIdf(n, dfs[i]);
  }

  std::vector<std::pair<std::string, double>> out;
  for (const auto& d : docs) {
    if (d.doc.is_all_null || !MatchesBm25Query(d.doc, query)) {
      continue;
    }
    double score = 0.0;
    for (size_t i = 0; i < query.unique_positive_terms.size(); ++i) {
      const auto it = d.doc.postings.find(query.unique_positive_terms[i]);
      if (it == d.doc.postings.end()) {
        continue;
      }
      // Match segment fixed-point `tf_x16` quantization (`round(tf * 16) / 16`).
      const double quantized_tf =
          std::round(static_cast<double>(it->second.weighted_tf) *
                     kBm25TfScale) /
          static_cast<double>(kBm25TfScale);
      score += ComputeOkapiTermScore(quantized_tf, d.doc.weighted_doc_len,
                                     avgdl, idfs[i], k1, b);
    }
    out.emplace_back(d.pk, score);
  }

  std::sort(out.begin(), out.end(), [](const auto& lhs, const auto& rhs) {
    if (lhs.second != rhs.second) {
      return lhs.second > rhs.second;
    }
    return lhs.first < rhs.first;
  });
  return out;
}

TEST(Bm25SegmentTest, MultiColumnBm25FScoreParityAndPhrases) {
  const std::vector<float> weights = {2.0f, 1.0f};
  const float k1 = 1.2f;
  const float b = 0.75f;
  Bm25SegmentBuilder builder(TextTokenizerKind::STANDARD, k1, b, weights);

  struct RawRow {
    std::string pk;
    std::optional<std::string> title;
    std::optional<std::string> body;
  };
  const std::vector<RawRow> rows = {
      {"pk_01", "vector database engine", "fast hnsw search and hybrid rag"},
      {"pk_02", "cooking recipes", "vector database engine mentioned in body"},
      {"pk_03", "database systems", "acid transactions and mvcc snapshots"},
      {"pk_04", "vector vector", "repeat repeat phrase"},
      {"pk_05", std::nullopt, std::nullopt},
      {"pk_06", "分布式向量数据库", "支持混合检索与全文索引"},
  };

  std::vector<BruteForceDoc> ref_docs;
  for (const auto& r : rows) {
    std::vector<std::optional<std::string_view>> fields;
    fields.push_back(r.title ? std::optional<std::string_view>(*r.title)
                             : std::nullopt);
    fields.push_back(r.body ? std::optional<std::string_view>(*r.body)
                            : std::nullopt);
    TokenizedDocument doc =
        TokenizeDocumentFields(fields, weights, TextTokenizerKind::STANDARD);
    if (!doc.is_all_null) {
      builder.AddDocument(r.pk, doc, /*insert_ts=*/10);
      ref_docs.push_back({r.pk, std::move(doc)});
    }
  }

  const Bm25Segment seg = builder.Build();
  EXPECT_EQ(seg.live_docs(), 5u);
  EXPECT_GT(seg.num_terms(), 10u);

  const std::vector<std::string> queries = {
      "vector database",
      "\"vector database\"",
      "\"vector vector\"",
      "vector -recipes",
      "database AND mvcc",
      "向量数据库",
      "\"database engine\" -cooking",
  };

  const TextDeltaPkSet empty_superseded;
  for (const auto& q_str : queries) {
    const ParsedBm25Query q =
        ParseBm25Query(q_str, TextTokenizerKind::STANDARD);
    const std::vector<uint64_t> zero_extra(q.unique_positive_terms.size(), 0);
    const EffectiveBm25Stats stats = seg.ComputeEffectiveStats(
        /*read_ts=*/100, /*seg_applied_ts=*/10, q.unique_positive_terms,
        empty_superseded, 0, 0.0, zero_extra);

    Bm25SearchCursor cursor;
    ASSERT_TRUE(cursor
                    .Init(&seg, &q, &stats, /*read_ts=*/100,
                          /*ordered_by_score=*/true)
                    .ok());

    std::vector<Bm25Candidate> got;
    std::vector<Bm25Candidate> batch;
    while (cursor.NextBatch(32, &batch)) {
      got.insert(got.end(), batch.begin(), batch.end());
    }
    std::sort(got.begin(), got.end(), [](const auto& lhs, const auto& rhs) {
      if (lhs.score != rhs.score) {
        return lhs.score > rhs.score;
      }
      return lhs.logical_pk < rhs.logical_pk;
    });

    const auto expected = BruteForceRank(ref_docs, q, k1, b);
    ASSERT_EQ(got.size(), expected.size()) << "query: " << q_str;
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_EQ(got[i].logical_pk, expected[i].first) << "query: " << q_str;
      EXPECT_NEAR(got[i].score, expected[i].second, 1e-6)
          << "query: " << q_str << " pk: " << expected[i].first;
    }
  }

  // Verify title weight (2.0) boosts `pk_01` above `pk_02` for "vector database".
  {
    const ParsedBm25Query q =
        ParseBm25Query("vector database", TextTokenizerKind::STANDARD);
    const auto expected = BruteForceRank(ref_docs, q, k1, b);
    ASSERT_GE(expected.size(), 2u);
    EXPECT_EQ(expected[0].first, "pk_01");
    EXPECT_GT(expected[0].second, expected[1].second);
  }
}

TEST(Bm25SegmentTest, BlockMaxWandSkipsBlocksAndPreservesExactTopKAndTies) {
  const std::vector<float> weights = {1.0f};
  const float k1 = 1.2f;
  const float b = 0.75f;
  Bm25SegmentBuilder builder(TextTokenizerKind::STANDARD, k1, b, weights);

  std::vector<BruteForceDoc> ref_docs;
  constexpr uint32_t kNumDocs = 700;  // Spans 6 x 128-doc blocks.

  for (uint32_t i = 0; i < kNumDocs; ++i) {
    char pk_buf[16];
    std::snprintf(pk_buf, sizeof(pk_buf), "pk_%04u", i);
    std::string body;

    if (i < 12) {
      // High-scoring docs in block 0, including deliberate identical-score ties.
      body = "rocksql rocksql rocksql wand search engine";
    } else if (i % 7 == 0) {
      // Medium-scoring long documents spread across blocks 1..5.
      body =
          "rocksql filler0 filler1 filler2 filler3 filler4 filler5 filler6 "
          "filler7 filler8 filler9 filler10 filler11 filler12 filler13 "
          "filler14 filler15 filler16 filler17 filler18 filler19 search";
    } else if (i == 680 || i == 681) {
      // Two tied high-scoring docs deep in the final block to verify WAND never
      // skips a block that can tie or beat the top-K threshold.
      body = "rocksql rocksql rocksql wand search engine";
    } else {
      // Low-scoring long docs containing only one common term.
      body =
          "rocksql alpha beta gamma delta epsilon zeta eta theta iota kappa "
          "lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega";
    }

    std::vector<std::optional<std::string_view>> fields = {body};
    TokenizedDocument doc =
        TokenizeDocumentFields(fields, weights, TextTokenizerKind::STANDARD);
    builder.AddDocument(pk_buf, doc, /*insert_ts=*/1);
    ref_docs.push_back({pk_buf, std::move(doc)});
  }

  const Bm25Segment seg = builder.Build();
  const ParsedBm25Query q =
      ParseBm25Query("rocksql wand search", TextTokenizerKind::STANDARD);
  const TextDeltaPkSet empty_superseded;
  const std::vector<uint64_t> zero_extra(q.unique_positive_terms.size(), 0);
  const EffectiveBm25Stats stats = seg.ComputeEffectiveStats(
      /*read_ts=*/10, /*seg_applied_ts=*/1, q.unique_positive_terms,
      empty_superseded, 0, 0.0, zero_extra);

  Bm25SearchCursor cursor;
  ASSERT_TRUE(cursor
                  .Init(&seg, &q, &stats, /*read_ts=*/10,
                        /*ordered_by_score=*/true)
                  .ok());

  constexpr size_t kTopK = 10;
  std::vector<std::pair<std::string, double>> top_k;
  std::vector<Bm25Candidate> batch;
  while (cursor.NextBatch(8, &batch)) {
    for (const auto& c : batch) {
      top_k.emplace_back(std::string(c.logical_pk), c.score);
    }
    std::sort(top_k.begin(), top_k.end(), [](const auto& lhs, const auto& rhs) {
      if (lhs.second != rhs.second) {
        return lhs.second > rhs.second;
      }
      return lhs.first < rhs.first;
    });
    if (top_k.size() > kTopK) {
      top_k.resize(kTopK);
    }
    if (top_k.size() == kTopK) {
      cursor.UpdateMinScoreThreshold(top_k.back().second);
    }
  }

  // Block-Max WAND must skip intermediate low-upper-bound blocks.
  EXPECT_GT(cursor.blocks_skipped(), 0u);

  const auto expected = BruteForceRank(ref_docs, q, k1, b);
  ASSERT_GE(expected.size(), kTopK);
  ASSERT_EQ(top_k.size(), kTopK);
  for (size_t i = 0; i < kTopK; ++i) {
    EXPECT_EQ(top_k[i].first, expected[i].first) << "rank " << i;
    EXPECT_NEAR(top_k[i].second, expected[i].second, 1e-6) << "rank " << i;
  }

  // Also test unordered filter streaming (must visit every matching document).
  Bm25SearchCursor filter_cursor;
  ASSERT_TRUE(filter_cursor
                  .Init(&seg, &q, &stats, /*read_ts=*/10,
                        /*ordered_by_score=*/false)
                  .ok());
  size_t filter_count = 0;
  while (filter_cursor.NextBatch(64, &batch)) {
    filter_count += batch.size();
  }
  EXPECT_EQ(filter_count, expected.size());
}

TEST(Bm25SegmentTest, MvccRepeatableReadAndZeroRetokenizationCompact) {
  const std::vector<float> weights = {1.0f};
  Bm25SegmentBuilder builder(TextTokenizerKind::ENGLISH, 1.2f, 0.75f, weights);

  auto tok = [&](std::string_view s) {
    std::vector<std::optional<std::string_view>> fields = {s};
    return TokenizeDocumentFields(fields, weights, TextTokenizerKind::ENGLISH);
  };

  // Initial committed segment at applied_ts = 10.
  builder.AddDocument("k1", tok("running databases fast"), /*insert_ts=*/5);
  builder.AddDocument("k2", tok("storage engine compaction"), /*insert_ts=*/5);
  // Update k1 at ts = 10 inside segment (old doc gets delete_ts = 10).
  builder.AddDocument("k1", tok("vector quantization engine"),
                      /*insert_ts=*/10);

  const Bm25Segment seg = builder.Build();
  EXPECT_EQ(seg.num_docs(), 3u);
  EXPECT_EQ(seg.live_docs(), 2u);
  EXPECT_EQ(seg.deleted_docs(), 1u);

  // At read_ts = 7 (REPEATABLE READ), k1 must match "run" (stemmed from
  // "running") and NOT match "vector".
  {
    const ParsedBm25Query q_run =
        ParseBm25Query("running", TextTokenizerKind::ENGLISH);
    const TextDeltaPkSet empty_superseded;
    const std::vector<uint64_t> zero_extra(q_run.unique_positive_terms.size(),
                                           0);
    const EffectiveBm25Stats stats = seg.ComputeEffectiveStats(
        /*read_ts=*/7, /*seg_applied_ts=*/10, q_run.unique_positive_terms,
        empty_superseded, 0, 0.0, zero_extra);
    EXPECT_EQ(stats.live_docs, 2u);

    Bm25SearchCursor cursor;
    ASSERT_TRUE(cursor.Init(&seg, &q_run, &stats, /*read_ts=*/7, true).ok());
    std::vector<Bm25Candidate> batch;
    ASSERT_TRUE(cursor.NextBatch(16, &batch));
    ASSERT_EQ(batch.size(), 1u);
    EXPECT_EQ(batch[0].logical_pk, "k1");
  }

  // Add post-checkpoint mutations into TextDeltaStore at ts = 20 and ts = 30.
  TextDeltaStore delta;
  delta.ApplyPut("k2", /*commit_ts=*/20, tok("distributed fulltext search"));
  delta.ApplyPut("k3", /*commit_ts=*/25, tok("hybrid rrf ranking engine"));
  delta.ApplyDelete("k1", /*commit_ts=*/30);

  // Verify TextDeltaStore ResolveVisible and SummarizeVisibleAt.
  EXPECT_NE(delta.ResolveVisible("k2", 20), nullptr);
  EXPECT_EQ(delta.ResolveVisible("k2", 19), nullptr);
  ASSERT_NE(delta.ResolveVisible("k1", 30), nullptr);
  EXPECT_TRUE(delta.ResolveVisible("k1", 30)->is_delete);

  const ParsedBm25Query q_engine =
      ParseBm25Query("engine", TextTokenizerKind::ENGLISH);
  const TextDeltaStatsSummary summary =
      delta.SummarizeVisibleAt(/*read_ts=*/30, q_engine.unique_positive_terms);
  EXPECT_EQ(summary.live_docs, 2u);  // k2 and k3 are live in delta; k1 deleted.
  EXPECT_EQ(summary.superseded_pks.size(), 3u);
  EXPECT_EQ(summary.term_dfs[0], 1u);  // only k3 has "engine".

  // Compact with safe_gc_ts = 15, compact_ts = 30:
  //   - old k1 (delete_ts = 10 <= 15) is GC'd;
  //   - k1 (ts = 10 -> deleted at 30 > 15) is RETAINED for snapshots in [15, 30);
  //   - k2 (ts = 5 -> updated at 20 > 15) retains old version + new version;
  //   - k3 (ts = 25) is folded as live.
  auto compacted_res =
      seg.Compact(/*safe_gc_ts=*/15, &delta, /*compact_ts=*/30);
  ASSERT_TRUE(compacted_res.ok()) << compacted_res.status().message();
  const Bm25Segment compacted = std::move(compacted_res).value();
  EXPECT_EQ(compacted.live_docs(), 2u);  // k2 (v20) and k3 (v25)

  // Snapshot at read_ts = 18 sees pre-update k2 ("compaction") and pre-delete k1 ("vector").
  {
    const ParsedBm25Query q_comp =
        ParseBm25Query("compaction", TextTokenizerKind::ENGLISH);
    const TextDeltaPkSet empty_superseded;
    const std::vector<uint64_t> zero_extra(q_comp.unique_positive_terms.size(),
                                           0);
    const EffectiveBm25Stats stats = compacted.ComputeEffectiveStats(
        /*read_ts=*/18, /*seg_applied_ts=*/30, q_comp.unique_positive_terms,
        empty_superseded, 0, 0.0, zero_extra);
    Bm25SearchCursor cursor;
    ASSERT_TRUE(
        cursor.Init(&compacted, &q_comp, &stats, /*read_ts=*/18, true).ok());
    std::vector<Bm25Candidate> batch;
    ASSERT_TRUE(cursor.NextBatch(16, &batch));
    ASSERT_EQ(batch.size(), 1u);
    EXPECT_EQ(batch[0].logical_pk, "k2");
  }

  // Snapshot at read_ts = 30 sees k3 ("hybrid") and updated k2 ("fulltext"), NOT k1.
  {
    const ParsedBm25Query q_vec =
        ParseBm25Query("vector", TextTokenizerKind::ENGLISH);
    const TextDeltaPkSet empty_superseded;
    const std::vector<uint64_t> zero_extra(q_vec.unique_positive_terms.size(),
                                           0);
    const EffectiveBm25Stats stats = compacted.ComputeEffectiveStats(
        /*read_ts=*/30, /*seg_applied_ts=*/30, q_vec.unique_positive_terms,
        empty_superseded, 0, 0.0, zero_extra);
    Bm25SearchCursor cursor;
    ASSERT_TRUE(
        cursor.Init(&compacted, &q_vec, &stats, /*read_ts=*/30, true).ok());
    std::vector<Bm25Candidate> batch;
    EXPECT_FALSE(cursor.NextBatch(16, &batch));
  }

  // Pruning delta at compact_ts = 30 empties it cleanly.
  delta.PruneAtOrBelow(30);
  EXPECT_TRUE(delta.Empty());
  EXPECT_EQ(delta.VersionCount(), 0u);
  EXPECT_EQ(delta.EstimatedMemoryBytes(), 0u);
}

TEST(Bm25SegmentTest, FormatPersistenceRoundTripAndCorruptionDetection) {
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "rocksql_bm25_format_unit_test";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir, ec);

  const std::vector<float> weights = {2.5f, 1.0f};
  Bm25SegmentBuilder builder(TextTokenizerKind::STANDARD, 1.5f, 0.6f, weights);
  for (int i = 0; i < 40; ++i) {
    const std::string title = "title " + std::to_string(i);
    const std::string body =
        "rocksql bm25 persistence roundtrip document " + std::to_string(i % 5);
    std::vector<std::optional<std::string_view>> fields = {title, body};
    builder.AddDocument(
        "doc_" + std::to_string(i),
        TokenizeDocumentFields(fields, weights, TextTokenizerKind::STANDARD),
        /*insert_ts=*/100 + static_cast<uint64_t>(i));
  }
  const Bm25Segment orig = builder.Build();

  const std::filesystem::path seg_path =
      bm25_format::SegmentFilePath(tmp_dir, 7);
  ASSERT_TRUE(bm25_format::SaveSegmentToFile(seg_path, orig, /*artifact_id=*/42,
                                             /*applied_ts=*/999)
                  .ok());

  TextIndexManifest manifest;
  manifest.artifact_id = 42;
  manifest.active_gen = 7;
  manifest.applied_ts = 999;
  manifest.min_visible_snapshot_ts = 50;
  manifest.tokenizer = TextTokenizerKind::STANDARD;
  manifest.num_fields = 2;
  manifest.k1 = 1.5f;
  manifest.b = 0.6f;
  ASSERT_TRUE(bm25_format::SaveManifest(tmp_dir, manifest).ok());

  auto loaded_manifest = bm25_format::LoadManifest(tmp_dir);
  ASSERT_TRUE(loaded_manifest.ok()) << loaded_manifest.status().message();
  EXPECT_EQ(loaded_manifest.value(), manifest);

  auto loaded_seg = bm25_format::LoadSegmentFromFile(seg_path);
  ASSERT_TRUE(loaded_seg.ok()) << loaded_seg.status().message();
  EXPECT_EQ(loaded_seg.value().artifact_id, 42u);
  EXPECT_EQ(loaded_seg.value().applied_ts, 999u);
  EXPECT_EQ(loaded_seg.value().segment.live_docs(), orig.live_docs());
  EXPECT_EQ(loaded_seg.value().segment.num_terms(), orig.num_terms());
  EXPECT_EQ(loaded_seg.value().segment.field_weights(), weights);

  // Flip 1 bit in payload and assert XXH3-64 checksum rejection.
  {
    std::fstream f(seg_path, std::ios::in | std::ios::out | std::ios::binary);
    ASSERT_TRUE(f.is_open());
    f.seekg(static_cast<std::streamoff>(bm25_format::kSegmentHeaderBytes + 8));
    char byte = 0;
    f.read(&byte, 1);
    byte ^= 0x01;
    f.seekp(static_cast<std::streamoff>(bm25_format::kSegmentHeaderBytes + 8));
    f.write(&byte, 1);
    f.flush();
  }
  auto corrupt_seg = bm25_format::LoadSegmentFromFile(seg_path);
  EXPECT_FALSE(corrupt_seg.ok());

  // Flip 1 bit in manifest and assert rejection.
  {
    const auto mpath = bm25_format::ManifestFilePath(tmp_dir);
    std::fstream f(mpath, std::ios::in | std::ios::out | std::ios::binary);
    ASSERT_TRUE(f.is_open());
    f.seekg(16);
    char byte = 0;
    f.read(&byte, 1);
    byte ^= 0x80;
    f.seekp(16);
    f.write(&byte, 1);
    f.flush();
  }
  auto corrupt_manifest = bm25_format::LoadManifest(tmp_dir);
  EXPECT_FALSE(corrupt_manifest.ok());

  std::filesystem::remove_all(tmp_dir, ec);
}

TEST(Bm25SegmentTest, TrigramSegmentLeapfrogWandCompactionAndPersistence) {
  Bm25SegmentBuilder builder(TextTokenizerKind::STANDARD, /*k1=*/0.0f,
                             /*b=*/0.0f, {1.0f}, TextIndexMode::TRIGRAM,
                             /*gram_size=*/3u, /*cjk_bigram=*/true);

  // Insert 400 docs spanning 4 posting blocks (128 docs/block) so Leapfrog and
  // WAND block skipping are genuinely exercised.
  for (uint32_t i = 0; i < 400u; ++i) {
    std::string text = "common_log_prefix_record_" + std::to_string(i);
    if (i == 350u) {
      text += "_rare_timeout_token";
    } else if (i == 200u) {
      text = "欢迎来到北京市海淀区";
    } else if (i == 10u) {
      text = "rocksql_htap_engine";
    }
    builder.AddDocument("pk_" + std::to_string(i),
                        trigram_query::ExtractTrigramDocument(text, 3u, true),
                        /*insert_ts=*/10);
  }

  const Bm25Segment seg = builder.Build();
  EXPECT_EQ(seg.index_mode(), TextIndexMode::TRIGRAM);
  EXPECT_EQ(seg.gram_size(), 3u);
  EXPECT_TRUE(seg.cjk_bigram());
  // Compact trigram mode omits the position stream completely.
  EXPECT_TRUE(seg.positions_blob_raw().empty());

  // 1. Leapfrog intersection skips intermediate posting blocks for the common
  //    term when intersected with a rare term residing in block 3.
  {
    const auto dnf = trigram_query::ExtractTrigramsFromLike(
        "%common_log%rare_timeout%", 3u, true);
    ASSERT_FALSE(dnf.match_all);
    TrigramDnfCursor cursor;
    ASSERT_TRUE(cursor.Init(&seg, &dnf, /*read_ts=*/10).ok());
    std::vector<Bm25Candidate> out;
    ASSERT_TRUE(cursor.NextBatch(32, &out));
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0].logical_pk, "pk_350");
    EXPECT_GT(cursor.blocks_skipped(), 0u);
  }

  // 2. Multi-branch DNF (`OR`) deduplicates cleanly and supports CJK 2-grams.
  {
    const auto b1 = trigram_query::ExtractTrigramsFromLike("%北京%", 3u, true);
    const auto b2 =
        trigram_query::ExtractTrigramsFromLike("%rare_timeout%", 3u, true);
    const auto u = trigram_query::UnionTrigramDnf(b1, b2);
    TrigramDnfCursor cursor;
    ASSERT_TRUE(cursor.Init(&seg, &u, /*read_ts=*/10).ok());
    std::vector<Bm25Candidate> out;
    ASSERT_TRUE(cursor.NextBatch(32, &out));
    ASSERT_EQ(out.size(), 2u);
    EXPECT_EQ(out[0].logical_pk, "pk_200");
    EXPECT_EQ(out[1].logical_pk, "pk_350");
  }

  // 3. WAND similarity cursor computes exact Jaccard similarity matching
  //    `ComputeTrigramSimilarity` and respects threshold updates.
  {
    const std::string q = "rocksql_htap_engin";
    const auto q_grams = trigram_query::ExtractCanonicalTrigrams(q);
    const double expected_sim =
        trigram_query::ComputeTrigramSimilarity("rocksql_htap_engine", q);
    TrigramSimilarityCursor cursor;
    ASSERT_TRUE(cursor.Init(&seg, q_grams, 0.5, true, /*read_ts=*/10).ok());
    std::vector<Bm25Candidate> out;
    ASSERT_TRUE(cursor.NextBatch(32, &out));
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0].logical_pk, "pk_10");
    EXPECT_NEAR(out[0].score, expected_sim, 1e-9);
  }

  // 4. Delta folding, zero-retokenization compaction, and disk round-trip.
  TextDeltaStore delta;
  delta.ApplyPut(
      "pk_400", /*commit_ts=*/20,
      trigram_query::ExtractTrigramDocument("北京市朝阳区", 3u, true));
  delta.ApplyDelete("pk_200", /*commit_ts=*/20);

  std::vector<TextDeltaCandidate> dmatches;
  TextDeltaPkSet dsuperseded;
  const auto cjk_dnf =
      trigram_query::ExtractTrigramsFromLike("%北京%", 3u, true);
  delta.CollectVisibleTrigramDnfMatches(20, cjk_dnf, &dmatches, &dsuperseded);
  EXPECT_EQ(dsuperseded.size(), 2u);
  ASSERT_EQ(dmatches.size(), 1u);
  EXPECT_EQ(dmatches[0].logical_pk, "pk_400");

  auto compacted_res =
      seg.Compact(/*safe_gc_ts=*/15, &delta, /*compact_ts=*/20);
  ASSERT_TRUE(compacted_res.ok()) << compacted_res.status().message();
  const Bm25Segment& compacted = compacted_res.value();
  EXPECT_EQ(compacted.index_mode(), TextIndexMode::TRIGRAM);
  EXPECT_TRUE(compacted.positions_blob_raw().empty());

  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "rocksql_trigram_format_test";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  const auto seg_path = bm25_format::SegmentFilePath(tmp_dir, 1);
  ASSERT_TRUE(bm25_format::SaveSegmentToFile(seg_path, compacted,
                                             /*artifact_id=*/99, 20)
                  .ok());

  TextIndexManifest man;
  man.artifact_id = 99;
  man.active_gen = 1;
  man.applied_ts = 20;
  man.min_visible_snapshot_ts = 10;
  man.index_mode = TextIndexMode::TRIGRAM;
  man.gram_size = 3;
  man.cjk_bigram = true;
  man.num_fields = 1;
  man.k1 = 0.0f;
  man.b = 0.0f;
  ASSERT_TRUE(bm25_format::SaveManifest(tmp_dir, man).ok());

  auto loaded_man = bm25_format::LoadManifest(tmp_dir);
  ASSERT_TRUE(loaded_man.ok());
  EXPECT_EQ(loaded_man.value(), man);

  auto loaded_seg = bm25_format::LoadSegmentFromFile(seg_path);
  ASSERT_TRUE(loaded_seg.ok());
  EXPECT_EQ(loaded_seg.value().segment.index_mode(), TextIndexMode::TRIGRAM);
  EXPECT_EQ(loaded_seg.value().segment.gram_size(), 3u);
  EXPECT_TRUE(loaded_seg.value().segment.cjk_bigram());
  EXPECT_TRUE(loaded_seg.value().segment.positions_blob_raw().empty());

  std::filesystem::remove_all(tmp_dir, ec);
}

TEST(Bm25SegmentTest, TrigramSimilarityCursorIeee754UlpBoundarySoundness) {
  // Reproduces the exact binary64 ULP boundary where `min_sim * Q` rounds UP
  // by 1 ULP (`Q = 33164`, `overlap = L_d = 16583`, `min_sim = 16583/33164`):
  // `TrigramSimilarityCursor` must never prune the exact-boundary document.
  constexpr size_t kQueryCount = 33164u;
  constexpr size_t kDocOverlap = 16583u;
  const double min_sim =
      static_cast<double>(kDocOverlap) / static_cast<double>(kQueryCount);

  std::vector<std::string> q_grams;
  q_grams.reserve(kQueryCount);
  text_query::TokenizedDocument doc;
  doc.is_all_null = false;
  doc.weighted_doc_len = static_cast<float>(kDocOverlap);
  for (size_t i = 0; i < kQueryCount; ++i) {
    // 1-byte internal tag + 4-byte unique token payload.
    std::string g(5, '\0');
    g[0] = trigram_query::kGramTagInternal;
    g[1] = static_cast<char>('a' + (i % 26));
    g[2] = static_cast<char>('a' + ((i / 26) % 26));
    g[3] = static_cast<char>('a' + ((i / 676) % 26));
    g[4] = static_cast<char>('a' + ((i / 17576) % 26));
    if (i < kDocOverlap) {
      doc.postings.emplace(
          g, text_query::DocTermPosting{.weighted_tf = 1.0f, .positions = {}});
    }
    q_grams.push_back(std::move(g));
  }

  Bm25SegmentBuilder builder(TextTokenizerKind::STANDARD, /*k1=*/0.0f,
                             /*b=*/0.0f, {1.0f}, TextIndexMode::TRIGRAM,
                             /*gram_size=*/3u, /*cjk_bigram=*/true);
  builder.AddDocument("boundary_pk", doc, /*insert_ts=*/10);
  const Bm25Segment seg = builder.Build();

  TrigramSimilarityCursor cur;
  ASSERT_TRUE(
      cur.Init(&seg, q_grams, min_sim, /*threshold_inclusive=*/true, 10).ok());
  std::vector<Bm25Candidate> hits;
  ASSERT_TRUE(cur.NextBatch(16, &hits));
  ASSERT_EQ(hits.size(), 1u);
  EXPECT_EQ(hits[0].logical_pk, "boundary_pk");
  EXPECT_DOUBLE_EQ(hits[0].score, min_sim);
}

TEST(Bm25SegmentTest, JiebaTokenizerSegmentSearchAndPersistenceRoundTrip) {
  const std::vector<float> weights = {2.0f, 1.0f};
  Bm25SegmentBuilder builder(TextTokenizerKind::JIEBA, 1.2f, 0.75f, weights);

  std::vector<std::optional<std::string_view>> d1 = {"南京市长江大桥",
                                                     "桥梁工程建成通车"};
  std::vector<std::optional<std::string_view>> d2 = {"市长会议纪要",
                                                     "讨论城市轨道交通规划"};
  builder.AddDocument(
      "pk_bridge",
      TokenizeDocumentFields(d1, weights, TextTokenizerKind::JIEBA),
      /*insert_ts=*/10);
  builder.AddDocument(
      "pk_mayor", TokenizeDocumentFields(d2, weights, TextTokenizerKind::JIEBA),
      /*insert_ts=*/10);

  const Bm25Segment seg = builder.Build();
  EXPECT_EQ(seg.tokenizer(), TextTokenizerKind::JIEBA);

  // Querying "市长" MUST match only `pk_mayor` (zero cross-word false positive
  // on "南京市长江大桥").
  {
    const auto q = ParseBm25Query("市长", TextTokenizerKind::JIEBA);
    const EffectiveBm25Stats stats = seg.ComputeEffectiveStats(
        10, 10, q.unique_positive_terms, {}, 0, 0.0, {});
    Bm25SearchCursor cur;
    ASSERT_TRUE(cur.Init(&seg, &q, &stats, 10, true).ok());
    std::vector<Bm25Candidate> hits;
    ASSERT_TRUE(cur.NextBatch(16, &hits));
    ASSERT_EQ(hits.size(), 1u);
    EXPECT_EQ(hits[0].logical_pk, "pk_mayor");
  }

  // Persistence round-trip preserves `TextTokenizerKind::JIEBA` cleanly.
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "rocksql_jieba_seg_unit_test";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  const auto seg_path = bm25_format::SegmentFilePath(tmp_dir, 1);
  ASSERT_TRUE(
      bm25_format::SaveSegmentToFile(seg_path, seg, /*artifact_id=*/77, 10)
          .ok());

  TextIndexManifest man;
  man.artifact_id = 77;
  man.active_gen = 1;
  man.applied_ts = 10;
  man.min_visible_snapshot_ts = 10;
  man.tokenizer = TextTokenizerKind::JIEBA;
  man.num_fields = 2;
  man.k1 = 1.2f;
  man.b = 0.75f;
  ASSERT_TRUE(bm25_format::SaveManifest(tmp_dir, man).ok());

  auto loaded_man = bm25_format::LoadManifest(tmp_dir);
  ASSERT_TRUE(loaded_man.ok());
  EXPECT_EQ(loaded_man.value().tokenizer, TextTokenizerKind::JIEBA);

  auto loaded_seg = bm25_format::LoadSegmentFromFile(seg_path);
  ASSERT_TRUE(loaded_seg.ok());
  EXPECT_EQ(loaded_seg.value().segment.tokenizer(), TextTokenizerKind::JIEBA);

  std::filesystem::remove_all(tmp_dir, ec);
}

TEST(Bm25SegmentTest, ApplySingleEventDefersVisibleTsToBatchBoundary) {
  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 1;
  tbl->schema_name = "public";
  tbl->table_name = "docs";
  tbl->schema_version = 1;
  tbl->columns = {
      ColumnDef(/*id=*/1, "id", LogicalType{TypeId::INT4},
                /*is_nullable=*/false),
      ColumnDef(/*id=*/2, "body", LogicalType{TypeId::TEXT},
                /*is_nullable=*/true),
  };

  IndexCatalogEntry idx_entry(
      /*iid=*/12, /*tid=*/1, "public", "idx_docs_bm25", false,
      {IndexColumnDef{1, false}}, 1, false, IndexAccessMethod::BM25,
      /*artifact_id=*/12,
      std::make_shared<Bm25IndexSpec>(TextTokenizerKind::STANDARD, 1.2f, 0.75f,
                                      std::vector<float>{1.0f}));

  RootMemoryPool pool(/*limit_bytes=*/0);
  Bm25SegmentBuilder builder(TextTokenizerKind::STANDARD, 1.2f, 0.75f, {1.0f});
  auto seg0 = std::make_shared<Bm25Segment>(builder.Build());
  TextIndex tidx(tbl, idx_entry, std::filesystem::temp_directory_path(), &pool,
                 seg0, /*initial_applied_ts=*/1, /*initial_gen=*/1,
                 /*initial_tracked_bytes=*/0, ChangeStream::Subscription{});
  ASSERT_EQ(tidx.visible_ts(), 1u);

  const std::vector<Value> row1 = {Value::MakeInt4(1),
                                   Value::MakeText("standard document")};
  const std::vector<Value> row2 = {Value::MakeInt4(2),
                                   Value::MakeText("quantum_needle document")};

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
  ASSERT_TRUE(tidx.ApplySingleEvent(ev1).ok());
  EXPECT_EQ(tidx.visible_ts(), 1u);
  ASSERT_TRUE(tidx.ApplySingleEvent(ev2).ok());
  EXPECT_EQ(tidx.visible_ts(), 1u);

  ChangeEvent del_ev;
  del_ev.table_id = 1;
  del_ev.commit_ts = 12;
  del_ev.op = ChangeOp::DELETE;
  del_ev.logical_pk = "pk_1";
  ASSERT_TRUE(tidx.ApplySingleEvent(del_ev).ok());
  EXPECT_EQ(tidx.visible_ts(), 1u);

  // Batch-boundary advance makes the full transaction visible atomically.
  tidx.AdvanceVisibleTs(10);
  EXPECT_EQ(tidx.visible_ts(), 10u);

  const ParsedBm25Query q =
      ParseBm25Query("quantum_needle", TextTokenizerKind::STANDARD);
  const std::vector<uint64_t> zero_extra(q.unique_positive_terms.size(), 0);
  TextIndexSearchSnapshot snap;
  ASSERT_TRUE(tidx.SnapshotForSearch(/*read_ts=*/10, q,
                                     /*ordered_by_score=*/true,
                                     /*ryow_superseded_pks=*/nullptr,
                                     /*ryow_extra_live_docs=*/0,
                                     /*ryow_extra_weighted_len=*/0.0,
                                     zero_extra, &snap));
  ASSERT_EQ(snap.delta_matches.size(), 1u);
  EXPECT_EQ(snap.delta_matches[0].logical_pk, "pk_2");

  ChangeEvent trunc_ev;
  trunc_ev.table_id = 1;
  trunc_ev.commit_ts = 20;
  trunc_ev.op = ChangeOp::TRUNCATE;
  ASSERT_TRUE(tidx.ApplySingleEvent(trunc_ev).ok());
  EXPECT_EQ(tidx.visible_ts(), 10u);
}

TEST(Bm25SegmentTest, TextIndexManagerGen2Parity) {
  const auto nonce =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const auto db_dir = std::filesystem::temp_directory_path() /
                      ("rocksql_text_gen2_parity_" + std::to_string(nonce));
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
  TextIndexManager mgr(engine.get(), &txn_mgr, cat.get(), &pool, nullptr);
  ASSERT_TRUE(mgr.RecoverOnOpen().ok());

  CreateTableRequest req;
  req.table_name = "txt_docs";
  req.columns = {
      {0, "id", {TypeId::INT4}, false},
      {1, "body", {TypeId::TEXT}, true},
      {2, "title", {TypeId::TEXT}, true},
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

  auto insert_doc = [&](int32_t id, std::string_view body,
                        std::string_view title) {
    auto txn = txn_mgr.Begin();
    ASSERT_NE(txn, nullptr);
    const Value pk[1] = {Value::MakeInt4(id)};
    const std::string key = KeyCodec::EncodeTableLogicalKey(tbl->table_id, pk);
    const std::vector<Value> row = {Value::MakeInt4(id),
                                    Value::MakeText(std::string(body)),
                                    Value::MakeText(std::string(title))};
    const std::string val = RowCodec::EncodeLiveRow(tbl->schema_version, row);
    ASSERT_TRUE(txn->BufferPut(key, val, WriteIntent::INSERT).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(txn.get()).ok());
  };
  insert_doc(1, "rocksql inverted fulltext engine", "overview");

  const uint64_t aid_bm25 = cat->AllocateSidecarArtifactId().value();
  const uint64_t aid_tri = cat->AllocateSidecarArtifactId().value();
  auto create_text_idx = [&](const std::string& name,
                             std::vector<IndexColumnDef> cols,
                             IndexAccessMethod am, uint64_t aid,
                             std::shared_ptr<IndexAmSpec> spec) {
    CreateIndexRequest ireq;
    ireq.table_name = "txt_docs";
    ireq.index_name = name;
    ireq.key_columns = std::move(cols);
    ireq.access_method = am;
    ireq.sidecar_artifact_id = aid;
    ireq.am_spec = std::move(spec);
    auto txn =
        txn_mgr.Begin(IsolationLevel::READ_COMMITTED, AccessMode::READ_WRITE);
    EXPECT_NE(txn, nullptr);
    auto res = cat->CreateIndexInTxn(ireq, txn.get());
    EXPECT_TRUE(res.ok()) << res.status().message();
    EXPECT_TRUE(txn->CommitStatement().ok());
    EXPECT_TRUE(txn_mgr.Commit(txn.get(), cat.get()).ok());
    return res.value();
  };

  const IndexCatalogEntry bm25_entry = create_text_idx(
      "idx_txt_bm25", {{1, false}, {2, false}}, IndexAccessMethod::BM25,
      aid_bm25,
      std::make_shared<Bm25IndexSpec>(TextTokenizerKind::STANDARD, 1.2f, 0.75f,
                                      std::vector<float>{1.0f, 2.0f}));
  const IndexCatalogEntry tri_entry = create_text_idx(
      "idx_txt_tri", {{1, false}}, IndexAccessMethod::TRIGRAM, aid_tri,
      std::make_shared<TrigramIndexSpec>(3u, true));
  tbl = cat->GetTable("public", "txt_docs").value();

  ChangeStream::Subscription bm25_sub =
      txn_mgr.change_stream()->Subscribe({tbl->table_id});
  ChangeStream::Subscription tri_sub =
      txn_mgr.change_stream()->Subscribe({tbl->table_id});
  const uint64_t snap_ts = txn_mgr.CurrentTimestamp();
  ASSERT_TRUE(mgr.PrebuildIndexSnapshotToDir(tbl, bm25_entry, snap_ts).ok());
  ASSERT_TRUE(mgr.PrebuildIndexSnapshotToDir(tbl, tri_entry, snap_ts).ok());
  ASSERT_TRUE(mgr.ActivatePrebuiltIndex(tbl, bm25_entry, std::move(bm25_sub),
                                        snap_ts, snap_ts)
                  .ok());
  ASSERT_TRUE(mgr.ActivatePrebuiltIndex(tbl, tri_entry, std::move(tri_sub),
                                        snap_ts, snap_ts)
                  .ok());

  auto bm25_idx = mgr.GetIndex(bm25_entry.index_id);
  auto tri_idx = mgr.GetIndex(tri_entry.index_id);
  ASSERT_NE(bm25_idx, nullptr);
  ASSERT_NE(tri_idx, nullptr);
  const uint64_t durable_ts = bm25_idx->applied_ts();
  EXPECT_EQ(durable_ts, snap_ts);

  // (a) `MinDurableAppliedTs()` MUST pin an `EVICTED` text index.
  ASSERT_TRUE(bm25_idx->TryEvictFromMemory(bm25_idx->residency_epoch()));
  ASSERT_TRUE(tri_idx->TryEvictFromMemory(tri_idx->residency_epoch()));
  EXPECT_EQ(bm25_idx->state(), SidecarResidencyState::EVICTED);
  EXPECT_EQ(tri_idx->state(), SidecarResidencyState::EVICTED);
  EXPECT_EQ(mgr.MinDurableAppliedTs(), durable_ts);

  // Reload both indexes to exercise compaction/reclamation and schema refresh.
  ASSERT_TRUE(mgr.WaitForVisibleTs(bm25_entry.index_id, aid_bm25, snap_ts,
                                   /*timeout_ms=*/2000)
                  .ok());
  ASSERT_TRUE(mgr.WaitForVisibleTs(tri_entry.index_id, aid_tri, snap_ts,
                                   /*timeout_ms=*/2000)
                  .ok());
  insert_doc(2, "delta_reclaim_needle", "second");
  ASSERT_TRUE(mgr.SyncIndexNow(bm25_entry.index_id).ok());
  ASSERT_TRUE(mgr.SyncIndexNow(tri_entry.index_id).ok());
  EXPECT_TRUE(bm25_idx->IsDirty());

  // (b) `ReclaimRetiredArtifact` blocks behind an active `ArtifactIoGate` write
  //     guard, prevents subsequent forced compaction from recreating
  //     `t_<aid_bm25>`, and fences late `ActivatePrebuiltIndex` resurrection
  //     via `RegisterIndexIfLive`.
  {
    auto io_guard = mgr.artifact_io_gate()->TryBeginWrite(aid_bm25);
    ASSERT_TRUE(static_cast<bool>(io_guard));
    std::atomic<bool> reclaim_done{false};
    std::thread reclaimer([&]() {
      mgr.ReclaimRetiredArtifact(aid_bm25);
      reclaim_done.store(true, std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    EXPECT_FALSE(reclaim_done.load(std::memory_order_acquire));
    io_guard.Release();
    reclaimer.join();
    EXPECT_TRUE(reclaim_done.load(std::memory_order_acquire));
  }
  EXPECT_FALSE(std::filesystem::exists(mgr.ArtifactDirPath(aid_bm25), ec));
  ASSERT_TRUE(mgr.CompactIndex(bm25_entry.index_id, 0, /*force=*/true).ok());
  EXPECT_FALSE(std::filesystem::exists(mgr.ArtifactDirPath(aid_bm25), ec));

  ASSERT_TRUE(mgr.PrebuildIndexSnapshotToDir(tbl, bm25_entry, snap_ts).ok());
  mgr.OnIndexDropped(bm25_entry.index_id);
  EXPECT_EQ(mgr.GetIndex(bm25_entry.index_id), nullptr);
  ChangeStream::Subscription stale_sub =
      txn_mgr.change_stream()->Subscribe({tbl->table_id});
  ASSERT_TRUE(mgr.ActivatePrebuiltIndex(tbl, bm25_entry, std::move(stale_sub),
                                        snap_ts, snap_ts)
                  .ok());
  EXPECT_EQ(mgr.GetIndex(bm25_entry.index_id), nullptr);

  // (c) `RecoverOnOpen()` sweeps orphan `t_999999` while retaining an artifact
  //     ID pending in `catalog->deferred_drop_queue()`.
  const uint64_t pending_aid = cat->AllocateSidecarArtifactId().value();
  const auto orphan_dir = mgr.ArtifactDirPath(999999u);
  const auto pending_dir = mgr.ArtifactDirPath(pending_aid);
  std::filesystem::create_directories(orphan_dir, ec);
  std::filesystem::create_directories(pending_dir, ec);
  DeferredDropEntry dde;
  dde.drop_id = cat->deferred_drop_queue()->AllocateDropId();
  dde.drop_ts = txn_mgr.CurrentTimestamp() + 1000u;
  dde.retired_sidecars.push_back(
      RetiredSidecarArtifact{SidecarKind::TEXT_INDEX, pending_aid});
  cat->deferred_drop_queue()->OnCommitted(std::move(dde));

  TextIndexManager mgr2(engine.get(), &txn_mgr, cat.get(), &pool, nullptr);
  ASSERT_TRUE(mgr2.RecoverOnOpen().ok());
  EXPECT_FALSE(std::filesystem::exists(orphan_dir, ec));
  EXPECT_TRUE(std::filesystem::exists(pending_dir, ec));
  mgr2.Stop();

  // (d) `ADD COLUMN` followed by `PUT` refreshes `tri_idx` schema in place
  //     without triggering a full snapshot resync (`active_gen()` unchanged).
  const uint64_t tri_gen_before = tri_idx->active_gen();
  {
    auto ddl_txn =
        txn_mgr.Begin(IsolationLevel::READ_COMMITTED, AccessMode::READ_WRITE);
    ASSERT_NE(ddl_txn, nullptr);
    auto cur = cat->GetTableById(tbl->table_id, {ddl_txn.get()}).value();
    auto upd = std::make_shared<TableCatalogEntry>(*cur);
    SchemaVersionEntry old_layout;
    old_layout.schema_version = cur->schema_version;
    old_layout.physical_col_ids = {0u, 1u, 2u};
    upd->schema_history.push_back(std::move(old_layout));
    upd->schema_version = static_cast<uint16_t>(cur->schema_version + 1u);
    ColumnDef extra(/*id=*/3u, "tag", LogicalType{TypeId::TEXT},
                    /*is_nullable=*/true);
    extra.missing_default_value = Value::Null(LogicalType{TypeId::TEXT});
    upd->columns.push_back(std::move(extra));
    upd->next_col_id = 4u;
    upd->RefreshEvolutionLayouts();
    TableOverlayMutationFlags flags;
    ASSERT_TRUE(
        cat->StageTableMutationInTxn(ddl_txn.get(), upd, flags).ok());
    ASSERT_TRUE(ddl_txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(ddl_txn.get(), cat.get()).ok());
  }
  auto tbl_v2 = cat->GetTable("public", "txt_docs").value();
  {
    auto dml_txn = txn_mgr.Begin();
    ASSERT_NE(dml_txn, nullptr);
    const Value pk[1] = {Value::MakeInt4(99)};
    const std::string key =
        KeyCodec::EncodeTableLogicalKey(tbl_v2->table_id, pk);
    const std::vector<Value> row = {
        Value::MakeInt4(99), Value::MakeText("schema_refresh_trigram_token"),
        Value::MakeText("after"), Value::MakeText("v2_tag")};
    const std::string val =
        RowCodec::EncodeLiveRow(tbl_v2->schema_version, row);
    ASSERT_TRUE(dml_txn->BufferPut(key, val, WriteIntent::INSERT).ok());
    ASSERT_TRUE(dml_txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(dml_txn.get()).ok());
  }

  ASSERT_TRUE(mgr.SyncIndexNow(tri_entry.index_id).ok());
  EXPECT_EQ(tri_idx->active_gen(), tri_gen_before);
  EXPECT_EQ(tri_idx->table()->schema_version, tbl_v2->schema_version);

  const auto dnf =
      trigram_query::ExtractTrigramsFromLike("%schema_refresh_trigram%", 3u,
                                             true);
  TrigramIndexSearchSnapshot snap;
  ASSERT_TRUE(tri_idx->SnapshotForTrigramDnf(txn_mgr.CurrentTimestamp(), dnf,
                                              /*ryow_superseded_pks=*/nullptr,
                                              &snap));
  EXPECT_EQ(snap.delta_matches.size(), 1u);

  mgr.Stop();
  cat.reset();
  engine.reset();
  std::filesystem::remove_all(db_dir, ec);
}

}  // namespace
}  // namespace rocksql
