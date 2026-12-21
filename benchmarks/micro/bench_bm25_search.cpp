// =============================================================================
// benchmarks/micro/bench_bm25_search.cpp — Tokenizer, BM25 WAND & Hybrid RRF
// =============================================================================
//
// Layer 1 Google Benchmark suite measuring RockSQL's native full-text & hybrid
// search stack:
//   - `BM_TokenizerStandard` / `BM_TokenizerEnglish`: ASCII + CJK tokenization
//     throughput (MB/s & docs/s).
//   - `BM_Bm25SegmentBuild`: 128-doc block-compressed inverted segment build
//     throughput over `2,000` multi-field documents.
//   - `BM_Bm25BlockMaxWandTopK`: Block-Max WAND Top-10 QPS with custom
//     `wand_skip_rate` counter.
//   - `BM_SqlBm25TopK` & `BM_SqlHybridRrf`: End-to-end SQL Top-10 BM25F and
//     Hybrid SQ8 HNSW + BM25F Reciprocal Rank Fusion query latency.
// =============================================================================

#include <benchmark/benchmark.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "catalog/catalog_types.hpp"
#include "catalog/index_am.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "text/text_query.hpp"
#include "text/text_tokenizer.hpp"
#include "text_index/bm25_segment.hpp"

namespace rocksql {
namespace {

constexpr std::array<std::string_view, 32> kVocab = {
    "database",  "vector",   "storage",   "engine",      "query",
    "optimizer", "index",    "bm25",      "hnsw",        "transaction",
    "mvcc",      "snapshot", "columnar",  "compression", "block",
    "wand",      "ranking",  "hybrid",    "retrieval",   "fusion",
    "posting",   "segment",  "manifest",  "recovery",    "checkpoint",
    "parallel",  "pipeline", "scheduler", "memory",      "budget",
    "eviction",  "reload",
};

std::string MakeSyntheticDoc(std::mt19937& rng, size_t word_count) {
  std::uniform_int_distribution<size_t> dist(0, kVocab.size() - 1u);
  std::string out;
  out.reserve(word_count * 10u);
  for (size_t i = 0; i < word_count; ++i) {
    if (i > 0) {
      out.push_back(' ');
    }
    out.append(kVocab[dist(rng)]);
  }
  return out;
}

std::string MakeUnitVec(std::mt19937& rng, size_t dim) {
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> v(dim);
  float norm_sq = 0.0f;
  for (float& x : v) {
    x = dist(rng);
    norm_sq += x * x;
  }
  const float inv = 1.0f / std::sqrt(std::max(norm_sq, 1e-6f));
  std::string s = "[";
  for (size_t i = 0; i < dim; ++i) {
    if (i > 0) {
      s.push_back(',');
    }
    fmt::format_to(std::back_inserter(s), "{:.5f}", v[i] * inv);
  }
  s.push_back(']');
  return s;
}

// -----------------------------------------------------------------------------
// 1. Tokenizer Throughput (`STANDARD` ASCII+CJK and `ENGLISH`)
// -----------------------------------------------------------------------------

void BM_TokenizerStandard(benchmark::State& state) {
  const std::string sample =
      "RockSQL native BM25F inverted index with Block-Max WAND pruning and "
      "中文二元分词全文检索支持 Hybrid RAG Vector Search 2026.";
  std::vector<text_tokenizer::TextToken> tokens;
  size_t total_tokens = 0;
  for (auto _ : state) {
    tokens.clear();
    text_tokenizer::TokenizeText(sample, TextTokenizerKind::STANDARD,
                                 text_tokenizer::TokenizeMode::INDEX, &tokens);
    total_tokens += tokens.size();
  }
  benchmark::DoNotOptimize(total_tokens);
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(sample.size()));
}
BENCHMARK(BM_TokenizerStandard);

void BM_TokenizerEnglish(benchmark::State& state) {
  const std::string sample =
      "The distributed database engines are running indexed queries quickly "
      "while combining semantic vectors and lexical rankings for retrieval.";
  std::vector<text_tokenizer::TextToken> tokens;
  size_t total_tokens = 0;
  for (auto _ : state) {
    tokens.clear();
    text_tokenizer::TokenizeText(sample, TextTokenizerKind::ENGLISH,
                                 text_tokenizer::TokenizeMode::INDEX, &tokens);
    total_tokens += tokens.size();
  }
  benchmark::DoNotOptimize(total_tokens);
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(sample.size()));
}
BENCHMARK(BM_TokenizerEnglish);

// -----------------------------------------------------------------------------
// 2. BM25 Segment Build & Block-Max WAND Top-K QPS
// -----------------------------------------------------------------------------

struct SharedSegmentFixture {
  static constexpr size_t kNumDocs = 2000;

  struct InputDoc {
    std::string pk_bytes;
    text_query::TokenizedDocument doc;
  };

  Bm25IndexSpec spec;
  std::vector<InputDoc> docs;
  std::shared_ptr<Bm25Segment> segment;
  std::vector<text_query::ParsedBm25Query> queries;
  std::vector<EffectiveBm25Stats> query_stats;

  SharedSegmentFixture() {
    spec.tokenizer = TextTokenizerKind::STANDARD;
    spec.k1 = 1.2f;
    spec.b = 0.75f;
    spec.field_weights = {2.0f, 1.0f};

    std::mt19937 rng(20261213);
    docs.reserve(kNumDocs);
    Bm25SegmentBuilder builder(spec.tokenizer, spec.k1, spec.b,
                               spec.field_weights);
    for (size_t i = 0; i < kNumDocs; ++i) {
      InputDoc d;
      d.pk_bytes = fmt::format("{:08d}", i);
      const std::string title = MakeSyntheticDoc(rng, 5);
      const std::string body = MakeSyntheticDoc(rng, 32);
      const std::array<std::optional<std::string_view>, 2> fields = {title,
                                                                     body};
      d.doc = text_query::TokenizeDocumentFields(fields, spec.field_weights,
                                                 spec.tokenizer);
      builder.AddDocument(d.pk_bytes, d.doc, /*insert_ts=*/1u);
      docs.push_back(std::move(d));
    }

    segment = std::make_shared<Bm25Segment>(builder.Build());

    for (const std::string_view q :
         {"vector database", "hybrid bm25 retrieval", "block wand pruning",
          "mvcc snapshot transaction", "columnar storage compression"}) {
      auto parsed = text_query::ParseBm25Query(q, spec.tokenizer);
      const ankerl::unordered_dense::set<std::string, TransparentStringHash,
                                         std::equal_to<>>
          empty_superseded;
      EffectiveBm25Stats st = segment->ComputeEffectiveStats(
          /*read_ts=*/10u, /*seg_applied_ts=*/1u, parsed.unique_positive_terms,
          empty_superseded, /*extra_live_docs=*/0u,
          /*extra_weighted_len=*/0.0, /*extra_term_dfs=*/{});
      queries.push_back(std::move(parsed));
      query_stats.push_back(std::move(st));
    }
  }
};

const SharedSegmentFixture& GetSharedSegment() {
  static const SharedSegmentFixture fixture;
  return fixture;
}

void BM_Bm25SegmentBuild(benchmark::State& state) {
  const auto& fx = GetSharedSegment();
  for (auto _ : state) {
    Bm25SegmentBuilder builder(fx.spec.tokenizer, fx.spec.k1, fx.spec.b,
                               fx.spec.field_weights);
    for (const auto& d : fx.docs) {
      builder.AddDocument(d.pk_bytes, d.doc, /*insert_ts=*/1u);
    }
    Bm25Segment seg = builder.Build();
    benchmark::DoNotOptimize(seg.live_docs());
  }
  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(fx.docs.size()));
}
BENCHMARK(BM_Bm25SegmentBuild);

void BM_Bm25BlockMaxWandTopK(benchmark::State& state) {
  const auto& fx = GetSharedSegment();
  const size_t k = static_cast<size_t>(state.range(0));
  size_t q_idx = 0;
  uint64_t total_blocks_visited = 0;
  uint64_t total_blocks_skipped = 0;
  std::vector<Bm25Candidate> batch;
  batch.reserve(64);
  for (auto _ : state) {
    const size_t slot = q_idx % fx.queries.size();
    ++q_idx;
    Bm25SearchCursor cursor;
    (void)cursor.Init(fx.segment.get(), &fx.queries[slot],
                      &fx.query_stats[slot], /*read_ts=*/10u,
                      /*ordered_by_score=*/true);
    std::vector<double> top_scores;
    top_scores.reserve(k + 1u);
    while (cursor.NextBatch(64u, &batch)) {
      for (const auto& cand : batch) {
        if (top_scores.size() < k) {
          top_scores.push_back(cand.score);
          if (top_scores.size() == k) {
            std::make_heap(top_scores.begin(), top_scores.end(),
                           std::greater<double>{});
            cursor.UpdateMinScoreThreshold(top_scores.front());
          }
        } else if (cand.score > top_scores.front()) {
          std::pop_heap(top_scores.begin(), top_scores.end(),
                        std::greater<double>{});
          top_scores.back() = cand.score;
          std::push_heap(top_scores.begin(), top_scores.end(),
                         std::greater<double>{});
          cursor.UpdateMinScoreThreshold(top_scores.front());
        }
      }
    }
    total_blocks_visited += cursor.blocks_visited();
    total_blocks_skipped += cursor.blocks_skipped();
    benchmark::DoNotOptimize(top_scores);
  }
  state.SetItemsProcessed(state.iterations());
  const uint64_t total_blocks = total_blocks_visited + total_blocks_skipped;
  if (total_blocks > 0) {
    state.counters["wand_skip_rate"] =
        static_cast<double>(total_blocks_skipped) /
        static_cast<double>(total_blocks);
  }
}
BENCHMARK(BM_Bm25BlockMaxWandTopK)->Arg(10)->Arg(50);

// -----------------------------------------------------------------------------
// 3. End-to-End SQL BM25F Top-10 & Hybrid SQ8 Vector + BM25F RRF Top-10
// -----------------------------------------------------------------------------

struct SharedHybridSqlFixture {
  std::filesystem::path dir;
  std::unique_ptr<Database> db;

  SharedHybridSqlFixture() {
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    dir = std::filesystem::temp_directory_path() /
          ("rocksql_bench_bm25_" + std::to_string(nonce));
    std::filesystem::remove_all(dir);

    DbConfig cfg;
    cfg.data_dir = dir.string();
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;
    auto res = Database::Open(cfg);
    if (!res.ok()) {
      return;
    }
    db = std::move(res).value();

    auto sess = db->CreateSession();
    (void)sess->Execute(
        "CREATE TABLE docs ("
        "  id INT PRIMARY KEY,"
        "  title TEXT NOT NULL,"
        "  body TEXT NOT NULL,"
        "  emb VECTOR(16) NOT NULL"
        ")");

    std::mt19937 rng(20261213);
    constexpr int kRows = 1500;
    for (int start = 1; start <= kRows; start += 250) {
      std::string batch = "INSERT INTO docs VALUES ";
      const int end = std::min(kRows, start + 249);
      for (int id = start; id <= end; ++id) {
        if (id > start) {
          batch += ",";
        }
        batch +=
            fmt::format("({}, '{}', '{}', '{}')", id, MakeSyntheticDoc(rng, 4),
                        MakeSyntheticDoc(rng, 20), MakeUnitVec(rng, 16));
      }
      (void)sess->Execute(batch);
    }

    (void)sess->Execute(
        "CREATE INDEX idx_docs_vec ON docs USING hnsw (emb vector_cosine_ops) "
        "WITH (m = 12, ef_construction = 48, quantization = 'sq8')");
    (void)sess->Execute(
        "CREATE INDEX idx_docs_bm25f ON docs USING bm25 (title, body) "
        "WITH (tokenizer = 'standard', weights = '2.0,1.0')");
    (void)sess->Execute("ANALYZE docs");
  }

  ~SharedHybridSqlFixture() {
    db.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
};

SharedHybridSqlFixture& GetSharedSqlFixture() {
  static SharedHybridSqlFixture fx;
  return fx;
}

void BM_SqlBm25TopK(benchmark::State& state) {
  auto& fx = GetSharedSqlFixture();
  auto sess = fx.db->CreateSession();
  const std::string sql =
      "SELECT id, bm25_score(title, body, 'hybrid vector bm25') AS s "
      "FROM docs WHERE bm25_match(title, body, 'hybrid vector bm25') "
      "ORDER BY bm25_score(title, body, 'hybrid vector bm25') DESC LIMIT 10";
  for (auto _ : state) {
    auto res = sess->Execute(sql);
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlBm25TopK);

void BM_SqlHybridRrfTopK(benchmark::State& state) {
  auto& fx = GetSharedSqlFixture();
  auto sess = fx.db->CreateSession();
  const std::string sql =
      "WITH vec_hits AS ("
      "  SELECT id, ROW_NUMBER() OVER () AS rk "
      "  FROM ("
      "    SELECT id FROM docs "
      "    ORDER BY emb <=> '[1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]' LIMIT 20"
      "  ) v"
      "), "
      "txt_hits AS ("
      "  SELECT id, ROW_NUMBER() OVER () AS rk "
      "  FROM ("
      "    SELECT id FROM docs "
      "    WHERE bm25_match(title, body, 'hybrid vector bm25') "
      "    ORDER BY bm25_score(title, body, 'hybrid vector bm25') DESC LIMIT 20"
      "  ) t"
      ") "
      "SELECT d.id, rrf_score(v.rk, t.rk, 60) AS rrf "
      "FROM docs d "
      "LEFT JOIN vec_hits v ON d.id = v.id "
      "LEFT JOIN txt_hits t ON d.id = t.id "
      "WHERE v.rk IS NOT NULL OR t.rk IS NOT NULL "
      "ORDER BY rrf DESC LIMIT 10";
  for (auto _ : state) {
    auto res = sess->Execute(sql);
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlHybridRrfTopK);

}  // namespace
}  // namespace rocksql
