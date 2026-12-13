// =============================================================================
// tests/unit/text_tokenizer_query_test.cpp
// =============================================================================
//
// Unit tests for RockSQL's multilingual full-text tokenizer, BM25 query parser,
// snippet extractor, and registered SQL full-text / RRF built-ins:
//   - UTF-8 malformed-byte safety and CJK unigram+bigram indexing vs
//     bigram-precision querying
//   - English stopword filtering + Porter stemming with faithful phrase gaps
//   - Multi-column `+1024` field gap preventing cross-column phrase false hits
//   - `AND` / `OR` / `+` / `-` / `NOT` / `"phrase"` / `"foo foo"` / unclosed
//     quotes / pure-negative queries
//   - `bm25_snippet` UTF-8 boundary safety & highest-density windowing
//   - Built-in `bm25_match`, `__bm25_match_tok`, `bm25_score`, `bm25_snippet`,
//     `rrf_score`, and `rrf_score_weighted` evaluation & error bounds.
// =============================================================================

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/types/text_query.hpp"
#include "common/types/text_tokenizer.hpp"
#include "common/vector/vector.hpp"
#include "function/function_registry.hpp"

namespace rocksql {
namespace {

TEST(TextTokenizerQueryTest, StandardCjkPrecisionRecallAndMalformedUtf8Safety) {
  // 1. Mixed English + Chinese document indexed in `STANDARD` mode.
  const std::optional<std::string_view> doc1_fields[1] = {
      std::string_view("RockSQL 原生向量检索与 BM25 全文搜索引擎")};
  const std::optional<std::string_view> doc2_fields[1] = {std::string_view(
      "分布式事务方向研究报告")};  // shares '向' but not '向量'
  const std::optional<std::string_view> doc3_fields[1] = {
      std::string_view("家里养了一只小猫")};

  const auto d1 = text_query::TokenizeDocumentFields(
      doc1_fields, {}, TextTokenizerKind::STANDARD);
  const auto d2 = text_query::TokenizeDocumentFields(
      doc2_fields, {}, TextTokenizerKind::STANDARD);
  const auto d3 = text_query::TokenizeDocumentFields(
      doc3_fields, {}, TextTokenizerKind::STANDARD);

  // 2-char CJK query `"向量"` must match `d1` and NOT false-positive on `d2`!
  const auto q_vec =
      text_query::ParseBm25Query("向量", TextTokenizerKind::STANDARD);
  EXPECT_TRUE(text_query::MatchesBm25Query(d1, q_vec));
  EXPECT_FALSE(text_query::MatchesBm25Query(d2, q_vec));

  // 4-char CJK phrase `"向量检索"` must match `d1`.
  const auto q_phrase =
      text_query::ParseBm25Query("\"向量检索\"", TextTokenizerKind::STANDARD);
  EXPECT_TRUE(text_query::MatchesBm25Query(d1, q_phrase));

  // 1-char CJK query `"猫"` must recall `d3` via indexed unigrams.
  const auto q_cat =
      text_query::ParseBm25Query("猫", TextTokenizerKind::STANDARD);
  EXPECT_TRUE(text_query::MatchesBm25Query(d3, q_cat));
  EXPECT_FALSE(text_query::MatchesBm25Query(d1, q_cat));

  // Malformed UTF-8 bytes must never crash or produce out-of-bounds spans.
  const std::string bad_utf8("\xFF\xFEhello\xC0\xAFworld\x80", 15);
  std::vector<text_tokenizer::TextToken> toks;
  (void)text_tokenizer::TokenizeText(bad_utf8, TextTokenizerKind::STANDARD,
                                     text_tokenizer::TokenizeMode::INDEX,
                                     &toks);
  ASSERT_EQ(toks.size(), 2u);
  EXPECT_EQ(toks[0].term, "hello");
  EXPECT_EQ(toks[1].term, "world");
}

TEST(TextTokenizerQueryTest, EnglishStemmingStopwordsAndSimpleTokenizer) {
  const std::optional<std::string_view> fields[1] = {
      std::string_view("The database is running distributed indexing engines")};
  const auto doc_en = text_query::TokenizeDocumentFields(
      fields, {}, TextTokenizerKind::ENGLISH);
  const auto doc_simple =
      text_query::TokenizeDocumentFields(fields, {}, TextTokenizerKind::SIMPLE);

  // English stemmer matches `run` against `running` and `index` against
  // `indexing`, while filtering stopword `the`.
  const auto q_run =
      text_query::ParseBm25Query("run AND index", TextTokenizerKind::ENGLISH);
  EXPECT_TRUE(text_query::MatchesBm25Query(doc_en, q_run));

  const auto q_stop =
      text_query::ParseBm25Query("the", TextTokenizerKind::ENGLISH);
  EXPECT_FALSE(q_stop.has_positive_clause);
  EXPECT_FALSE(text_query::MatchesBm25Query(doc_en, q_stop));

  // `SIMPLE` does NOT stem `running` -> `run`, and keeps `the`.
  const auto q_simple_run =
      text_query::ParseBm25Query("run", TextTokenizerKind::SIMPLE);
  EXPECT_FALSE(text_query::MatchesBm25Query(doc_simple, q_simple_run));
  const auto q_simple_the =
      text_query::ParseBm25Query("the", TextTokenizerKind::SIMPLE);
  EXPECT_TRUE(text_query::MatchesBm25Query(doc_simple, q_simple_the));
}

TEST(TextTokenizerQueryTest, MultiColumnFieldGapBooleanAndRepeatedPhrase) {
  // Multi-column doc: `title` ends in "vector", `body` starts with "search".
  // The `+1024` inter-column gap must prevent `"vector search"` phrase match
  // across column boundaries while still allowing `vector AND search`!
  const std::optional<std::string_view> fields[2] = {
      std::string_view("native vector"),
      std::string_view("search engine foo foo bar"),
  };
  const float weights[2] = {2.0f, 1.0f};
  const auto doc = text_query::TokenizeDocumentFields(
      fields, weights, TextTokenizerKind::STANDARD);

  EXPECT_TRUE(text_query::MatchesBm25Query(
      doc, text_query::ParseBm25Query("vector AND search",
                                      TextTokenizerKind::STANDARD)));
  EXPECT_FALSE(text_query::MatchesBm25Query(
      doc, text_query::ParseBm25Query("\"vector search\"",
                                      TextTokenizerKind::STANDARD)));
  EXPECT_TRUE(text_query::MatchesBm25Query(
      doc, text_query::ParseBm25Query("\"search engine\"",
                                      TextTokenizerKind::STANDARD)));

  // Repeated-word phrase `"foo foo"` requires two adjacent occurrences of `foo`.
  EXPECT_TRUE(text_query::MatchesBm25Query(
      doc,
      text_query::ParseBm25Query("\"foo foo\"", TextTokenizerKind::STANDARD)));
  EXPECT_FALSE(text_query::MatchesBm25Query(
      doc,
      text_query::ParseBm25Query("\"bar bar\"", TextTokenizerKind::STANDARD)));

  // Negation (`-bar`, `NOT engine`), pure negative, and unclosed quote safety.
  EXPECT_FALSE(text_query::MatchesBm25Query(
      doc,
      text_query::ParseBm25Query("vector -bar", TextTokenizerKind::STANDARD)));
  EXPECT_TRUE(text_query::MatchesBm25Query(
      doc, text_query::ParseBm25Query("vector NOT legacy",
                                      TextTokenizerKind::STANDARD)));
  EXPECT_FALSE(text_query::MatchesBm25Query(
      doc, text_query::ParseBm25Query("-legacy", TextTokenizerKind::STANDARD)));
  EXPECT_TRUE(text_query::MatchesBm25Query(
      doc, text_query::ParseBm25Query("\"unclosed vector",
                                      TextTokenizerKind::STANDARD)));

  // Deduplication: `unique_positive_terms` must not double-count `foo`.
  const auto q_dup = text_query::ParseBm25Query("foo \"foo bar\" foo",
                                                TextTokenizerKind::STANDARD);
  ASSERT_EQ(q_dup.unique_positive_terms.size(), 2u);

  // Stopword gap in English phrase: `"state of art"` must match `"state of
  // art"` (pos 0, 2) and must NOT match `"state art"` (pos 0, 1).
  {
    const std::array<std::optional<std::string_view>, 1> f_with_sw = {
        "the state of art engine"};
    const std::array<std::optional<std::string_view>, 1> f_without_sw = {
        "the state art engine"};
    const auto d_with_sw = text_query::TokenizeDocumentFields(
        f_with_sw, {}, TextTokenizerKind::ENGLISH);
    const auto d_without_sw = text_query::TokenizeDocumentFields(
        f_without_sw, {}, TextTokenizerKind::ENGLISH);
    const auto q_sw = text_query::ParseBm25Query("\"state of art\"",
                                                 TextTokenizerKind::ENGLISH);
    EXPECT_TRUE(text_query::MatchesBm25Query(d_with_sw, q_sw));
    EXPECT_FALSE(text_query::MatchesBm25Query(d_without_sw, q_sw));
  }

  // CJK bigram phrase followed by another CJK or ASCII token (`"中文 测试"` and
  // `"向量检索 engine"`) must match its own literal text identically.
  {
    const std::array<std::optional<std::string_view>, 1> f_cjk = {
        "中文 测试 和 向量检索 engine 架构"};
    const auto d_cjk = text_query::TokenizeDocumentFields(
        f_cjk, {}, TextTokenizerKind::STANDARD);
    EXPECT_TRUE(text_query::MatchesBm25Query(
        d_cjk, text_query::ParseBm25Query("\"中文 测试\"",
                                          TextTokenizerKind::STANDARD)));
    EXPECT_TRUE(text_query::MatchesBm25Query(
        d_cjk, text_query::ParseBm25Query("\"向量检索 engine\"",
                                          TextTokenizerKind::STANDARD)));
  }
}

TEST(TextTokenizerQueryTest, SnippetUtf8BoundariesAndBuiltinRrfEvaluation) {
  const std::string text =
      "RockSQL 是一款高性能分布式数据库，原生支持向量检索与 BM25 "
      "全文检索功能。";
  const auto q =
      text_query::ParseBm25Query("向量检索 BM25", TextTokenizerKind::STANDARD);
  const std::string snip = text_query::ExtractBm25Snippet(
      text, q, TextTokenizerKind::STANDARD, /*max_chars=*/20, "[", "]");
  EXPECT_NE(snip.find("[向量检索]"), std::string::npos) << snip;
  EXPECT_NE(snip.find("[BM25]"), std::string::npos) << snip;

  // Verify `rrf_score` and `rrf_score_weighted` via `FunctionRegistry`.
  const ScalarFunction* rrf =
      FunctionRegistry::Instance().LookupScalar("rrf_score");
  ASSERT_NE(rrf, nullptr);
  const ScalarFunction* rrf_w =
      FunctionRegistry::Instance().LookupScalar("rrf_score_weighted");
  ASSERT_NE(rrf_w, nullptr);

  // Row 0: both ranks present (1, 3, k=60); Row 1: rank2 NULL (2, NULL, k=60);
  // Row 2: both NULL -> 0.0.
  Vector r1(LogicalType{TypeId::INT8}, 3);
  Vector r2(LogicalType{TypeId::INT8}, 3);
  Vector kv(LogicalType{TypeId::FLOAT8}, 3);
  r1.SetInt8(0, 1);
  r2.SetInt8(0, 3);
  kv.SetFloat8(0, 60.0);
  r1.SetInt8(1, 2);
  r2.SetNull(1);
  kv.SetFloat8(1, 60.0);
  r1.SetNull(2);
  r2.SetNull(2);
  kv.SetFloat8(2, 60.0);

  Vector out(LogicalType{TypeId::FLOAT8}, 3);
  ASSERT_TRUE(rrf->eval(LogicalType{TypeId::FLOAT8}, {r1, r2, kv}, false, 3,
                        &out, nullptr)
                  .ok());
  EXPECT_NEAR(out.GetFloat8(0), (1.0 / 61.0) + (1.0 / 63.0), 1e-12);
  EXPECT_NEAR(out.GetFloat8(1), 1.0 / 62.0, 1e-12);
  EXPECT_DOUBLE_EQ(out.GetFloat8(2), 0.0);

  // Weighted RRF: 0.7 / 61 + 0.3 / 63.
  Vector w1(LogicalType{TypeId::FLOAT8}, 1);
  Vector w2(LogicalType{TypeId::FLOAT8}, 1);
  Vector r1_one(LogicalType{TypeId::INT8}, 1);
  Vector r2_one(LogicalType{TypeId::INT8}, 1);
  r1_one.SetInt8(0, 1);
  w1.SetFloat8(0, 0.7);
  r2_one.SetInt8(0, 3);
  w2.SetFloat8(0, 0.3);
  Vector out_w(LogicalType{TypeId::FLOAT8}, 1);
  ASSERT_TRUE(rrf_w
                  ->eval(LogicalType{TypeId::FLOAT8}, {r1_one, w1, r2_one, w2},
                         false, 1, &out_w, nullptr)
                  .ok());
  EXPECT_NEAR(out_w.GetFloat8(0), (0.7 / 61.0) + (0.3 / 63.0), 1e-12);

  // Invalid rank `< 1` must fail with `INVALID_PARAMETER_VALUE`.
  Vector bad_r(LogicalType{TypeId::INT8}, 1);
  bad_r.SetInt8(0, 0);
  Status bad_st = rrf->eval(LogicalType{TypeId::FLOAT8}, {bad_r, r2_one}, false,
                            1, &out_w, nullptr);
  EXPECT_EQ(bad_st.sql_state(), SqlState::INVALID_PARAMETER_VALUE);
}

}  // namespace
}  // namespace rocksql
