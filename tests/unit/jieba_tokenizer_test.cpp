// =============================================================================
// tests/unit/jieba_tokenizer_test.cpp — Native C++20 Jieba Tokenizer Unit Tests
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "common/types/jieba_tokenizer.hpp"
#include "common/types/text_query.hpp"
#include "common/types/text_tokenizer.hpp"

namespace rocksql::text_tokenizer {
namespace {

std::vector<std::string> ExtractTerms(std::string_view input,
                                      TokenizeMode mode) {
  std::vector<TextToken> toks;
  (void)TokenizeText(input, TextTokenizerKind::JIEBA, mode, &toks, 0);
  std::vector<std::string> terms;
  terms.reserve(toks.size());
  for (const TextToken& t : toks) {
    terms.push_back(t.term);
  }
  return terms;
}

bool ContainsTerm(const std::vector<std::string>& terms,
                  std::string_view target) {
  return std::find(terms.begin(), terms.end(), target) != terms.end();
}

TEST(JiebaTokenizerTest, ParseNameAndDictionaryLoaded) {
  TextTokenizerKind kind = TextTokenizerKind::STANDARD;
  EXPECT_TRUE(ParseTextTokenizerKind("jieba", &kind));
  EXPECT_EQ(kind, TextTokenizerKind::JIEBA);
  EXPECT_TRUE(ParseTextTokenizerKind("ZH", &kind));
  EXPECT_EQ(kind, TextTokenizerKind::JIEBA);
  EXPECT_TRUE(ParseTextTokenizerKind("Chinese", &kind));
  EXPECT_EQ(kind, TextTokenizerKind::JIEBA);
  EXPECT_EQ(TextTokenizerName(TextTokenizerKind::JIEBA), "jieba");

  // Full MIT Jieba dictionary (~349K words) must load cleanly on demand.
  EXPECT_GT(JiebaDictionaryWordCount(), 340000u);
}

TEST(JiebaTokenizerTest, DisambiguationEliminatesCrossWordFalsePositives) {
  // Classic Chinese word-boundary disambiguation: unlike CJK bigram splitting,
  // Jieba segments "南京市长江大桥" into ["南京市", "长江大桥"] and MUST NOT
  // emit the cross-boundary false-positive "市长".
  const std::vector<std::string> query_terms =
      ExtractTerms("南京市长江大桥", TokenizeMode::QUERY);
  ASSERT_EQ(query_terms.size(), 2u);
  EXPECT_EQ(query_terms[0], "南京市");
  EXPECT_EQ(query_terms[1], "长江大桥");
  EXPECT_FALSE(ContainsTerm(query_terms, "市长"));

  const std::vector<std::string> index_terms =
      ExtractTerms("南京市长江大桥", TokenizeMode::INDEX);
  EXPECT_TRUE(ContainsTerm(index_terms, "南京市"));
  EXPECT_TRUE(ContainsTerm(index_terms, "南京"));
  EXPECT_TRUE(ContainsTerm(index_terms, "长江大桥"));
  EXPECT_TRUE(ContainsTerm(index_terms, "长江"));
  EXPECT_TRUE(ContainsTerm(index_terms, "大桥"));
  EXPECT_FALSE(ContainsTerm(index_terms, "市长"));

  // DAG-rejected dictionary compounds (where P(c0)*P(c1) > P(c0c1), e.g.,
  // "不在", "没了", "对了") must stay split into individual chars matching
  // upstream Jieba rather than re-merging in `flush_oov`.
  const std::vector<std::string> split_dag =
      ExtractTerms("北京不在南方", TokenizeMode::QUERY);
  ASSERT_EQ(split_dag.size(), 4u);
  EXPECT_EQ(split_dag[0], "北京");
  EXPECT_EQ(split_dag[1], "不");
  EXPECT_EQ(split_dag[2], "在");
  EXPECT_EQ(split_dag[3], "南方");

  // Unseen CJK Extension-B character (`U+20000`) inside an OOV run must NOT
  // wipe out accumulated HMM Viterbi scores for preceding characters.
  const std::vector<std::string> ext_b =
      ExtractTerms("小明\xF0\xA0\x80\x80", TokenizeMode::QUERY);
  ASSERT_EQ(ext_b.size(), 2u);
  EXPECT_EQ(ext_b[0], "小明");
  EXPECT_EQ(ext_b[1], "\xF0\xA0\x80\x80");

  // Repetitive compounds (`"一九九九年"` -> `"九九"` emitted twice at same
  // `word_pos`) must deduplicate `positions` in `TokenizeDocumentFields`.
  std::vector<std::optional<std::string_view>> rep_fields = {"一九九九年"};
  const std::vector<float> rep_weights = {1.0f};
  const auto rep_doc = text_query::TokenizeDocumentFields(
      rep_fields, rep_weights, TextTokenizerKind::JIEBA);
  const auto it_99 = rep_doc.postings.find("九九");
  ASSERT_NE(it_99, rep_doc.postings.end());
  EXPECT_EQ(it_99->second.positions.size(), 1u);
}

TEST(JiebaTokenizerTest, SearchModeSubwordsAndExactPhrasePositionAlignment) {
  const std::string_view doc_text = "中华人民共和国成立了，南京市长江大桥通车";

  std::vector<TextToken> idx_toks;
  (void)TokenizeText(doc_text, TextTokenizerKind::JIEBA, TokenizeMode::INDEX,
                     &idx_toks, 0);

  // Verify search-mode sub-words share the parent word's exact logical
  // position so subsequent primary words never drift out of alignment.
  uint32_t prc_pos = 9999u;
  uint32_t zhonghua_pos = 9998u;
  uint32_t renmin_pos = 9997u;
  uint32_t gongheguo_pos = 9996u;
  uint32_t chengli_pos = 9995u;
  for (const TextToken& t : idx_toks) {
    if (t.term == "中华人民共和国") {
      prc_pos = t.position;
    } else if (t.term == "中华") {
      zhonghua_pos = t.position;
    } else if (t.term == "人民") {
      renmin_pos = t.position;
    } else if (t.term == "共和国") {
      gongheguo_pos = t.position;
    } else if (t.term == "成立") {
      chengli_pos = t.position;
    }
  }
  EXPECT_EQ(prc_pos, 0u);
  EXPECT_EQ(zhonghua_pos, prc_pos);
  EXPECT_EQ(renmin_pos, prc_pos);
  EXPECT_EQ(gongheguo_pos, prc_pos);
  EXPECT_EQ(chengli_pos, prc_pos + 1u);

  // Full BM25 query engine phrase & sub-word matching parity under `JIEBA`.
  std::vector<std::optional<std::string_view>> fields = {doc_text};
  const std::vector<float> weights = {1.0f};
  const auto doc = text_query::TokenizeDocumentFields(fields, weights,
                                                      TextTokenizerKind::JIEBA);

  // Sub-words recall cleanly.
  for (std::string_view q : {"中华", "人民", "共和国", "长江", "大桥"}) {
    const auto parsed = text_query::ParseBm25Query(q, TextTokenizerKind::JIEBA);
    EXPECT_TRUE(text_query::MatchesBm25Query(doc, parsed))
        << "Expected sub-word match for: " << q;
  }

  // Exact multi-word phrases match accurately while non-adjacent/false terms
  // do not.
  EXPECT_TRUE(text_query::MatchesBm25Query(
      doc, text_query::ParseBm25Query("\"中华人民共和国 成立\"",
                                      TextTokenizerKind::JIEBA)));
  EXPECT_TRUE(text_query::MatchesBm25Query(
      doc, text_query::ParseBm25Query("\"南京市 长江大桥\"",
                                      TextTokenizerKind::JIEBA)));
  EXPECT_FALSE(text_query::MatchesBm25Query(
      doc, text_query::ParseBm25Query("市长", TextTokenizerKind::JIEBA)));
}

TEST(JiebaTokenizerTest, HmmOovRecognitionAndMixedScripts) {
  // Classic Jieba HMM OOV benchmark sentences (unseen names / compounds).
  const auto oov1 =
      ExtractTerms("小明硕士毕业于中国科学院计算所", TokenizeMode::QUERY);
  EXPECT_TRUE(ContainsTerm(oov1, "小明"));
  EXPECT_TRUE(ContainsTerm(oov1, "硕士"));
  EXPECT_TRUE(ContainsTerm(oov1, "毕业"));
  EXPECT_TRUE(ContainsTerm(oov1, "中国科学院"));
  EXPECT_TRUE(ContainsTerm(oov1, "计算所"));

  const auto oov2 = ExtractTerms("李小福是创新办主任", TokenizeMode::QUERY);
  EXPECT_TRUE(ContainsTerm(oov2, "李小福"));
  EXPECT_TRUE(ContainsTerm(oov2, "主任"));

  // Mixed Chinese + English + numbers + punctuation + Japanese Hiragana/Katakana
  // + malformed UTF-8 bytes must never crash and must keep exact byte spans.
  const std::string mixed =
      "RockSQL 2026引擎支持南京市长江大桥、ハイブリッド検索与\xFF\xFE测试!";
  std::vector<TextToken> toks;
  (void)TokenizeText(mixed, TextTokenizerKind::JIEBA, TokenizeMode::INDEX,
                     &toks, 0);
  ASSERT_FALSE(toks.empty());
  for (const TextToken& t : toks) {
    EXPECT_LT(t.start_byte, t.end_byte);
    EXPECT_LE(t.end_byte, mixed.size());
    EXPECT_FALSE(t.term.empty());
  }

  std::vector<std::string> mixed_terms;
  mixed_terms.reserve(toks.size());
  for (const TextToken& t : toks) {
    mixed_terms.push_back(t.term);
  }
  EXPECT_TRUE(ContainsTerm(mixed_terms, "rocksql"));
  EXPECT_TRUE(ContainsTerm(mixed_terms, "2026"));
  EXPECT_TRUE(ContainsTerm(mixed_terms, "引擎"));
  EXPECT_TRUE(ContainsTerm(mixed_terms, "长江大桥"));
  EXPECT_TRUE(ContainsTerm(mixed_terms, "测试"));
  EXPECT_TRUE(ContainsTerm(mixed_terms, "ハイ"));

  // Snippet highlighting under `JIEBA` produces valid UTF-8 wrapped matches.
  const auto parsed =
      text_query::ParseBm25Query("长江大桥", TextTokenizerKind::JIEBA);
  const std::string snip = text_query::ExtractBm25Snippet(
      mixed, parsed, TextTokenizerKind::JIEBA, 160, "<b>", "</b>");
  EXPECT_NE(snip.find("<b>长江大桥</b>"), std::string::npos) << snip;
}

TEST(JiebaTokenizerTest, LongHanRunAndConcurrentThreadSafety) {
  // 10,000-char contiguous Han run must stay linear and crash-free.
  std::string long_han;
  long_han.reserve(30000);
  for (int i = 0; i < 1250; ++i) {
    long_han += "南京市长江大桥";
  }
  std::vector<TextToken> long_toks;
  const uint32_t next_pos = TokenizeText(long_han, TextTokenizerKind::JIEBA,
                                         TokenizeMode::QUERY, &long_toks, 0);
  EXPECT_EQ(next_pos, long_toks.size());
  EXPECT_EQ(long_toks.size(), 2500u);

  // Concurrent multi-thread tokenization produces identical deterministic terms.
  const std::vector<std::string> expected =
      ExtractTerms("我来到北京清华大学学习分布式数据库", TokenizeMode::INDEX);
  std::vector<std::thread> threads;
  threads.reserve(8);
  for (int t = 0; t < 8; ++t) {
    threads.emplace_back([&expected]() {
      for (int iter = 0; iter < 50; ++iter) {
        const auto got = ExtractTerms("我来到北京清华大学学习分布式数据库",
                                      TokenizeMode::INDEX);
        EXPECT_EQ(got, expected);
      }
    });
  }
  for (std::thread& th : threads) {
    th.join();
  }
}

}  // namespace
}  // namespace rocksql::text_tokenizer
