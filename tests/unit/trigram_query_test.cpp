// =============================================================================
// tests/unit/trigram_query_test.cpp — Trigram Codec & Query Extractor Tests
// =============================================================================

#include "common/types/trigram_query.hpp"

#include <gtest/gtest.h>

#include <string>
#include <string_view>
#include <vector>

#include "common/base/text_utils.hpp"

namespace rocksql::trigram_query {
namespace {

TEST(TrigramQueryTest, DocumentExtractionNamespacesAndInvariance) {
  // NULL document marks `is_all_null = true` with zero postings.
  const auto null_doc = ExtractTrigramDocument(std::nullopt, 3, true);
  EXPECT_TRUE(null_doc.is_all_null);
  EXPECT_TRUE(null_doc.postings.empty());

  // Empty string is non-NULL with zero grams.
  const auto empty_doc = ExtractTrigramDocument("", 3, true);
  EXPECT_FALSE(empty_doc.is_all_null);
  EXPECT_TRUE(empty_doc.postings.empty());
  EXPECT_FLOAT_EQ(empty_doc.weighted_doc_len, 0.0f);

  // 1-char ASCII document emits `0x05` exact single-char gram for g=3.
  const auto one_doc = ExtractTrigramDocument("A", 3, true);
  EXPECT_EQ(one_doc.postings.size(), 1u);
  EXPECT_TRUE(one_doc.postings.contains(std::string(1, kGramTagSingle) + "a"));
  EXPECT_FLOAT_EQ(one_doc.weighted_doc_len, 1.0f);

  // Pure ASCII document produces zero CJK bigrams and empty positions.
  const auto ascii_doc = ExtractTrigramDocument("RockSQL", 3, true);
  EXPECT_FALSE(ascii_doc.is_all_null);
  EXPECT_TRUE(
      ascii_doc.postings.contains(std::string(1, kGramTagStart) + "ro"));
  EXPECT_TRUE(ascii_doc.postings.contains(std::string(1, kGramTagEnd) + "ql"));
  EXPECT_TRUE(
      ascii_doc.postings.contains(std::string(1, kGramTagInternal) + "roc"));
  EXPECT_TRUE(
      ascii_doc.postings.contains(std::string(1, kGramTagInternal) + "sql"));
  for (const auto& [term, posting] : ascii_doc.postings) {
    EXPECT_NE(term[0], kGramTagCjkBigram);
    EXPECT_TRUE(posting.positions.empty());
    EXPECT_FLOAT_EQ(posting.weighted_tf, 1.0f);
  }
  // 5 internal 3-grams + 1 start + 1 end = 7 canonical grams.
  EXPECT_FLOAT_EQ(ascii_doc.weighted_doc_len, 7.0f);

  // Chinese document emits `0x02` CJK bigrams when `cjk_bigram=true`, while
  // keeping `weighted_doc_len` identical to `cjk_bigram=false`.
  const auto cjk_with = ExtractTrigramDocument("欢迎来到北京市", 3, true);
  const auto cjk_without = ExtractTrigramDocument("欢迎来到北京市", 3, false);
  EXPECT_FLOAT_EQ(cjk_with.weighted_doc_len, cjk_without.weighted_doc_len);
  EXPECT_TRUE(
      cjk_with.postings.contains(std::string(1, kGramTagCjkBigram) + "北京"));
  EXPECT_FALSE(cjk_without.postings.contains(std::string(1, kGramTagCjkBigram) +
                                             "北京"));

  // `gram_size = 2` indexes 2-char ASCII substrings directly.
  const auto bi_doc = ExtractTrigramDocument("ab", 2, false);
  EXPECT_TRUE(bi_doc.postings.contains(std::string(1, kGramTagStart) + "a"));
  EXPECT_TRUE(bi_doc.postings.contains(std::string(1, kGramTagEnd) + "b"));
  EXPECT_TRUE(
      bi_doc.postings.contains(std::string(1, kGramTagInternal) + "ab"));
}

TEST(TrigramQueryTest, LikeExtractionAndZeroFalseNegatives) {
  const std::vector<std::string> corpus = {
      "",
      "a",
      "A",
      "ab",
      "abc",
      "RockSQL HTAP Engine",
      "/api/v2/users_100%_ok",
      "config.json",
      "main.c",
      "欢迎来到北京市海淀区",
      "北京",
      "foo-bar-baz",
      "back\\slash",
      "te\xC5\xBFt",  // U+017F long s
  };

  const std::vector<std::string> patterns = {
      "%",
      "a",
      "A",
      "ab%",
      "%ab",
      "%.c",
      "%.json",
      "%rocksql%",
      "%HTAP%Engine%",
      "%/api/v2/%",
      "%100\\%\\_ok",
      "%back\\\\slash",
      "%北京%",
      "%北京市%",
      "foo_bar_baz",
      "%a%",
      "a%",
      "%test%",
  };

  for (uint8_t gram_size : {uint8_t{2}, uint8_t{3}}) {
    for (bool cjk_bigram : {false, true}) {
      if (gram_size == 2 && cjk_bigram) {
        continue;
      }

      for (const std::string& pat : patterns) {
        const TrigramDnfQuery dnf =
            ExtractTrigramsFromLike(pat, gram_size, cjk_bigram);

        for (const std::string& doc_text : corpus) {
          const auto doc =
              ExtractTrigramDocument(doc_text, gram_size, cjk_bigram);
          const bool like_hit = text_utils::MatchLike(doc_text, pat, false);
          const bool ilike_hit = text_utils::MatchLike(doc_text, pat, true);
          const bool trigram_hit = MatchesTrigramDnf(doc, dnf);

          // Soundness invariant: zero false negatives for BOTH LIKE and ILIKE.
          if (like_hit) {
            EXPECT_TRUE(trigram_hit)
                << "LIKE false negative: text='" << doc_text << "' pat='" << pat
                << "' g=" << int{gram_size} << " cjk=" << cjk_bigram;
          }
          if (ilike_hit) {
            EXPECT_TRUE(trigram_hit)
                << "ILIKE false negative: text='" << doc_text << "' pat='"
                << pat << "' g=" << int{gram_size} << " cjk=" << cjk_bigram;
          }
        }
      }
    }
  }

  // Targeted selectivity checks on default (g=3, cjk_bigram=true).
  EXPECT_FALSE(ExtractTrigramsFromLike("%北京%", 3, true).match_all);
  EXPECT_TRUE(ExtractTrigramsFromLike("%北京%", 3, false).match_all);
  EXPECT_FALSE(ExtractTrigramsFromLike("ab%", 3, true).match_all);
  EXPECT_FALSE(ExtractTrigramsFromLike("%.c", 3, true).match_all);
  EXPECT_TRUE(ExtractTrigramsFromLike("%ab%", 3, true).match_all);
  EXPECT_FALSE(ExtractTrigramsFromLike("%ab%", 2, false).match_all);
  EXPECT_TRUE(ExtractTrigramsFromLike("%", 3, true).match_all);
}

TEST(TrigramQueryTest, RegexExtractionAndZeroFalseNegatives) {
  const std::vector<std::string> corpus = {
      "",
      "a",
      "error_404_timeout",
      "order_shipped_2026",
      "order_paid_2026",
      "Café Müller",
      "CAFÉ MÜLLER",
      "te\xC5\xBFt",  // U+017F -> folds to 's' under RE2 `~*`
      std::string("\xE2\x84\xAA") +
          "elvin",  // U+212A Kelvin -> folds to 'k' under RE2 `~*`
      "欢迎来到北京市",
      "foo.bar+baz",
      "ab_middle_xy",
  };

  const std::vector<std::string> regexes = {
      "^a$",
      "error_[0-9]+_timeout",
      "order_(paid|shipped)_[0-9]{4}",
      "^ab.*xy$",
      "foo\\.bar\\+baz",
      "(café|müller)",
      "test",
      "kelvin",
      "北京(市|省)?",
      "(timeout)+",
      "(optional)?error",
      "foo|bar|",
      "[[:digit:]]+timeout",
      "ab{0}xy",
  };

  for (bool icase : {false, true}) {
    for (const std::string& pat : regexes) {
      auto compiled_res = text_utils::CompiledPosixRegex::Compile(pat, icase);
      ASSERT_TRUE(compiled_res.ok()) << pat;
      const TrigramDnfQuery dnf = ExtractTrigramsFromRegex(pat, icase, 3, true);

      for (const std::string& doc_text : corpus) {
        const auto doc = ExtractTrigramDocument(doc_text, 3, true);
        const bool re_hit = compiled_res.value().PartialMatch(doc_text);
        const bool trigram_hit = MatchesTrigramDnf(doc, dnf);
        if (re_hit) {
          EXPECT_TRUE(trigram_hit) << "Regex false negative: text='" << doc_text
                                   << "' pat='" << pat << "' icase=" << icase;
        }
      }
    }
  }

  // Selective patterns must extract non-trivial DNF queries.
  const auto alt_dnf =
      ExtractTrigramsFromRegex("order_(paid|shipped)", false, 3, true);
  EXPECT_FALSE(alt_dnf.match_all);
  EXPECT_EQ(alt_dnf.branches.size(), 2u);

  const auto anchor_dnf = ExtractTrigramsFromRegex("^ab.*xy$", false, 3, true);
  EXPECT_FALSE(anchor_dnf.match_all);
  ASSERT_EQ(anchor_dnf.branches.size(), 1u);

  // Malformed regex syntax must degrade silently to `match_all = true`.
  EXPECT_TRUE(ExtractTrigramsFromRegex("[unclosed", false, 3, true).match_all);
  EXPECT_TRUE(ExtractTrigramsFromRegex("(unclosed", false, 3, true).match_all);
  EXPECT_TRUE(ExtractTrigramsFromRegex("*leading", false, 3, true).match_all);
  EXPECT_TRUE(ExtractTrigramsFromRegex("a{5,2}", false, 3, true).match_all);
  EXPECT_TRUE(ExtractTrigramsFromRegex("foo\\", false, 3, true).match_all);
  EXPECT_TRUE(ExtractTrigramsFromRegex("^*foo", false, 3, true).match_all);
}

TEST(TrigramQueryTest, DnfAlgebraAndSimilarity) {
  const auto d1 = ExtractTrigramsFromLike("%foo%", 3, true);
  const auto d2 = ExtractTrigramsFromLike("%bar%", 3, true);
  const auto d_and = IntersectTrigramDnf(d1, d2);
  EXPECT_FALSE(d_and.match_all);
  ASSERT_EQ(d_and.branches.size(), 1u);
  EXPECT_EQ(d_and.branches[0].required_grams.size(), 2u);

  const auto d_or = UnionTrigramDnf(d1, d2);
  EXPECT_FALSE(d_or.match_all);
  EXPECT_EQ(d_or.branches.size(), 2u);

  const TrigramDnfQuery match_all{.match_all = true, .branches = {}};
  EXPECT_TRUE(UnionTrigramDnf(d1, match_all).match_all);
  EXPECT_FALSE(IntersectTrigramDnf(d1, match_all).match_all);

  // Similarity properties.
  EXPECT_DOUBLE_EQ(ComputeTrigramSimilarity("", ""), 0.0);
  EXPECT_DOUBLE_EQ(ComputeTrigramSimilarity("abc", ""), 0.0);
  EXPECT_DOUBLE_EQ(ComputeTrigramSimilarity("a", "A"), 1.0);
  EXPECT_DOUBLE_EQ(ComputeTrigramSimilarity("RockSQL", "rocksql"), 1.0);
  EXPECT_DOUBLE_EQ(ComputeTrigramSimilarity("rocksql", "rocksqls"),
                   ComputeTrigramSimilarity("rocksqls", "rocksql"));
  EXPECT_GT(ComputeTrigramSimilarity("rocksql", "rocksqls"), 0.5);
  EXPECT_LT(ComputeTrigramSimilarity("rocksql", "postgres"), 0.2);

  // `FormatTrigramForShow` formatting.
  EXPECT_EQ(FormatTrigramForShow(std::string(1, kGramTagStart) + "ro"), "^ro");
  EXPECT_EQ(FormatTrigramForShow(std::string(1, kGramTagInternal) + "roc"),
            "roc");
  EXPECT_EQ(FormatTrigramForShow(std::string(1, kGramTagEnd) + "ql"), "ql$");
  EXPECT_EQ(FormatTrigramForShow(std::string(1, kGramTagSingle) + "a"), "^a$");
}

TEST(TrigramQueryTest, MalformedUtf8AndHugePatternSafety) {
  // Overlong 2-byte NUL and UTF-16 surrogate sequences must NEVER cause false
  // negatives between `MatchLike` and `ExtractTrigramsFromLike`.
  const std::vector<std::pair<std::string, std::string>> malformed_cases = {
      {"x\xC0\x80y", "%x\xC0\x80y%"},
      {"prefix_x\xC0\x80y_suffix", "%x\xC0\x80y%"},
      {"\xED\xA0\x80"
       "ab",
       "\xED\xA0\x80"
       "ab"},
      {"pre_\xED\xA0\x80"
       "abc_post",
       "%\xED\xA0\x80"
       "abc%"},
      {"\xF4\x90\x80\x80"
       "rocksql",
       "%\xF4\x90\x80\x80"
       "rocksql%"},
  };
  for (const auto& [doc_str, pat] : malformed_cases) {
    ASSERT_TRUE(text_utils::MatchLike(doc_str, pat, /*case_insensitive=*/false))
        << "MatchLike unexpectedly false for malformed UTF-8 test case";
    for (uint8_t g : {uint8_t{2}, uint8_t{3}}) {
      const auto doc = ExtractTrigramDocument(doc_str, g, /*cjk_bigram=*/true);
      const auto dnf = ExtractTrigramsFromLike(pat, g, /*cjk_bigram=*/true);
      EXPECT_TRUE(MatchesTrigramDnf(doc, dnf))
          << "False negative on malformed UTF-8 LIKE for g="
          << static_cast<int>(g);
    }
  }

  // Huge literal pattern must stay strictly bounded (`<= kMaxGramsPerBranch`)
  // and still match the target document soundly.
  std::string huge(256 * 1024, 'a');
  for (size_t i = 0; i < huge.size(); i += 7) {
    huge[i] = static_cast<char>('a' + (i % 26));
  }
  const std::string huge_pat = "%" + huge + "%";
  const auto dnf = ExtractTrigramsFromLike(huge_pat, 3, /*cjk_bigram=*/true);
  ASSERT_FALSE(dnf.match_all);
  ASSERT_EQ(dnf.branches.size(), 1u);
  EXPECT_LE(dnf.branches[0].required_grams.size(), kMaxGramsPerBranch);
  const auto huge_doc = ExtractTrigramDocument(huge, 3, /*cjk_bigram=*/true);
  EXPECT_TRUE(MatchesTrigramDnf(huge_doc, dnf));
}

}  // namespace
}  // namespace rocksql::trigram_query
