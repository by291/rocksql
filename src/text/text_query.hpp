#pragma once

// =============================================================================
// text/text_query.hpp — BM25 Query Parser, Matcher, Scorer & Snippets
// =============================================================================
//
// Shared full-text query semantics consumed identically by:
//   - `src/function/builtins/fulltext.cpp` (`bm25_match`, `bm25_score`,
//     `bm25_snippet`)
//   - `src/text_index/` (`Bm25Segment`, `TextDeltaStore`)
//   - `src/execution/operators/bm25_index_scan.cpp` (WAND, RYOW, exact fallback)
//
// Supported Query Syntax:
//   - Default multi-term OR: `rocksql vector search`
//   - Required terms: `+vector +search`, `vector AND search`
//   - Optional explicit OR: `vector OR bm25`
//   - Exclusion: `-legacy`, `NOT legacy`, `-"exact phrase"`
//   - Phrase matching: `"exact phrase"` (respecting multi-column `+1024` gap
//     and repeated words such as `"foo foo"`)
//   - Unclosed quotes degrade gracefully to regular terms (never error on raw
//     search-box strings).
//
// Layer Boundary Invariant:
//   Standalone foundation module (`src/text/`): depends strictly on standard
//   C++20 headers, `common/base/`, `text/text_tokenizer.hpp`, and
//   `ankerl::unordered_dense`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "text/text_tokenizer.hpp"

namespace rocksql::text_query {

// Single term clause inside a parsed BM25 query.
struct Bm25TermClause {
  std::string term;
  bool required = false;
  bool negated = false;
};

// Multi-term ordered phrase clause (`"t0 t1 ..."` with `terms.size() >= 2`).
// `pos_offsets` stores exact relative token position deltas from `terms[0]`
// (`tok.position - toks[0].position`) so English stopwords (`"state of art"` ->
// `{0, 2}`) and CJK bigram runs followed by another token (`"中文 测试"` ->
// `{0, 2}`) match their indexed positions identically.
struct Bm25PhraseClause {
  std::vector<std::string> terms;
  std::vector<uint32_t> pos_offsets;
  bool required = false;
  bool negated = false;
};

// Structured representation of a parsed BM25 search query.
struct ParsedBm25Query {
  std::vector<Bm25TermClause> terms;
  std::vector<Bm25PhraseClause> phrases;

  // Deduplicated non-negated scoring terms across all positive term and phrase
  // clauses so BM25F scores and Block-Max WAND upper bounds never double-count
  // repeated terms (e.g. `foo "foo bar"` or `"foo foo"`).
  std::vector<std::string> unique_positive_terms;

  bool has_positive_clause = false;
};

// Per-term weighted frequency and sorted token positions for one tokenized
// single- or multi-column document.
struct DocTermPosting {
  float weighted_tf = 0.0f;
  std::vector<uint32_t> positions;
};

// Lightweight transparent hash for zero-allocation `string_view` term lookups.
struct TransparentTermHash {
  using is_transparent = void;
  using is_avalanching = void;

  [[nodiscard]] uint64_t operator()(std::string_view sv) const noexcept {
    return ankerl::unordered_dense::hash<std::string_view>{}(sv);
  }
};

// Tokenized document ready for boolean matching, Okapi BM25F scoring, or
// ingestion into `Bm25Segment` / `TextDeltaStore`.
struct TokenizedDocument {
  ankerl::unordered_dense::map<std::string, DocTermPosting, TransparentTermHash,
                               std::equal_to<>>
      postings;
  float weighted_doc_len = 0.0f;
  bool is_all_null = true;
};

// Parses `query_text` into a `ParsedBm25Query` using `kind`.
[[nodiscard]] ParsedBm25Query ParseBm25Query(std::string_view query_text,
                                             TextTokenizerKind kind);

// Tokenizes `1..8` optional `TEXT` column values with per-column `weights`
// (default `1.0` when `weights` is empty) using `kind`, inserting
// `kFieldPositionGap` (`+1024`) between adjacent columns so phrase queries
// never span column boundaries.
[[nodiscard]] TokenizedDocument TokenizeDocumentFields(
    std::span<const std::optional<std::string_view>> fields,
    std::span<const float> weights, TextTokenizerKind kind);

// Verifies whether `phrase.terms` occur at relative positions matching
// `phrase.pos_offsets` (falling back to consecutive `0, 1, 2, ...` if empty)
// using `lookup_positions(term)` returning a sorted `std::span<const uint32_t>`.
template <typename PosLookupFn>
[[nodiscard]] bool PhrasePositionsMatch(const Bm25PhraseClause& phrase,
                                        PosLookupFn&& lookup_positions) {
  const auto& phrase_terms = phrase.terms;
  if (phrase_terms.empty()) {
    return false;
  }
  const std::span<const uint32_t> first_pos = lookup_positions(phrase_terms[0]);
  if (first_pos.empty()) {
    return false;
  }
  if (phrase_terms.size() == 1u) {
    return true;
  }

  for (uint32_t start_p : first_pos) {
    bool all_found = true;
    for (size_t offset = 1u; offset < phrase_terms.size(); ++offset) {
      const uint32_t delta = (offset < phrase.pos_offsets.size())
                                 ? phrase.pos_offsets[offset]
                                 : static_cast<uint32_t>(offset);
      const uint32_t need_p = start_p + delta;
      const std::span<const uint32_t> next_pos =
          lookup_positions(phrase_terms[offset]);
      auto it = std::lower_bound(next_pos.begin(), next_pos.end(), need_p);
      if (it == next_pos.end() || *it != need_p) {
        all_found = false;
        break;
      }
    }
    if (all_found) {
      return true;
    }
  }
  return false;
}

// Evaluates exact boolean match semantics for `doc` against `query`.
[[nodiscard]] bool MatchesBm25Query(const TokenizedDocument& doc,
                                    const ParsedBm25Query& query);

// Computes standard Lucene/Okapi non-negative IDF:
//   `ln(1.0 + (max(0, live_docs - doc_freq + 0.5) / (doc_freq + 0.5)))`.
[[nodiscard]] double ComputeOkapiIdf(uint64_t live_docs,
                                     uint64_t doc_freq) noexcept;

// Computes single-term Okapi BM25F contribution for `(tf, dl, avgdl, idf, k1,
// b)`. Monotonically increasing in `tf` and monotonically decreasing in `dl`.
[[nodiscard]] double ComputeOkapiTermScore(double tf, double dl, double avgdl,
                                           double idf, double k1,
                                           double b) noexcept;

// Evaluates deterministic standalone single-document BM25F score (`IDF = ln(2)`,
// `avgdl = max(1.0, dl)`). Returns `0.0` when `MatchesBm25Query` is `false`.
[[nodiscard]] double ScoreSingleDocBm25(const TokenizedDocument& doc,
                                        const ParsedBm25Query& query,
                                        float k1 = 1.2f, float b = 0.75f);

// Extracts the highest-density matching snippet window of at most `max_chars`
// Unicode codepoints around matched query tokens, wrapping matched spans in
// `pre_tag` / `post_tag` and preserving valid UTF-8 boundaries.
[[nodiscard]] std::string ExtractBm25Snippet(
    std::string_view text, const ParsedBm25Query& query, TextTokenizerKind kind,
    size_t max_chars = 160, std::string_view pre_tag = "<b>",
    std::string_view post_tag = "</b>");

}  // namespace rocksql::text_query
