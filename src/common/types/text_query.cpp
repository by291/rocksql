// =============================================================================
// common/types/text_query.cpp — BM25 Query Parser, Matcher, Scorer & Snippets
// =============================================================================

#include "common/types/text_query.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace rocksql::text_query {
namespace {

struct RawQueryAtom {
  std::string text;
  bool is_quoted = false;
  bool is_and_kw = false;
  bool is_or_kw = false;
  bool is_not_kw = false;
  bool prefix_plus = false;
  bool prefix_minus = false;
};

[[nodiscard]] bool IsAsciiSpace(char c) noexcept {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' ||
         c == '\v';
}

// Lexes a raw search string into quoted phrases, +/- prefixed atoms, and
// uppercase boolean keywords (`AND`, `OR`, `NOT`). Unclosed quotes degrade
// gracefully to unquoted text.
std::vector<RawQueryAtom> LexQueryAtoms(std::string_view q) {
  std::vector<RawQueryAtom> atoms;
  size_t i = 0;

  while (i < q.size()) {
    while (i < q.size() && IsAsciiSpace(q[i])) {
      ++i;
    }
    if (i >= q.size()) {
      break;
    }

    bool prefix_plus = false;
    bool prefix_minus = false;
    if (q[i] == '+' && i + 1u < q.size() && !IsAsciiSpace(q[i + 1u])) {
      prefix_plus = true;
      ++i;
    } else if (q[i] == '-' && i + 1u < q.size() && !IsAsciiSpace(q[i + 1u])) {
      prefix_minus = true;
      ++i;
    }

    if (q[i] == '"') {
      const size_t close = q.find('"', i + 1u);
      if (close != std::string_view::npos) {
        atoms.push_back(RawQueryAtom{
            .text = std::string(q.substr(i + 1u, close - (i + 1u))),
            .is_quoted = true,
            .prefix_plus = prefix_plus,
            .prefix_minus = prefix_minus,
        });
        i = close + 1u;
        continue;
      }
      // Unclosed quote: skip the quote character and treat remainder as normal
      // terms so search-box input never fails with a syntax error.
      ++i;
      continue;
    }

    const size_t start = i;
    while (i < q.size() && !IsAsciiSpace(q[i]) && q[i] != '"') {
      ++i;
    }
    const std::string_view tok = q.substr(start, i - start);
    if (tok.empty()) {
      continue;
    }

    if (!prefix_plus && !prefix_minus) {
      if (tok == "AND") {
        atoms.push_back(RawQueryAtom{.is_and_kw = true});
        continue;
      }
      if (tok == "OR") {
        atoms.push_back(RawQueryAtom{.is_or_kw = true});
        continue;
      }
      if (tok == "NOT") {
        atoms.push_back(RawQueryAtom{.is_not_kw = true});
        continue;
      }
    }

    atoms.push_back(RawQueryAtom{
        .text = std::string(tok),
        .is_quoted = false,
        .prefix_plus = prefix_plus,
        .prefix_minus = prefix_minus,
    });
  }

  return atoms;
}

// Rewinds `byte_pos` to the start of a valid UTF-8 codepoint boundary.
[[nodiscard]] size_t AlignUtf8BoundaryBack(std::string_view s,
                                           size_t byte_pos) noexcept {
  size_t p = std::min(byte_pos, s.size());
  while (p > 0 && (static_cast<uint8_t>(s[p]) & 0xC0u) == 0x80u) {
    --p;
  }
  return p;
}

}  // namespace

ParsedBm25Query ParseBm25Query(std::string_view query_text,
                               TextTokenizerKind kind) {
  ParsedBm25Query out;
  const std::vector<RawQueryAtom> atoms = LexQueryAtoms(query_text);

  // Track the indices of the previous clause(s) emitted by the immediately
  // preceding atom so `lhs AND rhs` can retroactively mark `lhs` as required.
  size_t prev_term_begin = 0;
  size_t prev_phrase_begin = 0;
  bool has_prev_clause = false;
  bool next_required = false;
  bool next_negated = false;

  std::vector<text_tokenizer::TextToken> toks;

  for (const RawQueryAtom& atom : atoms) {
    if (atom.is_and_kw) {
      if (has_prev_clause) {
        for (size_t k = prev_term_begin; k < out.terms.size(); ++k) {
          if (!out.terms[k].negated) {
            out.terms[k].required = true;
          }
        }
        for (size_t k = prev_phrase_begin; k < out.phrases.size(); ++k) {
          if (!out.phrases[k].negated) {
            out.phrases[k].required = true;
          }
        }
        next_required = true;
      }
      continue;
    }

    if (atom.is_or_kw) {
      next_required = false;
      continue;
    }

    if (atom.is_not_kw) {
      next_negated = true;
      continue;
    }

    const bool negated = atom.prefix_minus || next_negated;
    const bool required = !negated && (atom.prefix_plus || next_required);
    next_required = false;
    next_negated = false;

    toks.clear();
    (void)text_tokenizer::TokenizeText(atom.text, kind,
                                       text_tokenizer::TokenizeMode::QUERY,
                                       &toks, /*base_position=*/0);
    if (toks.empty()) {
      continue;
    }

    prev_term_begin = out.terms.size();
    prev_phrase_begin = out.phrases.size();
    has_prev_clause = true;

    if (atom.is_quoted && toks.size() >= 2u) {
      Bm25PhraseClause phrase;
      phrase.required = required;
      phrase.negated = negated;
      phrase.terms.reserve(toks.size());
      phrase.pos_offsets.reserve(toks.size());
      const uint32_t base_pos = toks[0].position;
      for (auto& t : toks) {
        phrase.pos_offsets.push_back(t.position - base_pos);
        phrase.terms.push_back(std::move(t.term));
      }
      if (!negated) {
        out.has_positive_clause = true;
      }
      out.phrases.push_back(std::move(phrase));
      continue;
    }

    // Unquoted atom (or single-token quoted phrase): emit individual term
    // clauses. When an unquoted CJK run splits into multiple bigrams (e.g.
    // `向量检索` -> `向量`, `量检`, `检索`), require all bigrams when `required`
    // is set or when negated (`-向量检索` negates the phrase if >= 2 tokens).
    if (negated && toks.size() >= 2u) {
      Bm25PhraseClause neg_phrase;
      neg_phrase.negated = true;
      neg_phrase.terms.reserve(toks.size());
      neg_phrase.pos_offsets.reserve(toks.size());
      const uint32_t base_pos = toks[0].position;
      for (auto& t : toks) {
        neg_phrase.pos_offsets.push_back(t.position - base_pos);
        neg_phrase.terms.push_back(std::move(t.term));
      }
      out.phrases.push_back(std::move(neg_phrase));
      continue;
    }

    for (auto& t : toks) {
      out.terms.push_back(Bm25TermClause{
          .term = std::move(t.term),
          .required = required,
          .negated = negated,
      });
      if (!negated) {
        out.has_positive_clause = true;
      }
    }
  }

  // Deduplicate all non-negated scoring terms across term & phrase clauses so
  // WAND upper bounds and BM25F sums never double-count repeated terms.
  ankerl::unordered_dense::set<std::string_view, TransparentTermHash,
                               std::equal_to<>>
      seen;
  for (const Bm25TermClause& tc : out.terms) {
    if (!tc.negated && seen.insert(tc.term).second) {
      out.unique_positive_terms.push_back(tc.term);
    }
  }
  for (const Bm25PhraseClause& pc : out.phrases) {
    if (!pc.negated) {
      for (const std::string& t : pc.terms) {
        if (seen.insert(t).second) {
          out.unique_positive_terms.push_back(t);
        }
      }
    }
  }

  return out;
}

TokenizedDocument TokenizeDocumentFields(
    std::span<const std::optional<std::string_view>> fields,
    std::span<const float> weights, TextTokenizerKind kind) {
  TokenizedDocument doc;
  std::vector<text_tokenizer::TextToken> toks;
  uint32_t base_pos = 0;

  for (size_t f = 0; f < fields.size(); ++f) {
    const float w =
        (f < weights.size() && weights[f] > 0.0f) ? weights[f] : 1.0f;
    if (fields[f].has_value()) {
      doc.is_all_null = false;
      toks.clear();
      const uint32_t end_pos = text_tokenizer::TokenizeText(
          *fields[f], kind, text_tokenizer::TokenizeMode::INDEX, &toks,
          base_pos);
      const uint32_t field_len = end_pos - base_pos;
      doc.weighted_doc_len += w * static_cast<float>(field_len);

      for (auto& tok : toks) {
        auto& posting = doc.postings[std::move(tok.term)];
        posting.weighted_tf += w;
        posting.positions.push_back(tok.position);
      }

      // Leave a fixed inter-column position gap so phrase queries cannot cross
      // field boundaries.
      base_pos = end_pos + text_tokenizer::kFieldPositionGap;
    } else {
      base_pos += text_tokenizer::kFieldPositionGap;
    }
  }

  // Ensure every posting's position list is strictly sorted and deduplicated
  // (protects against duplicate identical positions from repetitive search-mode
  // sub-words such as "一九九九年" -> "九九" emitted twice at `word_pos`).
  for (auto& [term, posting] : doc.postings) {
    (void)term;
    if (!std::is_sorted(posting.positions.begin(), posting.positions.end())) {
      std::sort(posting.positions.begin(), posting.positions.end());
    }
    posting.positions.erase(
        std::unique(posting.positions.begin(), posting.positions.end()),
        posting.positions.end());
  }

  return doc;
}

bool MatchesBm25Query(const TokenizedDocument& doc,
                      const ParsedBm25Query& query) {
  if (doc.is_all_null || !query.has_positive_clause) {
    return false;
  }

  auto lookup_pos = [&](const std::string& term) -> std::span<const uint32_t> {
    const auto it = doc.postings.find(term);
    if (it == doc.postings.end()) {
      return {};
    }
    return it->second.positions;
  };

  bool has_any_required = false;
  bool matched_any_optional = false;

  for (const Bm25TermClause& tc : query.terms) {
    const bool present = doc.postings.contains(tc.term);
    if (tc.negated) {
      if (present) {
        return false;
      }
      continue;
    }
    if (tc.required) {
      has_any_required = true;
      if (!present) {
        return false;
      }
    } else if (present) {
      matched_any_optional = true;
    }
  }

  for (const Bm25PhraseClause& pc : query.phrases) {
    const bool present = PhrasePositionsMatch(pc, lookup_pos);
    if (pc.negated) {
      if (present) {
        return false;
      }
      continue;
    }
    if (pc.required) {
      has_any_required = true;
      if (!present) {
        return false;
      }
    } else if (present) {
      matched_any_optional = true;
    }
  }

  return has_any_required || matched_any_optional;
}

double ComputeOkapiIdf(uint64_t live_docs, uint64_t doc_freq) noexcept {
  const double n = static_cast<double>(std::max<uint64_t>(1u, live_docs));
  const double df = static_cast<double>(
      std::min<uint64_t>(doc_freq, std::max<uint64_t>(1u, live_docs)));
  const double numer = std::max(0.0, n - df + 0.5);
  return std::log(1.0 + numer / (df + 0.5));
}

double ComputeOkapiTermScore(double tf, double dl, double avgdl, double idf,
                             double k1, double b) noexcept {
  if (!(tf > 0.0) || !(idf > 0.0)) {
    return 0.0;
  }
  const double safe_avgdl = std::max(1.0, avgdl);
  const double safe_dl = std::max(0.0, dl);
  const double denom = tf + k1 * (1.0 - b + b * (safe_dl / safe_avgdl));
  if (!(denom > 0.0)) {
    return 0.0;
  }
  return idf * ((tf * (k1 + 1.0)) / denom);
}

double ScoreSingleDocBm25(const TokenizedDocument& doc,
                          const ParsedBm25Query& query, float k1, float b) {
  if (!MatchesBm25Query(doc, query)) {
    return 0.0;
  }

  // Standalone single-document fallback (no corpus index attached): fixed
  // positive `IDF = ln(2.0)` and `avgdl = max(1.0, dl)` produce strictly
  // positive scores monotonic in matched distinct terms and term frequencies.
  constexpr double kStandaloneIdf = 0.6931471805599453;  // ln(2)
  const double dl = std::max(1.0, static_cast<double>(doc.weighted_doc_len));
  double total = 0.0;

  for (const std::string& term : query.unique_positive_terms) {
    const auto it = doc.postings.find(term);
    if (it != doc.postings.end()) {
      total +=
          ComputeOkapiTermScore(static_cast<double>(it->second.weighted_tf), dl,
                                dl, kStandaloneIdf, k1, b);
    }
  }
  return total;
}

std::string ExtractBm25Snippet(std::string_view text,
                               const ParsedBm25Query& query,
                               TextTokenizerKind kind, size_t max_chars,
                               std::string_view pre_tag,
                               std::string_view post_tag) {
  if (text.empty() || max_chars == 0) {
    return {};
  }

  // Build lookup set of positive query terms to highlight.
  ankerl::unordered_dense::set<std::string_view, TransparentTermHash,
                               std::equal_to<>>
      match_terms;
  for (const std::string& t : query.unique_positive_terms) {
    match_terms.insert(t);
  }

  // Tokenize document once to recover matched byte spans `[start, end)`.
  std::vector<text_tokenizer::TextToken> doc_toks;
  (void)text_tokenizer::TokenizeText(text, kind,
                                     text_tokenizer::TokenizeMode::INDEX,
                                     &doc_toks, /*base_position=*/0);

  std::vector<std::pair<size_t, size_t>> raw_spans;
  for (const auto& tok : doc_toks) {
    if (match_terms.contains(tok.term) && tok.end_byte <= text.size() &&
        tok.start_byte < tok.end_byte) {
      raw_spans.emplace_back(tok.start_byte, tok.end_byte);
    }
  }

  // Merge overlapping/adjacent highlight spans (e.g. overlapping CJK bigrams).
  std::sort(raw_spans.begin(), raw_spans.end());
  std::vector<std::pair<size_t, size_t>> merged;
  for (const auto& sp : raw_spans) {
    if (!merged.empty() && sp.first <= merged.back().second) {
      merged.back().second = std::max(merged.back().second, sp.second);
    } else {
      merged.push_back(sp);
    }
  }

  // Map codepoint indices -> UTF-8 byte offsets so `max_chars` slices strictly
  // on valid UTF-8 codepoint boundaries.
  std::vector<size_t> cp_offsets;
  cp_offsets.reserve(text.size() + 1u);
  size_t scan = 0;
  while (scan < text.size()) {
    cp_offsets.push_back(scan);
    (void)text_tokenizer::DecodeUtf8Codepoint(text, &scan);
  }
  cp_offsets.push_back(text.size());

  const size_t total_cps = cp_offsets.size() - 1u;
  size_t win_start_cp = 0;
  size_t win_end_cp = std::min(total_cps, max_chars);

  if (total_cps > max_chars && !merged.empty()) {
    // Pick the highlight window maximizing distinct matched spans inside
    // `max_chars` codepoints using an O(M) two-pointer sweep over `merged`.
    size_t best_hits = 0;
    size_t best_start_cp = 0;
    size_t first_cand_start_cp = 0;
    size_t lo = 0;
    size_t hi = 0;
    for (size_t i = 0; i < merged.size(); ++i) {
      const size_t match_cp = static_cast<size_t>(
          std::lower_bound(cp_offsets.begin(), cp_offsets.end(),
                           merged[i].first) -
          cp_offsets.begin());
      const size_t cand_start =
          (match_cp > max_chars / 4u) ? (match_cp - max_chars / 4u) : 0u;
      const size_t clamped_start = std::min(cand_start, total_cps - max_chars);
      if (i == 0) {
        first_cand_start_cp = clamped_start;
      }
      const size_t cand_start_byte = cp_offsets[clamped_start];
      const size_t cand_end_byte = cp_offsets[clamped_start + max_chars];

      while (lo < merged.size() && merged[lo].first < cand_start_byte) {
        ++lo;
      }
      if (hi < lo) {
        hi = lo;
      }
      while (hi < merged.size() && merged[hi].second <= cand_end_byte) {
        ++hi;
      }
      const size_t hits = (hi > lo) ? (hi - lo) : 0u;
      if (hits > best_hits) {
        best_hits = hits;
        best_start_cp = clamped_start;
      }
    }
    win_start_cp = (best_hits > 0) ? best_start_cp : first_cand_start_cp;
    win_end_cp = std::min(total_cps, win_start_cp + max_chars);
  }

  const size_t win_start_byte =
      AlignUtf8BoundaryBack(text, cp_offsets[win_start_cp]);
  const size_t win_end_byte =
      AlignUtf8BoundaryBack(text, cp_offsets[win_end_cp]);

  std::string out;
  out.reserve((win_end_byte - win_start_byte) + merged.size() * 8u + 8u);
  if (win_start_byte > 0) {
    out.append("...");
  }

  size_t cur = win_start_byte;
  for (const auto& [sp_start, sp_end] : merged) {
    if (sp_end <= win_start_byte) {
      continue;
    }
    if (sp_start >= win_end_byte) {
      break;
    }
    const size_t hs = std::max(sp_start, win_start_byte);
    const size_t he = std::min(sp_end, win_end_byte);
    if (hs > cur) {
      out.append(text.data() + cur, hs - cur);
    }
    out.append(pre_tag.data(), pre_tag.size());
    out.append(text.data() + hs, he - hs);
    out.append(post_tag.data(), post_tag.size());
    cur = he;
  }

  if (cur < win_end_byte) {
    out.append(text.data() + cur, win_end_byte - cur);
  }
  if (win_end_byte < text.size()) {
    out.append("...");
  }
  return out;
}

}  // namespace rocksql::text_query
