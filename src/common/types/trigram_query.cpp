// =============================================================================
// common/types/trigram_query.cpp — Tagged UTF-8 N-Gram Codec & Query Extractors
// =============================================================================
//
// Implements 4-namespace collision-free UTF-8 n-gram tokenization, canonical
// Jaccard similarity (`similarity`, `show_trgm`), DNF algebra (`AND`/`OR`),
// and lossless-recall query extractors for `LIKE`/`ILIKE` and POSIX ERE regex
// (`~`, `~*`).
// =============================================================================

#include "common/types/trigram_query.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/text_utils.hpp"

namespace rocksql::trigram_query {
namespace {

[[nodiscard]] constexpr uint8_t EffectiveGramSize(uint8_t gram_size) noexcept {
  return (gram_size == 2u) ? 2u : 3u;
}

// Encodes a tagged slice of normalized codepoints as `[tag] || utf8(cps)`.
[[nodiscard]] std::string MakeTaggedGram(char tag,
                                         std::span<const uint32_t> cps) {
  std::string out;
  out.reserve(1u + cps.size() * 3u);
  out.push_back(tag);
  for (uint32_t cp : cps) {
    AppendUtf8Codepoint(cp, &out);
  }
  return out;
}

// Decodes `text` into normalized Unicode codepoints.
[[nodiscard]] std::vector<uint32_t> DecodeNormalizedCodepoints(
    std::string_view text) {
  std::vector<uint32_t> cps;
  cps.reserve(text.size());

  size_t pos = 0;
  while (pos < text.size()) {
    const uint32_t raw_cp = text_tokenizer::DecodeUtf8Codepoint(text, &pos);
    cps.push_back(NormalizeTrigramCodepoint(raw_cp));
  }
  return cps;
}

// Deduplicates and sorts a branch's required grams, capping at
// `kMaxGramsPerBranch` (dropping extra AND conjuncts is always a sound
// superset with zero false negatives).
void NormalizeBranch(TrigramBranch* branch) {
  auto& grams = branch->required_grams;
  std::sort(grams.begin(), grams.end());
  grams.erase(std::unique(grams.begin(), grams.end()), grams.end());
  if (grams.size() > kMaxGramsPerBranch) {
    grams.resize(kMaxGramsPerBranch);
  }
}

// Emits all sound required grams for a single contiguous literal codepoint run
// `run` with optional start/end anchoring and exact whole-string flag.
void EmitGramsForLiteralRun(std::span<const uint32_t> run, bool start_anchored,
                            bool end_anchored, bool whole_string_exact,
                            uint8_t gram_size, bool cjk_bigram,
                            std::vector<std::string>* out) {
  const uint8_t g = EffectiveGramSize(gram_size);
  const size_t len = run.size();
  if (len == 0u) {
    return;
  }

  // Exact single-character match (e.g., `LIKE 'a'` or `^a$`): every 1-char
  // document emits `0x05 || c0` (g=3) or both `0x01 || c0` and `0x04 || c0`
  // (g=2).
  if (whole_string_exact && len == 1u) {
    if (g == 3u) {
      out->push_back(MakeTaggedGram(kGramTagSingle, run));
    } else {
      out->push_back(MakeTaggedGram(kGramTagStart, run));
      out->push_back(MakeTaggedGram(kGramTagEnd, run));
    }
    return;
  }

  // Start-anchored boundary `(g - 1)`-gram (e.g., `ILIKE 'ab%'` on g=3).
  const size_t boundary_len = static_cast<size_t>(g - 1u);
  if (start_anchored && len >= boundary_len) {
    out->push_back(
        MakeTaggedGram(kGramTagStart, run.subspan(0u, boundary_len)));
  }

  // End-anchored boundary `(g - 1)`-gram (e.g., `LIKE '%.c'` on g=3).
  if (end_anchored && len >= boundary_len) {
    out->push_back(MakeTaggedGram(
        kGramTagEnd, run.subspan(len - boundary_len, boundary_len)));
  }

  // Bound temporary gram emission on huge literal patterns (e.g. multi-MB
  // strings) before `NormalizeBranch` truncates to `kMaxGramsPerBranch`.
  // Dropping additional AND conjuncts is always sound (superset).
  constexpr size_t kMaxRawGramsCap = kMaxGramsPerBranch * 4u;

  // Internal sliding-window `g`-grams.
  if (len >= g) {
    for (size_t i = 0u; i + g <= len && out->size() < kMaxRawGramsCap; ++i) {
      out->push_back(MakeTaggedGram(kGramTagInternal, run.subspan(i, g)));
    }
  }

  // Filter-only CJK 2-grams (`0x02`) when `g == 3 && cjk_bigram` so 2-char
  // Chinese substrings (e.g., `LIKE '%北京%'`) hit the index cleanly.
  if (g == 3u && cjk_bigram && len >= 2u) {
    for (size_t i = 0u; i + 1u < len && out->size() < kMaxRawGramsCap; ++i) {
      if (text_tokenizer::IsCjkCodepoint(run[i]) &&
          text_tokenizer::IsCjkCodepoint(run[i + 1u])) {
        out->push_back(MakeTaggedGram(kGramTagCjkBigram, run.subspan(i, 2u)));
      }
    }
  }
}

[[nodiscard]] TrigramDnfQuery MakeSingleBranchDnf(
    std::vector<std::string> grams) {
  if (grams.empty()) {
    return TrigramDnfQuery{.match_all = true, .branches = {}};
  }
  TrigramBranch b;
  b.required_grams = std::move(grams);
  NormalizeBranch(&b);
  return TrigramDnfQuery{.match_all = false, .branches = {std::move(b)}};
}

// -----------------------------------------------------------------------------
// Recursive-Descent POSIX ERE Literal / DNF Trigram Extractor
// -----------------------------------------------------------------------------

constexpr int kMaxRegexRecursionDepth = 64;

// Synthesized sound summary of one POSIX ERE AST subexpression.
struct RegexSummary {
  // True iff every string matched by this subexpression equals `exact_cps`
  // (ignoring case folding handled by normalization).
  bool is_exact = false;
  std::vector<uint32_t> exact_cps;

  // True iff this subexpression anchors its leading edge to BOS (`^`) or its
  // trailing edge to EOS (`$`). Meaningful only while `is_exact` is true (once
  // flushed into `dnf`, boundary grams have already been emitted).
  bool anchored_start = false;
  bool anchored_end = false;

  // Already-committed sound DNF grams for non-exact subexpressions.
  TrigramDnfQuery dnf;
};

[[nodiscard]] RegexSummary MakeWildcardSummary() {
  return RegexSummary{
      .is_exact = false,
      .exact_cps = {},
      .anchored_start = false,
      .anchored_end = false,
      .dnf = TrigramDnfQuery{.match_all = true, .branches = {}},
  };
}

[[nodiscard]] RegexSummary MakeEmptyExactSummary(bool bos, bool eos) {
  return RegexSummary{
      .is_exact = true,
      .exact_cps = {},
      .anchored_start = bos,
      .anchored_end = eos,
      .dnf = TrigramDnfQuery{.match_all = true, .branches = {}},
  };
}

// Materializes a `RegexSummary` into a standalone `TrigramDnfQuery` by
// extracting grams from `exact_cps` if `is_exact` is still active.
[[nodiscard]] TrigramDnfQuery FinalizeSummary(const RegexSummary& node,
                                              uint8_t gram_size,
                                              bool cjk_bigram) {
  if (!node.is_exact) {
    return node.dnf;
  }

  std::vector<std::string> grams;
  const bool whole_exact = node.anchored_start && node.anchored_end;
  EmitGramsForLiteralRun(node.exact_cps, node.anchored_start, node.anchored_end,
                         whole_exact, gram_size, cjk_bigram, &grams);
  return MakeSingleBranchDnf(std::move(grams));
}

// Returns true iff `ch` is a POSIX ERE metacharacter or ASCII punctuation
// symbol whose `\ch` escape represents the literal character `ch`.
[[nodiscard]] bool IsLiteralEscapeTarget(unsigned char ch) noexcept {
  if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
      (ch >= '0' && ch <= '9')) {
    return false;
  }
  return ch < 0x80u;
}

class PosixEreExtractor {
 public:
  PosixEreExtractor(std::string_view pattern, bool case_insensitive,
                    uint8_t gram_size, bool cjk_bigram) noexcept
      : pat_(pattern),
        icase_(case_insensitive),
        gram_size_(EffectiveGramSize(gram_size)),
        cjk_bigram_(cjk_bigram) {}

  [[nodiscard]] TrigramDnfQuery Extract() {
    RegexSummary root = ParseAlternation(/*depth=*/0);
    if (syntax_error_ || pos_ != pat_.size()) {
      return TrigramDnfQuery{.match_all = true, .branches = {}};
    }
    return FinalizeSummary(root, gram_size_, cjk_bigram_);
  }

 private:
  [[nodiscard]] bool Eof() const noexcept { return pos_ >= pat_.size(); }
  [[nodiscard]] char Peek() const noexcept { return pat_[pos_]; }

  // Parses `branch ('|' branch)*`.
  [[nodiscard]] RegexSummary ParseAlternation(int depth) {
    if (depth > kMaxRegexRecursionDepth) {
      syntax_error_ = true;
      return MakeWildcardSummary();
    }

    RegexSummary first = ParseConcat(depth + 1);
    if (syntax_error_) {
      return MakeWildcardSummary();
    }
    if (Eof() || Peek() != '|') {
      return first;
    }

    TrigramDnfQuery combined = FinalizeSummary(first, gram_size_, cjk_bigram_);
    while (!Eof() && Peek() == '|') {
      ++pos_;
      RegexSummary arm = ParseConcat(depth + 1);
      if (syntax_error_) {
        return MakeWildcardSummary();
      }
      TrigramDnfQuery arm_dnf = FinalizeSummary(arm, gram_size_, cjk_bigram_);
      combined = UnionTrigramDnf(combined, arm_dnf);
    }

    return RegexSummary{
        .is_exact = false,
        .exact_cps = {},
        .anchored_start = false,
        .anchored_end = false,
        .dnf = std::move(combined),
    };
  }

  // Concatenates `lhs` and `rhs`, merging adjacent exact literal runs to
  // preserve cross-boundary n-grams before falling back to DNF intersection.
  [[nodiscard]] RegexSummary ConcatSummaries(RegexSummary lhs,
                                             RegexSummary rhs) const {
    if (lhs.is_exact && rhs.is_exact) {
      // If `lhs` was already `$`-anchored and followed by non-empty content,
      // or `rhs` is `^`-anchored after non-empty content, drop the conflicting
      // inner anchor conservatively so we never emit an unsound boundary gram.
      if (lhs.anchored_end && !rhs.exact_cps.empty()) {
        lhs.anchored_end = false;
      }
      if (rhs.anchored_start && !lhs.exact_cps.empty()) {
        rhs.anchored_start = false;
      }

      RegexSummary merged;
      merged.is_exact = true;
      merged.anchored_start =
          lhs.anchored_start || (lhs.exact_cps.empty() && rhs.anchored_start);
      merged.anchored_end =
          rhs.anchored_end || (rhs.exact_cps.empty() && lhs.anchored_end);
      merged.exact_cps.reserve(lhs.exact_cps.size() + rhs.exact_cps.size());
      merged.exact_cps.insert(merged.exact_cps.end(), lhs.exact_cps.begin(),
                              lhs.exact_cps.end());
      merged.exact_cps.insert(merged.exact_cps.end(), rhs.exact_cps.begin(),
                              rhs.exact_cps.end());
      return merged;
    }

    TrigramDnfQuery l_dnf = FinalizeSummary(lhs, gram_size_, cjk_bigram_);
    TrigramDnfQuery r_dnf = FinalizeSummary(rhs, gram_size_, cjk_bigram_);
    return RegexSummary{
        .is_exact = false,
        .exact_cps = {},
        .anchored_start = false,
        .anchored_end = false,
        .dnf = IntersectTrigramDnf(l_dnf, r_dnf),
    };
  }

  // Parses zero or more quantified atoms until EOF, `|`, or `)`.
  [[nodiscard]] RegexSummary ParseConcat(int depth) {
    if (depth > kMaxRegexRecursionDepth) {
      syntax_error_ = true;
      return MakeWildcardSummary();
    }

    bool has_any = false;
    RegexSummary acc = MakeEmptyExactSummary(/*bos=*/false, /*eos=*/false);

    while (!Eof() && Peek() != '|' && Peek() != ')') {
      RegexSummary item = ParseQuantified(depth + 1);
      if (syntax_error_) {
        return MakeWildcardSummary();
      }
      if (!has_any) {
        acc = std::move(item);
        has_any = true;
      } else {
        acc = ConcatSummaries(std::move(acc), std::move(item));
      }
    }

    return acc;
  }

  // Parses `{m}`, `{m,}`, or `{m,n}` starting at `{`. Sets `syntax_error_` on
  // malformed bounds so execution falls back to RE2 validation.
  void ParseBraceQuantifier(uint32_t* min_rep,
                            std::optional<uint32_t>* max_rep) {
    ++pos_;  // consume '{'
    if (Eof() || Peek() < '0' || Peek() > '9') {
      syntax_error_ = true;
      return;
    }

    uint64_t lo = 0;
    while (!Eof() && Peek() >= '0' && Peek() <= '9') {
      lo = lo * 10u + static_cast<uint64_t>(Peek() - '0');
      if (lo > 100000u) {
        syntax_error_ = true;
        return;
      }
      ++pos_;
    }

    if (Eof()) {
      syntax_error_ = true;
      return;
    }

    if (Peek() == '}') {
      ++pos_;
      *min_rep = static_cast<uint32_t>(lo);
      *max_rep = static_cast<uint32_t>(lo);
      return;
    }

    if (Peek() != ',') {
      syntax_error_ = true;
      return;
    }
    ++pos_;  // consume ','

    if (Eof()) {
      syntax_error_ = true;
      return;
    }

    if (Peek() == '}') {
      ++pos_;
      *min_rep = static_cast<uint32_t>(lo);
      *max_rep = std::nullopt;
      return;
    }

    if (Peek() < '0' || Peek() > '9') {
      syntax_error_ = true;
      return;
    }

    uint64_t hi = 0;
    while (!Eof() && Peek() >= '0' && Peek() <= '9') {
      hi = hi * 10u + static_cast<uint64_t>(Peek() - '0');
      if (hi > 100000u) {
        syntax_error_ = true;
        return;
      }
      ++pos_;
    }

    if (Eof() || Peek() != '}' || hi < lo) {
      syntax_error_ = true;
      return;
    }
    ++pos_;

    *min_rep = static_cast<uint32_t>(lo);
    *max_rep = static_cast<uint32_t>(hi);
  }

  // Parses `atom quantifier?`.
  [[nodiscard]] RegexSummary ParseQuantified(int depth) {
    const size_t start_pos = pos_;
    RegexSummary atom = ParseAtom(depth + 1);
    if (syntax_error_) {
      return MakeWildcardSummary();
    }

    if (Eof()) {
      return atom;
    }

    const char q = Peek();
    if (q != '*' && q != '+' && q != '?' && q != '{') {
      return atom;
    }

    // Anchors or zero-length atoms followed by quantifiers are conservatively
    // rejected as syntax errors so RE2 handles exact validation.
    const bool is_empty_anchor = atom.is_exact && atom.exact_cps.empty() &&
                                 (atom.anchored_start || atom.anchored_end);
    if (pos_ == start_pos || is_empty_anchor) {
      syntax_error_ = true;
      return MakeWildcardSummary();
    }

    uint32_t min_rep = 0;
    std::optional<uint32_t> max_rep;
    if (q == '*') {
      ++pos_;
      min_rep = 0;
      max_rep = std::nullopt;
    } else if (q == '?') {
      ++pos_;
      min_rep = 0;
      max_rep = 1;
    } else if (q == '+') {
      ++pos_;
      min_rep = 1;
      max_rep = std::nullopt;
    } else {
      ParseBraceQuantifier(&min_rep, &max_rep);
      if (syntax_error_) {
        return MakeWildcardSummary();
      }
    }

    // Chained quantifiers (e.g., `a+*`, `a??`) are rejected cleanly so RE2
    // handles POSIX vs non-greedy validation.
    if (!Eof() &&
        (Peek() == '*' || Peek() == '+' || Peek() == '?' || Peek() == '{')) {
      syntax_error_ = true;
      return MakeWildcardSummary();
    }

    // `{0}` matches empty string unconditionally without requiring `atom`.
    if (min_rep == 0u && max_rep.has_value() && *max_rep == 0u) {
      return MakeEmptyExactSummary(/*bos=*/false, /*eos=*/false);
    }

    // `*`, `?`, `{0,n}` are optional: cannot require any gram from `atom`.
    if (min_rep == 0u) {
      return MakeWildcardSummary();
    }

    // `{1}` / `{1,1}` is an identity quantifier.
    if (min_rep == 1u && max_rep.has_value() && *max_rep == 1u) {
      return atom;
    }

    // `+` or `{m,n}` with `m >= 1`: `atom` must match at least once, but
    // repeated/variable bounds break literal adjacency and anchors.
    if (atom.is_exact) {
      atom.anchored_start = false;
      atom.anchored_end = false;
    }
    return RegexSummary{
        .is_exact = false,
        .exact_cps = {},
        .anchored_start = false,
        .anchored_end = false,
        .dnf = FinalizeSummary(atom, gram_size_, cjk_bigram_),
    };
  }

  // Skips a POSIX bracket expression `[...]` (including leading `]`, `^]`, and
  // nested `[:class:]` / `[.coll.]` / `[=equiv=]`). Sets `syntax_error_` if
  // unclosed.
  void SkipBracketExpression() {
    ++pos_;  // consume '['
    if (Eof()) {
      syntax_error_ = true;
      return;
    }
    if (Peek() == '^') {
      ++pos_;
    }
    if (!Eof() && Peek() == ']') {
      ++pos_;
    }

    while (!Eof()) {
      const char ch = Peek();
      if (ch == ']') {
        ++pos_;
        return;
      }
      if (ch == '[' && pos_ + 1u < pat_.size() &&
          (pat_[pos_ + 1u] == ':' || pat_[pos_ + 1u] == '.' ||
           pat_[pos_ + 1u] == '=')) {
        const char delim = pat_[pos_ + 1u];
        pos_ += 2u;
        bool closed = false;
        while (pos_ + 1u < pat_.size()) {
          if (pat_[pos_] == delim && pat_[pos_ + 1u] == ']') {
            pos_ += 2u;
            closed = true;
            break;
          }
          ++pos_;
        }
        if (!closed) {
          syntax_error_ = true;
          return;
        }
        continue;
      }
      ++pos_;
    }

    syntax_error_ = true;
  }

  // Parses a single regex atom.
  [[nodiscard]] RegexSummary ParseAtom(int depth) {
    if (depth > kMaxRegexRecursionDepth || Eof()) {
      syntax_error_ = true;
      return MakeWildcardSummary();
    }

    const char ch = Peek();
    if (ch == '*' || ch == '+' || ch == '?' || ch == '{') {
      syntax_error_ = true;
      return MakeWildcardSummary();
    }

    if (ch == '^') {
      ++pos_;
      return MakeEmptyExactSummary(/*bos=*/true, /*eos=*/false);
    }

    if (ch == '$') {
      ++pos_;
      return MakeEmptyExactSummary(/*bos=*/false, /*eos=*/true);
    }

    if (ch == '.') {
      ++pos_;
      return MakeWildcardSummary();
    }

    if (ch == '[') {
      SkipBracketExpression();
      return MakeWildcardSummary();
    }

    if (ch == '(') {
      ++pos_;
      RegexSummary inner = ParseAlternation(depth + 1);
      if (syntax_error_ || Eof() || Peek() != ')') {
        syntax_error_ = true;
        return MakeWildcardSummary();
      }
      ++pos_;
      return inner;
    }

    if (ch == '\\') {
      ++pos_;
      if (Eof()) {
        syntax_error_ = true;
        return MakeWildcardSummary();
      }
      const unsigned char esc = static_cast<unsigned char>(Peek());
      if (IsLiteralEscapeTarget(esc)) {
        ++pos_;
        return MakeLiteralCharSummary(static_cast<uint32_t>(esc));
      }
      // Alphanumeric or non-ASCII escapes (e.g., `\d`, `\w`, `\s`, `\1`):
      // consume one codepoint and treat conservatively as a wildcard.
      (void)text_tokenizer::DecodeUtf8Codepoint(pat_, &pos_);
      return MakeWildcardSummary();
    }

    // Ordinary UTF-8 literal character. Reject malformed UTF-8 bytes
    // conservatively as wildcard breaks.
    const unsigned char lead = static_cast<unsigned char>(ch);
    const size_t expected_len = text_utils::Utf8CharLen(pat_, pos_);
    if ((lead & 0x80u) != 0u && expected_len == 1u) {
      ++pos_;
      return MakeWildcardSummary();
    }

    const uint32_t cp = text_tokenizer::DecodeUtf8Codepoint(pat_, &pos_);
    // For case-insensitive regex (`~*`), RE2 applies full Unicode simple case
    // folding (e.g. `É` <-> `é`). Keep ASCII and CJK ideographs (which have no
    // Unicode case mappings; `ſ`/`K` are already folded at index time) and
    // conservatively treat other non-ASCII codepoints as wildcards.
    if (icase_ && cp >= 0x80u && !text_tokenizer::IsCjkCodepoint(cp)) {
      return MakeWildcardSummary();
    }
    return MakeLiteralCharSummary(cp);
  }

  [[nodiscard]] RegexSummary MakeLiteralCharSummary(uint32_t cp) const {
    RegexSummary out;
    out.is_exact = true;
    out.exact_cps.push_back(NormalizeTrigramCodepoint(cp));
    return out;
  }

  std::string_view pat_;
  bool icase_ = false;
  uint8_t gram_size_ = 3;
  bool cjk_bigram_ = true;
  size_t pos_ = 0;
  bool syntax_error_ = false;
};

}  // namespace

// -----------------------------------------------------------------------------
// UTF-8 Encoding & Document Extraction
// -----------------------------------------------------------------------------

void AppendUtf8Codepoint(uint32_t cp, std::string* out) {
  if (cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
    cp = 0xFFFDu;
  }

  if (cp <= 0x7Fu) {
    out->push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out->push_back(static_cast<char>(0xC0u | (cp >> 6u)));
    out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out->push_back(static_cast<char>(0xE0u | (cp >> 12u)));
    out->push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
    out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out->push_back(static_cast<char>(0xF0u | (cp >> 18u)));
    out->push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
    out->push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
    out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

text_query::TokenizedDocument ExtractTrigramDocument(
    std::optional<std::string_view> text, uint8_t gram_size, bool cjk_bigram) {
  text_query::TokenizedDocument doc;
  if (!text.has_value()) {
    doc.is_all_null = true;
    return doc;
  }

  doc.is_all_null = false;
  const uint8_t g = EffectiveGramSize(gram_size);
  const std::vector<uint32_t> cps = DecodeNormalizedCodepoints(*text);
  const size_t len = cps.size();
  if (len == 0u) {
    doc.weighted_doc_len = 0.0f;
    return doc;
  }

  uint32_t canonical_count = 0;
  auto emit_gram = [&](std::string&& gram, bool is_canonical) {
    auto [it, inserted] = doc.postings.emplace(
        std::move(gram),
        text_query::DocTermPosting{.weighted_tf = 1.0f, .positions = {}});
    (void)it;
    if (inserted && is_canonical) {
      ++canonical_count;
    }
  };

  if (len == 1u && g == 3u) {
    emit_gram(MakeTaggedGram(kGramTagSingle, std::span<const uint32_t>(cps)),
              /*is_canonical=*/true);
  } else {
    const size_t boundary_len = static_cast<size_t>(g - 1u);
    if (len >= boundary_len) {
      emit_gram(
          MakeTaggedGram(kGramTagStart, std::span<const uint32_t>(cps).subspan(
                                            0u, boundary_len)),
          /*is_canonical=*/true);
      emit_gram(
          MakeTaggedGram(kGramTagEnd, std::span<const uint32_t>(cps).subspan(
                                          len - boundary_len, boundary_len)),
          /*is_canonical=*/true);
    }

    if (len >= g) {
      for (size_t i = 0u; i + g <= len; ++i) {
        emit_gram(MakeTaggedGram(kGramTagInternal,
                                 std::span<const uint32_t>(cps).subspan(i, g)),
                  /*is_canonical=*/true);
      }
    }
  }

  // Emit filter-only CJK bigrams (`0x02`) when `g == 3 && cjk_bigram`. These
  // are intentionally excluded from `canonical_count` so `similarity()` stays
  // bit-identical regardless of `cjk_bigram`.
  if (g == 3u && cjk_bigram && len >= 2u) {
    for (size_t i = 0u; i + 1u < len; ++i) {
      if (text_tokenizer::IsCjkCodepoint(cps[i]) &&
          text_tokenizer::IsCjkCodepoint(cps[i + 1u])) {
        emit_gram(MakeTaggedGram(kGramTagCjkBigram,
                                 std::span<const uint32_t>(cps).subspan(i, 2u)),
                  /*is_canonical=*/false);
      }
    }
  }

  doc.weighted_doc_len = static_cast<float>(canonical_count);
  return doc;
}

std::vector<std::string> ExtractCanonicalTrigrams(std::string_view text) {
  text_query::TokenizedDocument doc =
      ExtractTrigramDocument(text, /*gram_size=*/3u, /*cjk_bigram=*/false);
  std::vector<std::string> grams;
  grams.reserve(doc.postings.size());
  for (const auto& [term, _] : doc.postings) {
    grams.push_back(term);
  }
  std::sort(grams.begin(), grams.end());
  return grams;
}

double ComputeTrigramSimilarity(std::string_view a, std::string_view b) {
  const std::vector<std::string> ta = ExtractCanonicalTrigrams(a);
  const std::vector<std::string> tb = ExtractCanonicalTrigrams(b);
  if (ta.empty() && tb.empty()) {
    return 0.0;
  }
  if (ta.empty() || tb.empty()) {
    return 0.0;
  }

  size_t ia = 0;
  size_t ib = 0;
  size_t shared = 0;
  while (ia < ta.size() && ib < tb.size()) {
    const int cmp = ta[ia].compare(tb[ib]);
    if (cmp == 0) {
      ++shared;
      ++ia;
      ++ib;
    } else if (cmp < 0) {
      ++ia;
    } else {
      ++ib;
    }
  }

  const size_t union_sz = ta.size() + tb.size() - shared;
  return (union_sz == 0u)
             ? 0.0
             : static_cast<double>(shared) / static_cast<double>(union_sz);
}

std::string FormatTrigramForShow(std::string_view tagged_gram) {
  if (tagged_gram.empty()) {
    return {};
  }

  const char tag = tagged_gram[0];
  const std::string_view body = tagged_gram.substr(1u);
  switch (tag) {
    case kGramTagStart:
      return "^" + std::string(body);
    case kGramTagEnd:
      return std::string(body) + "$";
    case kGramTagSingle:
      return "^" + std::string(body) + "$";
    case kGramTagInternal:
    case kGramTagCjkBigram:
    default:
      return std::string(body);
  }
}

// -----------------------------------------------------------------------------
// DNF Matching & Algebra
// -----------------------------------------------------------------------------

bool MatchesTrigramDnf(const text_query::TokenizedDocument& doc,
                       const TrigramDnfQuery& query) {
  if (doc.is_all_null) {
    return false;
  }
  if (query.match_all) {
    return true;
  }

  for (const TrigramBranch& branch : query.branches) {
    if (branch.required_grams.empty()) {
      continue;
    }
    bool all_present = true;
    for (const std::string& gram : branch.required_grams) {
      if (doc.postings.find(gram) == doc.postings.end()) {
        all_present = false;
        break;
      }
    }
    if (all_present) {
      return true;
    }
  }
  return false;
}

TrigramDnfQuery IntersectTrigramDnf(const TrigramDnfQuery& lhs,
                                    const TrigramDnfQuery& rhs) {
  if (lhs.match_all) {
    return rhs;
  }
  if (rhs.match_all) {
    return lhs;
  }
  if (lhs.branches.empty() || rhs.branches.empty()) {
    return TrigramDnfQuery{.match_all = false, .branches = {}};
  }

  // Cap Cartesian expansion to prevent combinatorial blowup. If the product
  // would exceed `kMaxTrigramDnfBranches`, keep the tighter single side (sound
  // superset!).
  if (lhs.branches.size() > kMaxTrigramDnfBranches / rhs.branches.size()) {
    return (lhs.branches.size() <= rhs.branches.size()) ? lhs : rhs;
  }

  TrigramDnfQuery out;
  out.match_all = false;
  out.branches.reserve(lhs.branches.size() * rhs.branches.size());

  for (const TrigramBranch& lb : lhs.branches) {
    for (const TrigramBranch& rb : rhs.branches) {
      TrigramBranch merged;
      merged.required_grams.reserve(lb.required_grams.size() +
                                    rb.required_grams.size());
      merged.required_grams.insert(merged.required_grams.end(),
                                   lb.required_grams.begin(),
                                   lb.required_grams.end());
      merged.required_grams.insert(merged.required_grams.end(),
                                   rb.required_grams.begin(),
                                   rb.required_grams.end());
      NormalizeBranch(&merged);
      out.branches.push_back(std::move(merged));
    }
  }
  return out;
}

TrigramDnfQuery UnionTrigramDnf(const TrigramDnfQuery& lhs,
                                const TrigramDnfQuery& rhs) {
  if (lhs.match_all || rhs.match_all) {
    return TrigramDnfQuery{.match_all = true, .branches = {}};
  }
  if (lhs.branches.size() + rhs.branches.size() > kMaxTrigramDnfBranches) {
    return TrigramDnfQuery{.match_all = true, .branches = {}};
  }

  TrigramDnfQuery out;
  out.match_all = false;
  out.branches.reserve(lhs.branches.size() + rhs.branches.size());
  out.branches.insert(out.branches.end(), lhs.branches.begin(),
                      lhs.branches.end());
  out.branches.insert(out.branches.end(), rhs.branches.begin(),
                      rhs.branches.end());
  return out;
}

// -----------------------------------------------------------------------------
// `LIKE` / `ILIKE` & POSIX ERE Regex Extractors
// -----------------------------------------------------------------------------

TrigramDnfQuery ExtractTrigramsFromLike(std::string_view pattern,
                                        uint8_t gram_size, bool cjk_bigram) {
  const uint8_t g = EffectiveGramSize(gram_size);

  struct LiteralRun {
    std::vector<uint32_t> cps;
    bool at_start = false;
    bool at_end = false;
  };

  std::vector<LiteralRun> runs;
  LiteralRun current;
  current.at_start = true;
  bool saw_wildcard = false;

  size_t pi = 0;
  while (pi < pattern.size()) {
    const char ch = pattern[pi];
    if (ch == '%' || ch == '_') {
      saw_wildcard = true;
      if (!current.cps.empty()) {
        runs.push_back(std::move(current));
        current = LiteralRun{};
      }
      current.at_start = false;
      ++pi;
      continue;
    }

    // Match `text_utils::MatchLike`'s exact backslash escaping rule: a `\`
    // followed by another byte escapes that byte; a trailing bare `\` at the
    // end of `pattern` matches literal `\`.
    const bool escaped = (ch == '\\' && pi + 1u < pattern.size());
    const size_t lit_pi = escaped ? (pi + 1u) : pi;
    const size_t plen = text_utils::Utf8CharLen(pattern, lit_pi);
    const unsigned char first_byte =
        static_cast<unsigned char>(pattern[lit_pi]);

    size_t dec_pos = lit_pi;
    const uint32_t cp = text_tokenizer::DecodeUtf8Codepoint(pattern, &dec_pos);

    // Malformed, truncated, overlong, surrogate, or >U+10FFFF UTF-8 sequence:
    // `DecodeUtf8Codepoint` steps 1 byte (`dec_pos != lit_pi + plen`) whereas
    // `MatchLike` steps `plen` bytes. Break the literal run conservatively so
    // we never emit a gram that disagrees with document indexing.
    if (((first_byte & 0x80u) != 0u && plen == 1u) ||
        dec_pos != lit_pi + plen) {
      saw_wildcard = true;
      if (!current.cps.empty()) {
        runs.push_back(std::move(current));
        current = LiteralRun{};
      }
      current.at_start = false;
      pi = lit_pi + plen;
      continue;
    }

    current.cps.push_back(NormalizeTrigramCodepoint(cp));
    pi = lit_pi + plen;
  }

  if (!current.cps.empty()) {
    current.at_end = true;
    runs.push_back(std::move(current));
  }

  std::vector<std::string> grams;
  const bool whole_exact =
      !saw_wildcard && runs.size() == 1u && runs[0].at_start && runs[0].at_end;
  for (const LiteralRun& run : runs) {
    EmitGramsForLiteralRun(run.cps, run.at_start, run.at_end, whole_exact, g,
                           cjk_bigram, &grams);
  }

  return MakeSingleBranchDnf(std::move(grams));
}

TrigramDnfQuery ExtractTrigramsFromRegex(std::string_view pattern,
                                         bool case_insensitive,
                                         uint8_t gram_size, bool cjk_bigram) {
  PosixEreExtractor extractor(pattern, case_insensitive, gram_size, cjk_bigram);
  return extractor.Extract();
}

}  // namespace rocksql::trigram_query
