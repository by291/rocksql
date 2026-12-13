#pragma once

// =============================================================================
// common/types/trigram_query.hpp — Tagged UTF-8 N-Gram Codec & Query Extractors
// =============================================================================
//
// Shared trigram / bigram tokenization, `LIKE`/`ILIKE`/POSIX-ERE DNF query
// extraction, and `pg_trgm`-compatible `similarity()` / `show_trgm()` utilities
// consumed identically by:
//   - `src/function/builtins/fulltext.cpp` (`similarity`, `show_trgm`)
//   - `src/text_index/` (`Bm25Segment` trigram mode, `TextDeltaStore`,
//     `TextIndex`, `TrigramDnfCursor`, `TrigramSimilarityCursor`)
//   - `src/optimizer/physical/trigram_scan_candidates.cpp` (static pre-check)
//   - `src/execution/operators/trigram_index_scan.cpp` (runtime extraction &
//     RYOW verification)
//
// 4-Namespace Collision-Free Gram Encoding:
//   Every indexed gram begins with a 1-byte namespace tag so boundary grams,
//   CJK bigrams, single-char exact grams, and internal n-grams never collide
//   with each other or with arbitrary UTF-8 payloads:
//     - `0x01` + first `g - 1` normalized codepoints  (start-anchored boundary)
//     - `0x02` + 2 adjacent CJK codepoints            (CJK bigram, filter-only)
//     - `0x03` + `g` consecutive normalized codepoints (internal sliding gram)
//     - `0x04` + last `g - 1` normalized codepoints   (end-anchored boundary)
//     - `0x05` + 1 normalized codepoint               (single-char exact, g=3)
//
// Layer Boundary Invariant:
//   Tier 2 (`src/common/types/`): depends strictly on standard C++20 headers,
//   `common/base/`, `common/types/text_tokenizer.hpp`, and
//   `common/types/text_query.hpp` (zero `<re2/...>` or upper-layer includes).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/types/text_query.hpp"
#include "common/types/text_tokenizer.hpp"

namespace rocksql::trigram_query {

// Namespace tag bytes prefixed to every indexed trigram dictionary term.
inline constexpr char kGramTagStart = '\x01';
inline constexpr char kGramTagCjkBigram = '\x02';
inline constexpr char kGramTagInternal = '\x03';
inline constexpr char kGramTagEnd = '\x04';
inline constexpr char kGramTagSingle = '\x05';

// Safety caps preventing combinatorial DNF blowup on complex `OR` / regex
// alternations while always preserving lossless recall (sound superset).
inline constexpr size_t kMaxTrigramDnfBranches = 16;
inline constexpr size_t kMaxGramsPerBranch = 64;

// One conjunctive (logical AND) branch of required tagged grams.
struct TrigramBranch {
  std::vector<std::string> required_grams;
};

// Disjunctive Normal Form (OR of ANDs) trigram prefilter query.
struct TrigramDnfQuery {
  // True iff no lossless prefilter can be extracted (e.g., `LIKE '%'`,
  // `LIKE '%a%'` on a 3-gram index, malformed regex, or an OR arm yielding
  // `match_all`). Callers must fall back to an exact scan.
  bool match_all = true;

  // Logical OR of non-empty AND branches (`1..kMaxTrigramDnfBranches`).
  // Empty with `match_all == false` represents a statically unsatisfiable
  // predicate (0 matching rows).
  std::vector<TrigramBranch> branches;
};

// Normalizes one decoded Unicode codepoint for trigram indexing and matching:
//   - ASCII `'A'..'Z'` -> `'a'..'z'`
//   - `U+017F` (LATIN SMALL LETTER LONG S) -> `'s'`
//   - `U+212A` (KELVIN SIGN) -> `'k'`
// All other valid codepoints pass through unchanged. Folding `U+017F` and
// `U+212A` makes ASCII literals in case-insensitive RE2 regexes (`~*`) 100%
// sound with zero false negatives while remaining a strict superset for `LIKE`
// and `ILIKE`.
[[nodiscard]] constexpr uint32_t NormalizeTrigramCodepoint(
    uint32_t cp) noexcept {
  if (cp >= 'A' && cp <= 'Z') {
    return cp + ('a' - 'A');
  }
  if (cp == 0x017Fu) {
    return static_cast<uint32_t>('s');
  }
  if (cp == 0x212Au) {
    return static_cast<uint32_t>('k');
  }
  return cp;
}

// Appends the valid UTF-8 encoding of `cp` to `out` (invalid or surrogate
// codepoints encode as U+FFFD).
void AppendUtf8Codepoint(uint32_t cp, std::string* out);

// Tokenizes a single nullable `TEXT` column value into a `TokenizedDocument`
// suitable for ingestion into `Bm25Segment` (trigram mode) or `TextDeltaStore`.
//
// Invariants:
//   - `gram_size` must be `2` or `3` (clamped safely to `3` otherwise).
//   - Every distinct gram is emitted with `weighted_tf = 1.0f` and empty
//     `positions` (`positions.empty() == true`).
//   - `weighted_doc_len` stores the exact count of distinct canonical
//     (non-`0x02`) grams so `similarity()` results are invariant under
//     `cjk_bigram = true|false`.
[[nodiscard]] text_query::TokenizedDocument ExtractTrigramDocument(
    std::optional<std::string_view> text, uint8_t gram_size = 3,
    bool cjk_bigram = true);

// Extracts the sorted, deduplicated canonical 3-gram set (`gram_size = 3,
// cjk_bigram = false`, tags `0x01`/`0x03`/`0x04`/`0x05`) used identically by
// `similarity()`, `show_trgm()`, and `TrigramSimilarityCursor`.
[[nodiscard]] std::vector<std::string> ExtractCanonicalTrigrams(
    std::string_view text);

// Computes `pg_trgm`-compatible Jaccard similarity in `[0.0, 1.0]` over
// canonical 3-grams (`0.0` when both inputs are empty).
[[nodiscard]] double ComputeTrigramSimilarity(std::string_view a,
                                              std::string_view b);

// Formats a tagged canonical trigram for `show_trgm(text)`:
//   - `0x01` -> `"^" + body`
//   - `0x03` -> `body`
//   - `0x04` -> `body + "$"`
//   - `0x05` -> `"^" + body + "$"`
[[nodiscard]] std::string FormatTrigramForShow(std::string_view tagged_gram);

// Returns true iff `doc` contains every required gram of at least one branch
// in `query` (or `query.match_all` is true).
[[nodiscard]] bool MatchesTrigramDnf(const text_query::TokenizedDocument& doc,
                                     const TrigramDnfQuery& query);

// Combines two DNF trigram queries via logical AND (Cartesian product of
// branches, capped safely at `kMaxTrigramDnfBranches` and `kMaxGramsPerBranch`).
[[nodiscard]] TrigramDnfQuery IntersectTrigramDnf(const TrigramDnfQuery& lhs,
                                                  const TrigramDnfQuery& rhs);

// Combines two DNF trigram queries via logical OR (union of branches; if either
// side is `match_all` or the branch count exceeds `kMaxTrigramDnfBranches`,
// returns `match_all = true`).
[[nodiscard]] TrigramDnfQuery UnionTrigramDnf(const TrigramDnfQuery& lhs,
                                              const TrigramDnfQuery& rhs);

// Extracts a lossless-recall DNF trigram query from a SQL `LIKE` or `ILIKE`
// pattern using the exact `\` escape and UTF-8 stepping semantics of
// `text_utils::MatchLike`.
[[nodiscard]] TrigramDnfQuery ExtractTrigramsFromLike(std::string_view pattern,
                                                      uint8_t gram_size = 3,
                                                      bool cjk_bigram = true);

// Extracts a lossless-recall DNF trigram query from a POSIX ERE regex (`~` or
// `~*`) matching `CompiledPosixRegex` (`posix_syntax=true, one_line=true,
// dot_nl=true`). Malformed regex syntax never raises an error and instead
// returns `match_all = true` so execution falls back to exact validation.
[[nodiscard]] TrigramDnfQuery ExtractTrigramsFromRegex(std::string_view pattern,
                                                       bool case_insensitive,
                                                       uint8_t gram_size = 3,
                                                       bool cjk_bigram = true);

}  // namespace rocksql::trigram_query
