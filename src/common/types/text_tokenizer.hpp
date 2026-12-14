#pragma once

// =============================================================================
// common/types/text_tokenizer.hpp — Zero-Dependency Multilingual Tokenizer
// =============================================================================
//
// Shared UTF-8 full-text tokenizer consumed identically by:
//   - `src/function/builtins/fulltext.cpp` (`bm25_match`, `bm25_score`,
//     `bm25_snippet`, `@@@`)
//   - `src/text_index/` (`Bm25Segment`, `TextDeltaStore`, `TextIndexManager`)
//   - `src/execution/operators/bm25_index_scan.cpp` (RYOW & exact fallback)
//
// Supported Tokenizer Modes:
//   - `STANDARD` (default): UTF-8 alphanumeric runs with ASCII lowercase plus
//     automatic CJK unigram+bigram indexing (`INDEX` mode) and bigram-precision
//     querying (`QUERY` mode: 1-char CJK -> unigram, 2+ char CJK -> bigrams).
//   - `ENGLISH`: `STANDARD` plus built-in English stopword filtering and
//     lightweight Porter suffix stemming on ASCII words.
//   - `SIMPLE`: ASCII lowercase splitting strictly on whitespace and ASCII
//     punctuation (no stemming, no stopwords, no CJK bigram splitting).
//   - `JIEBA`: dictionary-backed Chinese word segmentation (DAG + 4-state HMM
//     Viterbi + search-mode sub-words in `INDEX`, exact words in `QUERY`) with
//     lazy-loaded embedded MIT dictionary.
//
// Layer Boundary Invariant:
//   Tier 2 (`src/common/types/`): depends strictly on standard C++20 headers.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace rocksql {

// Persistent tokenizer selector stored on `Bm25IndexSpec` and `.bm25` headers.
enum class TextTokenizerKind : uint8_t {
  STANDARD = 0,
  ENGLISH = 1,
  SIMPLE = 2,
  JIEBA = 3,
};

// Returns the canonical lowercase SQL/telemetry name for a tokenizer kind.
[[nodiscard]] inline constexpr std::string_view TextTokenizerName(
    TextTokenizerKind kind) noexcept {
  switch (kind) {
    case TextTokenizerKind::STANDARD:
      return "standard";
    case TextTokenizerKind::ENGLISH:
      return "english";
    case TextTokenizerKind::SIMPLE:
      return "simple";
    case TextTokenizerKind::JIEBA:
      return "jieba";
  }
  return "standard";
}

// Parses a case-insensitive SQL tokenizer option (`standard`/`unicode`,
// `english`/`en`, `simple`, `jieba`/`zh`/`chinese`). Returns `false` if
// unrecognized.
[[nodiscard]] bool ParseTextTokenizerKind(std::string_view raw,
                                          TextTokenizerKind* out) noexcept;

namespace text_tokenizer {

// Maximum UTF-8 byte length of a single emitted token (longer tokens are
// truncated cleanly on a valid UTF-8 codepoint boundary).
inline constexpr size_t kMaxTokenBytes = 64;

// Position gap added between adjacent indexed columns of a multi-column BM25F
// document so `"exact phrase"` queries never falsely span field boundaries.
inline constexpr uint32_t kFieldPositionGap = 1024;

// Controls CJK segmentation emission:
//   - `INDEX`: emits both unigrams and overlapping bigrams for CJK runs so
//     both 1-character queries and 2+ character queries recall accurately.
//   - `QUERY`: emits unigram for 1-char CJK runs and overlapping bigrams for
//     2+ char CJK runs to prevent single-character false positives.
enum class TokenizeMode : uint8_t {
  INDEX = 0,
  QUERY = 1,
};

// Single normalized token emitted by `TokenizeText`, carrying both logical
// token position (for phrase matching) and source byte span `[start_byte,
// end_byte)` (for `bm25_snippet` UTF-8-safe highlighting).
struct TextToken {
  std::string term;
  uint32_t position = 0;
  uint32_t start_byte = 0;
  uint32_t end_byte = 0;
};

// Tokenizes `input` according to `kind` and `mode`, appending tokens to `out`
// starting at logical position `base_position`. Returns the next available
// token position after the last emitted token (or `base_position` if empty).
//
// Invalid UTF-8 byte sequences are skipped safely without throwing or reading
// out of bounds.
uint32_t TokenizeText(std::string_view input, TextTokenizerKind kind,
                      TokenizeMode mode, std::vector<TextToken>* out,
                      uint32_t base_position = 0);

// Decodes one UTF-8 codepoint starting at `s[pos]`, advancing `pos` past the
// codepoint (or by 1 byte on malformed input, returning `0xFFFD`).
[[nodiscard]] uint32_t DecodeUtf8Codepoint(std::string_view s,
                                           size_t* pos) noexcept;

// Returns `true` iff `cp` falls within CJK Unified Ideographs, Extension A,
// Hiragana, Katakana, or Hangul Syllables.
[[nodiscard]] bool IsCjkCodepoint(uint32_t cp) noexcept;

// Returns `true` iff `term` is a built-in English stopword (lowercase ASCII).
[[nodiscard]] bool IsEnglishStopword(std::string_view term) noexcept;

// Applies lightweight Porter suffix stemming to a lowercase ASCII word.
[[nodiscard]] std::string StemEnglishWord(std::string_view word);

}  // namespace text_tokenizer
}  // namespace rocksql
