#pragma once

// =============================================================================
// text/jieba_tokenizer.hpp — Native C++20 Jieba Chinese Word Segmenter
// =============================================================================
//
// Self-contained Chinese word-segmentation engine implementing the classic
// Jieba pipeline (Prefix Dictionary + DAG Maximum-Probability DP + 4-State
// HMM Viterbi OOV Recognition + Search/Exact Dual Mode) backed by the
// embedded zstd-compressed MIT Jieba dictionary
// (`text/assets/jieba_dict_data.{hpp,cpp}`).
//
// Key Properties:
//   - Lazy, thread-safe initialization on first `TextTokenizerKind::JIEBA`
//     invocation: zero startup latency and zero RAM overhead when unused.
//   - Lock-free concurrent tokenization after initial load.
//   - Preserves exact UTF-8 byte spans `[start_byte, end_byte)` for every
//     emitted token (primary words, HMM OOV words, search-mode sub-words, and
//     mixed-script ASCII/non-Han tokens) so `bm25_snippet` highlights cleanly.
//   - Sub-words emitted in `TokenizeMode::INDEX` share their parent word's
//     logical `position` (`positionIncrement = 0`) so exact multi-word phrase
//     queries (`"南京市 长江大桥"`, `"中华人民共和国 成立"`) maintain identical
//     `pos_offsets` between `INDEX` and `QUERY` modes.
//
// Layer Boundary Invariant:
//   Standalone foundation module (`src/text/`): depends strictly on standard
//   C++20 headers, `common/base/`, `text/text_tokenizer.hpp`,
//   `text/assets/jieba_dict_data.hpp`, `ankerl::unordered_dense`, and
//   (private to `.cpp`) `<zstd.h>`.
// =============================================================================

#include <cstdint>
#include <string_view>
#include <vector>

#include "text/text_tokenizer.hpp"

namespace rocksql::text_tokenizer {

// Tokenizes `input` using the native Jieba Chinese word segmenter, appending
// tokens to `out` starting at logical position `base_position` and returning
// the next available token position.
//
// - `TokenizeMode::INDEX` (Search Mode): emits every primary DAG+HMM word and
//   additionally emits dictionary-verified 2-char and 3-char sub-words inside
//   longer (>2 / >3 char) primary words at the same logical `position`.
// - `TokenizeMode::QUERY` (Exact Mode): emits only the primary DAG+HMM words
//   with strictly consecutive `position` values.
uint32_t TokenizeJieba(std::string_view input, TokenizeMode mode,
                       std::vector<TextToken>* out, uint32_t base_position = 0);

// Returns the number of dictionary words loaded into the lazy Jieba singleton
// (triggers lazy initialization on first call; intended for unit tests and
// diagnostics).
[[nodiscard]] size_t JiebaDictionaryWordCount();

}  // namespace rocksql::text_tokenizer
