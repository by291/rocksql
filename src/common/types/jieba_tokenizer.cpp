// =============================================================================
// common/types/jieba_tokenizer.cpp — Native C++20 Jieba Chinese Word Segmenter
// =============================================================================

#include "common/types/jieba_tokenizer.hpp"

#include <zstd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <utility>

#include <ankerl/unordered_dense.h>

#include "common/types/jieba_dict_data.hpp"

namespace rocksql::text_tokenizer {
namespace {

// 4-state HMM tags matching upstream Jieba `hmm_model.utf8` ordering.
constexpr size_t kStateB = 0;  // Begin of multi-char word
constexpr size_t kStateE = 1;  // End of multi-char word
constexpr size_t kStateM = 2;  // Middle of multi-char word
constexpr size_t kStateS = 3;  // Single-character word

// Finite sentinel log-probability used for impossible HMM start/transition
// edges (avoids IEEE -inf arithmetic edge cases), and a strictly finite floor
// for unseen character emissions (below the model's minimum -17.33f so rare or
// CJK Extension-B codepoints never wipe out accumulated `prev_dp` scores).
constexpr float kMinHmmLogProb = -1.0e30f;
constexpr float kUnseenHmmEmitLogProb = -25.0f;

// Transparent hash for zero-allocation `std::string_view` lookups into the
// read-only prefix dictionary map.
struct TransparentSvHash {
  using is_transparent = void;
  using is_avalanching = void;

  [[nodiscard]] uint64_t operator()(std::string_view sv) const noexcept {
    return ankerl::unordered_dense::hash<std::string_view>{}(sv);
  }
};

struct HmmEmitEntry {
  uint32_t codepoint = 0;
  float log_prob = kMinHmmLogProb;
};

struct CharSpan {
  uint32_t cp = 0;
  uint32_t start_byte = 0;
  uint32_t end_byte = 0;
};

// Little-endian binary readers over the decompressed `RJBD` payload.
[[nodiscard]] uint32_t ReadLeU32(const uint8_t* p) noexcept {
  uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

[[nodiscard]] uint64_t ReadLeU64(const uint8_t* p) noexcept {
  uint64_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

[[nodiscard]] float ReadLeF32(const uint8_t* p) noexcept {
  float v = 0.0f;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

[[nodiscard]] bool IsAsciiAlnum(uint32_t cp) noexcept {
  return (cp >= '0' && cp <= '9') || (cp >= 'A' && cp <= 'Z') ||
         (cp >= 'a' && cp <= 'z');
}

// Returns `true` iff `cp` is a Han ideograph eligible for Jieba DAG/HMM
// segmentation (CJK Unified Ideographs, Extension A, Compatibility Ideographs,
// and Extension B).
[[nodiscard]] bool IsHanCodepoint(uint32_t cp) noexcept {
  return (cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0x3400u && cp <= 0x4DBFu) ||
         (cp >= 0xF900u && cp <= 0xFAFFu) || (cp >= 0x20000u && cp <= 0x2A6DFu);
}

// Mirrors `text_tokenizer.cpp`'s non-ASCII word classifier for non-CJK scripts
// (accented Latin, Cyrillic, Greek, etc.).
[[nodiscard]] bool IsNonAsciiWordCodepoint(uint32_t cp) noexcept {
  if (cp < 0x80u || cp == 0xFFFDu || IsCjkCodepoint(cp) || IsHanCodepoint(cp)) {
    return false;
  }
  if (cp == 0x00A0u || (cp >= 0x2000u && cp <= 0x206Fu) ||
      (cp >= 0x3000u && cp <= 0x303Fu) || (cp >= 0xFF00u && cp <= 0xFF0Fu) ||
      (cp >= 0xFF1Au && cp <= 0xFF20u) || (cp >= 0xFF3Bu && cp <= 0xFF40u) ||
      (cp >= 0xFF5Bu && cp <= 0xFF65u)) {
    return false;
  }
  return true;
}

void AppendTruncatedUtf8(std::string* dst, std::string_view piece) {
  if (dst->size() + piece.size() <= kMaxTokenBytes) {
    dst->append(piece.data(), piece.size());
  }
}

// Truncates `raw` cleanly on a UTF-8 codepoint boundary to `<= kMaxTokenBytes`.
[[nodiscard]] std::string TruncateTokenUtf8(std::string_view raw) {
  if (raw.size() <= kMaxTokenBytes) {
    return std::string(raw);
  }
  std::string out;
  out.reserve(kMaxTokenBytes);
  size_t pos = 0;
  while (pos < raw.size()) {
    const size_t cp_start = pos;
    (void)DecodeUtf8Codepoint(raw, &pos);
    if (out.size() + (pos - cp_start) > kMaxTokenBytes) {
      break;
    }
    out.append(raw.data() + cp_start, pos - cp_start);
  }
  return out;
}

// Read-only, lazily initialized Jieba prefix dictionary and 4-state HMM model.
class JiebaDictionary {
 public:
  JiebaDictionary() { LoadEmbedded(); }

  [[nodiscard]] bool loaded() const noexcept { return loaded_; }
  [[nodiscard]] size_t word_count() const noexcept { return word_count_; }
  [[nodiscard]] float min_log_prob() const noexcept { return min_log_prob_; }

  // Looks up `sv` in the prefix map:
  //   - returns `nullptr` if `sv` is neither a dictionary word nor a prefix.
  //   - returns pointer to `0.0f` if `sv` is strictly a proper prefix.
  //   - returns pointer to `< 0.0f` (`log_prob`) if `sv` is a dictionary word.
  [[nodiscard]] const float* FindPrefixOrWord(
      std::string_view sv) const noexcept {
    const auto it = prefix_map_.find(sv);
    if (it == prefix_map_.end()) {
      return nullptr;
    }
    return &it->second;
  }

  [[nodiscard]] bool IsWord(std::string_view sv) const noexcept {
    const float* p = FindPrefixOrWord(sv);
    return p != nullptr && *p < 0.0f;
  }

  [[nodiscard]] float HmmStart(size_t state) const noexcept {
    return hmm_start_[state];
  }

  [[nodiscard]] float HmmTrans(size_t from, size_t to) const noexcept {
    return hmm_trans_[from][to];
  }

  [[nodiscard]] float HmmEmit(size_t state, uint32_t cp) const noexcept {
    const auto& table = hmm_emit_[state];
    const auto it = std::lower_bound(
        table.begin(), table.end(), cp,
        [](const HmmEmitEntry& entry, uint32_t target) noexcept {
          return entry.codepoint < target;
        });
    if (it == table.end() || it->codepoint != cp) {
      return kUnseenHmmEmitLogProb;
    }
    return it->log_prob;
  }

 private:
  void ClearOnError() noexcept {
    prefix_map_.clear();
    string_arena_.clear();
    string_arena_.shrink_to_fit();
    for (auto& tbl : hmm_emit_) {
      tbl.clear();
      tbl.shrink_to_fit();
    }
    word_count_ = 0;
    loaded_ = false;
  }

  void LoadEmbedded() {
    using namespace jieba_detail;

    const unsigned long long raw_sz =
        ZSTD_getFrameContentSize(kJiebaDictZstd, kJiebaDictZstdSize);
    if (raw_sz == ZSTD_CONTENTSIZE_ERROR ||
        raw_sz == ZSTD_CONTENTSIZE_UNKNOWN || raw_sz < kJiebaDictHeaderBytes ||
        raw_sz > static_cast<unsigned long long>(
                     std::numeric_limits<size_t>::max())) {
      return;
    }

    std::vector<uint8_t> raw(static_cast<size_t>(raw_sz));
    const size_t dec = ZSTD_decompress(raw.data(), raw.size(), kJiebaDictZstd,
                                       kJiebaDictZstdSize);
    if (ZSTD_isError(dec) != 0u || dec != raw.size()) {
      return;
    }

    const uint8_t* ptr = raw.data();
    const uint8_t* end = raw.data() + raw.size();

    const uint32_t magic = ReadLeU32(ptr);
    const uint32_t version = ReadLeU32(ptr + 4);
    const uint32_t n_words = ReadLeU32(ptr + 8);
    const uint32_t arena_bytes = ReadLeU32(ptr + 12);
    const uint64_t total_freq = ReadLeU64(ptr + 16);
    std::array<uint32_t, kJiebaHmmStateCount> emit_counts{};
    for (size_t s = 0; s < kJiebaHmmStateCount; ++s) {
      emit_counts[s] = ReadLeU32(ptr + 24 + s * 4u);
    }
    ptr += kJiebaDictHeaderBytes;

    if (magic != kJiebaDictMagic || version != kJiebaDictVersion ||
        n_words == 0u || total_freq == 0u) {
      return;
    }

    // Validate exact payload bounds in `uint64_t` before reading any slice.
    uint64_t expected_remaining = static_cast<uint64_t>(arena_bytes) +
                                  static_cast<uint64_t>(n_words) * 5u +
                                  static_cast<uint64_t>((4u + 16u) * 4u);
    for (uint32_t ec : emit_counts) {
      expected_remaining += static_cast<uint64_t>(ec) * 8u;
    }
    if (static_cast<uint64_t>(end - ptr) != expected_remaining) {
      return;
    }

    // Copy the flat UTF-8 string arena once; `string_arena_` is immutable
    // thereafter so all `string_view` keys in `prefix_map_` stay valid forever.
    string_arena_.assign(reinterpret_cast<const char*>(ptr), arena_bytes);
    ptr += arena_bytes;

    const uint8_t* word_lens = ptr;
    ptr += n_words;
    const uint8_t* word_freqs = ptr;
    ptr += static_cast<size_t>(n_words) * sizeof(uint32_t);

    // Pre-size prefix map (~1.45x words covers words + strict prefixes without
    // repeated rehashing during lazy initialization).
    prefix_map_.reserve(static_cast<size_t>(n_words) * 3u / 2u);

    const double log_total = std::log(static_cast<double>(total_freq));
    float min_lp = 0.0f;
    size_t arena_off = 0;

    for (uint32_t i = 0; i < n_words; ++i) {
      const size_t wlen = word_lens[i];
      const uint32_t freq = ReadLeU32(word_freqs + static_cast<size_t>(i) * 4u);
      if (wlen == 0u || freq == 0u || arena_off + wlen > string_arena_.size()) {
        ClearOnError();
        return;
      }

      float lp =
          static_cast<float>(std::log(static_cast<double>(freq)) - log_total);
      if (lp >= -1.0e-7f) {
        lp = -1.0e-7f;
      }
      if (lp < min_lp) {
        min_lp = lp;
      }

      const std::string_view word(string_arena_.data() + arena_off, wlen);
      arena_off += wlen;

      // Register word log-probability (overwriting any prior `0.0f` prefix).
      auto [it, inserted] = prefix_map_.try_emplace(word, lp);
      if (!inserted) {
        it->second = lp;
      }

      // Register every strict UTF-8 prefix with the `0.0f` sentinel so DAG
      // forward scanning stops immediately on non-prefix substrings.
      size_t p = 0;
      while (p < wlen) {
        (void)DecodeUtf8Codepoint(word, &p);
        if (p < wlen) {
          prefix_map_.try_emplace(word.substr(0, p), 0.0f);
        }
      }
    }

    if (arena_off != string_arena_.size()) {
      ClearOnError();
      return;
    }

    // Load HMM start & 4x4 transition probability matrices.
    for (size_t s = 0; s < kJiebaHmmStateCount; ++s) {
      hmm_start_[s] = ReadLeF32(ptr);
      ptr += sizeof(float);
    }
    for (size_t from = 0; from < kJiebaHmmStateCount; ++from) {
      for (size_t to = 0; to < kJiebaHmmStateCount; ++to) {
        hmm_trans_[from][to] = ReadLeF32(ptr);
        ptr += sizeof(float);
      }
    }

    // Load sorted per-state HMM emission tables and verify monotonic ordering
    // required by `std::lower_bound`.
    for (size_t s = 0; s < kJiebaHmmStateCount; ++s) {
      const uint32_t ec = emit_counts[s];
      hmm_emit_[s].resize(ec);
      const uint8_t* cps_ptr = ptr;
      const uint8_t* probs_ptr = ptr + static_cast<size_t>(ec) * 4u;
      uint32_t prev_cp = 0;
      for (uint32_t j = 0; j < ec; ++j) {
        const uint32_t cp = ReadLeU32(cps_ptr + static_cast<size_t>(j) * 4u);
        if (j > 0u && cp < prev_cp) {
          ClearOnError();
          return;
        }
        prev_cp = cp;
        hmm_emit_[s][j] = HmmEmitEntry{
            .codepoint = cp,
            .log_prob = ReadLeF32(probs_ptr + static_cast<size_t>(j) * 4u),
        };
      }
      ptr += static_cast<size_t>(ec) * 8u;
    }

    word_count_ = n_words;
    min_log_prob_ = (min_lp < 0.0f) ? min_lp : -18.0f;
    loaded_ = true;
  }

  std::string string_arena_;
  ankerl::unordered_dense::map<std::string_view, float, TransparentSvHash,
                               std::equal_to<>>
      prefix_map_;
  std::array<float, jieba_detail::kJiebaHmmStateCount> hmm_start_{};
  std::array<std::array<float, jieba_detail::kJiebaHmmStateCount>,
             jieba_detail::kJiebaHmmStateCount>
      hmm_trans_{};
  std::array<std::vector<HmmEmitEntry>, jieba_detail::kJiebaHmmStateCount>
      hmm_emit_;
  size_t word_count_ = 0;
  float min_log_prob_ = -18.0f;
  bool loaded_ = false;
};

[[nodiscard]] const JiebaDictionary& GetJiebaDictionary() {
  static const JiebaDictionary kDict;
  return kDict;
}

// Per-call reusable scratch storage for `TokenizeJieba`.
//
// Typical Chinese clauses between punctuation marks are <= 64 Han characters
// and OOV HMM runs are <= 32 characters, so inline stack arrays eliminate
// heap allocations completely on the hot path while seamlessly reusing heap
// vectors across long clauses without any `thread_local` state.
struct JiebaScratch {
  static constexpr size_t kInlineHanCap = 64;
  static constexpr size_t kInlineHmmCap = 32;

  std::array<CharSpan, kInlineHanCap> han_inline{};
  size_t han_inline_len = 0;
  std::vector<CharSpan> han_heap;
  bool han_on_heap = false;

  std::vector<CharSpan> non_han_cjk;

  std::array<double, kInlineHanCap + 1u> dp_prob_inline{};
  std::array<size_t, kInlineHanCap> dp_end_inline{};
  std::vector<double> dp_prob_heap;
  std::vector<size_t> dp_end_heap;

  std::array<std::array<uint8_t, 4>, kInlineHmmCap> hmm_backptr_inline{};
  std::array<uint8_t, kInlineHmmCap> hmm_path_inline{};
  std::vector<std::array<uint8_t, 4>> hmm_backptr_heap;
  std::vector<uint8_t> hmm_path_heap;

  void PushHan(CharSpan sp) {
    if (!han_on_heap) {
      if (han_inline_len < kInlineHanCap) {
        han_inline[han_inline_len++] = sp;
        return;
      }
      han_heap.assign(han_inline.begin(), han_inline.end());
      han_on_heap = true;
    }
    han_heap.push_back(sp);
  }

  [[nodiscard]] bool HanEmpty() const noexcept {
    return han_on_heap ? han_heap.empty() : (han_inline_len == 0u);
  }

  [[nodiscard]] std::span<const CharSpan> HanSpan() const noexcept {
    if (han_on_heap) {
      return han_heap;
    }
    return {han_inline.data(), han_inline_len};
  }

  void ClearHan() noexcept {
    han_inline_len = 0;
    if (han_on_heap) {
      han_heap.clear();
      han_on_heap = false;
    }
  }

  [[nodiscard]] double* DpProbBuf(size_t needed) {
    if (needed <= dp_prob_inline.size()) {
      return dp_prob_inline.data();
    }
    if (dp_prob_heap.size() < needed) {
      dp_prob_heap.resize(needed);
    }
    return dp_prob_heap.data();
  }

  [[nodiscard]] size_t* DpEndBuf(size_t needed) {
    if (needed <= dp_end_inline.size()) {
      return dp_end_inline.data();
    }
    if (dp_end_heap.size() < needed) {
      dp_end_heap.resize(needed);
    }
    return dp_end_heap.data();
  }

  [[nodiscard]] std::array<uint8_t, 4>* HmmBackptrBuf(size_t needed) {
    if (needed <= hmm_backptr_inline.size()) {
      return hmm_backptr_inline.data();
    }
    if (hmm_backptr_heap.size() < needed) {
      hmm_backptr_heap.resize(needed);
    }
    return hmm_backptr_heap.data();
  }

  [[nodiscard]] uint8_t* HmmPathBuf(size_t needed) {
    if (needed <= hmm_path_inline.size()) {
      return hmm_path_inline.data();
    }
    if (hmm_path_heap.size() < needed) {
      hmm_path_heap.resize(needed);
    }
    return hmm_path_heap.data();
  }
};

// Emits one primary Han word spanning `spans[w_start .. w_end)` at `word_pos =
// (*next_pos)++`. In `TokenizeMode::INDEX` (Search Mode), also emits every
// dictionary-verified 2-char and 3-char sub-word inside longer (>2 / >3 char)
// words at the SAME `word_pos` (`positionIncrement = 0`) so exact phrase
// positions of subsequent words stay identical to `TokenizeMode::QUERY`.
void EmitHanWord(std::string_view input, const JiebaDictionary& dict,
                 std::span<const CharSpan> spans, size_t w_start, size_t w_end,
                 TokenizeMode mode, uint32_t* next_pos,
                 std::vector<TextToken>* out) {
  if (w_start >= w_end) {
    return;
  }

  const uint32_t word_pos = (*next_pos)++;
  const uint32_t start_b = spans[w_start].start_byte;
  const uint32_t end_b = spans[w_end - 1u].end_byte;
  const std::string_view primary = input.substr(start_b, end_b - start_b);

  out->push_back(TextToken{
      .term = TruncateTokenUtf8(primary),
      .position = word_pos,
      .start_byte = start_b,
      .end_byte = end_b,
  });

  if (mode != TokenizeMode::INDEX) {
    return;
  }

  const size_t char_len = w_end - w_start;

  // Search-mode 2-character sub-words for compounds of length > 2.
  if (char_len > 2u) {
    for (size_t i = w_start; i + 2u <= w_end; ++i) {
      const uint32_t sb = spans[i].start_byte;
      const uint32_t eb = spans[i + 1u].end_byte;
      const std::string_view sub = input.substr(sb, eb - sb);
      if (dict.IsWord(sub)) {
        out->push_back(TextToken{
            .term = TruncateTokenUtf8(sub),
            .position = word_pos,
            .start_byte = sb,
            .end_byte = eb,
        });
      }
    }
  }

  // Search-mode 3-character sub-words for compounds of length > 3.
  if (char_len > 3u) {
    for (size_t i = w_start; i + 3u <= w_end; ++i) {
      const uint32_t sb = spans[i].start_byte;
      const uint32_t eb = spans[i + 2u].end_byte;
      const std::string_view sub = input.substr(sb, eb - sb);
      if (dict.IsWord(sub)) {
        out->push_back(TextToken{
            .term = TruncateTokenUtf8(sub),
            .position = word_pos,
            .start_byte = sb,
            .end_byte = eb,
        });
      }
    }
  }
}

// Runs 4-state (`B/E/M/S`) Viterbi decoding over a contiguous OOV run of
// `spans[run_start .. run_end)` (length >= 2) and emits the resulting words.
void SegmentOovWithHmm(std::string_view input, const JiebaDictionary& dict,
                       std::span<const CharSpan> spans, size_t run_start,
                       size_t run_end, TokenizeMode mode, JiebaScratch* scratch,
                       uint32_t* next_pos, std::vector<TextToken>* out) {
  const size_t len = run_end - run_start;
  if (len == 0u) {
    return;
  }
  if (len == 1u) {
    EmitHanWord(input, dict, spans, run_start, run_end, mode, next_pos, out);
    return;
  }

  // Valid predecessor states for each tag:
  //   B <- {E, S}, E <- {B, M}, M <- {B, M}, S <- {E, S}
  static constexpr std::array<std::array<size_t, 2>, 4> kPrevStates = {{
      {kStateE, kStateS},  // B
      {kStateB, kStateM},  // E
      {kStateB, kStateM},  // M
      {kStateE, kStateS},  // S
  }};

  std::array<double, 4> prev_dp{};
  std::array<double, 4> cur_dp{};
  std::array<uint8_t, 4>* const backptr = scratch->HmmBackptrBuf(len);

  for (size_t s = 0; s < 4u; ++s) {
    prev_dp[s] = static_cast<double>(dict.HmmStart(s)) +
                 static_cast<double>(dict.HmmEmit(s, spans[run_start].cp));
    backptr[0][s] = static_cast<uint8_t>(s);
  }

  for (size_t t = 1u; t < len; ++t) {
    const uint32_t cp = spans[run_start + t].cp;
    for (size_t s = 0; s < 4u; ++s) {
      const double emit = static_cast<double>(dict.HmmEmit(s, cp));
      const size_t p0 = kPrevStates[s][0];
      const size_t p1 = kPrevStates[s][1];
      const double score0 =
          prev_dp[p0] + static_cast<double>(dict.HmmTrans(p0, s)) + emit;
      const double score1 =
          prev_dp[p1] + static_cast<double>(dict.HmmTrans(p1, s)) + emit;

      if (score1 > score0) {
        cur_dp[s] = score1;
        backptr[t][s] = static_cast<uint8_t>(p1);
      } else {
        cur_dp[s] = score0;
        backptr[t][s] = static_cast<uint8_t>(p0);
      }
    }
    prev_dp = cur_dp;
  }

  // A valid word sequence must terminate in either `E` (end of multi-char word)
  // or `S` (single-character word).
  uint8_t* const path = scratch->HmmPathBuf(len);
  path[len - 1u] = static_cast<uint8_t>(
      (prev_dp[kStateE] >= prev_dp[kStateS]) ? kStateE : kStateS);
  for (size_t t = len - 1u; t > 0u; --t) {
    path[t - 1u] = backptr[t][path[t]];
  }

  size_t word_begin = 0;
  bool in_word = false;
  for (size_t t = 0; t < len; ++t) {
    const uint8_t st = path[t];
    if (st == kStateB) {
      if (in_word) {
        EmitHanWord(input, dict, spans, run_start + word_begin, run_start + t,
                    mode, next_pos, out);
      }
      word_begin = t;
      in_word = true;
    } else if (st == kStateE) {
      const size_t seg_start = in_word ? word_begin : t;
      EmitHanWord(input, dict, spans, run_start + seg_start, run_start + t + 1u,
                  mode, next_pos, out);
      in_word = false;
    } else if (st == kStateS) {
      if (in_word) {
        EmitHanWord(input, dict, spans, run_start + word_begin, run_start + t,
                    mode, next_pos, out);
        in_word = false;
      }
      EmitHanWord(input, dict, spans, run_start + t, run_start + t + 1u, mode,
                  next_pos, out);
    } else {
      // `kStateM`: continue current word (defensively start one if needed).
      if (!in_word) {
        word_begin = t;
        in_word = true;
      }
    }
  }
  if (in_word) {
    EmitHanWord(input, dict, spans, run_start + word_begin, run_end, mode,
                next_pos, out);
  }
}

// Segments a contiguous Han codepoint run via DAG maximum-probability DP +
// HMM Viterbi OOV recognition.
void EmitHanRun(std::string_view input, const JiebaDictionary& dict,
                std::span<const CharSpan> spans, TokenizeMode mode,
                JiebaScratch* scratch, uint32_t* next_pos,
                std::vector<TextToken>* out) {
  const size_t n = spans.size();
  if (n == 0u) {
    return;
  }

  // Fallback gracefully if embedded dictionary ever failed to load.
  if (!dict.loaded()) {
    for (size_t i = 0; i < n; ++i) {
      EmitHanWord(input, dict, spans, i, i + 1u, mode, next_pos, out);
    }
    return;
  }

  // Step 1: Backward DAG dynamic programming using stack/reused scratch
  // buffers (`dp_prob[i]` = max log-prob of `spans[i..n)`, `dp_end[i]` =
  // exclusive end index `j + 1` of the optimal first word starting at `i`).
  double* const dp_prob = scratch->DpProbBuf(n + 1u);
  size_t* const dp_end = scratch->DpEndBuf(n);
  dp_prob[n] = 0.0;
  const double fallback_lp = static_cast<double>(dict.min_log_prob());

  for (size_t i = n; i-- > 0u;) {
    double best_prob = -std::numeric_limits<double>::infinity();
    size_t best_next = i + 1u;
    bool matched_single = false;

    const uint32_t start_b = spans[i].start_byte;
    for (size_t j = i; j < n; ++j) {
      const uint32_t end_b = spans[j].end_byte;
      const std::string_view sub = input.substr(start_b, end_b - start_b);
      const float* entry = dict.FindPrefixOrWord(sub);
      if (entry == nullptr) {
        break;
      }
      if (*entry < 0.0f) {
        if (j == i) {
          matched_single = true;
        }
        const double cand = static_cast<double>(*entry) + dp_prob[j + 1u];
        if (cand > best_prob) {
          best_prob = cand;
          best_next = j + 1u;
        }
      }
    }

    // Ensure every position has at least a 1-character fallback edge.
    if (!matched_single) {
      const double cand = fallback_lp + dp_prob[i + 1u];
      if (cand > best_prob) {
        best_prob = cand;
        best_next = i + 1u;
      }
    }

    dp_prob[i] = best_prob;
    dp_end[i] = best_next;
  }

  // Step 2: Walk the optimal DAG path, coalescing consecutive 1-char segments
  // into OOV runs for HMM Viterbi disambiguation (identical to upstream Jieba).
  size_t oov_start = 0;
  size_t oov_end = 0;

  auto flush_oov = [&]() {
    if (oov_start >= oov_end) {
      return;
    }
    const size_t oov_len = oov_end - oov_start;
    if (oov_len == 1u) {
      EmitHanWord(input, dict, spans, oov_start, oov_end, mode, next_pos, out);
    } else {
      const uint32_t sb = spans[oov_start].start_byte;
      const uint32_t eb = spans[oov_end - 1u].end_byte;
      if (dict.IsWord(input.substr(sb, eb - sb))) {
        // The DAG already evaluated this dictionary word and rejected it
        // because individual single-character probabilities scored higher
        // (e.g. "不在", "没了", "对了"): preserve the DAG's single-character
        // split instead of merging or invoking HMM (matches upstream Jieba).
        for (size_t k = oov_start; k < oov_end; ++k) {
          EmitHanWord(input, dict, spans, k, k + 1u, mode, next_pos, out);
        }
      } else {
        SegmentOovWithHmm(input, dict, spans, oov_start, oov_end, mode, scratch,
                          next_pos, out);
      }
    }
    oov_start = oov_end;
  };

  size_t i = 0;
  while (i < n) {
    const size_t next = dp_end[i];
    if (next == i + 1u) {
      if (oov_start == oov_end) {
        oov_start = i;
      }
      oov_end = next;
    } else {
      flush_oov();
      EmitHanWord(input, dict, spans, i, next, mode, next_pos, out);
    }
    i = next;
  }
  flush_oov();
}

// Non-Han CJK fallback (Hiragana, Katakana, Hangul) matching `STANDARD`'s
// unigram+bigram indexing and bigram querying so mixed East-Asian text inside
// a `jieba` index continues to recall cleanly.
void EmitNonHanCjkRun(std::string_view input,
                      const std::vector<CharSpan>& spans, TokenizeMode mode,
                      uint32_t* next_pos, std::vector<TextToken>* out) {
  const size_t len = spans.size();
  if (len == 0u) {
    return;
  }

  const uint32_t base = *next_pos;
  if (mode == TokenizeMode::INDEX) {
    for (size_t i = 0; i < len; ++i) {
      out->push_back(TextToken{
          .term = std::string(input.substr(
              spans[i].start_byte, spans[i].end_byte - spans[i].start_byte)),
          .position = base + static_cast<uint32_t>(i),
          .start_byte = spans[i].start_byte,
          .end_byte = spans[i].end_byte,
      });
      if (i + 1u < len) {
        out->push_back(TextToken{
            .term = std::string(
                input.substr(spans[i].start_byte,
                             spans[i + 1u].end_byte - spans[i].start_byte)),
            .position = base + static_cast<uint32_t>(i),
            .start_byte = spans[i].start_byte,
            .end_byte = spans[i + 1u].end_byte,
        });
      }
    }
    *next_pos = base + static_cast<uint32_t>(len);
    return;
  }

  if (len == 1u) {
    out->push_back(TextToken{
        .term = std::string(input.substr(
            spans[0].start_byte, spans[0].end_byte - spans[0].start_byte)),
        .position = base,
        .start_byte = spans[0].start_byte,
        .end_byte = spans[0].end_byte,
    });
    *next_pos = base + 1u;
    return;
  }

  for (size_t i = 0; i + 1u < len; ++i) {
    out->push_back(TextToken{
        .term = std::string(input.substr(
            spans[i].start_byte, spans[i + 1u].end_byte - spans[i].start_byte)),
        .position = base + static_cast<uint32_t>(i),
        .start_byte = spans[i].start_byte,
        .end_byte = spans[i + 1u].end_byte,
    });
  }
  *next_pos = base + static_cast<uint32_t>(len);
}

}  // namespace

size_t JiebaDictionaryWordCount() {
  return GetJiebaDictionary().word_count();
}

uint32_t TokenizeJieba(std::string_view input, TokenizeMode mode,
                       std::vector<TextToken>* out, uint32_t base_position) {
  if (out == nullptr || input.empty()) {
    return base_position;
  }

  const JiebaDictionary& dict = GetJiebaDictionary();
  uint32_t next_pos = base_position;

  std::string word_buf;
  uint32_t word_start = 0;
  uint32_t word_end = 0;
  JiebaScratch scratch;

  auto flush_word = [&]() {
    if (!word_buf.empty()) {
      out->push_back(TextToken{
          .term = std::move(word_buf),
          .position = next_pos++,
          .start_byte = word_start,
          .end_byte = word_end,
      });
      word_buf.clear();
    }
  };
  auto flush_han = [&]() {
    if (!scratch.HanEmpty()) {
      EmitHanRun(input, dict, scratch.HanSpan(), mode, &scratch, &next_pos,
                 out);
      scratch.ClearHan();
    }
  };
  auto flush_non_han_cjk = [&]() {
    if (!scratch.non_han_cjk.empty()) {
      EmitNonHanCjkRun(input, scratch.non_han_cjk, mode, &next_pos, out);
      scratch.non_han_cjk.clear();
    }
  };

  size_t pos = 0;
  while (pos < input.size()) {
    const size_t cp_start = pos;
    const uint32_t cp = DecodeUtf8Codepoint(input, &pos);
    const size_t cp_end = pos;

    if (IsHanCodepoint(cp)) {
      flush_word();
      flush_non_han_cjk();
      scratch.PushHan(CharSpan{
          .cp = cp,
          .start_byte = static_cast<uint32_t>(cp_start),
          .end_byte = static_cast<uint32_t>(cp_end),
      });
      continue;
    }

    if (IsCjkCodepoint(cp)) {
      flush_word();
      flush_han();
      scratch.non_han_cjk.push_back(CharSpan{
          .cp = cp,
          .start_byte = static_cast<uint32_t>(cp_start),
          .end_byte = static_cast<uint32_t>(cp_end),
      });
      continue;
    }

    if (IsAsciiAlnum(cp)) {
      flush_han();
      flush_non_han_cjk();
      if (word_buf.empty()) {
        word_start = static_cast<uint32_t>(cp_start);
      }
      word_end = static_cast<uint32_t>(cp_end);
      if (word_buf.size() < kMaxTokenBytes) {
        word_buf.push_back(
            static_cast<char>(std::tolower(static_cast<unsigned char>(cp))));
      }
      continue;
    }

    if (IsNonAsciiWordCodepoint(cp)) {
      flush_han();
      flush_non_han_cjk();
      if (word_buf.empty()) {
        word_start = static_cast<uint32_t>(cp_start);
      }
      word_end = static_cast<uint32_t>(cp_end);
      AppendTruncatedUtf8(&word_buf, input.substr(cp_start, cp_end - cp_start));
      continue;
    }

    // Delimiter, whitespace, punctuation, or invalid UTF-8 byte.
    flush_word();
    flush_han();
    flush_non_han_cjk();
  }

  flush_word();
  flush_han();
  flush_non_han_cjk();
  return next_pos;
}

}  // namespace rocksql::text_tokenizer
