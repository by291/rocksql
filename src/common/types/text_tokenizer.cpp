// =============================================================================
// common/types/text_tokenizer.cpp — Zero-Dependency Multilingual Tokenizer
// =============================================================================

#include "common/types/text_tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cctype>

#include "common/types/jieba_tokenizer.hpp"

namespace rocksql {

bool ParseTextTokenizerKind(std::string_view raw,
                            TextTokenizerKind* out) noexcept {
  if (out == nullptr) {
    return false;
  }

  std::string lower;
  lower.reserve(raw.size());
  for (unsigned char c : raw) {
    lower.push_back(static_cast<char>(std::tolower(c)));
  }

  if (lower == "standard" || lower == "unicode") {
    *out = TextTokenizerKind::STANDARD;
    return true;
  }
  if (lower == "english" || lower == "en") {
    *out = TextTokenizerKind::ENGLISH;
    return true;
  }
  if (lower == "simple") {
    *out = TextTokenizerKind::SIMPLE;
    return true;
  }
  if (lower == "jieba" || lower == "zh" || lower == "chinese") {
    *out = TextTokenizerKind::JIEBA;
    return true;
  }
  return false;
}

namespace text_tokenizer {
namespace {

// Sorted table of common English stopwords (checked via binary search in O(1)
// with zero heap allocations).
constexpr std::array<std::string_view, 40> kEnglishStopwords = {
    "a",    "an",   "and",  "are",   "as",   "at",    "be",    "but",
    "by",   "for",  "from", "has",   "have", "if",    "in",    "into",
    "is",   "it",   "its",  "no",    "not",  "of",    "on",    "or",
    "such", "that", "the",  "their", "then", "there", "these", "they",
    "this", "to",   "was",  "were",  "will", "with",  "would", "you",
};

[[nodiscard]] bool IsAsciiAlnum(uint32_t cp) noexcept {
  return (cp >= '0' && cp <= '9') || (cp >= 'A' && cp <= 'Z') ||
         (cp >= 'a' && cp <= 'z');
}

[[nodiscard]] bool IsAsciiLetter(char c) noexcept {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

[[nodiscard]] bool IsVowel(std::string_view w, size_t idx) noexcept {
  const char c = w[idx];
  if (c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u') {
    return true;
  }
  if (c == 'y' && idx > 0) {
    return !IsVowel(w, idx - 1u);
  }
  return false;
}

// Counts VC (vowel-consonant) sequences in `w[0..len)` (Porter measure `m`).
[[nodiscard]] size_t PorterMeasure(std::string_view w, size_t len) noexcept {
  size_t m = 0;
  bool in_vowel = false;
  for (size_t i = 0; i < len; ++i) {
    if (IsVowel(w, i)) {
      in_vowel = true;
    } else if (in_vowel) {
      ++m;
      in_vowel = false;
    }
  }
  return m;
}

[[nodiscard]] bool ContainsVowel(std::string_view w, size_t len) noexcept {
  for (size_t i = 0; i < len; ++i) {
    if (IsVowel(w, i)) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] bool EndsWithDoubleConsonant(std::string_view w) noexcept {
  const size_t n = w.size();
  return n >= 2u && w[n - 1u] == w[n - 2u] && !IsVowel(w, n - 1u);
}

[[nodiscard]] bool EndsWithCvc(std::string_view w) noexcept {
  const size_t n = w.size();
  if (n < 3u) {
    return false;
  }
  const char last = w[n - 1u];
  if (last == 'w' || last == 'x' || last == 'y') {
    return false;
  }
  return !IsVowel(w, n - 1u) && IsVowel(w, n - 2u) && !IsVowel(w, n - 3u);
}

// Returns `true` iff `cp` is a non-ASCII Unicode word character (excluding
// whitespace, control characters, and common Unicode punctuation/symbols).
[[nodiscard]] bool IsNonAsciiWordCodepoint(uint32_t cp) noexcept {
  if (cp < 0x80u || cp == 0xFFFDu) {
    return false;
  }
  if (IsCjkCodepoint(cp)) {
    return false;  // Handled separately by the CJK bigram/unigram pipeline.
  }
  // Common Unicode whitespace & general/CJK punctuation blocks.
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

void EmitWordToken(std::string term, uint32_t start_byte, uint32_t end_byte,
                   TextTokenizerKind kind, uint32_t* next_pos,
                   std::vector<TextToken>* out) {
  if (term.empty()) {
    return;
  }

  if (kind == TextTokenizerKind::ENGLISH) {
    if (IsEnglishStopword(term)) {
      // Advance position even for stopwords so phrase distances remain
      // faithful to the original text (e.g. `"state of art"` vs `"state art"`).
      ++(*next_pos);
      return;
    }
    term = StemEnglishWord(term);
    if (term.empty()) {
      ++(*next_pos);
      return;
    }
  }

  out->push_back(TextToken{
      .term = std::move(term),
      .position = (*next_pos)++,
      .start_byte = start_byte,
      .end_byte = end_byte,
  });
}

struct CjkCharSpan {
  uint32_t start_byte = 0;
  uint32_t end_byte = 0;
};

void EmitCjkRun(std::string_view input, const std::vector<CjkCharSpan>& run,
                TokenizeMode mode, uint32_t* next_pos,
                std::vector<TextToken>* out) {
  const size_t len = run.size();
  if (len == 0) {
    return;
  }

  const uint32_t base = *next_pos;
  if (mode == TokenizeMode::INDEX) {
    // Emit every unigram AND every overlapping adjacent bigram at the same
    // base position offset `base + i` so 1-char queries, 2+ char queries, and
    // multi-character CJK phrase queries all match accurately.
    for (size_t i = 0; i < len; ++i) {
      out->push_back(TextToken{
          .term = std::string(input.substr(
              run[i].start_byte, run[i].end_byte - run[i].start_byte)),
          .position = base + static_cast<uint32_t>(i),
          .start_byte = run[i].start_byte,
          .end_byte = run[i].end_byte,
      });
      if (i + 1u < len) {
        out->push_back(TextToken{
            .term = std::string(input.substr(
                run[i].start_byte, run[i + 1u].end_byte - run[i].start_byte)),
            .position = base + static_cast<uint32_t>(i),
            .start_byte = run[i].start_byte,
            .end_byte = run[i + 1u].end_byte,
        });
      }
    }
    *next_pos = base + static_cast<uint32_t>(len);
    return;
  }

  // `QUERY` mode: 1-character CJK runs emit a unigram; 2+ character runs emit
  // overlapping bigrams at consecutive positions `base + i`.
  if (len == 1u) {
    out->push_back(TextToken{
        .term = std::string(input.substr(run[0].start_byte,
                                         run[0].end_byte - run[0].start_byte)),
        .position = base,
        .start_byte = run[0].start_byte,
        .end_byte = run[0].end_byte,
    });
    *next_pos = base + 1u;
    return;
  }

  for (size_t i = 0; i + 1u < len; ++i) {
    out->push_back(TextToken{
        .term = std::string(input.substr(
            run[i].start_byte, run[i + 1u].end_byte - run[i].start_byte)),
        .position = base + static_cast<uint32_t>(i),
        .start_byte = run[i].start_byte,
        .end_byte = run[i + 1u].end_byte,
    });
  }
  // Advance by `len` (matching `INDEX` mode) so tokens following a CJK bigram
  // run carry the exact same relative position offset during phrase matching.
  *next_pos = base + static_cast<uint32_t>(len);
}

}  // namespace

uint32_t DecodeUtf8Codepoint(std::string_view s, size_t* pos) noexcept {
  const size_t i = *pos;
  if (i >= s.size()) {
    return 0;
  }

  const auto b0 = static_cast<uint8_t>(s[i]);
  if (b0 < 0x80u) {
    *pos = i + 1u;
    return b0;
  }

  if ((b0 & 0xE0u) == 0xC0u && i + 1u < s.size()) {
    const auto b1 = static_cast<uint8_t>(s[i + 1u]);
    if ((b1 & 0xC0u) == 0x80u) {
      const uint32_t cp =
          (static_cast<uint32_t>(b0 & 0x1Fu) << 6u) | (b1 & 0x3Fu);
      if (cp >= 0x80u) {
        *pos = i + 2u;
        return cp;
      }
    }
  } else if ((b0 & 0xF0u) == 0xE0u && i + 2u < s.size()) {
    const auto b1 = static_cast<uint8_t>(s[i + 1u]);
    const auto b2 = static_cast<uint8_t>(s[i + 2u]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
      const uint32_t cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12u) |
                          (static_cast<uint32_t>(b1 & 0x3Fu) << 6u) |
                          (b2 & 0x3Fu);
      if (cp >= 0x800u && (cp < 0xD800u || cp > 0xDFFFu)) {
        *pos = i + 3u;
        return cp;
      }
    }
  } else if ((b0 & 0xF8u) == 0xF0u && i + 3u < s.size()) {
    const auto b1 = static_cast<uint8_t>(s[i + 1u]);
    const auto b2 = static_cast<uint8_t>(s[i + 2u]);
    const auto b3 = static_cast<uint8_t>(s[i + 3u]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u &&
        (b3 & 0xC0u) == 0x80u) {
      const uint32_t cp = (static_cast<uint32_t>(b0 & 0x07u) << 18u) |
                          (static_cast<uint32_t>(b1 & 0x3Fu) << 12u) |
                          (static_cast<uint32_t>(b2 & 0x3Fu) << 6u) |
                          (b3 & 0x3Fu);
      if (cp >= 0x10000u && cp <= 0x10FFFFu) {
        *pos = i + 4u;
        return cp;
      }
    }
  }

  *pos = i + 1u;
  return 0xFFFDu;
}

bool IsCjkCodepoint(uint32_t cp) noexcept {
  return (cp >= 0x4E00u && cp <= 0x9FFFu) ||  // CJK Unified Ideographs
         (cp >= 0x3400u && cp <= 0x4DBFu) ||  // CJK Extension A
         (cp >= 0x3040u && cp <= 0x309Fu) ||  // Hiragana
         (cp >= 0x30A0u && cp <= 0x30FFu) ||  // Katakana
         (cp >= 0xAC00u && cp <= 0xD7AFu);    // Hangul Syllables
}

bool IsEnglishStopword(std::string_view term) noexcept {
  return std::binary_search(kEnglishStopwords.begin(), kEnglishStopwords.end(),
                            term);
}

std::string StemEnglishWord(std::string_view word) {
  if (word.size() < 3u) {
    return std::string(word);
  }
  // Only stem pure lowercase ASCII alphabetic words (leave numbers/IDs/CJK
  // untouched).
  for (char c : word) {
    if (!IsAsciiLetter(c)) {
      return std::string(word);
    }
  }

  std::string s(word);

  // Step 1a: Plurals (`sses -> ss`, `ies -> i`, trailing `s` except `ss`/`us`).
  if (s.ends_with("sses")) {
    s.resize(s.size() - 2u);
  } else if (s.ends_with("ies") && s.size() > 3u) {
    s.resize(s.size() - 2u);
  } else if (s.ends_with('s') && !s.ends_with("ss") && !s.ends_with("us") &&
             !s.ends_with("is") && s.size() > 3u) {
    s.pop_back();
  }

  // Step 1b: Past/progressive suffixes (`eed`, `ed`, `ing`).
  bool trimmed_ed_ing = false;
  if (s.ends_with("eed")) {
    if (PorterMeasure(s, s.size() - 3u) > 0) {
      s.pop_back();
    }
  } else if (s.ends_with("ed") && s.size() > 3u &&
             ContainsVowel(s, s.size() - 2u)) {
    s.resize(s.size() - 2u);
    trimmed_ed_ing = true;
  } else if (s.ends_with("ing") && s.size() > 4u &&
             ContainsVowel(s, s.size() - 3u)) {
    s.resize(s.size() - 3u);
    trimmed_ed_ing = true;
  }

  if (trimmed_ed_ing) {
    if (s.ends_with("at") || s.ends_with("bl") || s.ends_with("iz")) {
      s.push_back('e');
    } else if (EndsWithDoubleConsonant(s)) {
      const char last = s.back();
      if (last != 'l' && last != 's' && last != 'z') {
        s.pop_back();
      }
    } else if (PorterMeasure(s, s.size()) == 1u && EndsWithCvc(s)) {
      s.push_back('e');
    }
  }

  // Step 1c: Terminal `y -> i` when stem contains a vowel.
  if (s.ends_with('y') && s.size() > 2u && ContainsVowel(s, s.size() - 1u)) {
    s.back() = 'i';
  }

  // Step 2: Common derivational suffixes (requires measure `m > 0`).
  struct SuffixRule {
    std::string_view suffix;
    std::string_view repl;
  };
  constexpr std::array<SuffixRule, 12> kStep2Rules = {{
      {"ational", "ate"},
      {"ization", "ize"},
      {"iveness", "ive"},
      {"fulness", "ful"},
      {"ousness", "ous"},
      {"tional", "tion"},
      {"biliti", "ble"},
      {"ation", "ate"},
      {"alism", "al"},
      {"aliti", "al"},
      {"iviti", "ive"},
      {"enci", "ence"},
  }};
  for (const auto& rule : kStep2Rules) {
    if (s.ends_with(rule.suffix) && s.size() > rule.suffix.size() + 1u) {
      const size_t stem_len = s.size() - rule.suffix.size();
      if (PorterMeasure(s, stem_len) > 0) {
        s.resize(stem_len);
        s.append(rule.repl.data(), rule.repl.size());
      }
      break;
    }
  }

  // Step 5a: Strip silent trailing `e` when `m > 1`.
  if (s.ends_with('e') && s.size() > 3u) {
    const size_t stem_len = s.size() - 1u;
    const size_t m = PorterMeasure(s, stem_len);
    if (m > 1u ||
        (m == 1u && !EndsWithCvc(std::string_view(s).substr(0, stem_len)))) {
      s.pop_back();
    }
  }

  return s;
}

uint32_t TokenizeText(std::string_view input, TextTokenizerKind kind,
                      TokenizeMode mode, std::vector<TextToken>* out,
                      uint32_t base_position) {
  if (out == nullptr || input.empty()) {
    return base_position;
  }

  if (kind == TextTokenizerKind::JIEBA) {
    return TokenizeJieba(input, mode, out, base_position);
  }

  uint32_t next_pos = base_position;

  if (kind == TextTokenizerKind::SIMPLE) {
    size_t i = 0;
    while (i < input.size()) {
      // Skip ASCII whitespace and ASCII punctuation.
      while (i < input.size()) {
        const auto c = static_cast<unsigned char>(input[i]);
        if (c < 0x80u && !std::isalnum(c)) {
          ++i;
        } else {
          break;
        }
      }
      if (i >= input.size()) {
        break;
      }

      const uint32_t start = static_cast<uint32_t>(i);
      std::string term;
      while (i < input.size()) {
        const auto c = static_cast<unsigned char>(input[i]);
        if (c < 0x80u) {
          if (!std::isalnum(c)) {
            break;
          }
          const char lc = static_cast<char>(std::tolower(c));
          if (term.size() < kMaxTokenBytes) {
            term.push_back(lc);
          }
          ++i;
        } else {
          const size_t cp_start = i;
          (void)DecodeUtf8Codepoint(input, &i);
          AppendTruncatedUtf8(&term, input.substr(cp_start, i - cp_start));
        }
      }
      EmitWordToken(std::move(term), start, static_cast<uint32_t>(i), kind,
                    &next_pos, out);
    }
    return next_pos;
  }

  // `STANDARD` / `ENGLISH`: UTF-8 codepoint scan separating alphanumeric word
  // runs from contiguous CJK runs (automatically bigram/unigram segmented).
  std::string word_buf;
  uint32_t word_start = 0;
  uint32_t word_end = 0;
  std::vector<CjkCharSpan> cjk_run;

  auto flush_word = [&]() {
    if (!word_buf.empty()) {
      EmitWordToken(std::move(word_buf), word_start, word_end, kind, &next_pos,
                    out);
      word_buf.clear();
    }
  };
  auto flush_cjk = [&]() {
    if (!cjk_run.empty()) {
      EmitCjkRun(input, cjk_run, mode, &next_pos, out);
      cjk_run.clear();
    }
  };

  size_t pos = 0;
  while (pos < input.size()) {
    const size_t cp_start = pos;
    const uint32_t cp = DecodeUtf8Codepoint(input, &pos);
    const size_t cp_end = pos;

    if (IsCjkCodepoint(cp)) {
      flush_word();
      cjk_run.push_back(CjkCharSpan{
          .start_byte = static_cast<uint32_t>(cp_start),
          .end_byte = static_cast<uint32_t>(cp_end),
      });
      continue;
    }

    if (IsAsciiAlnum(cp)) {
      flush_cjk();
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
      flush_cjk();
      if (word_buf.empty()) {
        word_start = static_cast<uint32_t>(cp_start);
      }
      word_end = static_cast<uint32_t>(cp_end);
      AppendTruncatedUtf8(&word_buf, input.substr(cp_start, cp_end - cp_start));
      continue;
    }

    // Delimiter / whitespace / punctuation / invalid byte.
    flush_word();
    flush_cjk();
  }

  flush_word();
  flush_cjk();
  return next_pos;
}

}  // namespace text_tokenizer
}  // namespace rocksql
