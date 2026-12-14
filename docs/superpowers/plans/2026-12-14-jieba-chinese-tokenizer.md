# Native Jieba Chinese Tokenizer (`tokenizer = 'jieba'`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a native C++20 Jieba Chinese word-segmentation tokenizer (`tokenizer = 'jieba'`, aliases `'zh'`, `'chinese'`) backed by the complete zstd-compressed MIT Jieba dictionary and 4-state HMM model to RockSQL's `USING bm25` full-text index engine.

**Architecture:** Pre-compile upstream MIT-licensed `jieba.dict.utf8` and `hmm_model.utf8` into a compact binary `RJBD` v1 blob compressed with `zstd -19` and embedded in `src/common/types/jieba_dict_data.cpp`. Implement a lazy-loaded, lock-free DAG + HMM Viterbi + Search/Exact dual-mode segmenter in `src/common/types/jieba_tokenizer.{hpp,cpp}` (Tier 2 `rocksql_common`), wire `TextTokenizerKind::JIEBA = 3` across catalog/format/builtins, and keep `standard` as default.

**Tech Stack:** C++20, `ankerl::unordered_dense`, `zstd`, Protobuf, GoogleTest, Python 3.

**Spec:** `docs/superpowers/specs/2026-12-14-jieba-chinese-tokenizer-design.md`

## Global Constraints

- Default BM25 tokenizer remains `TextTokenizerKind::STANDARD` (`'standard'`); `JIEBA` is opt-in via `WITH (tokenizer = 'jieba')` (aliases `'zh'`, `'chinese'`).
- Zero new third-party C++ dependencies (`vcpkg.json` unchanged); zero `FetchContent`; zero `dynamic_cast<...>`; canonical `src/`-relative `#include "..."`.
- `<zstd.h>` strictly confined via `scripts/check_layer_deps.py` (`lz4_zstd_allowlist` updated to include `common/types/jieba_tokenizer.cpp`).
- Lazy thread-safe dictionary decompression: 0 RAM and 0 CPU when `JIEBA` is unused; lock-free read-only concurrent tokenization after first init.
- Code style: logical blank lines, detailed English comments, `.clang-format` clean, 0 `clang-tidy --warnings-as-errors='*'` warnings, grouped meaningful commits (no `phase*` messages).

## Review Focus

- **Phrase position alignment**: `"南京市 长江大桥"` and `"中华人民共和国 成立"` must match identically between `INDEX` (search mode with sub-words at `positionIncrement = 0`) and `QUERY` (exact mode), and never let sub-words shift subsequent primary word positions.
- **Exact UTF-8 byte spans**: Every emitted `TextToken` (primary word, HMM OOV word, search-mode sub-word, ASCII/non-Han word) must satisfy `start_byte < end_byte <= input.size()` and point to exact valid UTF-8 boundaries so `bm25_snippet` never slices mid-codepoint.
- **Mixed scripts & malformed UTF-8**: Chinese + English + numbers + punctuation + Japanese/Korean (Hiragana/Katakana/Hangul) + truncated/invalid UTF-8 bytes must never crash, hang, or read out of bounds.
- **Very long Han runs & empty/1-char inputs**: Huge contiguous Han strings (e.g., 10K+ chars) must run cleanly in $O(N \cdot L_{\max})$ without stack overflow or quadratic blowup.
- **Persistence & `SeqScan` parity**: `bm25_match` / `bm25_score` / `bm25_snippet` with `tokenizer = 'jieba'` must produce identical matches across `Bm25IndexScan`, `SeqScan` (`__bm25_match_tok`), RYOW uncommitted writes, and reopen recovery from `.bm25` + `manifest.bin`.

---

### Task 1: Reproducible MIT Jieba Binary Dictionary & Embedded Asset

**Files:**
- Create: `third_party/jieba/LICENSE`
- Create: `scripts/build_jieba_dict.py`
- Create: `src/common/types/jieba_dict_data.hpp`
- Create: `src/common/types/jieba_dict_data.cpp`

**Interfaces:**
- Produces:
  - `namespace rocksql::text_tokenizer::jieba_detail`:
    - `extern const uint8_t kJiebaDictZstd[];`
    - `extern const size_t kJiebaDictZstdSize;`
    - `inline constexpr uint32_t kJiebaDictMagic = 0x44424A52u; // "RJBD" LE`
    - `inline constexpr uint32_t kJiebaDictVersion = 1u;`
- Binary `RJBD` v1 layout (little-endian):
  - Header (36 bytes): `magic(u32)`, `version(u32)`, `word_count(u32)`, `string_arena_bytes(u32)`, `min_log_prob(f32)`, `hmm_emit_counts[4](4*u32)`.
  - `string_arena[string_arena_bytes]` (concatenated UTF-8 word bytes).
  - `word_records[word_count]` (`uint32_t offset`, `uint16_t byte_len`, `uint16_t reserved=0`, `float log_prob`).
  - `hmm_start[4]` (`float[4]`), `hmm_trans[4][4]` (`float[16]`).
  - For `s in 0..3`: `hmm_emit[s]` sorted ascending by `codepoint`: `hmm_emit_counts[s]` records of `(uint32_t codepoint, float log_prob)`.

- [ ] **Step 1**: Write `third_party/jieba/LICENSE` (MIT license attributing `fxsjy/jieba` & `yanyiwu/cppjieba`) and `scripts/build_jieba_dict.py` supporting `--dict`, `--hmm`, `--out-cpp` (and `--fetch` to download official MIT `jieba.dict.utf8` and `hmm_model.utf8` from GitHub when building/refreshing).
- [ ] **Step 2**: Run `scripts/build_jieba_dict.py` to generate `src/common/types/jieba_dict_data.cpp` compressed with `zstd -19`, verify compressed size (~1.0–1.5 MB) and round-trip decode sanity check inside the script.
- [ ] **Step 3**: Create `src/common/types/jieba_dict_data.hpp` declaring the embedded symbol and `RJBD` format constants.
- [ ] **Step 4**: Commit `feat(text_index): add precompiled zstd-compressed MIT Jieba dictionary asset`.

---

### Task 2: Native C++20 Jieba Tokenizer Engine & Unit Tests

**Files:**
- Create: `src/common/types/jieba_tokenizer.hpp`
- Create: `src/common/types/jieba_tokenizer.cpp`
- Modify: `src/common/types/text_tokenizer.hpp`
- Modify: `src/common/types/text_tokenizer.cpp`
- Modify: `CMakeLists.txt` (`rocksql_common` sources + `rocksql_engine_unit_tests`)
- Modify: `scripts/check_layer_deps.py` (`lz4_zstd_allowlist`)
- Create: `tests/unit/jieba_tokenizer_test.cpp`

**Interfaces:**
- Produces:
  - `TextTokenizerKind::JIEBA = 3` in `src/common/types/text_tokenizer.hpp` (`TextTokenizerName` -> `"jieba"`, `ParseTextTokenizerKind` accepts `"jieba"`, `"zh"`, `"chinese"`).
  - `uint32_t rocksql::text_tokenizer::TokenizeJieba(std::string_view input, TokenizeMode mode, std::vector<TextToken>* out, uint32_t base_position)` in `src/common/types/jieba_tokenizer.hpp`, dispatched from `TokenizeText(..., TextTokenizerKind::JIEBA, ...)`.

- [ ] **Step 1**: Add `TextTokenizerKind::JIEBA = 3`, wire `ParseTextTokenizerKind` & `TokenizeText` dispatch, register new `.cpp` files in `CMakeLists.txt`, and update `lz4_zstd_allowlist` in `scripts/check_layer_deps.py`.
- [ ] **Step 2**: Implement `src/common/types/jieba_tokenizer.{hpp,cpp}`:
  - Thread-safe lazy singleton `GetJiebaDictionary()` decompressing `kJiebaDictZstd` via `ZSTD_decompress`, populating `string_arena_` + `ankerl::unordered_dense::map<std::string_view, float>` (words `< 0.0f`, strict UTF-8 prefixes `0.0f`) + sorted HMM emit tables.
  - `TokenizeJieba`: mixed-script loop routing Han runs to DAG DP + 4-state HMM Viterbi + Search/Exact mode (sub-words of len 2 and 3 at `position = word_pos`, `positionIncrement = 0`), ASCII/non-CJK words to lowercase emitter, and Hiragana/Katakana/Hangul to bigram/unigram helper.
- [ ] **Step 3**: Write `tests/unit/jieba_tokenizer_test.cpp` covering:
  - `DisambiguationAndNoFalsePositive`: `"南京市长江大桥"` -> `["南京市", "长江大桥"]` (absent `"市长"`).
  - `SearchModeSubwordsAndExactPhraseAlignment`: `"中华人民共和国成立"` `INDEX` vs `QUERY` modes, sub-words (`"中华"`, `"人民"`, `"共和国"`) at same position as parent word, exact `"中华人民共和国 成立"` and `"南京市 长江大桥"` phrase offset alignment.
  - `HmmOovRecognition`: `"小明硕士毕业于中国科学院计算所"`, `"李小福是创新办主任"`.
  - `MixedScriptsByteSpansLongRunAndMalformedUtf8`: English+numbers+punctuation+Japanese/Korean+10,000-char Han run+malformed UTF-8, asserting exact UTF-8 byte spans on every token.
  - `ConcurrentLazyInitAndTokenization`: 8 threads tokenizing concurrently from cold start with identical outputs.
- [ ] **Step 4**: Build `rocksql_engine_unit_tests`, run `JiebaTokenizerTest.*`, `clang-format`, `clang-tidy --warnings-as-errors='*'`, and `python3 scripts/check_layer_deps.py`.
- [ ] **Step 5**: Commit `feat(text_index): implement native C++20 Jieba DAG+HMM tokenizer`.

---

### Task 3: Catalog, Protobuf, Segment Format & `bm25_*` Builtins Wiring

**Files:**
- Modify: `src/catalog/proto/catalog.proto`
- Modify: `src/catalog/catalog_codec.cpp`
- Modify: `src/text_index/bm25_format.cpp`
- Modify: `src/function/builtins/fulltext.cpp`
- Modify: `tests/unit/bm25_segment_test.cpp`

**Interfaces:**
- Produces:
  - `TEXT_TOKENIZER_JIEBA = 3` in `TextTokenizerKindPb`.
  - `DecodeTokenizerKind` in `bm25_format.cpp` maps `3 -> TextTokenizerKind::JIEBA`.
  - `DecodeTokenizerId` in `fulltext.cpp` maps `3 -> TextTokenizerKind::JIEBA`.
  - `bm25_snippet(text, query [, max_chars [, pre_tag [, post_tag [, tokenizer]]]])` supports optional 6th `TEXT` argument parsed via `ParseTextTokenizerKind` (default `'standard'`, rejects unknown tokenizer name with `INVALID_PARAMETER_VALUE`).

- [ ] **Step 1**: Update `catalog.proto`, `catalog_codec.cpp`, `bm25_format.cpp`, and `fulltext.cpp` (both `DecodeTokenizerId` and optional 6th `tokenizer` arg on `bm25_snippet`, updating `max_args = 6`).
- [ ] **Step 2**: Add segment persistence round-trip test for `TextTokenizerKind::JIEBA` in `tests/unit/bm25_segment_test.cpp`.
- [ ] **Step 3**: Build, run `Bm25SegmentTest.*` & `FunctionRegistryTest.*`, format, `clang-tidy --warnings-as-errors='*'`, and `check_layer_deps.py`.
- [ ] **Step 4**: Commit `feat(text_index): wire jieba tokenizer across catalog, segment format, and bm25 builtins`.

---

### Task 4: End-to-End Integration Tests, Interactive Demo & Whole-Branch Review

**Files:**
- Modify: `tests/integration/bm25_hybrid_search_integration_test.cpp`
- Modify: `examples/10_hybrid_search_rag.sql` (or add a clean Jieba Chinese section in `examples/10_hybrid_search_rag.sql`)

- [ ] **Step 1**: Add comprehensive integration test `JiebaChineseTokenizerPrecisionRecallPhraseParityAndRecovery` in `tests/integration/bm25_hybrid_search_integration_test.cpp`:
  - `CREATE INDEX ... USING bm25 (title, body) WITH (tokenizer = 'jieba')` (plus `'zh'` alias validation).
  - Verify precision (`bm25_match(title, body, '市长')` returns **0 rows** on `"南京市长江大桥"`!), sub-word recall (`"长江"`, `"大桥"`, `"中华"`, `"共和国"`), exact phrase query (`'"南京市 长江大桥"'`), HMM OOV matching (`"李小福"`, `"计算所"`), and `bm25_score` Top-K ordering.
  - Verify `SeqScan` (`__bm25_match_tok`) vs `Bm25IndexScan` exact parity, RYOW uncommitted `INSERT`/`UPDATE`/`DELETE`, `bm25_snippet(..., 'jieba')` highlighting, `pg_catalog.rocksql_text_indexes` & `pg_get_indexdef` reporting `tokenizer=jieba`, and DB reopen persistence recovery.
- [ ] **Step 2**: Add a concise Chinese Jieba showcase section to `examples/10_hybrid_search_rag.sql` (verified automatically by `test_native_bm25_fulltext_and_hybrid_rrf_psql_and_psycopg`).
- [ ] **Step 3**: Commit `test(text_index): add jieba tokenizer integration tests and showcase demo`.
- [ ] **Step 4**: Run independent fresh `research` whole-branch adversarial code review on the full Jieba diff, fix every legitimate finding, and commit fixes cleanly.
- [ ] **Step 5**: Run final full verification gate (`cmake --build build -j8`, `format-check`, `clang-tidy --warnings-as-errors='*'`, `check_layer_deps.py`, full `ctest`, `AsioServerTest`, full `pytest tests/e2e/test_pg_ecosystem.py -v`).
