# Native Jieba Chinese Tokenizer (`tokenizer = 'jieba'`) Design

**Date**: 2026-12-14  
**Status**: Approved  
**Scope**: Add a built-in, zero-external-C++-library Chinese word-segmentation tokenizer (`tokenizer = 'jieba'`, aliases `'zh'`, `'chinese'`) to RockSQL's native `USING bm25` full-text index engine.

---

## 1. Intent & Goals

RockSQL's existing `STANDARD` BM25 tokenizer segments CJK text via character unigrams/bigrams. While high-recall and zero-dictionary, CJK bigrams suffer from cross-word false positives (e.g., querying `"市长"` matches `"南京市长江大桥"`) and inflated BM25 postings on Chinese corpora.

This feature adds a dictionary-backed Chinese word segmenter implementing the classic Jieba algorithm (**Prefix Dictionary + DAG Maximum-Probability DP + 4-State HMM Viterbi OOV Recognition + Search/Exact Dual Mode**) directly inside RockSQL's Tier-2 tokenizer layer:

- **Goals**:
  - `CREATE INDEX idx ON tbl USING bm25 (col1 [, col2...]) WITH (tokenizer = 'jieba' [, k1=..., b=..., weights=...])` (aliases `'zh'`, `'chinese'`).
  - Complete MIT-licensed Jieba dictionary (~349K entries) and 4-state HMM weights pre-compiled into a compact binary format and embedded via `zstd` (~1.0–1.4 MB) inside the binary — single-binary, zero-configuration out of the box.
  - Lazy, thread-safe initialization on first `JIEBA` use (**zero startup latency and zero RAM overhead** for databases/queries that do not use `tokenizer = 'jieba'`).
  - Full compatibility with existing BM25F multi-column weights, Block-Max WAND Top-K, exact phrase matching (`"南京市 长江大桥"`), MVCC/RYOW/compaction/cold-reload, `SeqScan` parity (`__bm25_match_tok`), and `bm25_snippet` UTF-8 highlighting.
- **Non-Goals**:
  - Custom/dynamic user dictionaries (explicitly excluded by user decision to keep the design stateless, lock-free on the hot path, and zero-config).
  - Changing the default `STANDARD` tokenizer behavior or existing `.bm25` v1 on-disk format compatibility.
  - Adding `FetchContent` or third-party C++ tokenizer libraries.

---

## 2. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
| --- | --- | --- | --- |
| **A. `FetchContent` `cppjieba`** | Pull header-only `yanyiwu/cppjieba` + `limonp` via CMake `FetchContent` and isolate in one `.cpp`. | Not in official `vcpkg`; adds network fetch to CMake configure, older C++11/limonp headers, and ~50 MB Trie RAM footprint. | Rejected |
| **B. `vcpkg` `icu`** | Add `icu` to `vcpkg.json` and use `icu::BreakIterator`. | Heavy build/data (~30 MB), no search-engine sub-word mode, weaker Chinese search relevance. | Rejected |
| **C. Native C++20 Jieba + Embedded MIT Dict** | ~400 LOC C++20 DAG + HMM Viterbi engine reusing `ankerl::unordered_dense` + `zstd` (already linked in `rocksql_common`), with pre-parsed binary MIT Jieba dict & HMM weights embedded via `zstd`. | Zero new dependencies, offline-buildable, ~12–18 MB lazy RAM, ~10× faster cold load than text parsing, native `TextToken` byte spans & phrase positions. | **Selected** |

---

## 3. Architecture & Technical Design

### 3.1 Compact Embedded Binary Dictionary & Licensing

- **Provenance & License**: Source dictionary (`jieba.dict.utf8`) and HMM model (`hmm_model.utf8`) come from upstream MIT-licensed Jieba (`fxsjy/jieba` / `yanyiwu/cppjieba`). Store full MIT license notice in `third_party/jieba/LICENSE` and a reproducible generator script `scripts/build_jieba_dict.py`.
- **Pre-Compiled Binary Format (`RJBD` v1, columnar)** compressed with `zstd -19` into `src/common/types/jieba_dict_data.cpp` (`extern const uint8_t kJiebaDictZstd[]`, `kJiebaDictZstdSize`):
  - **Header (40 bytes)**: magic `"RJBD"` (4B), version `1` (u32), `word_count` (u32), `string_arena_bytes` (u32), `total_freq` (u64), `hmm_emit_counts[4]` (4 × u32).
  - **Dictionary Table**:
    - Flat concatenated UTF-8 word arena (`string_arena_bytes`, sorted lexicographically) — single allocation on load!
    - Columnar `word_lens[word_count]` (`uint8_t`) and `word_freqs[word_count]` (`uint32_t`) — maximizes zstd compression (~1.49 MiB for all 348,982 words + HMM model) and computes `log(freq / total_freq)` on lazy load in ~2 ms.
    - At lazy load time, populates a single `ankerl::unordered_dense::map<std::string_view, float>` mapping every word to its `log_prob` (`< 0.0f`) and every strict UTF-8 prefix (not already a word) to `0.0f` (prefix sentinel). Memory stays compact (~15 MB) with zero per-word heap allocations.
  - **HMM Model Table**:
    - `start_prob[4]` (`float[4]`), `trans_prob[4][4]` (`float[4][4]`) for states `{B=0, E=1, M=2, S=3}`.
    - For each state `s in 0..3`: columnar sorted `uint32_t codepoints[E_s]` + `float log_probs[E_s]` queried via `std::lower_bound` (zero hash overhead, cache-friendly, ~150 KB uncompressed).
- **Lazy Thread-Safe Singleton**:
  - `const JiebaDictionary& GetJiebaDictionary()` uses a function-local `static` (`__cxa_guard`, guaranteed thread-safe in C++20) that calls `ZSTD_decompress` once on first use and validates the magic/bounds.
  - Read-only after init -> **100% lock-free concurrent tokenization** across all worker threads.
- **Layer Boundary Compliance**:
  - `src/common/types/jieba_tokenizer.{hpp,cpp}` and `src/common/types/jieba_dict_data.cpp` live in Tier 2 (`rocksql_common`), which already links `unordered_dense::unordered_dense` and `PRIVATE zstd::libzstd`.
  - Add `common/types/jieba_tokenizer.cpp` to `lz4_zstd_allowlist` in `scripts/check_layer_deps.py` so `<zstd.h>` remains strictly confined.

### 3.2 Segmentation Algorithm (`src/common/types/jieba_tokenizer.{hpp,cpp}`)

Invoked from `text_tokenizer::TokenizeText(input, TextTokenizerKind::JIEBA, mode, out, base_position)`:

1. **Mixed-Script Scanning**:
   - **ASCII alphanumeric & non-CJK Unicode word runs**: tokenized identically to `STANDARD` (ASCII lowercase, `kMaxTokenBytes = 64` cap, exact `[start_byte, end_byte)`, `position++`).
   - **Han runs** (CJK Unified Ideographs `U+4E00..U+9FFF`, Extension A `U+3400..U+4DBF`, Compatibility Ideographs `U+F900..U+FAFF`): routed to the Jieba segmenter below.
   - **Non-Han CJK** (Hiragana, Katakana, Hangul): routed to the existing `EmitCjkRun` unigram/bigram fallback so mixed Japanese/Korean text still recalls cleanly.
   - **Whitespace / punctuation / invalid UTF-8**: flushes current run and skips safely.

2. **DAG + Maximum-Probability DP**:
   - Given a contiguous Han run of $N$ codepoints with byte spans `spans[0..N-1]`:
   - For each start index $i \in [0, N)$, scan $j = i, i+1, \dots$ while `input[spans[i].start .. spans[j].end]` exists in the prefix map:
     - If `entry < 0.0f` (actual dictionary word), record edge `(i -> j, log_prob)`.
     - Always ensure single-char fallback edge `(i -> i, min_log_prob)`.
   - Backward DP from $i = N-1$ down to $0$:
     - `best_prob[i] = max_{(i->j)} (edge_prob + best_prob[j + 1])`, storing `best_end[i] = j`.

3. **HMM Viterbi for OOV Single-Character Runs**:
   - Walk the DAG path from `i = 0`:
     - Multi-char words (`end > i`): flush any pending single-char buffer first, then emit the word.
     - Single-char segments (`end == i`): accumulate consecutive single characters into `oov_buf`.
     - When flushing `oov_buf`:
       - Length 1: emit directly as 1-char word.
       - Length $\ge 2$: if the entire `oov_buf` slice is not a dictionary word, run 4-state (`B/E/M/S`) Viterbi DP over `oov_buf` using the HMM tables (with standard valid-predecessor constraints: `B <- {E, S}`, `M <- {B, M}`, `E <- {B, M}`, `S <- {E, S}`, terminating in `{E, S}`) to group OOV compounds/names cleanly.

4. **Index vs. Query Mode & Exact Phrase Positions**:
   - **`TokenizeMode::QUERY` (Exact Mode)**:
     - Emit each segmented word with exact `[start_byte, end_byte)` and consecutive `position = next_pos++`.
   - **`TokenizeMode::INDEX` (Search Mode — `CutForSearch`)**:
     - For each segmented word spanning $L$ codepoints at `word_pos = next_pos++`:
       - Emit the primary word at `position = word_pos` with its exact byte span.
       - If $L > 2$: scan all 2-char sub-slices; if present in dictionary (`log_prob < 0.0f`), emit sub-word at **`position = word_pos`** (position-increment 0) with the sub-slice's exact `[start_byte, end_byte)`.
       - If $L > 3$: scan all 3-char sub-slices; if present in dictionary (`log_prob < 0.0f`), emit sub-word at **`position = word_pos`** with the sub-slice's exact `[start_byte, end_byte)`.
     - **Why `position = word_pos` for sub-words**: Preserves exact primary word distances so phrase queries like `"中华人民共和国 成立"` or `"南京市 长江大桥"` have identical `pos_offsets` between `INDEX` and `QUERY` mode, while single-word queries for sub-words (`"中华"`, `"人民"`, `"共和国"`, `"南京"`, `"长江"`, `"大桥"`) recall with exact highlight byte offsets!

### 3.3 Catalog, Storage, Builtins & Optimizer Wiring

- `src/common/types/text_tokenizer.hpp`: `TextTokenizerKind::JIEBA = 3`, `TextTokenizerName` -> `"jieba"`.
- `src/common/types/text_tokenizer.cpp`: `ParseTextTokenizerKind` accepts `"jieba"`, `"zh"`, `"chinese"`.
- `src/catalog/proto/catalog.proto` + regenerate `catalog.pb.{h,cc}`: add `TEXT_TOKENIZER_JIEBA = 3`.
- `src/catalog/catalog_codec.cpp`: map `TextTokenizerKind::JIEBA <-> TEXT_TOKENIZER_JIEBA`.
- `src/text_index/bm25_format.cpp`: `DecodeTokenizerKind` maps `3 -> TextTokenizerKind::JIEBA`.
- `src/function/builtins/fulltext.cpp`:
  - `DecodeTokenizerId` maps `3 -> TextTokenizerKind::JIEBA` (so `RewriteBm25MatchWithIndexTokenizer` automatically runs `JIEBA` on `SeqScan` / residual filters / fallback paths!).
  - **Builder call**: allow an optional 6th argument `tokenizer TEXT` on `bm25_snippet(text, query [, max_chars [, pre_tag [, post_tag [, tokenizer]]]])` (default `'standard'`, backward-compatible) so users can highlight Chinese snippets using `'jieba'` directly in SQL.

---

## 4. Verification Plan

1. **Unit Tests** (`tests/unit/text_tokenizer_test.cpp` or new `tests/unit/jieba_tokenizer_test.cpp`):
   - Classic disambiguation: `"南京市长江大桥"` -> `["南京市", "长江大桥"]` (does NOT emit false-positive `"市长"`!).
   - Search-mode recall vs exact-mode precision: `"中华人民共和国"` emits sub-words (`"中华"`, `"人民"`, `"共和国"`) in `INDEX` mode, exact word only in `QUERY` mode.
   - HMM OOV recognition: `"小明硕士毕业于中国科学院计算所"`, `"李小福是创新办主任"`.
   - Mixed Chinese + English + numbers + punctuation + malformed UTF-8 safety + exact `[start_byte, end_byte)` invariants.
   - Phrase position alignment between `INDEX` and `QUERY` modes (`"南京市 长江大桥"`, `"中华人民共和国 成立"`).
   - Concurrent multi-thread lazy-init & tokenization stress test.
2. **Integration Tests** (`tests/integration/bm25_hybrid_search_integration_test.cpp` or dedicated test case):
   - `CREATE INDEX ... USING bm25 (title, body) WITH (tokenizer = 'jieba')` end-to-end: precision test (`"市长"` returns 0 rows on `"南京市长江大桥"`!), sub-word recall (`"长江"`, `"大桥"` match), exact phrase query, `bm25_score` Top-K ordering, `SeqScan` vs `Bm25IndexScan` exact parity, MVCC/RYOW, disk persistence & reopen recovery, `pg_catalog.rocksql_text_indexes` & `pg_get_indexdef` reporting `tokenizer='jieba'`, and `bm25_snippet(..., 'jieba')`.
3. **Full Verification Gate**: `cmake --build build -j8`, `format-check`, `clang-tidy --warnings-as-errors='*'`, `check_layer_deps.py`, full `ctest`, `AsioServerTest`, and `pytest`.
