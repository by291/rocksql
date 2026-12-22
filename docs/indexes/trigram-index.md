# Native Trigram Inverted Index

RockSQL provides a first-class **`USING trigram`** inverted index access method that accelerates substring/suffix/infix/case-insensitive `LIKE` and `ILIKE`, POSIX ERE regular expressions (`~`, `~*`), Chinese/CJK 2-character substring matching (`LIKE '%北京%'`), and `pg_trgm`-compatible Jaccard fuzzy similarity (`similarity()`, `show_trgm()`).

Rather than duplicating inverted storage or MVCC infrastructure, `USING trigram` reuses `src/text_index/` inside `rocksql_sidecars` (`TextIndexManager` inheriting `SidecarIndexManagerBase`, `TextIndex`, `TextDeltaStore` backed by `MvccPkDeltaMap`, `Bm25Segment`, `bm25_format` wrapped in `SidecarBinaryFrame` v2, `ArtifactIoGate`, `SidecarResidencyGate`, `MemoryPoolKind::TEXT_INDEX`, `SidecarSyncDriver`, `DeferredDropQueue`, and `pg_catalog.rocksql_text_indexes`) in compact position-less mode paired with dedicated Leapfrog DNF and WAND similarity cursors (`src/text_index/trigram_cursor.cpp`). A single `TEXT` column may simultaneously carry `USING btree`, `USING bm25`, and `USING trigram` indexes, and the CBO picks the cheapest plan per query.

Related documentation:
- [Unified Sidecar Framework](../architecture/sidecar-framework.md)
- [Native BM25 Full-Text Index](./fulltext-bm25.md)
- [Cost-Based Query Optimizer](../query/optimizer.md)
- [SQL Reference](../query/sql-reference.md)

---

## 1. DDL, Functions, Catalog & GUC

### 1.1 `CREATE INDEX ... USING trigram`

```sql
CREATE INDEX [IF NOT EXISTS] idx_logs_trgm
  ON [schema.]logs
  USING trigram (msg)
  WITH (gram_size = 3, cjk_bigram = true);
```

- **Validation Rules** (`src/binder/bind_ddl_index.cpp`):
  - Single `TEXT`/`VARCHAR` column only (multi-column rejected with `0A000`; non-`TEXT` rejected with `42804`).
  - Rejects `UNIQUE`, `DESC`, and column operator classes (`0A000`).
  - `gram_size`: integer `2` or `3` (default `3`).
  - `cjk_bigram`: boolean (default `true` when `gram_size = 3`, `false` when `gram_size = 2`; explicitly passing `cjk_bigram = true` with `gram_size = 2` fails with `22023` because 2-grams already cover CJK pairs).
  - Online non-blocking autocommit DDL (`SHARE_UPDATE_EXCLUSIVE` MDL; rejects explicit transaction blocks with `25001`).
- **Catalog & Telemetry**: Stored via open-closed `TrigramIndexSpec` (`src/catalog/index_am.hpp`, `pg_am.oid = 602`). `pg_catalog.rocksql_text_indexes` reports Trigram rows with `access_method = 'trigram'` and `tokenizer = 'trigram(3,cjk)' | 'trigram(3)' | 'trigram(2)'`.
- **Session GUC**: `trigram.catchup_timeout_ms` (`uint64_t`, default `200`, range `[0, 60000]`, outside `OptimizerConfig`).

### 1.2 Built-In Functions (`src/function/builtins/fulltext.cpp`)

- **`similarity(a TEXT, b TEXT) -> FLOAT8`**: NULL-strict; computes exact Jaccard similarity $|T(a) \cap T(b)| / |T(a) \cup T(b)| \in [0.0, 1.0]$ over canonical 3-gram sets (tags `0x01`, `0x03`, `0x04`, `0x05`, excluding filter-only `0x02` CJK bigrams so results are bit-identical regardless of `cjk_bigram`). `similarity('', '') = 0.0` (matching PostgreSQL `pg_trgm`).
- **`show_trgm(s TEXT) -> TEXT[]`**: NULL-strict; returns sorted human-readable canonical 3-grams (`^ab`, `abc`, `bc$`, `^a$`).

---

## 2. Tagged UTF-8 Gram Encoding (`src/text/trigram_query.{hpp,cpp}`)

### 2.1 Unicode Normalization (Soundness for `~*` and `ILIKE`)

Every valid UTF-8 codepoint is normalized by `NormalizeTrigramCodepoint`:
1. ASCII `'A'..'Z'` -> `'a'..'z'`
2. `U+017F` (`ſ`, Latin small letter long s) -> `'s'`
3. `U+212A` (`K`, Kelvin sign) -> `'k'`
4. All other Unicode codepoints pass through unchanged.

Because `U+017F` and `U+212A` are the only two non-ASCII codepoints in Unicode simple case folding that fold to ASCII letters under RE2 `~*`, folding them at index time guarantees zero false negatives for case-insensitive ASCII patterns.

### 2.2 4-Namespace Collision-Free Gram Tags

Every indexed gram carries a 1-byte namespace prefix so boundary grams, internal grams, and filter-only CJK bigrams never collide with each other or with arbitrary UTF-8 bytes:

| Tag Byte | Kind | Emitted When | Payload | Counted in `doc_len` (Similarity)? |
| :---: | :--- | :--- | :--- | :---: |
| `0x03` | Internal $g$-gram | $L \ge g$: for $i \in [0, L - g]$ | `utf8(c_i .. c_{i+g-1})` | Yes |
| `0x01` | Start boundary $(g-1)$-gram | $L \ge g - 1$ | `utf8(c_0 .. c_{g-2})` | Yes |
| `0x04` | End boundary $(g-1)$-gram | $L \ge g - 1$ | `utf8(c_{L-(g-1)} .. c_{L-1})` | Yes |
| `0x05` | Single-char exact gram | $L == 1$ when $g == 3$ | `utf8(c_0)` | Yes |
| `0x02` | CJK bigram | $g == 3 \land \text{cjk\_bigram} \land L \ge 2$ where both $c_i, c_{i+1}$ are CJK | `utf8(c_i) \|\| utf8(c_{i+1})` | **No** (filter-only) |

Each distinct tagged gram per document is stored once with `weighted_tf = 1.0f` and empty positions (`pos_bytes = 0` in `.bm25` posting blocks). `weighted_doc_len` stores the exact count of distinct non-`0x02` grams ($|T(doc)|$).

---

## 3. Sound DNF Query Compilation (`src/text/trigram_dnf.hpp`, `src/text/trigram_query.cpp`)

The lightweight `TrigramBranch` / `TrigramDnfQuery` PODs live in `src/text/trigram_dnf.hpp` (so `src/plan/physical_plan.hpp` carries compiled DNF plans without pulling `text_tokenizer.hpp` into plan fan-in). A `TrigramDnfQuery` represents an OR of AND branches capped at `kMaxTrigramDnfBranches = 16` and `kMaxGramsPerBranch = 64` (dropping excess AND conjuncts or collapsing overflowing OR expansions to `match_all = true` always preserves a sound superset with zero false negatives).

### 3.1 `LIKE` / `ILIKE` Extraction (`ExtractTrigramsFromLike`)

Parses `\` escapes and `%`/`_` wildcards identically to `text_utils::MatchLike` (treating malformed/truncated UTF-8 bytes as wildcard breaks):
- `col LIKE '%rocksql%'` -> AND(`0x03roc`, `0x03ock`, `0x03cks`, `0x03ksq`, `0x03sql`)
- `col ILIKE 'ab%'` -> AND(`0x01ab`) (accelerates 2-char case-insensitive prefix)
- `col LIKE '%.c'` -> AND(`0x04.c`) (accelerates 2-char suffix)
- `col LIKE '%北京%'` -> AND(`0x02北京`) (accelerates 2-char CJK substring when `gram_size = 3, cjk_bigram = true`)
- `col LIKE '%foo%bar%'` -> AND(`0x03foo`, `0x03bar`)
- `col LIKE '%a%'` (3-gram) -> `match_all = true` (falls back to `SeqScan`)

### 3.2 POSIX ERE Regex Extraction (`ExtractTrigramsFromRegex`)

A bounded-depth (`max_depth = 64`) recursive-descent parser over POSIX ERE synthesizes `{exact_literal, dnf}` summaries:
- Keeps ASCII and CJK literals under `~*` (conservatively treating other non-ASCII letters like `É`/`Ω`/`Д` as wildcards so RE2 Unicode case folding never produces false negatives).
- Concatenation merges adjacent exact literals or takes bounded Cartesian products of DNF branches; alternation unions DNF branches (collapsing to `match_all` if either arm is `match_all`).
- `*`, `?`, `{0,n}` yield `match_all = true`; `+`, `{m,n}` (`m >= 1`) preserve inner `dnf`.
- Malformed regex syntax never errors during extraction—it returns `match_all = true`. At execution time, `PhysicalTrigramIndexScan` pre-validates regex patterns via `CompiledPosixRegex::Compile` and falls back to exact scan on invalid patterns so `2201B` is raised iff a non-NULL row exists (100% empty-table / all-NULL parity with `SeqScan`).

### 3.3 Multi-Predicate Combination

Multiple `AND` pattern predicates on the same indexed column merge into a narrower single branch; `OR` disjunctions (`<= 16` arms on the same column) union their branches when every arm is extractable.

---

## 4. Segment Reuse & Specialized Cursors (`src/text_index/trigram_cursor.cpp`)

`USING trigram` shares `seg_<gen>.bm25` (`"RSQBM252"`, v2) and `manifest.bin` (`"RSQTMAN2"`, v2) wrapped in `SidecarBinaryFrame` v2 via payload bytes `[2..4)` (file offsets `[26..28)`: `index_mode = 1`, `mode_flags = gram_size | (cjk_bigram << 4)`) with `store_positions = false` (zero position payload overhead) and zero-retokenization compaction.

### 4.1 `TrigramDnfCursor` (Rarest-First Leapfrog Intersection)

- **Single-branch AND fast path**: Looks up all required grams in `seg->FindTerm(gram)` (if any gram is absent, returns 0 candidates in O(1)). Sorts posting cursors by ascending `doc_freq` (rarest gram drives). Repeatedly advances every other cursor via `AdvanceTo(target)` — skipping entire 128-doc blocks via `last_doc_id` without decoding them — until all cursors align on `target`, then verifies `DocMvcc(target).VisibleAt(read_ts)` and yields `DocPk(target)`.
- **Multi-branch DNF (`OR` of ANDs)**: Merges per-branch leapfrog streams in ascending `doc_id` order with deduplication so each `doc_id` is emitted at most once.

### 4.2 `TrigramSimilarityCursor` (T-Occurrence / WAND Jaccard Top-K)

For query canonical 3-gram set $Q$ ($|Q| > 0$) and threshold $\tau$:
- **Early-Exit Upper Bound**: If $M \le |Q|$ query grams exist in the segment and $M / |Q| < \tau$, returns 0 segment candidates in O(1).
- **Minimum Overlap Pruning**: Because $\text{sim}(d, Q) = \frac{c}{L_d + |Q| - c} \ge \tau$ and $L_d \ge c$, any matching document must overlap at least $k_{\text{req}} = \lceil \tau \cdot |Q| \rceil$ query grams. Sorting active cursors by `cur_doc`, the `(k_req - 1)`-th cursor's `cur_doc` acts as pivot `p`: all preceding cursors skip directly to `p` via `AdvanceTo(p)`.
- During Top-K execution, `UpdateMinSimilarityThreshold(min_sim)` raises `k_req` conservatively (`floor(min_sim * |Q|)`) so tied-similarity rows are never pruned before deterministic `logical_pk` tie-breaking.

---

## 5. Optimizer Selection & Execution (`physical_trigram_candidates.cpp`, `trigram_index_scan.cpp`)

`PhysicalTrigramIndexScanNode` (`src/plan/physical_plan.hpp`) supports three modes (`TrigramScanMode`):
1. **`PATTERN_FILTER`**: Accelerates `LIKE` / `ILIKE` / `~` / `~*` (including runtime `$1` parameters). **Critical invariant**: original pattern predicates are **always retained in `residual_filter`** for exact verification after batched `VerifyAndFetchBaseRows` (`SidecarScanHelper`). When a B-Tree index also exists on `col`, B-Tree naturally beats Trigram for case-sensitive prefix `LIKE 'abc%'` due to contiguous sequential scan cost.
2. **`SIMILARITY_FILTER`**: Accelerates `WHERE similarity(col, q) >= thresh` / `> thresh` on `gram_size = 3` indexes (supports `zero_output_cols` for `SELECT COUNT(*)` when `similarity` is the sole predicate).
3. **`SIMILARITY_TOPK`**: Accelerates `ORDER BY similarity(col, q) DESC [NULLS LAST] LIMIT k [OFFSET o]` on `gram_size = 3` indexes (`emit_similarity_col = true`). Mirrors HNSW's `NULLS FIRST` safety gate: activates only when `!nulls_first` (`DESC NULLS LAST`) or `col` is provably non-NULL (`NOT NULL` schema constraint or null-rejecting `WHERE`), and falls back cleanly via `SidecarScanHelper::RunFullTableFallbackScan` if `!require_match` needs zero-similarity / `NULL` padding.
