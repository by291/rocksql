# Native BM25 Full-Text Index

RockSQL implements a native Okapi **BM25 / BM25F** full-text inverted index (`USING bm25`), built-in multilingual tokenizers (including a zero-external-C++-library **Jieba Chinese word segmenter** with an embedded `zstd`-compressed dictionary), **Block-Max WAND** Top-K early termination, 3-way cost-based query optimization, full MVCC/RYOW/Zero-WAL crash recovery with single-flight cold-index reload, and **Reciprocal Rank Fusion** (`rrf_score` / `rrf_score_weighted`) for hybrid Vector + Full-Text RAG search.

Text analysis (`src/text/`, compiled into `rocksql_common`) depends strictly on `common/base/`. The inverted segment engine (`src/text_index/`, compiled into `rocksql_sidecars` inside the 7-library, 24-module DAG; enforced by `scripts/check_layer_deps.py`) depends strictly on `storage_stack` + `text` + `sidecar` — isolated from `columnar/`, `vector_index/`, `graph_index/`, `spatial_index/`, `notify/`, `<rocksdb/...>`, and upper layers — and is shared cleanly with `USING trigram`.

Related documentation:
- [Unified Sidecar Framework](../architecture/sidecar-framework.md)
- [Native Trigram Inverted Index](./trigram-index.md)
- [Native HNSW Vector Index](./vector-hnsw.md)
- [Cost-Based Query Optimizer](../query/optimizer.md)
- [SQL Reference](../query/sql-reference.md)

---

## 1. SQL Surface, Operators, Functions & GUCs

### 1.1 `CREATE INDEX ... USING bm25`

```sql
CREATE INDEX [IF NOT EXISTS] idx_fts
  ON [schema.]articles
  USING bm25 (title, body)
  WITH (tokenizer = 'jieba', k1 = 1.2, b = 0.75, weights = '2.0,1.0');
```

- **Columns**: Accepts `1..8` non-duplicate `TEXT`/`VARCHAR` columns. Rejects `UNIQUE`, `DESC`, and column operator classes (`0A000`). Rejects creating a second BM25 index on the exact same ordered column list with a different `tokenizer` (`0A000`) to guarantee unambiguous tokenizer resolution across plans.
- **`WITH (...)` Options** (`src/binder/bind_ddl_index.cpp`):
  - `tokenizer`: `'standard'` (default, alias `'unicode'`), `'english'` (`'en'`), `'simple'`, or `'jieba'` (`'zh'`, `'chinese'`).
  - `k1`: finite float in `[0.0, 10.0]` (default `1.2`).
  - `b`: finite float in `[0.0, 1.0]` (default `0.75`).
  - `weights`: comma-separated positive finite floats matching column count, each in `(0.0, 100.0]` (default all `1.0`).
- **Online DDL Lifecycle**: Runs strictly as online non-blocking autocommit DDL (`SHARE_UPDATE_EXCLUSIVE` MDL; rejects explicit transaction blocks with `25001`). Persisted via open-closed `Bm25IndexSpec` (`src/catalog/index_am.hpp`, `pg_am.oid = 601`).
- **Session GUC**: `bm25.catchup_timeout_ms` (`uint64_t`, default `200`, range `[0, 60000]`, outside `OptimizerConfig`).

### 1.2 Operators & Built-In Functions (`src/function/builtins/fulltext.cpp`)

| Syntax | Return | Semantics |
|---|---|---|
| `col @@@ 'query'` | `BOOLEAN` | Syntactic sugar for `bm25_match(col, 'query')`; binds `$1` parameter as `TEXT` |
| `bm25_match(c1 [, ...c8], query)` | `BOOLEAN` | `IMMUTABLE`; returns `NULL` if `query` is `NULL`, `false` if all fields are `NULL` or query has no positive clause |
| `bm25_score(c1 [, ...c8], query)` | `FLOAT8` | `STABLE`; projects true corpus-wide Okapi BM25F score inside `PhysicalBm25IndexScan` (incl. nested compound expressions); deterministic single-doc fallback (`IDF = ln(2)`) when unindexed |
| `bm25_snippet(text, query [, max_chars [, pre_tag [, post_tag [, tokenizer]]]])` | `TEXT` | `IMMUTABLE`; locates highest-density match window (default `160` chars, `<b>`/`</b>`, `'standard'`), preserves UTF-8 codepoint boundaries, supports optional 6th `'jieba'`/`'english'`/`'simple'` tokenizer arg |
| `rrf_score(rank1, rank2 [, k])` | `FLOAT8` | `IMMUTABLE`; $\frac{\mathbb{1}_{r_1 \neq \text{NULL}}}{k + r_1} + \frac{\mathbb{1}_{r_2 \neq \text{NULL}}}{k + r_2}$ (`k` default `60.0`, `> 0`; `NULL` rank contributes `0.0`; rank `< 1` raises `22023`) |
| `rrf_score_weighted(r1, w1, r2, w2 [, k])` | `FLOAT8` | `IMMUTABLE`; weighted RRF fusion $\frac{w_1 \cdot \mathbb{1}_{r_1 \neq \text{NULL}}}{k + r_1} + \frac{w_2 \cdot \mathbb{1}_{r_2 \neq \text{NULL}}}{k + r_2}$ |

**Tokenizer Plan-Invariance (`__bm25_match_tok` / `__bm25_score_tok`)**: Whenever a table has an MVCC-visible BM25 index matching `(c1, ..., cF)`, `PhysicalOptimizer` rewrites fallback/residual `bm25_match` and `bm25_score` calls on `SeqScan` / `B-Tree` / `Projection` / `Sort` / `TopN` nodes into internal tokenizer-pinned helpers so `SeqScan`, `B-Tree + Filter`, and `Bm25IndexScan` always tokenize identically.

---

## 2. Tokenizers & Query DSL (`src/text/`)

### 2.1 Built-In Tokenizers (`src/text/text_tokenizer.{hpp,cpp}`)

All tokenizers decode UTF-8 safely (skipping malformed byte sequences without crashing), preserve exact `[start_byte, end_byte)` spans for `bm25_snippet`, and advance token position by `+1024` across multi-column fields so phrase queries never falsely match across column boundaries:

1. **`STANDARD` (default)**: ASCII lowercase alphanumeric runs (capped at 64 bytes) plus CJK codepoints (Han Unified Ideographs `U+4E00..U+9FFF`, Ext A `U+3400..U+4DBF`, Hiragana, Katakana, Hangul). In `INDEX` mode, contiguous CJK runs emit both unigrams $c_i$ at $p+i$ and bigrams $c_i c_{i+1}$ at $p+i$; in `QUERY` mode, 1-char runs emit unigrams and $\ge 2$-char runs emit bigrams for high precision and consecutive phrase matching.
2. **`ENGLISH`**: `STANDARD` plus a built-in ~40-word stopword filter and lightweight Porter suffix stemmer on ASCII words (`len >= 3`).
3. **`SIMPLE`**: ASCII lowercase split strictly on whitespace and ASCII punctuation (no stemming, stopwords, or CJK bigrams).
4. **`JIEBA` (`src/text/jieba_tokenizer.{hpp,cpp}`, `src/text/assets/jieba_dict_data.{hpp,cpp}`)**:
   - **Native C++20 Jieba Engine**: Prefix Dictionary + DAG Maximum-Probability DP + 4-State (`B/E/M/S`) HMM Viterbi OOV recognition.
   - **Embedded `zstd` Binary Dictionary (`RJBD` v1)**: Complete MIT-licensed Jieba dictionary (348,982 words, `third_party/jieba/LICENSE`) + HMM weights pre-compiled by `scripts/build_jieba_dict.py` and compressed with `zstd -19` (~1.49 MiB in `src/text/assets/jieba_dict_data.cpp`, marked `SKIP_LINTING ON` / `-w`).
   - **Lazy Lock-Free Singleton**: Decompressed once on first `JIEBA` call via C++20 function-local `static` (`~2 ms`, ~15 MB flat `string_view` arena + `ankerl::unordered_dense::map`; zero startup/RAM overhead when unused) and read-only thereafter.
   - **Search vs. Exact Mode with Aligned Phrase Positions**:
     - `QUERY` mode emits exact DAG+HMM words at consecutive positions `p, p+1, ...` (e.g., `"南京市长江大桥"` -> `["南京市", "长江大桥"]`, avoiding false-positive `"市长"`).
     - `INDEX` mode (`CutForSearch`) emits the primary word at `word_pos` plus any dictionary-present 2-char (`L > 2`) and 3-char (`L > 3`) sub-words at the **same `position = word_pos`** (position-increment 0), preserving exact primary word distances for phrase queries (`"南京市 长江大桥"`) while recalling sub-word queries (`"长江"`, `"大桥"`).
   - Non-Han CJK (Hiragana/Katakana/Hangul) falls back to `STANDARD` CJK bigrams; ASCII runs tokenize identically to `STANDARD`.

### 2.2 Search Query DSL (`src/text/text_query.{hpp,cpp}`)

- Whitespace-separated terms default to `OR` (more matched terms score higher).
- `AND` (uppercase between clauses) or `+term` / `+"phrase"` marks clauses `required = true`.
- `OR` (uppercase) keeps clauses optional.
- `NOT term` or `-term` / `-"phrase"` marks clauses `negated = true`.
- `"quoted phrase"` validates consecutive positions `(p, p+1, ..., p+k-1)` in order (including repeated tokens `"foo foo"`). Unclosed quotes degrade safely to regular terms rather than erroring on user input.
- `ParsedBm25Query::unique_positive_terms` deduplicates all positive terms across term and phrase clauses so BM25F sums and WAND upper bounds never double-count repeated terms.

---

## 3. Okapi BM25F Scoring, `.bm25` Format & Block-Max WAND (`src/text_index/`)

### 3.1 Multi-Version Corpus Statistics & Dynamic WAND Bounds

For weighted term frequency $tf(t, D) = \sum_{f=0}^{F-1} w_f \cdot tf_f(t, D)$ (stored compactly as fixed-point `tf_x16 = round(clamp(tf * 16, 1, 1e9))`), weighted document length $dl(D) = \sum_{f=0}^{F-1} w_f \cdot len_f(D)$, live document count $N$, average weighted length $\text{avgdl}$, and live document frequency $df(t)$:

$$\text{IDF}(t) = \ln\!\left(1.0 + \frac{\max(0.0, N - df(t) + 0.5)}{df(t) + 0.5}\right)$$

$$\text{score}(t, D) = \text{IDF}(t) \cdot \frac{tf(t, D) \cdot (k_1 + 1.0)}{tf(t, D) + k_1 \cdot \left(1.0 - b + b \cdot \frac{dl(D)}{\text{avgdl}}\right)}$$

At query time (`read_ts`), `EffectiveCorpusStats` starts from segment-live `(live_docs, total_weighted_len, df[t])`, adjusts for historical `versioned_doc_ids_` when `read_ts < seg.applied_ts`, subtracts delta/RYOW-superseded PKs present in `live_pk_to_doc_id_`, and adds visible `TextDeltaStore` + RYOW live docs. `Bm25SearchCursor` computes per-term and per-128-doc-block upper bounds dynamically from `(effective_N, effective_avgdl, effective_df[t])` and each block's raw `(block_max_tf, block_min_dl)`, remaining provably admissible under concurrent mutations.

### 3.2 Persistent `.bm25` & `manifest.bin` Layout (`src/text_index/bm25_format.{hpp,cpp}`)

Stored under `<data_dir>/text_index/t_<artifact_id>/` and wrapped in the canonical 32-byte-overhead `SidecarBinaryFrame` v2 envelope (`[0..8) magic8 | [8..12) version=2 | [12..16) flags=0 | [16..24) payload_bytes | payload | 8B XXH3-64 trailer`), persisted atomically via `sidecar_frame::FinalizeAndWriteFramedFile`:
- **`manifest.bin`** (magic **`"RSQTMAN2"`**, version `2`, **80 bytes total** = 32B frame + 48B payload):
  - Payload (LE): `[0] tokenizer (u8)`, `[1] num_fields (u8)`, `[2] index_mode (u8: 0=BM25, 1=TRIGRAM)`, `[3] mode_flags (u8)`, `[4..8) k1 (f32)`, `[8..12) b (f32)`, `[12..16) reserved (u32=0)`, `[16..24) artifact_id (u64)`, `[24..32) active_gen (u64)`, `[32..40) applied_ts (u64)`, `[40..48) min_visible_snapshot_ts (u64)`.
- **`seg_<gen>.bm25`** (magic **`"RSQBM252"`**, version `2`, **80-byte header** = 24B frame header + 56B metadata):
  - Payload `[0..56)` metadata (LE): `[0] tokenizer (u8)`, `[1] num_fields (u8)`, `[2] index_mode (u8)`, `[3] mode_flags (u8)`, `[4..8) k1 (f32)`, `[8..12) b (f32)`, `[12..16) reserved (u32=0)`, `[16..24) num_docs (u64)`, `[24..32) live_docs (u64)`, `[32..40) total_weighted_len (f64)`, `[40..48) applied_ts (u64)`, `[48..56) artifact_id (u64)`.
  - Payload `[56..end)` sections:
    1. `field_weights`: `num_fields * float32`.
    2. `doc_table`: `num_docs` records (`weighted_doc_len`, `insert_ts`, `delete_ts`, `pk_len`, `pk_bytes`).
    3. `term_dict`: sorted terms (`term`, `doc_freq`, `max_tf`, `min_dl`, `block_offset`, `num_blocks`).
    4. `posting_blocks`: contiguous **128-doc blocks** (`last_doc_id`, `doc_count`, `block_max_tf`, `block_min_dl`, `posting_bytes`, `pos_bytes`), delta-varint `doc_id`s + varint `tf_x16`s, followed by delta-varint phrase positions (skipped in O(1) via `pos_bytes` on non-phrase queries!).

### 3.3 Block-Max WAND Cursor (`src/text_index/bm25_cursor.cpp`)

`Bm25SearchCursor` operates lock-free on an immutable `std::shared_ptr<const Bm25Segment>` snapshot:
- **Top-K Scored Mode (`ordered_by_score = true`)**: Builds one posting cursor per deduplicated positive term (negated terms excluded from upper bounds). Maintains dynamic `min_score_threshold_` updated from the `(limit + offset)`-th verified score. Skips blocks strictly `< min_score_threshold_` (preserving tied-score deterministic `logical_pk` tie-breaking parity with exact fallback!), checks `doc_mvcc[doc_id].VisibleAt(read_ts)`, decodes phrase positions lazily only on matched docs, and scores delta/RYOW candidates independently so updated docs are never missed.
- **Unordered Filter Mode (`ordered_by_score = false`)**: Uses Leapfrog / Galloping intersection for all-required queries (`+a +b`) or streams matching MVCC-visible PKs in ascending `doc_id` order with zero WAND heap overhead.

---

## 4. Lifecycle, Memory Governance, 3-Way CBO & Hybrid RRF

### 4.1 Sidecar Lifecycle & `TEXT_INDEX` Memory Pool (`src/text_index/text_index*.{hpp,cpp}`)

- **`TextDeltaStore`**: Multi-version per-PK chains backed by shared `MvccPkDeltaMap`, storing tokenized `tf_x16`, positions, `weighted_doc_len`, and `is_delete`/`is_all_null`.
- **`TextIndex` & `TextIndexManager`**: Inherits `SidecarIndexManagerBase<TextIndexManager, TextIndex>` (`src/sidecar/`), gaining full Gen-2 parity: `ArtifactIoGate` guarding writes against `DeferredDropQueue` reclamation, drop-tombstone registration fencing, startup orphan `t_<id>` / `.tmp*` sweeps, `MinDurableAppliedTs()` pinning all non-dropping (`!is_dropping()`), non-`FAILED` indexes, and unified `Database::FlushSidecar(SidecarKind::TEXT_INDEX)`. Defaults: `delta_merge_threshold = 2048`, `compaction_delete_ratio_threshold = 0.20`, `kSyncBeforeCompactIndex = false`, `kForceCompactOnFlush = true`. Strict lock order: `sync_mu_ -> mu_ -> {residency_gate_.mu_, wait_mu_}`.
- **Memory Budget & Cold Reload**: Tracked under `MemoryPoolKind::TEXT_INDEX` (default `25%` of `OlapCapBytes()` when `max_query_memory_bytes > 0`, sharing the unified `EffectiveStandardTotalCapBytes()` ceiling with `VECTOR_INDEX`, `GRAPH_INDEX`, and `SPATIAL_INDEX`). Uses `SidecarResidencyGate` (`SidecarResidencyState = {READY = 0, EVICTED = 1, RELOADING = 2, RESYNCING = 3, FAILED = 4}`; dropping tracked separately via `is_dropping()` / `MarkDroppingAndClose()`) with single-flight cold reload, 1-second anti-thrash backoff, LRU eviction, and Zero-WAL `RecoverOnOpen()`.

### 4.2 3-Way CBO & Execution (`src/optimizer/physical/physical_bm25_candidates.cpp`, `src/execution/operators/bm25_index_scan.cpp`)

- **Top-K Pattern**: Matches `ORDER BY bm25_score(cols..., q) DESC LIMIT k [OFFSET o]`, absorbing any matching `WHERE col @@@ q` / `bm25_match(...)` (`require_match = true`) and substituting nested `bm25_score(...)` sub-expressions with `emit_score_col = true`.
- **Unordered Filter Pattern**: Matches `WHERE col @@@ q` / `bm25_match(...)` (including zero-column `SELECT COUNT(*)` optimization).
- **Non-Match Padding Parity**: When `ORDER BY bm25_score(...) DESC LIMIT k` has no `WHERE ... @@@ ...` (`require_match = false`) and fewer than `limit + offset` docs match, `PhysicalBm25IndexScan` transparently delegates to `ExecuteExactFallback` (via `SidecarScanHelper`) so trailing zero-score rows pad identically to `SeqScan + TopN`.

### 4.3 Hybrid Vector + BM25 RRF Query Pattern

Ranking each Top-K leg inside an outer CTE layer ensures both `PhysicalVectorIndexScan` and `PhysicalBm25IndexScan` fire directly:

```sql
WITH vec_top AS (
  SELECT id FROM docs ORDER BY emb <=> '[...]'::vector(1536) LIMIT 20
),
vec_ranked AS (
  SELECT id, ROW_NUMBER() OVER () AS rk FROM vec_top
),
fts_top AS (
  SELECT id, bm25_score(title, body, 'vector mvcc') AS bm25
  FROM docs
  WHERE bm25_match(title, body, 'vector mvcc')
  ORDER BY bm25 DESC
  LIMIT 20
),
fts_ranked AS (
  SELECT id, ROW_NUMBER() OVER () AS rk FROM fts_top
)
SELECT d.id, d.title,
       rrf_score(v.rk, f.rk, 60) AS hybrid_score,
       bm25_snippet(d.body, 'vector mvcc') AS snippet
FROM vec_ranked v
FULL OUTER JOIN fts_ranked f ON v.id = f.id
JOIN docs d ON d.id = COALESCE(v.id, f.id)
ORDER BY hybrid_score DESC
LIMIT 10;
```

### 4.4 Telemetry (`pg_catalog.rocksql_text_indexes`)

`pg_catalog.rocksql_text_indexes` (22 columns, shared with `USING trigram`) reports:
`table_id`, `index_id`, `schema_name`, `table_name`, `index_name`, `artifact_id`, `state`, `tokenizer`, `k1`, `b`, `weights`, `applied_ts`, `visible_ts`, `lag_ts`, `live_docs`, `deleted_docs`, `delta_docs`, `num_terms`, `segment_bytes`, `compaction_count`, `reload_count`, `access_method` (`'bm25'` or `'trigram'`).
