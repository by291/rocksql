# Native Full-Text Search (BM25 Inverted Index) & Hybrid Vector/Text Search (RRF) Design

**Date:** 2026-12-13  
**Status:** Ready for Approval (Builder-Reviewed)  
**Scope:** Native Okapi BM25 / BM25F inverted index engine (`USING bm25`), built-in Unicode/CJK + English tokenizers, Block-Max WAND Top-K execution, 3-way CBO integration, MVCC/RYOW/Zero-WAL/cold-reload lifecycle, and Reciprocal Rank Fusion (`rrf_score` / `rrf_score_weighted`) for hybrid Vector + Full-Text RAG search.

---

## 1. Intent & Goals

RockSQL already provides native PAX columnar storage and quantized HNSW vector search with 3-way CBO, online DDL, Zero-WAL crash recovery, and single-flight cold-index reload. To make RockSQL a complete single-node HTAP + AI/RAG database engine, this feature adds native full-text search with true Okapi BM25/BM25F relevance ranking and seamless hybrid Vector + Text search.

### Goals
1. **Modern BM25 / BM25F SQL Surface**:
   - `CREATE INDEX idx ON tbl USING bm25 (col1 [, col2 ...]) WITH (tokenizer = 'standard'|'english'|'simple', k1 = 1.2, b = 0.75, weights = '2.0,1.0')` (supports 1 to 8 `TEXT`/`VARCHAR` columns).
   - Operators & scalar functions: `col @@@ 'query'` (syntactic sugar for `bm25_match(col, 'query')`), `bm25_match(c1 [, ...], 'query')`, `bm25_score(c1 [, ...], 'query')`, `bm25_snippet(text, 'query' [, max_chars [, pre_tag, post_tag]])`, `rrf_score(rank1, rank2 [, k])`, and `rrf_score_weighted(rank1, w1, rank2, w2 [, k])`.
2. **Zero-Dependency Multilingual Tokenization**:
   - Built-in UTF-8 tokenizer supporting mixed English + CJK (`'standard'` default with CJK unigram+bigram indexing and bigram-precision querying), English Porter stemming + stopwords (`'english'`), and literal ASCII lowercase (`'simple'`).
3. **High-Performance Block-Max WAND Inverted Engine**:
   - Immutable block-compressed sidecar `.bm25` segments (128-doc blocks with per-block `max_tf` / `min_dl` upper bounds) delivering Block-Max WAND Top-K early termination without decoding skipped blocks or touching phrase positions on non-phrase queries.
4. **Full Reuse of RockSQL Sidecar & HTAP Infrastructure**:
   - Reuses `PrebuiltSidecarBackfill`, `ChangeStream` Dekker fence, `ForEachRawDataDeltaInRange` Zero-WAL tail replay, `DeferredDropQueue` crash-safe reclamation, `CooperativeScheduler` (`L1_INTERACTIVE` sync/reload, `L2_OLAP` compaction), `RootMemoryPool` budget governance, and single-flight cold-index reload.
5. **Strict Correctness & Plan Invariance**:
   - Full MVCC visibility (`REPEATABLE READ`, `READ COMMITTED`, `SERIALIZABLE` SSI prefix lock), Read-Your-Own-Writes (`INSERT`/`UPDATE`/`DELETE`/`SET NULL`/`ROLLBACK`), exact tokenizer & boolean match parity across `Bm25IndexScan`, `B-Tree + Filter`, and `SeqScan`, and exact non-match padding when `ORDER BY bm25_score(...) DESC LIMIT K` has no `WHERE ... @@@ ...`.

### Non-Goals / Anti-Goals
- **No legacy PostgreSQL `tsvector` / `tsquery` / `@@` / `ts_rank` type system**: Keeps the type system clean and focused on true BM25F (legacy sugar can always be layered later without altering the engine).
- **No synchronous RocksDB posting writes on OLTP commit**: Never inflate OLTP commit write amplification with hundreds of synchronous per-term RocksDB keys.
- **No external dictionary/ICU/NLP library dependencies**: Zero new `vcpkg.json` dependencies.
- **No module dependency cycles**: Strictly isolated `src/text_index/` module enforced by `scripts/check_layer_deps.py` (Rule 3d + Rule 3e).

---

## 2. Approaches Considered

### Approach A (Selected): Sidecar Immutable Inverted Segments + Block-Max WAND + `ChangeStream` Delta
Mirror `src/vector_index/` and `src/columnar/`: persist immutable block-compressed inverted segments (`<data_dir>/text_index/t_<artifact_id>/seg_<gen>.bm25` + atomic `manifest.bin`), buffer recent committed mutations in an in-memory multi-version `TextDeltaStore` driven by `ChangeStream`, merge compact segments asynchronously on `CooperativeScheduler` (`L2_OLAP`), and serve Top-K queries via Block-Max WAND + batched RocksDB MVCC verification.
- **Trade-offs**: Requires implementing a compact binary inverted segment codec and Block-Max WAND scorer, but delivers zero OLTP commit write amplification, 10x–50x faster Top-K pruning on high-frequency terms, low resident memory, and 100% lifecycle reuse of RockSQL's proven sidecar architecture.

### Approach B (Rejected): Synchronous RocksDB `cf_index` Posting Keys
Store `(index_id, term, pk) -> tf` and `(index_id, pk) -> doc_len` directly in RocksDB `cf_index` inside each write transaction.
- **Why Rejected**: Updating a 150-word document synchronously writes 300+ RocksDB keys inside the OLTP commit path; RocksDB range scans cannot perform Block-Max WAND block skipping; maintaining exact global `(N, avgdl)` under concurrent writers creates a hot contention bottleneck.

---

## 3. SQL Surface, Catalog Metadata & Runtime GUC

### 3.1 `CREATE INDEX ... USING bm25`
- **Access Method**:
  - `IndexAccessMethod::BM25 = 2` (`src/catalog/catalog_types.hpp`), `IndexAccessMethodPb::INDEX_ACCESS_METHOD_BM25 = 2` (`src/catalog/proto/catalog.proto`), and `pg_catalog.pg_am` entry `bm25` with `kBm25AmOid = 601` (`src/catalog/pg_catalog_virtual.hpp`, `src/catalog/pg_catalog/static_tables.cpp`).
- **Parser & MDL (`src/parser/parse_ddl.cpp`, `src/server/mdl_extractor.cpp`)**:
  - Upgrade `parse_ddl.cpp` from 2-way (`btree | hnsw`) to 3-way (`btree | hnsw | bm25`), allowing `WITH (...)` options on `bm25`, rejecting operator classes and `DESC` ordering on `bm25` index columns with `FEATURE_NOT_SUPPORTED`.
  - Update `src/server/mdl_extractor.cpp` so `CREATE INDEX ... USING bm25` acquires `SHARE_UPDATE_EXCLUSIVE` (non-blocking concurrent OLTP DML, identical to `hnsw`).
- **DDL Constraints (`src/binder/bind_ddl.cpp`, `src/catalog/catalog_ddl_index_seq.cpp`)**:
  - Online non-blocking autocommit-only DDL (rejects explicit transaction blocks with `25001 ACTIVE_SQL_TRANSACTION` and `CREATE UNIQUE INDEX ... USING bm25` with `0A000 FEATURE_NOT_SUPPORTED`).
  - Accepts `1..8` non-duplicate `TEXT`/`VARCHAR` columns.
  - Rejects creating a second BM25 index on the **exact same ordered column list** with a **different `tokenizer`** (`FEATURE_NOT_SUPPORTED`), guaranteeing unambiguous tokenizer resolution for plan invariance.
- **`WITH (...)` Options** (case-insensitive, parsed in `src/binder/bind_ddl.cpp`):
  - `tokenizer`: `'standard'` (default, alias `'unicode'`), `'english'` (alias `'en'`), `'simple'` -> `TextTokenizerKind`.
  - `k1`: finite float in `[0.0, 10.0]` (default `1.2`).
  - `b`: finite float in `[0.0, 1.0]` (default `0.75`).
  - `weights`: comma-separated finite positive floats matching column count, each in `(0.0, 100.0]` (default all `1.0`; e.g., `weights = '2.0,1.0'`).
- **Catalog Struct & Protobuf**:
  ```cpp
  enum class TextTokenizerKind : uint8_t {
    STANDARD = 0,
    ENGLISH = 1,
    SIMPLE = 2,
  };

  struct Bm25IndexSpec {
    TextTokenizerKind tokenizer = TextTokenizerKind::STANDARD;
    float k1 = 1.2f;
    float b = 0.75f;
    std::vector<float> field_weights;  // size == key_columns.size()
    uint64_t artifact_id = 0;

    bool operator==(const Bm25IndexSpec&) const = default;
  };
  ```
  - Persisted as `Bm25IndexSpecPb bm25_spec = 12;` on `IndexCatalogEntryPb` in `src/catalog/proto/catalog.proto` (100% backward compatible with existing catalog entries).
  - `IndexCatalogEntry::IsBm25()` returns `access_method == IndexAccessMethod::BM25 && bm25_spec.has_value()`.
- **Full DDL & Rewrite Lifecycle Touchpoints**:
  - `src/catalog/catalog_codec.cpp`: 3-way access method encode/decode + strict `bm25_spec` bounds validation on deserialize.
  - `src/catalog/catalog_store.cpp`: startup recovery of `next_columnar_replica_id_` includes `idx.bm25_spec->artifact_id` and `drop_queue_->MaxTextArtifactId()` to prevent artifact ID collisions after crash recovery.
  - `src/catalog/deferred_drop_queue.{hpp,cpp}`: add `retired_text_artifact_ids`, `SetTextIndexDropCallback`, and `MaxTextArtifactId()` for crash-safe `t_<artifact_id>` directory reclamation.
  - `src/txn/txn_ddl_journal.hpp`, `src/txn/txn_manager.hpp`, `src/txn/txn_commit_barrier.cpp`: add `TextIndexDdlOp` (with savepoint truncation) and `PostCommitTextDdlCallback` mirroring `VectorIndexDdlOp`.
  - `src/ddl/ddl_context.hpp`, `src/ddl/ddl_executor.cpp`, `src/server/session_utility.cpp`: add `SidecarBackfillKind::TEXT_INDEX` and `TextIndexManager*` for online pre-build + post-commit activation.
  - `src/catalog/catalog_ddl_index_seq.cpp`, `src/catalog/catalog_ddl_table.cpp`, `src/ddl/alter_table_columns.cpp`, `src/ddl/alter_table_rewrite.cpp`:
    - Skip `cf_index` backfill/delete-range for `BM25`; retire `artifact_id` on `DROP INDEX`, `DROP TABLE`, `TRUNCATE`, `DROP COLUMN CASCADE`, and full-table rewrites (rotating to a fresh `AllocateSidecarArtifactId()` on rewrites/truncates).
    - O(1) `ALTER TABLE DROP COLUMN` of a non-indexed preceding column shifts `IndexColumnDef::col_idx` and calls `TextIndex::RefreshTable(...)`.
    - `ALTER COLUMN ... TYPE` on a BM25-indexed column rejects non-`TEXT`/`VARCHAR` type changes cleanly (`FEATURE_NOT_SUPPORTED`).

### 3.2 Operators & Built-In Functions (`src/function/builtins/fulltext.cpp`)
- **Operator `@@@`**:
  - `libpg_query` lexes `@@@` as a standard `AEXPR_OP` at PostgreSQL's generic operator precedence (tighter than `=`, `NOT`, `AND`, `OR`; looser than `+`, `-`, `*`, `/`), so `WHERE body @@@ 'q' AND tenant_id = 1` parses as `(body @@@ 'q') AND (tenant_id = 1)`.
  - Parsed in `src/parser/parse_expr.cpp` as `ast::BinaryOp::TEXT_BM25_MATCH`, bound in `src/binder/bind_expr_ops.cpp` directly to `bm25_match(lhs, rhs)` with `PropagateParamType(..., TypeId::TEXT, ctx.params)` so parameterized `WHERE body @@@ $1` infers `TEXT` cleanly over PG wire protocol.
- **`bm25_match(c1 [, c2 ... c8], query)`** (`min_args = 2, max_args = 9`, `IMMUTABLE`, returns `BOOLEAN`):
  - Returns `NULL` if `query` is `NULL`; returns `false` if all text columns are `NULL` or `query` yields zero positive clauses.
  - **Tokenizer Plan-Invariance Mechanism**:
    - An internal, parser-hidden helper `__bm25_match_tok(c1 [, ...], query, tok_id_int4)` (matching `__array_subscript` in `ScalarFunction`) executes with explicit `TextTokenizerKind`.
    - During physical lowering (`LowerBoundExprToPhysical` / `LowerGetLeaf` / `TryBuildBm25*Candidate`), whenever a table has a BM25 index matching the exact `(c1, ..., cF)` column list, any residual/fallback `bm25_match(c1, ..., query)` expression is lowered to `__bm25_match_tok(c1, ..., query, index.bm25_spec->tokenizer)`.
    - Guarantee: With `tokenizer = 'english'` or `'simple'`, `SeqScan`, `B-Tree IndexScan + PhysicalFilter`, and `Bm25IndexScan` **always** tokenize identically and return the **exact same matching row set**! (`PlanCacheManager` already invalidates cached plans on `CREATE/DROP INDEX` via `schema_epoch`.)
- **`bm25_score(c1 [, c2 ... c8], query)`** (`min_args = 2, max_args = 9`, `STABLE`, returns `FLOAT8`):
  - Returns `NULL` if `query` is `NULL`; `0.0` if no match.
  - Inside `PhysicalBm25IndexScan`: projected directly from the index's true corpus-wide Okapi BM25F score (`emit_score_col = true`), including recursive substitution inside compound expressions (e.g., `ROUND(bm25_score(body, 'q')::numeric, 4)` or `bm25_score(body, 'q') * 2.0`).
  - Standalone fallback (tables with no BM25 index or non-BM25 scan plans): evaluates deterministic single-doc BM25F (`k1 = 1.2, b = 0.75, IDF = ln(2.0), avgdl = max(1.0, dl)`), returning `0.0` for non-matches and strictly positive scores monotonic in term frequency.
  - Note: Marked `FunctionVolatility::STABLE` so all-literal calls are not folded away during stateless RBO while remaining cacheable in Generic Plans and CSE-eligible.
- **`bm25_snippet(text, query [, max_chars [, pre_tag, post_tag]])`** (`min_args = 2, max_args = 5`, `IMMUTABLE`, returns `TEXT`):
  - Locates the highest-density matching window (default `max_chars = 160`, `pre_tag = "<b>"`, `post_tag = "</b>"`), preserves valid UTF-8 codepoint boundaries, and wraps matched tokens with `...` ellipsis when truncated.
- **`rrf_score(rank1, rank2 [, k])`** (`min_args = 2, max_args = 3`, `IMMUTABLE`, returns `FLOAT8`) & **`rrf_score_weighted(rank1, w1, rank2, w2 [, k])`** (`min_args = 4, max_args = 5`, `IMMUTABLE`, returns `FLOAT8`):
  - Default `k = 60.0` (must be `> 0.0`, else `22023 INVALID_PARAMETER_VALUE`).
  - `NULL` rank contributes `0.0` (so `FULL OUTER JOIN` rows present in only Vector or only BM25 still score cleanly); non-NULL rank `< 1` raises `22023`.
  - Formula:
    $$\text{rrf\_score}(r_1, r_2, k) = \frac{\mathbb{1}_{r_1 \neq \text{NULL}}}{k + r_1} + \frac{\mathbb{1}_{r_2 \neq \text{NULL}}}{k + r_2}$$
    $$\text{rrf\_score\_weighted}(r_1, w_1, r_2, w_2, k) = \frac{w_1 \cdot \mathbb{1}_{r_1 \neq \text{NULL}}}{k + r_1} + \frac{w_2 \cdot \mathbb{1}_{r_2 \neq \text{NULL}}}{k + r_2}$$

### 3.3 `pg_catalog`, `EXPLAIN` & Runtime GUC
- `pg_get_indexdef` (`src/catalog/pg_catalog/pg_formatters.cpp`): emits `CREATE INDEX <idx> ON <schema>.<tbl> USING bm25 (<cols>) WITH (tokenizer='<name>', k1=<val>, b=<val>[, weights='<w1,...>'])`.
- `pg_class.reloptions` (`src/catalog/pg_catalog/live_tables.cpp`): 3-way `am_oid` (`kBtreeAmOid` / `kHnswAmOid` / `kBm25AmOid`) and `reloptions` array for `bm25`.
- New live telemetry view `pg_catalog.rocksql_text_indexes` (21 columns, backed by `TextIndexTelemetryRow` on `EngineTelemetryProvider`):
  `table_id, index_id, schema_name, table_name, index_name, artifact_id, state, tokenizer, k1, b, num_fields, applied_ts, visible_ts, lag_ts, live_docs, deleted_docs, delta_docs, total_terms, index_bytes, compaction_count, reload_count`.
- `pg_catalog.rocksql_memory_pools`: exposes new `text_index` tier (`MemoryPoolKind::TEXT_INDEX = 9`).
- Runtime GUC (outside `OptimizerConfig`): `bm25.catchup_timeout_ms` (`uint64_t`, default `200`, range `[0, 60000]`).
- `EXPLAIN` (`src/plan/explain.cpp`):
  - `Bm25IndexScan on <tbl> using <idx> (tokenizer=<tok>, cols=<...>, [limit=K, offset=O, ]emit_score=true|false[, filter=...])`
  - `EXPLAIN (ANALYZE)` telemetry line: `(bm25: blocks_visited=..., blocks_skipped=..., docs_scored=..., delta_scanned=..., mvcc_filtered=..., filter_rejected=..., [fallback=exact])`.

---

## 4. Multilingual Tokenizer & Search Query Engine (`src/common/types/`)

Placed inside `src/common/types/` (tier 2 of the 5-tier acyclic `common/` firewall) so `function/`, `text_index/`, `execution/`, and unit tests share one exact implementation with zero drift.

### 4.1 `text_tokenizer.{hpp,cpp}`
- **UTF-8 Decoding**: Strict, non-crashing UTF-8 codepoint iterator skipping malformed byte sequences safely, tracking byte offsets `[start_byte, end_byte)` for `bm25_snippet` highlighting.
- **Tokenization Modes**:
  1. **`STANDARD` (default)**:
     - ASCII letters folded to lowercase (`A-Z -> a-z`); contiguous ASCII/Unicode alphanumeric runs emitted as one token (max token length 64 bytes).
     - **CJK Codepoint Ranges** (Han Unified Ideographs `U+4E00..U+9FFF`, Ext A `U+3400..U+4DBF`, Hiragana `U+3040..U+309F`, Katakana `U+30A0..U+30FF`, Hangul Syllables `U+AC00..U+D7AF`):
       - **Index mode**: For a contiguous CJK run $c_0 c_1 \dots c_{L-1}$ starting at token position $p$, emit unigram $c_i$ at position $p + i$ for all $0 \le i < L$, AND bigram $c_i c_{i+1}$ at position $p + i$ for all $0 \le i < L - 1$. Advance $p$ by $L$.
       - **Query mode**: If $L = 1$, emit unigram $c_0$ at $p$; if $L \ge 2$, emit bigrams $c_i c_{i+1}$ at $p + i$ for $0 \le i < L - 1$.
       - Guarantee: 1-char CJK queries (`"猫"`) recall cleanly, 2+ char queries (`"向量检索"`) have zero single-char false positives, and CJK phrase matching works via consecutive positions `p, p+1, ...`.
  2. **`ENGLISH`**:
     - `STANDARD` tokenization + built-in ~40-word English stopword list (`a, an, and, are, as, at, be, but, by, for, if, in, into, is, it, no, not, of, on, or, such, that, the, their, then, there, these, they, this, to, was, will, with`) + lightweight built-in Porter suffix stemmer (`ing`, `ed`, `es`, `s`, `ies -> y`, `ational -> ate`, `ization -> ize`, etc. on ASCII words len >= 3).
  3. **`SIMPLE`**:
     - ASCII lowercase + split strictly on whitespace and ASCII punctuation (no stemming, no stopwords, no CJK bigrams).
- **Multi-Column Position Gap**:
  - When tokenizing fields $0, 1, \dots, F-1$ of a row, advance `base_pos` by `+1024` between fields so phrase queries (`"a b"`) never falsely match across field boundaries.

### 4.2 `text_query.{hpp,cpp}`
- **Parsed Representation (`ParsedBm25Query`)**:
  ```cpp
  struct Bm25PhraseClause {
    std::vector<std::string> terms;  // tokenized consecutive terms (>= 2)
    bool required = false;
    bool negated = false;
  };

  struct Bm25TermClause {
    std::string term;
    bool required = false;  // from `+term` or `AND`
    bool negated = false;   // from `-term` or `NOT`
  };

  struct ParsedBm25Query {
    std::vector<Bm25TermClause> terms;
    std::vector<Bm25PhraseClause> phrases;
    // Deduplicated positive scoring terms across all non-negated term and
    // phrase clauses so WAND upper bounds and BM25F sums never double-count
    // repeated terms (e.g. `foo "foo bar"` or `"foo foo"`).
    std::vector<std::string> unique_positive_terms;
    bool has_positive_clause = false;
  };
  ```
- **Supported Syntax**:
  - Whitespace-separated terms default to `OR` (`rocksql vector search` -> any term matches; more matched terms score higher).
  - `AND` (uppercase keyword between clauses) marks both adjacent clauses `required = true`.
  - `OR` (uppercase keyword) keeps clauses optional.
  - `+term` / `+"phrase"` marks clause `required = true`.
  - `-term` / `-"phrase"` or `NOT term` marks clause `negated = true`.
  - `"quoted phrase"` tokenizes inside quotes; if >= 2 tokens, creates a `Bm25PhraseClause`; if 1 token, degrades to a `Bm25TermClause`. Unclosed quotes degrade safely to regular terms (never fails with syntax error on end-user search strings).
- **Semantics**:
  - A document matches iff: (a) `has_positive_clause` is true, (b) every `negated` clause is absent, (c) every `required` clause is present, and (d) if no clause is `required`, at least one optional positive clause is present.
  - Phrase matching validates consecutive positions `(p, p + 1, ..., p + k - 1)` in order, including repeated words like `"foo foo"` (requires two distinct positions `p` and `p + 1`).

---

## 5. Persistent `.bm25` Inverted Segment & Block-Max WAND Engine (`src/text_index/`)

### 5.1 Okapi BM25F Scoring Formula & Corpus Stats
For document $D$ with weighted term frequency $tf(t, D) = \sum_{f=0}^{F-1} w_f \cdot tf_f(t, D)$, weighted document length $dl(D) = \sum_{f=0}^{F-1} w_f \cdot len_f(D)$, live document count $N$, live average weighted length $\text{avgdl} = \max(1.0, \frac{1}{N}\sum dl)$, and live document frequency $df(t)$:
$$\text{IDF}(t) = \ln\left(1.0 + \frac{\max(0.0, N - df(t) + 0.5)}{df(t) + 0.5}\right)$$
$$\text{score}(t, D) = \text{IDF}(t) \cdot \frac{tf(t, D) \cdot (k_1 + 1.0)}{tf(t, D) + k_1 \cdot \left(1.0 - b + b \cdot \frac{dl(D)}{\text{avgdl}}\right)}$$
- Fixed-point posting storage: store `tf_x16 = round(clamp(tf * 16.0, 1.0, 1e9))` (`uint32_t`) so `tf = tf_x16 / 16.0f` handles integer and fractional weights compactly with varint compression.
- **Exact Multi-Version Corpus Stats (`EffectiveCorpusStats`)**:
  - `Bm25Segment` stores `live_docs`, `total_weighted_len`, and `term_dict[t].doc_freq` counting strictly `delete_ts == UINT64_MAX` documents (while posting blocks and `block_max_tf`/`block_min_dl` retain historical `delete_ts > safe_gc_ts` versions for `REPEATABLE READ`).
  - `Bm25Segment` maintains an in-memory `live_pk_to_doc_id_` map (rebuilt on load from `doc_table`, mirroring `HnswGraph::live_pk_to_node_`) plus a small `versioned_doc_ids_` list (historical versions with `delete_ts != UINT64_MAX`, empty once `safe_gc_ts` advances).
  - At query time (`read_ts`):
    1. Start from `(seg.live_docs, seg.total_weighted_len, seg.df[t])` for each `t` in `unique_positive_terms`.
    2. If `read_ts < seg.applied_ts`, adjust for any `doc_id` in `versioned_doc_ids_` whose visibility at `read_ts` differs from live (`insert_ts > read_ts` or `delete_ts > read_ts`).
    3. For every PK in `delta.superseded_pks` / `ryow.superseded_pks` that exists in `seg.live_pk_to_doc_id_` (and was visible in segment at `read_ts`), subtract `(1, seg.doc_len(doc_id), seg.DocHasTerm(doc_id, t))` (O(|Q|) binary search in posting block headers per superseded PK).
    4. Add live non-deleted visible docs from `TextDeltaStore` + `RYOW` to `(N, total_weighted_len, df[t])`.
    5. Clamp `N = max(1, N)`, `avgdl = max(1.0, total_weighted_len / N)`, `df[t] = min(df[t], N)`.
  - Guarantee: `IDF(t)` is always strictly positive (`>= ln(1 + 0.5 / (N + 0.5)) > 0`), and `REPEATABLE READ` / `UPDATE` / `DELETE` / `RYOW` scores match `ExecuteExactFallback()` cleanly!
- **Dynamic Per-Query Block-Max Upper Bound**:
  - `Bm25SearchCursor` computes `term_upper_bound(t)` and `block_ub(t, B)` **dynamically per query** from `(effective_N, effective_avgdl, effective_df[t])` using the block's raw `(block_max_tf, block_min_dl)`:
    $$\text{block\_ub}(t, B) = \text{IDF}_{\text{eff}}(t) \cdot \frac{\text{block\_max\_tf} \cdot (k_1 + 1.0)}{\text{block\_max\_tf} + k_1 \cdot \left(1.0 - b + b \cdot \frac{\text{block\_min\_dl}}{\text{avgdl}_{\text{eff}}}\right)}$$
  - Never caches segment-time scores; remains provably admissible even when `avgdl` or `df[t]` shifts after delta/RYOW writes.

### 5.2 Binary Disk Format (`src/text_index/bm25_format.{hpp,cpp}`)
Stored under `<data_dir>/text_index/t_<artifact_id>/`:
- **`seg_<gen>.bm25`**:
  - **80-byte little-endian header**:
    - `[0..8)` magic `"RSQBM251"`
    - `[8..12)` `format_version` (`u32 = 1`)
    - `[12]` `tokenizer` (`u8`)
    - `[13]` `num_fields` (`u8`, `1..8`)
    - `[14..16)` reserved (`u16 = 0`)
    - `[16..20)` `k1` (`float32`)
    - `[20..24)` `b` (`float32`)
    - `[24..32)` `num_docs` (`u64`)
    - `[32..40)` `live_docs` (`u64`)
    - `[40..48)` `total_weighted_len` (`float64`)
    - `[48..56)` `applied_ts` (`u64`)
    - `[56..64)` `artifact_id` (`u64`)
    - `[64..72)` `payload_bytes` (`u64`)
    - `[72..80)` `checksum_xxh3` over `header[0..72) + payload`
  - **Payload sections**:
    1. `field_weights`: `num_fields * float32`
    2. `doc_table`: `num_docs` records (`weighted_doc_len` f32, `insert_ts` u64, `delete_ts` u64, `pk_len` u32 + `pk_bytes`)
    3. `term_dict`: `num_terms` sorted entries (`term_len` u32 + `term_bytes`, `doc_freq` u32, `max_tf` f32, `min_dl` f32, `block_offset` u64, `num_blocks` u32)
    4. `posting_blocks`: contiguous sequence of 128-doc blocks:
       - Block header: `last_doc_id` (u32), `doc_count` (u16), `block_max_tf` (f32), `block_min_dl` (f32), `posting_bytes` (u32), `pos_bytes` (u32)
       - Posting payload: delta-varint `doc_id`s + varint `tf_x16`s
       - Position payload: per-doc varint `pos_count` + delta-varint positions (skipped in O(1) via `pos_bytes` for non-phrase queries!)
- **`manifest.bin`** (fixed 72-byte atomic descriptor via `WriteFileAtomically`):
  - magic `"RSQTMAN1"`, `version = 1`, `tokenizer`, `num_fields`, `k1`, `b`, `artifact_id`, `active_gen`, `applied_ts`, `min_visible_snapshot_ts`, `checksum_xxh3`.

### 5.3 Block-Max WAND & Iterative Filtered Cursor (`Bm25SearchCursor`)
- Operates lock-free on an immutable `std::shared_ptr<const Bm25Segment>` snapshot + MVCC `read_ts`.
- **Two Modes**:
  1. **Top-K Scored Mode (`ordered_by_score = true`)**:
     - Builds strictly **one** posting cursor per deduplicated term in `unique_positive_terms` (plus separate auxiliary cursors for negated terms, strictly excluded from WAND upper-bound sums).
     - Maintains dynamic `min_score_threshold_` (initially `0.0`, updated via `UpdateMinScoreThreshold(double kth_verified_score)` strictly once `accepted.size() >= limit + offset`, tracking the **`(limit + offset)`-th** verified score).
     - **Tie-Break-Safe Block-Max WAND**:
       - Sorts active positive cursors by current `doc_id`.
       - Finds pivot term whose cumulative `term_upper_bound` is strictly `>= min_score_threshold_` (skips blocks strictly `< min_score_threshold_` so equal-score ties with smaller `logical_pk` are never pruned, preserving deterministic tie-break parity with `ExecuteExactFallback`!).
       - Checks tighter block-level bound sum (`block_max_score` at pivot `doc_id`): if strictly `< min_score_threshold_`, advances leading cursor past `min(block_end_doc_id)` (`blocks_skipped++`) without decoding that block!
       - When aligned on candidate `doc_id`: checks `doc_mvcc[doc_id].VisibleAt(read_ts)`, verifies required/negated/phrase clauses (decoding positions lazily only on matched docs!), computes exact BM25F score using `EffectiveCorpusStats`, and yields candidates in batches.
       - `TextDeltaStore` and `RYOW` candidates are scored independently outside segment WAND skipping so updated docs with higher scores are never missed.
  2. **Unordered Filter Mode (`ordered_by_score = false`)**:
     - Streams all matching MVCC-visible `logical_pk`s in ascending `doc_id` order in batches (zero WAND heap overhead).

---

## 6. Sidecar Lifecycle, Multi-Version Delta, Memory Governance & Cold Reload

`src/text_index/` mirrors `src/vector_index/` directly with all concurrency invariants baked in from day 1:

1. **`TextDeltaStore` (`src/text_index/text_delta_store.{hpp,cpp}`)**:
   - Multi-version per-PK chains (`insert_ts` descending) storing tokenized per-term `tf_x16`, positions (for phrase matching), `weighted_doc_len`, and `is_delete`/`is_all_null` flags.
   - Tracks `EstimatedMemoryBytes()`, supports `ResolveVisible(pk, read_ts)`, `CollectVisibleMatches(read_ts, parsed_query, effective_stats, ...)`, and `PruneAtOrBelow(compact_ts)`.
2. **`TextIndex` (`src/text_index/text_index.{hpp,cpp}`)**:
   - State machine: `READY`, `RESYNCING`, `EVICTED`, `RELOADING`, `DROPPING`.
   - Strict lock ordering: `sync_mu_ -> mu_ -> wait_mu_` (never reversed, never held across disk I/O or segment builds).
   - `EvictFromMemory()` acquires `mu_` BEFORE CASing state, refuses to clobber `DROPPING` or `RELOADING`, and clears `segment_`/`delta_` atomically under `mu_`.
   - `InstallReloadedSegment()` and `InstallResyncedSegment()` use atomic CAS (`RELOADING -> READY` / non-`DROPPING -> READY`) so concurrent `DROP INDEX` / `Stop()` can never be resurrected, releasing 100% of reserved bytes on abort.
   - `CompactAndCheckpoint(safe_gc_ts, force)`: builds a clean compacted `Bm25Segment` off-lock (retaining strictly `delete_ts > safe_gc_ts` docs and folding all delta versions `<= compact_ts`), writes `seg_<next_gen>.bm25` + atomic `manifest.bin`, swaps under `mu_`, prunes `delta_ <= compact_ts`, and unlinks `seg_<old_gen>.bm25` even if budget pressure forces immediate eviction.
3. **`TextIndexManager` (`src/text_index/text_index_manager.{hpp,cpp}`)**:
   - Registered on `Database` and `ExecContext::EngineServices` (`text_index_manager`), wired into `Catalog::SetTelemetryProvider` (`GetTextIndexStats()`), `DeferredDropQueue::SetTextIndexDropCallback`, **`Database::RunGcPass` (`src/server/database.cpp`)** GC watermark coordination (`MinDurableAppliedTs()`), `VACUUM`, and `Database::Close`.
   - **Memory Governance (`src/common/memory_pool.{hpp,cpp}`, `src/common/base/config.hpp`)**:
     - Add `MemoryPoolKind::TEXT_INDEX = 9`, `DbConfig::text_index_memory_budget_bytes`, `SetTextIndexMemoryBudget`, `TextIndexLimitBytes`, `ReserveTextIndex`, `ReleaseTextIndex`.
     - **Anti-Starvation Default**: When explicit budgets are `0` and `global_limit_ > 0`, default BOTH `VectorIndexLimitBytes()` and `TextIndexLimitBytes()` to **`25%` of `OlapCapBytes()`** (50% combined sidecar ceiling) so hybrid Vector + BM25 RAG workloads never starve `OLAP_SPILLABLE` / `NON_SPILLABLE` joins or aggregations!
     - Account `text_index_bytes_` in `ComputeArbitratedBudget`'s `non_spill_pressure`, exclude `TEXT_INDEX` from `QueryCurrentBytes()`, and expose `"text_index"` in `SnapshotTiers()` / `pg_catalog.rocksql_memory_pools`.
   - **LRU Eviction**: `TryReserveWithLruEviction` uses `try_to_lock` on `cand->sync_mutex()` before checkpointing + evicting + closing subscription (never races with `CompactAndCheckpoint` or `ReloadOneIndex`).
   - **Single-Flight Cold Reload**: `WaitForVisibleTs` triggers `TriggerReloadIfEvicted` (`EVICTED -> RELOADING` CAS) on `CooperativeScheduler` (`L1_INTERACTIVE`), Dekker-fences `ChangeStream::Subscribe` (verifying `new_sub.is_open()`), loads `seg_<gen>.bm25` or rebuilds from RocksDB if history pruned/corrupt, replays `(applied_ts, recovered_ts]` into local `TextDeltaStore` BEFORE reserving, enforces anti-thrash budget cap (`seg_bytes + delta_bytes > limit` aborts with 1s backoff without evicting siblings), and installs atomically.
   - **`SyncOneIndex` TOCTOU guard**: Re-checks `idx->state() == EVICTED` inside `sync_mutex()` before closing `subscription()`.
   - **Zero-WAL Startup Recovery (`RecoverOnOpen`)**: Cleans stray `.tmp*` and orphaned `t_<id>` dirs, validates `manifest.bin` + `seg_<gen>.bm25` checksums & metadata, replays `(applied_ts, recovered_ts]` via `ForEachRawDataDeltaInRange`, or rebuilds cleanly if history pruned/corrupt.

---

## 7. Optimizer 3-Way CBO, Plan Cache, AQE & Execution (`PhysicalBm25IndexScan`)

### 7.1 Physical Plan Node (`src/plan/physical_plan.hpp`)
`PhysicalPlanKind::BM25_INDEX_SCAN` -> `PhysicalBm25IndexScanNode`:
- Carries `table`, `index` (`IndexCatalogEntry`), `query_expr` (`std::unique_ptr<PhysicalExpr>`), `projected_col_indices`, `emit_score_col` (`bool`), `ordered_by_score` (`bool`), `require_match` (`bool`), `limit`, `offset`, `residual_filter`, `filter_selectivity`.
- **Mandatory Integration Touchpoints**:
  - `ForEachPhysicalNodeExpr` (`src/plan/physical_plan.hpp`): visit `query_expr` and `residual_filter`.
  - `PlanCacheManager` (`src/server/plan_cache_manager.cpp`): handle `BM25_INDEX_SCAN` in `CollectPlanMaxIndexCreatedCommitTs` (MVCC `created_commit_ts` safety!) and `ComputePhysicalPlanShapeHash`.
  - `AqeSafetyGates` (`src/execution/aqe_safety_gates.cpp`): handle `BM25_INDEX_SCAN` in `IsSubtreeSafeForEmptyBuildSkip`.
  - `PhysicalOptimizer::MarkSubtreePreserveOrder` (`src/optimizer/physical/physical_optimizer.cpp`), `PipelineBuilder` (`src/execution/pipeline_builder*.cpp`), and `Explain` (`src/plan/explain.cpp`).

### 7.2 Optimizer Candidate Synthesis & 3-Way CBO (`src/optimizer/physical/physical_scan_candidates.cpp`, `src/optimizer/cbo/cost_model_physical.cpp`)
1. **Top-K Scored Pattern (`TryBuildBm25TopKCandidate`)**:
   - Matches `LogicalLimit( [StripProjection(] LogicalSort(ORDER BY bm25_score(cols..., q) DESC) ( [Projection(] [Filter*(] LogicalGet ) ) ) )` with `const_limit > 0`, `const_offset >= 0`, `order_by.size() == 1 && is_desc == true`, and `!BoundExprHasLocalColumnRef(*q) && !BoundExprHasVolatileOrSubquery(*q)`.
   - Verifies an MVCC-visible (`created_commit_ts <= snapshot_read_ts`) BM25 index whose `key_columns` match `cols...` in exact order.
   - Absorbs any matching `WHERE bm25_match(cols..., q)` / `col @@@ q` conjunct, setting `require_match = true` (or `require_match = false` when no such conjunct was present!).
   - Recursively substitutes **any nested sub-expression** matching `bm25_score(cols..., q)` in the outer projection with `PhysicalColumnRefExpr(score_col_slot)` and sets `emit_score_col = true`.
   - Competes in **3-way CBO** against `B-Tree IndexScan + TopN` and `SeqScan/ColumnarScan + TopN`. (Note: if a selective B-Tree plan wins CBO over BM25 on a query without `Bm25IndexScan`, any residual `bm25_match` still runs with the resolved index tokenizer via `__bm25_match_tok`, while standalone `bm25_score` uses its documented single-doc fallback.)
2. **Unordered Filter Pattern (`LowerGetLeaf`)**:
   - Inside `LowerGetLeaf` (`src/optimizer/physical/physical_scan_candidates.cpp`), if a `WHERE` conjunct is `col @@@ q` or `bm25_match(cols..., q)` matching an MVCC-visible BM25 index, synthesizes `PhysicalBm25IndexScanNode(ordered_by_score = false, require_match = true)` (supporting `zero_output_cols` for `SELECT COUNT(*) WHERE body @@@ 'q'`!) and competes it against `SeqScan` / `ColumnarScan` / `B-Tree IndexScan`.
   - Rewrites any non-absorbed `bm25_match` residual filter on other scan paths to `__bm25_match_tok(..., idx.tokenizer)` for strict boolean plan invariance.
3. **CBO Cost Model (`CostModel::EstimateBm25IndexScanCost`)**:
   - Estimates `filter_selectivity` strictly over the **remaining `residual_filter`** (excluding the absorbed `bm25_match` conjunct so text selectivity is never double-counted!).
   - Estimates `est_matches = max(1.0, table_rows * 0.05)`.
   - Top-K (`ordered_by_score = true`): prices Block-Max WAND (`scored_docs = min(est_matches, max(k * 4.0, sqrt(est_matches)) / residual_sel)`) + batched MVCC row lookups (`verify_lookups = min(est_matches, max(k * 1.5, 32.0) / residual_sel) * random_page_cost`).
   - Unordered Filter (`ordered_by_score = false`): `index_seek_cost + est_matches * (cpu_tuple_cost + random_page_cost * 0.5)`.

### 7.3 Execution Operator (`src/execution/operators/bm25_index_scan.cpp`)
- Evaluates `query_expr` once:
  - If `query IS NULL` or `!parsed.has_positive_clause`:
    - When `require_match == true`: returns **0 rows** immediately.
    - When `require_match == false`: delegates directly to `ExecuteExactFallback` (returning `limit` rows with `score = NULL` or `0.0`, preserving 100% SQL parity with `SeqScan + TopN`!).
- Acquires `SERIALIZABLE` prefix SIRead lock if isolation is `SERIALIZABLE`.
- Checks `eff_storage_id == table_->effective_storage_id()` and waits for `TextIndexManager::WaitForVisibleTs(index_id, artifact_id, read_ts, bm25_catchup_timeout_ms)` (triggering single-flight cold reload if `EVICTED`).
- On any fallback condition (evicted over budget, catch-up timeout, older snapshot `read_ts < min_visible_snapshot_ts`, pre-TRUNCATE snapshot): executes `ExecuteExactFallback()` (single-pass table scan collecting exact snapshot corpus stats + matching rows, then exact Okapi BM25F scoring + non-match padding if `!require_match` + Top-K).
- Normal indexed path:
  - Builds O(W) RYOW overlay only when `txn_->HasWritesInPrefix(tbl_prefix)` is true.
  - Computes `EffectiveCorpusStats` from segment + visible delta + RYOW.
  - Iteratively pulls candidate batches from `Bm25SearchCursor` + `TextDeltaStore` + RYOW, deduplicates superseded PKs, verifies live MVCC rows via batched `txn_->MultiGet` (skipping row decode when `zero_output_cols`!), evaluates `residual_filter`, and once `accepted.size() >= limit + offset` updates `cursor.UpdateMinScoreThreshold(kth_verified_score)` for live Block-Max WAND pruning.
  - **Non-match padding guard (`!require_match && accepted.size() < limit + offset`)**: transparently falls back to `ExecuteExactFallback` so `ORDER BY bm25_score(...) DESC LIMIT K` without `WHERE ... @@@ ...` always returns `K` rows identically to `SeqScan + TopN`!

### 7.4 Hybrid Vector + Full-Text RRF Query Shape
Because `ROW_NUMBER() OVER (...)` introduces a `LogicalWindow` node between `LogicalSort` and `LogicalGet`, hybrid RRF queries should rank each leg's Top-K subquery in an outer CTE layer so **both** `VectorIndexScan` and `Bm25IndexScan` fire directly:
```sql
WITH vec_top AS (
  SELECT id FROM docs ORDER BY emb <=> '[...]' LIMIT 20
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

---

## 8. Module Boundaries & Compile-Firewall Rules

- `src/common/types/text_tokenizer.{hpp,cpp}` & `src/common/types/text_query.{hpp,cpp}` -> `rocksql_common` (tier 2 `types/`, zero upward includes).
- `src/text_index/{bm25_segment,bm25_format,text_delta_store,text_index,text_index_manager}.{hpp,cpp}` -> `rocksql_execution` (same static library as `src/vector_index/`).
- `scripts/check_layer_deps.py`:
  - Update **Rule 3d** (`src/vector_index/` also forbids `text_index`).
  - Add **Rule 3e**: `src/text_index/` must have ZERO transitive includes from `execution/`, `optimizer/`, `parser/`, `binder/`, `ddl/`, `server/`, `columnar/`, `vector_index/`, `function/`, `storage/rocks_engine.hpp`, `<rocksdb/...>`, or `<asio/...>`.
- `src/function/builtins/fulltext.cpp` -> `rocksql_core` (depends strictly on `common/types/text_{tokenizer,query}.hpp` and `function/`).
- `src/execution/operators/bm25_index_scan.{hpp,cpp}` -> `rocksql_execution`.

---

## 9. Verification Strategy

1. **Unit Tests**:
   - `tests/unit/text_tokenizer_query_test.cpp`: UTF-8 safety, ASCII/English Porter stemming + stopwords, CJK 1-char & 2+ char precision/recall, multi-column `+1024` phrase gap, `AND`/`OR`/`+`/`-`/`"phrase"`/`"foo foo"`/unclosed quotes, `bm25_snippet` UTF-8 boundary highlighting, `rrf_score` & `rrf_score_weighted` NULL/bounds checks.
   - `tests/unit/bm25_segment_test.cpp`: Exact Okapi BM25 & multi-column BM25F parity vs brute-force reference, Block-Max WAND `blocks_skipped > 0` + 100% Top-K parity including tied-score PK tie-breaks, MVCC visibility + `safe_gc_ts` compaction + `versioned_doc_ids_` stats adjustment, `.bm25` + `manifest.bin` round-trip & XXH3 corruption rejection, `TextDeltaStore` multi-version chains, and `TextIndex` eviction/reload/drop state invariants.
   - `tests/unit/bm25_optimizer_test.cpp`: 3-way CBO (`Bm25IndexScan` vs `B-Tree + TopN` vs `SeqScan + TopN`), unordered `WHERE body @@@ ...` + `COUNT(*)` (`zero_output_cols`), nested compound `bm25_score(...)` substitution, `require_match` flag, and MVCC `created_commit_ts` + `PlanCacheManager` gate.
2. **Integration & Concurrency Tests (`tests/integration/bm25_hybrid_search_integration_test.cpp`)**:
   - End-to-end single-column & multi-column weighted BM25F SQL parity (exact score, tie-breaks, and `!require_match` non-match padding vs exact fallback), mixed Chinese + English RAG corpus, `'english'` tokenizer parity between `Bm25IndexScan` and `B-Tree + Filter`/`SeqScan`, phrase/AND/NOT queries, `bm25_snippet`, `pg_get_indexdef`, `rocksql_text_indexes`.
   - Multi-version MVCC (`REPEATABLE READ` + `READ COMMITTED`), RYOW (`INSERT`/`UPDATE`/`DELETE`/`SET NULL`/`ROLLBACK`), online `CREATE INDEX ... USING bm25` under concurrent DML, `TRUNCATE` / `DROP INDEX` / `ALTER TABLE DROP COLUMN` / `ALTER COLUMN TYPE`.
   - 8-thread concurrent single-flight cold reload with post-eviction DML (`reload_count == 1`), anti-thrash budget cap protecting sibling resident indexes, and concurrent `DROP INDEX` during reload (zero leaked `TEXT_INDEX` bytes).
   - **Hybrid Vector (`SQ8` HNSW) + Full-Text (`BM25F`) RRF Search**: 2-level CTEs with `rrf_score` & `rrf_score_weighted` verifying BOTH `VectorIndexScan` and `Bm25IndexScan` fire in one query!
   - `SIGKILL` crash recovery (`sigkill_crash_recovery_test.cpp`) verifying Zero-WAL recovery of `USING bm25` indexes.
3. **Live E2E, Example & Micro-Benchmarks**:
   - Extend `tests/e2e/test_pg_ecosystem.py`: live `psql` (`\d+`, `\di+`) + `psycopg3` parameterized `@@@` / BM25F / Hybrid RRF queries over PG wire protocol.
   - Add `examples/10_hybrid_search_rag.sql` (`hybrid_rag` schema).
   - Add `benchmarks/micro/bench_bm25_search.cpp` measuring tokenization throughput, Block-Max WAND Top-K QPS & `blocks_skipped` ratio vs brute-force scan, and end-to-end Hybrid Vector + BM25 RRF latency.
4. **Full Gate**: `format-check`, `clang-tidy --warnings-as-errors='*'`, `scripts/check_layer_deps.py`, full `ctest -LE e2e`, `AsioServerTest`, live `pytest`, and whole-branch code review.
