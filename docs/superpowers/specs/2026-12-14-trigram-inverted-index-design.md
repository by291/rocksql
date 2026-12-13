# Native Trigram (`USING trigram`) Inverted Index Design

**Date:** 2026-12-14  
**Status:** Ready for User Approval (Builder Check Passed & Incorporated)  
**Scope:** Native Trigram / N-gram inverted index reusing and upgrading `src/text_index/`, accelerating `LIKE`, `ILIKE`, POSIX ERE regex (`~`, `~*`), and `pg_trgm`-compatible `similarity()` / `show_trgm()`.

---

## 1. Intent & Why

RockSQL currently accelerates leading-constant case-sensitive prefix `LIKE` (`col LIKE 'abc%'`) via B-tree range pushdown (`src/optimizer/physical/index_selection.cpp`), and compiles `LIKE`/`ILIKE` patterns per expression (`CompiledLikePattern`). However, real-world workloads rely heavily on:

- Substring / infix matching (`col LIKE '%error%'`, `col ILIKE '%timeout%'`)
- Suffix matching (`col LIKE '%.json'`, `col ILIKE '%@example.com'`)
- Multi-segment & disjunctive pattern matching (`col LIKE '%foo%bar%'`, `col LIKE '%a%' OR col LIKE '%b%'`)
- Case-insensitive prefix matching (`col ILIKE 'admin%'`)
- POSIX regular expression filtering (`col ~ 'err_[0-9]+_timeout'`, `col ~* 'order_(paid|shipped)'`)
- Chinese / CJK 2-character substring matching (`col LIKE '%北京%'`, `col LIKE '%订单%'`)
- Fuzzy similarity search (`WHERE similarity(col, 'rocksql') >= 0.3 ORDER BY similarity(col, 'rocksql') DESC LIMIT 10`)

None of these can use a B-tree index, forcing full table scans.

RockSQL already has a mature, MVCC-aware inverted index subsystem (`src/text_index/`) built for BM25/BM25F full-text search: immutable 128-doc delta-varint posting segments (`Bm25Segment`), multi-version `TextDeltaStore`, `ChangeStream` async sync, `RootMemoryPool::TEXT_INDEX` memory capping with LRU eviction and single-flight cold reload, online non-blocking `CREATE INDEX`, and transactional RYOW visibility.

This design adds a first-class **`USING trigram`** index access method that **reuses and upgrades** `src/text_index/` end-to-end — avoiding any parallel index manager or duplicated persistence/MVCC machinery — while upgrading the shared inverted segment cursor with **Leapfrog / Galloping posting-list intersection** (benefiting both Trigram AND queries and BM25 `+a +b` required-term queries).

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **First-class `CREATE INDEX ... USING trigram (col) [WITH (...)]`** with full online non-blocking DDL (`SHARE_UPDATE_EXCLUSIVE` MDL, snapshot pre-build, `ChangeStream` catch-up), `DROP INDEX`, `DROP TABLE`, `TRUNCATE`, `ALTER TABLE` (DROP COLUMN & full-table rewrite), and crash recovery (`manifest.bin` + `seg_<gen>.bm25` + raw RocksDB delta catch-up).
2. **Lossless-recall acceleration** (zero false negatives, zero false positives) for:
   - `LIKE` and `ILIKE` (prefix, suffix, substring, multi-segment `%a%b%`, `_` wildcards, `\` escapes, `AND` conjuncts, `OR` disjuncts on the same indexed column, and runtime parameter patterns `LIKE $1`).
   - POSIX ERE regex `~` and `~*` via a sound recursive-descent literal/DNF trigram extractor (with exact RE2 verification and 100% parity on invalid-regex `2201B` behavior).
   - `similarity(text, text) -> float8` and `show_trgm(text) -> text[]`, with index-accelerated `WHERE similarity(col, q) >= thresh` / `> thresh` and `ORDER BY similarity(col, q) DESC [LIMIT K [OFFSET O]]`.
3. **First-class CJK 2-character query support** (`LIKE '%北京%'`) out of the box via automatic CJK bigram emission (`cjk_bigram = true` default when `gram_size = 3`) with zero bloat on pure ASCII text, plus configurable `gram_size = 2 | 3` for workloads needing 2-char ASCII substring indexing.
4. **Maximal reuse & zero parallel infrastructure**: reuse `TextIndexManager`, `TextIndex`, `Bm25Segment`, `TextDeltaStore`, `bm25_format` (zero-breaking v1 reserved-byte extension), `RootMemoryPool::TEXT_INDEX`, `DeferredDropQueue`, and `pg_catalog.rocksql_text_indexes`.
5. **Coexistence**: a single `TEXT` column may simultaneously have a `USING btree`, `USING bm25`, and `USING trigram` index; the CBO picks the lowest-cost plan per query.

### Non-Goals
- Overloading the SQL `%` operator for trigram similarity (`col % 'foo'`), which conflicts with SQL numeric modulo and is non-standard; users use explicit `similarity(col, 'foo') >= 0.3`.
- `word_similarity()` / `strict_word_similarity()` (can be added later as pure scalar functions).
- Multi-column trigram indexes (single `TEXT` column per index; users create separate indexes per column if needed).
- Scan-layer `PushedColumnPredicate` `LIKE` pushdown, PAX dictionary/N-gram Bloom pruning, and SIMD `SubstringAsciiIcase` kernels (tracked separately as follow-up work).

### Anti-Goals
- **No separate `src/trigram_index/` engine**: duplicating `TextIndexManager`, `TextDeltaStore`, recovery, compaction, or memory accounting is strictly forbidden.
- **No false negatives**: every query accelerated by `USING trigram` MUST produce the exact same row set and ordering as `SeqScan` under MVCC, RYOW, `REPEATABLE READ`, `SERIALIZABLE`, `NULL`, empty strings, malformed UTF-8, and invalid regex inputs.
- **No compile-firewall regression**: `src/text_index/` stays within Rule 3e; `src/common/types/` stays Tier 2 (zero `<re2/...>` or upper-layer includes); `txn/lock_manager.hpp` fan-in remains `<= 20.0%`; new optimizer/execution code stays modular (`< 2,500` lines per TU).

---

## 3. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
| :--- | :--- | :--- | :--- |
| **A. Independent `USING trigram` AM reusing `src/text_index/`** | Add `IndexAccessMethod::TRIGRAM`, `TrigramIndexSpec`, compact position-less mode + Leapfrog intersection in `Bm25Segment`, dedicated `PhysicalTrigramIndexScanNode` | Cleanest SQL UX (`USING trigram (col)`); coexists with `USING bm25` on the same column; omits position streams & BM25F weights; 100% reuses `TextIndexManager` / MVCC / recovery / memory pool | **Selected** |
| **B. `USING bm25 (col) WITH (tokenizer = 'trigram')`** | Overload BM25 access method with a trigram tokenizer | Awkward UX for `LIKE` acceleration; carries irrelevant `k1`/`b`/`weights` metadata; mixes full-text scoring and pattern prefiltering | Rejected |
| **C. Separate `src/trigram_index/` subsystem** | Standalone manager, delta store, disk format, and worker | Duplicates thousands of lines of MVCC/recovery/eviction infrastructure | Rejected |

---

## 4. Detailed Design

### 4.1 SQL Surface, DDL, Catalog & Telemetry

#### DDL Syntax
```sql
CREATE INDEX [IF NOT EXISTS] <index_name>
  ON [schema.]<table>
  USING trigram (<column_name>)
  [WITH (gram_size = <2|3>, cjk_bigram = <true|false>)];
```

**Validation rules (`src/binder/bind_ddl.cpp`):**
- Access method name: case-insensitive `"trigram"` (canonical in `pg_am`).
- `UNIQUE` rejected with `0A000 FEATURE_NOT_SUPPORTED` (`"trigram indexes do not support UNIQUE"`).
- Column count MUST be exactly `1`; otherwise `0A000 FEATURE_NOT_SUPPORTED` (`"trigram indexes support exactly one TEXT column"`).
- Column type MUST be `TypeId::TEXT` (which includes `VARCHAR`); otherwise `42804 DATATYPE_MISMATCH`.
- `DESC` ordering rejected with `0A000 FEATURE_NOT_SUPPORTED` (`"trigram indexes do not support DESC ordering"`).
- Operator class on the column rejected with `0A000 FEATURE_NOT_SUPPORTED` (no custom opclasses).
- `WITH (...)` options (case-insensitive keys, unknown keys rejected with `22023 INVALID_PARAMETER_VALUE`):
  - `gram_size`: integer `2` or `3` (default `3`). Out-of-range or non-integer -> `22023`.
  - `cjk_bigram`: boolean (`true`/`false`/`on`/`off`/`1`/`0`, matching existing bool option parsing). Default: `true` when `gram_size == 3`, `false` when `gram_size == 2`. If `gram_size == 2` and the user explicitly specifies `cjk_bigram = true`, reject with `22023 INVALID_PARAMETER_VALUE` (`"cjk_bigram is redundant when gram_size = 2"`).
- Online non-blocking DDL:
  - `MdlExtractor` (`src/server/mdl_extractor.cpp`) acquires `SHARE_UPDATE_EXCLUSIVE` on the table (matching `"hnsw"` and `"bm25"`).
  - `DdlExecutor` (`src/ddl/ddl_executor.cpp`) rejects execution inside an explicit transaction block with `25001 ACTIVE_SQL_TRANSACTION` (`"CREATE INDEX USING trigram cannot run inside a transaction block"`), allocates a sidecar `artifact_id` via `Catalog::AllocateSidecarArtifactId()`, and reuses the exact `PrebuildIndexSnapshotToDir` -> `Catalog::CreateIndex` -> `ActivatePrebuiltIndex` lifecycle as `USING bm25`.

#### Catalog & Protobuf (`src/catalog/catalog_types.hpp`, `src/catalog/proto/catalog.proto`, `src/catalog/catalog_codec.cpp`)
- `IndexAccessMethod::TRIGRAM = 3` (`INDEX_ACCESS_METHOD_TRIGRAM = 3` in `catalog.proto`).
- `TrigramIndexSpec` / `TrigramIndexSpecPb`:
  ```cpp
  struct TrigramIndexSpec {
    uint8_t gram_size = 3;
    bool cjk_bigram = true;
    uint64_t artifact_id = 0;

    bool operator==(const TrigramIndexSpec&) const = default;
  };
  ```
- On `IndexCatalogEntry` & `CreateIndexRequest`: add `std::optional<TrigramIndexSpec> trigram_spec;` and helper predicates:
  - `bool IsTrigram() const noexcept`
  - `bool IsTextInverted() const noexcept { return IsBm25() || IsTrigram(); }`
  - `uint64_t TextArtifactId() const noexcept`
- All catalog lifecycle paths (`catalog_store.cpp`, `catalog_ddl_table.cpp`, `catalog_ddl_index_seq.cpp`, `alter_table_columns.cpp`, `alter_table_rewrite.cpp`, `session_utility.cpp`) use `IsTextInverted()` / `TextArtifactId()` so `DROP INDEX`, `DROP TABLE`, `TRUNCATE`, `ALTER TABLE DROP COLUMN`, and full-table rewrites retire and reclaim trigram artifacts via the existing `DeferredDropQueue` text-artifact list identically to BM25.

#### `pg_catalog` & Runtime GUC
- `pg_am`: add `(kTrigramAmOid = 602, "trigram", 0, "i")`; update `EstimateFixedRows<5>` in `src/catalog/pg_catalog/static_tables.cpp` and `tests/unit/virtual_catalog_test.cpp`.
- `pg_class`: `relam = kTrigramAmOid`, `reloptions = ARRAY['gram_size=3', 'cjk_bigram=true']`.
- `pg_get_indexdef` / `pg_indexes` (`src/catalog/pg_catalog/pg_formatters.cpp`):
  `CREATE INDEX <name> ON <schema>.<table> USING trigram (<col>) WITH (gram_size=3, cjk_bigram=true)`.
- `pg_catalog.rocksql_text_indexes`:
  - Include both BM25 and Trigram indexes in `EstimateRocksqlTextIndexesRows` and `TextIndexManager::GetTelemetryRows()`.
  - Append one trailing column `access_method TEXT` (`'bm25'` or `'trigram'`) to `kRocksqlTextIndexesCols` and `TextIndexTelemetryRow` (backward-compatible for all existing queries selecting named columns).
  - For Trigram rows: `tokenizer` reports `"trigram(3,cjk)"` / `"trigram(3)"` / `"trigram(2)"`; `k1 = 0.0`, `b = 0.0`, `weights = ""`.
- Runtime GUC: `trigram.catchup_timeout_ms` (uint64 ms, default `100`, range `[0, 60000]`), registered in `guc_registry.cpp` and plumbed via `SessionConfig` -> `ExecContext::config.trigram_catchup_timeout_ms` (excluded from `SessionConfig::PlanKey()`, matching `bm25.catchup_timeout_ms`).

---

### 4.2 Tagged UTF-8 Gram Encoding & Soundness Proof (`src/common/types/trigram_query.{hpp,cpp}`)

All trigram tokenization, `LIKE`/`ILIKE`/regex query extraction, and `similarity()`/`show_trgm()` logic lives in a single Tier 2 module `src/common/types/trigram_query.{hpp,cpp}` (depending strictly on `common/base/` and `common/types/text_tokenizer.hpp`, zero `<re2/...>`).

#### Character Normalization
Every UTF-8 codepoint decoded via `text_tokenizer::DecodeUtf8Codepoint` is normalized by `NormalizeTrigramCodepoint(uint32_t cp)`:
1. ASCII `'A'..'Z'` -> `'a'..'z'`
2. `U+017F` (`ſ`, Latin small letter long s) -> `'s'` (`U+0073`)
3. `U+212A` (`K`, Kelvin sign) -> `'k'` (`U+006B`)
4. All other valid Unicode codepoints pass through unchanged.

**Why fold `U+017F` and `U+212A`?** In Unicode simple case folding (`CaseFolding.txt` `C`/`S`, used by RE2 for `~*`), these are the ONLY two non-ASCII codepoints that fold to ASCII letters. Folding them at index time makes ASCII literals in `~*` (including ubiquitous `'s'` and `'k'`) 100% sound with zero false negatives, while keeping `LIKE`/`ILIKE` a strict superset (verified exactly by `MatchLike`).

#### 4-Namespace Collision-Free Gram Tags
Every indexed term begins with a 1-byte namespace tag so boundary grams, CJK bigrams, and internal n-grams NEVER collide with each other or with arbitrary UTF-8 content (even control bytes or NUL):

| Tag Byte | Name | Emitted When | Payload | Counted in `doc_len` (Similarity)? |
| :---: | :--- | :--- | :--- | :---: |
| `0x03` | Internal $g$-gram | $L \ge g$: for $i \in [0, L - g]$ | `utf8(c_i .. c_{i+g-1})` | Yes |
| `0x01` | Start boundary $(g-1)$-gram | $L \ge g - 1$ | `utf8(c_0 .. c_{g-2})` | Yes |
| `0x04` | End boundary $(g-1)$-gram | $L \ge g - 1$ | `utf8(c_{L-(g-1)} .. c_{L-1})` | Yes |
| `0x05` | Single-char exact gram | $L == 1$ (only when $g == 3$, or $L < g - 1$) | `utf8(c_0)` | Yes |
| `0x02` | CJK bigram | $g == 3 \land \text{cjk\_bigram} \land L \ge 2$: for $i \in [0, L-2]$ where both $c_i, c_{i+1}$ are CJK (`IsCjkCodepoint`) | `utf8(c_i) \|\| utf8(c_{i+1})` | **No** (filter-only!) |

*Note on $g = 2$:* when $g = 2$, $g - 1 = 1$, so for $L = 1$ both `0x01 || c_0` and `0x04 || c_0` are emitted (no `0x05` needed).  
*Deduplication & `doc_len`:* Each distinct tagged gram in a document is inserted once into `TokenizedDocument::postings` with `weighted_tf = 1.0f` and empty `positions = {}`. `TokenizedDocument::weighted_doc_len` stores the exact count of **distinct non-`0x02` grams** (`similarity`-canonical cardinality $|T(doc)|$).  
*Empty string `""` ($L = 0$):* Produces 0 grams (`weighted_doc_len = 0.0f`, `is_all_null = false`).  
*SQL `NULL`:* `is_all_null = true` (not indexed in postings).

#### Built-in Functions (`src/function/builtins/fulltext.cpp`)
1. **`similarity(a TEXT, b TEXT) -> FLOAT8`**:
   - NULL-strict (returns `NULL` if either input is `NULL`).
   - Extracts canonical 3-gram sets $T(a), T(b)$ using `gram_size = 3, cjk_bigram = false` (tags `0x01`, `0x03`, `0x04`, `0x05`).
   - If $T(a)$ and $T(b)$ are both empty (`""` vs `""`), returns `0.0` (matching PostgreSQL `pg_trgm`: `similarity('', '') = 0`).
   - Otherwise returns $|T(a) \cap T(b)| / |T(a) \cup T(b)| \in [0.0, 1.0]$.
   - **Invariance guarantee**: because `0x02` CJK bigrams are excluded from `doc_len` and ignored by similarity queries, `similarity(a, b)` returns the **bit-identical `FLOAT8`** whether computed standalone, via `SeqScan`, or via `USING trigram (gram_size = 3, cjk_bigram = true|false)`.
2. **`show_trgm(s TEXT) -> TEXT[]`**:
   - NULL-strict.
   - Extracts canonical 3-grams (`gram_size = 3, cjk_bigram = false`), formats each tagged gram deterministically for human inspection (`0x01` -> `"^" + body`, `0x03` -> `body`, `0x04` -> `body + "$"`, `0x05` -> `"^" + body + "$"`), sorts lexicographically by UTF-8 bytes, and returns `TEXT[]`.

---

### 4.3 Query Extraction to Sound DNF Trigram Plans

A compiled trigram prefilter query is represented in DNF (disjunction of conjunctions):

```cpp
struct TrigramBranch {
  // All grams in a branch are required (logical AND). Non-empty.
  std::vector<std::string> required_grams;
};

struct TrigramDnfQuery {
  // True iff the pattern cannot be prefiltered (e.g. `LIKE '%'`, `LIKE '%a%'`
  // on 3-gram, malformed regex, or an OR arm yielding MATCH_ALL).
  // Caller falls back to exact scan.
  bool match_all = true;

  // Logical OR of AND branches (1..kMaxTrigramDnfBranches).
  // Empty with `match_all == false` means statically unsatisfiable (0 rows).
  std::vector<TrigramBranch> branches;
};
```

Safety caps: `kMaxTrigramDnfBranches = 16`, `kMaxGramsPerBranch = 64`. If a branch has `> 64` grams, keep the first `64` distinct grams (dropping extra AND conjuncts is always a sound superset — zero false negatives!). If an OR expansion exceeds `16` branches, collapse to `match_all = true` (sound fallback).

#### 1. `LIKE` / `ILIKE` Extractor (`ExtractTrigramsFromLike(pattern, gram_size, cjk_bigram)`)
Parses `pattern` using the exact `\` escape and UTF-8 codepoint rules of `text_utils::MatchLike`:
- Splits `pattern` into literal codepoint runs separated by `%` or `_`.
- Tracks `start_anchored` (no leading `%` or `_`) and `end_anchored` (no trailing `%` or `_`).
- **Malformed UTF-8 guard**: if any byte in `pattern` is malformed/truncated UTF-8 (`(b & 0x80) != 0 && Utf8CharLen == 1`) or escaped mid-sequence, treat that byte as a wildcard break (never assume byte alignment across malformed bytes -> 100% sound with `MatchLike`).
- **Exact single-char case**: if `start_anchored && end_anchored` and there are NO wildcards and exact length `L == 1`:
  - If `gram_size == 3`, require `0x05 || norm(c_0)`.
  - If `gram_size == 2`, require `0x01 || norm(c_0)` AND `0x04 || norm(c_0)`.
- **Otherwise**, for every literal run $R$ of normalized codepoints:
  - Emit all `0x03` internal $g$-grams if $|R| \ge g$.
  - If `gram_size == 3 && cjk_bigram`, emit all `0x02` adjacent CJK-CJK pairs in $R$ (note: even if $|R| \ge 3$, emitting `0x03` already covers it; for $|R| == 2$ with 2 CJK chars — e.g. `LIKE '%北京%'` — `0x02 || "北京"` is emitted so 2-char CJK patterns hit the index!).
  - If $R$ is the first run and `start_anchored` and $|R| \ge g - 1$, emit `0x01 || R[0..g-1)`.
  - If $R$ is the last run and `end_anchored` and $|R| \ge g - 1$, emit `0x04 || R[|R|-(g-1)..|R|)`.
- If at least 1 gram was extracted, return single-branch DNF `{match_all = false, branches = [{grams}]}`; otherwise `{match_all = true}`.

**Examples (`gram_size = 3, cjk_bigram = true`):**
- `col LIKE '%rocksql%'` -> AND(`0x03roc`, `0x03ock`, `0x03cks`, `0x03ksq`, `0x03sql`)
- `col ILIKE 'ab%'` -> AND(`0x01ab`) — accelerates 2-char case-insensitive prefix!
- `col LIKE '%.json'` -> AND(`0x03.js`, `0x03jso`, `0x03son`, `0x04on`)
- `col LIKE '%.c'` -> AND(`0x04.c`) — accelerates 2-char suffix!
- `col LIKE '%北京%'` -> AND(`0x02北京`) — accelerates 2-char CJK substring!
- `col LIKE '%foo%bar%'` -> AND(`0x03foo`, `0x03bar`)
- `col LIKE '%a%'` -> `match_all = true` (skipped by optimizer / falls back to `SeqScan`)

#### 2. POSIX ERE Regex Extractor (`ExtractTrigramsFromRegex(pattern, case_insensitive, gram_size, cjk_bigram)`)
A clean, bounded-recursion (max depth 64) recursive-descent parser for POSIX ERE matching RockSQL's `CompiledPosixRegex` (`posix_syntax = true`, `one_line = true`, `dot_nl = true`):
- Each AST node synthesizes a sound **Literal Automaton Summary**:
  - `exact_literal`: optional exact codepoint string if the subexpression ALWAYS matches one fixed string (with `start_anchored` / `end_anchored` flags for `^` / `$`), enabling concatenation of adjacent literals (`foo` + `bar` -> `foobar`).
  - `dnf`: sound `TrigramDnfQuery` of grams that MUST appear in any string matching this subexpression.
- Composition rules:
  - **Literal char**: if `case_insensitive` (`~*`), keep ASCII chars and CJK codepoints (`IsCjkCodepoint`) as exact literals; conservatively treat other non-ASCII Unicode letters (e.g., `É`, `Ω`, `Д`) as wildcard (zero false negatives under RE2 Unicode case folding).
  - **Escaped char `\x`**: if `x` is a POSIX ERE metacharacter (`.^$*+?()[]{}|\`) or non-alphanumeric symbol (like `\/`, `\-`), treat as exact literal `x`; for alphanumeric escapes (like `\d`, `\w`, `\s`, `\b`), conservatively treat as wildcard.
  - **Concatenation `A B`**: merge `exact_literal` if both are exact (preserving cross-boundary grams); otherwise take Cartesian product of DNF branches (capped at `kMaxTrigramDnfBranches`, degrading gracefully to `match_all = true` on cap overflow).
  - **Alternation `A | B`**: union of DNF branches. If EITHER side is `match_all`, result is `match_all`.
  - **Quantifiers**:
    - `*`, `?`, `{0,n}` -> `match_all = true` (breaks literal adjacency).
    - `+`, `{m,n}` with `m >= 1` -> keeps inner `dnf` (breaks adjacency unless `{1}` or `{1,1}`).
  - **Character class `[...]` / dot `.` / invalid or unclosed syntax**:
    - `[a]` (single non-negated literal char, not a range or POSIX class) may be kept as literal or conservatively treated as wildcard; multi-char `[a-z]` / `[^x]` / `.` -> wildcard.
    - **Malformed regex syntax** (unclosed `(`, `[`, dangling quantifier, invalid `{a,b}`): MUST NOT throw an error — immediately returns `match_all = true`. Additionally, at execution time in `PhysicalTrigramIndexScan` (before using the trigram index for any `~` / `~*` predicate), pre-validate the pattern via `text_utils::CompiledPosixRegex::Compile(pattern, icase)`; if RE2 rejects the pattern (e.g., backreference `\1` or unsupported lookahead), DO NOT raise `2201B` eagerly — fall back to exact scan (`match_all = true`) so `EvalTextRegexBinary` raises `2201B` if and only if a non-NULL row exists, guaranteeing 100% empty-table / all-NULL parity while keeping `src/common/types/trigram_query.{hpp,cpp}` strictly Tier 2 (zero `<re2/...>` includes).

#### 3. Multi-Predicate Combination (AND / OR on the Same Column)
- **Conjunction (`AND`)**: `col LIKE '%err%' AND col ILIKE '%timeout%'` -> merges `required_grams` into a single narrower AND branch!
- **Disjunction (`OR`)**: `col LIKE '%foo%' OR col LIKE '%bar%'` (up to `kMaxTrigramDnfBranches = 16` arms on the same indexed column) -> combines each arm's branches into a single `TrigramDnfQuery`! If ANY arm is not extractable (`match_all = true`), the `OR` conjunct is NOT eligible for trigram scan.

---

### 4.4 Reusing & Upgrading `src/text_index/`

#### 1. Zero-Breaking Segment & Manifest Format Extension (`src/text_index/bm25_format.{hpp,cpp}`)
Reuse bytes `[14..16)` (previously `reserved (u16 = 0)`) in BOTH `seg_<gen>.bm25` (80-byte header) and `manifest.bin` (72-byte header):
- Byte `[14]`: `index_mode` (`uint8_t`: `0` = `BM25`, `1` = `TRIGRAM`)
- Byte `[15]`: `mode_flags` (`uint8_t`: for `BM25`: `0`; for `TRIGRAM`: bits `[0..3]` = `gram_size` (`2` or `3`), bit `4` = `cjk_bigram` (`0` or `1`)).
- Existing v1 BM25 files have `[14] == 0, [15] == 0` -> 100% backward compatible with zero on-disk migration.
- Validate `index_mode` & `mode_flags` on load (reject corrupt/unknown values cleanly).
- Add `TextIndexMode` + `gram_size` + `cjk_bigram` fields to `TextIndexManifest`, `Bm25Segment`, `Bm25SegmentBuilder`, and `TextIndex`.

#### 2. Compact Position-Less Postings in `Bm25Segment` (`src/text_index/bm25_segment.{hpp,cpp}`)
- When `Bm25SegmentBuilder` builds a `TRIGRAM` segment (`store_positions == false`):
  - Skip writing `positions_blob_` entirely (`blk.pos_offset = 0, blk.pos_bytes = 0` for every posting block), eliminating per-doc position varint overhead!
  - `Bm25Segment::Compact()` preserves `index_mode`, `gram_size`, `cjk_bigram`, and `store_positions` seamlessly during zero-retokenization compaction.
  - Note: `Bm25Segment::doc_lens_` stores exact canonical trigram count $|T(doc)|$, and `Bm25TermEntry::min_dl` / `Bm25PostingBlockMeta::block_min_dl` ALREADY track the minimum `doc_len` globally and per 128-doc block!

#### 3. Leapfrog / Galloping Intersection & Trigram Cursors (`src/text_index/bm25_segment.{hpp,cpp}`)
Add two focused, high-performance cursors directly on `Bm25Segment` (and upgrade `Bm25SearchCursor::NextUnorderedCandidate` to use the same Leapfrog fast path for all-required BM25 `+a +b` queries!):

1. **`TrigramDnfCursor` (for `LIKE` / `ILIKE` / `~` / `~*`)**:
   - Evaluates one `TrigramDnfQuery` against an immutable `Bm25Segment` at `read_ts`:
   - **Single-branch AND fast path** (99% of queries):
     - Look up every gram in `branch.required_grams` in `seg->FindTerm(gram)`. If ANY gram is absent from the segment -> immediately `done_ = true` (0 candidates in O(1)!).
     - Sort posting cursors in **ascending `doc_freq`** order (rarest gram drives the leapfrog!).
     - **Leapfrog / Galloping loop**:
       - Start with `target = cursors[0].cur_doc`.
       - For each cursor `i = 1 .. k-1`: call `cursors[i].AdvanceTo(target)` (which skips entire 128-doc blocks via `last_doc_id` without decoding them!).
       - If `cursors[i].cur_doc > target`, set `target = cursors[i].cur_doc` and restart from cursor `0`!
       - When all cursors align on `target`: check `seg->DocMvcc(target).VisibleAt(read_ts)`; if visible, yield `seg->DocPk(target)`; then advance `target + 1`!
   - **Multi-branch DNF (`OR` of ANDs)**:
     - Maintains one leapfrog sub-cursor per non-empty branch, merges their ascending `doc_id` streams with a min-step deduplicator (`last_emitted_doc_id`) so each matching `doc_id` is emitted **at most once** in ascending `doc_id` order!

2. **`TrigramSimilarityCursor` (for `similarity(col, query)` filter & Top-K)**:
   - Given canonical query 3-grams $Q$ (deduplicated, size $|Q| > 0$), optional minimum threshold $\tau \in [0.0, 1.0]$, `inclusive` (`>=` vs `>`), and `ordered_by_similarity`:
   - Look up all query grams present in `seg_`. Let $M \le |Q|$ be the number of query grams present in `seg_`.
   - **Exact early-exit upper bound**: for any doc $d$, $\text{sim}(d, Q) \le \frac{M}{|Q|}$. If $M == 0$ or $\text{max\_possible} < \tau$ (or $\le \tau$ when `!inclusive`) -> 0 segment matches in O(1)!
   - **Threshold pruning (WAND-style exact minimum overlap)**:
     - For a doc $d$ with canonical length $L_d \ge 1$ and overlap $c \ge 1$:
       $$\text{sim}(d, Q) = \frac{c}{L_d + |Q| - c} \ge \tau \iff c \ge \frac{\tau (L_d + |Q|)}{1 + \tau}$$
     - Even without knowing $L_d$, $L_d \ge c$, so any doc matching $\ge \tau$ MUST have overlap $c \ge \lceil \tau \cdot |Q| \rceil$ (strictly $> \lfloor \tau \cdot |Q| \rfloor$ when `!inclusive`)!
     - **Block-level / Doc-level WAND cursor**:
       - Maintain cursors for the $M$ present query grams sorted by `cur_doc`.
       - When `min_overlap_required` (`k_req >= 1`) is known (initially from $\tau$, and monotonically raised as Top-K heap fills with score `min_sim` via $k_{\text{req}} = \lceil \text{min\_sim} \cdot |Q| \rceil$!):
         - **T-occurrence / WAND pivot skip**: if fewer than `k_req` cursors remain active -> `done_ = true`! Otherwise the `(k_req - 1)`-th cursor's `cur_doc` is the pivot `p` — EVERY cursor before `p` can immediately `AdvanceTo(p)` (skipping blocks!) because no `doc_id < p` can possibly appear in `k_req` lists!
         - When `>= k_req` cursors align at `p`, count exact overlap `c`, check `VisibleAt(read_ts)`, read exact `L_d = seg->DocLen(p)`, compute exact `sim = c / (L_d + |Q| - c)`, and emit if it meets the threshold!
   - **Zero-false-negative guarantee**: when `UpdateMinSimilarityThreshold(min_sim)` is called during Top-K, use conservative floor `k_req = floor(min_sim * |Q|)` (or `ceil` strictly below ties) so tied-similarity documents are NEVER pruned before deterministic `logical_pk` tie-breaking!

#### 4. `TextIndex` & `TextDeltaStore` Support (`src/text_index/text_index.{hpp,cpp}`, `text_delta_store.{hpp,cpp}`)
- `TextIndex` holds either `Bm25IndexSpec` or `TrigramIndexSpec` (plus `IndexAccessMethod mode_`).
- `TextIndex::ApplySingleEvent` tokenizes using `TokenizeDocumentFields` (for BM25) or `ExtractTrigramDocument` (for Trigram) identically into `TextDeltaStore`!
- Add two snapshot methods on `TextIndex`:
  - `SnapshotForTrigramDnf(read_ts, dnf_query, ryow_superseded_pks, &out)` -> returns `{segment, delta_matches, superseded_pks, trigram_spec, col_idx}`.
  - `SnapshotForTrigramSimilarity(read_ts, query_grams, min_sim, inclusive, ordered, ryow_superseded_pks, &out)` -> returns `{segment, delta_matches (with exact sim), superseded_pks, trigram_spec, col_idx}`.
- `TextDeltaStore` adds lightweight `CollectVisibleTrigramDnfMatches(...)` and `CollectVisibleTrigramSimilarityMatches(...)` scanning visible post-checkpoint delta versions (at most `delta_merge_threshold = 2048` entries before compaction).
- `TextIndexManager` handles BOTH `idx.IsBm25()` and `idx.IsTrigram()` transparently in `RecoverOnOpen`, `PrebuildIndexSnapshotToDir`, `ActivatePrebuiltIndex`, `OnTableCommitted`, `CompactEligibleIndexes`, and `GetTelemetryRows`.

---

### 4.5 Optimizer Integration (`src/optimizer/physical/trigram_scan_candidates.{hpp,cpp}`, `cost_model_physical.cpp`)

To keep `physical_scan_candidates.cpp` cleanly under 2,500 lines, place the new candidate builders in a dedicated file `src/optimizer/physical/trigram_scan_candidates.{hpp,cpp}` invoked from `physical_scan_candidates.cpp` alongside `TryBuildBm25FilterCandidate` and `TryBuildBm25TopKCandidate`.

#### 1. `PhysicalTrigramIndexScanNode` (`src/plan/physical_plan.hpp`)
```cpp
enum class TrigramScanMode : uint8_t {
  PATTERN_FILTER = 0,       // LIKE / ILIKE / ~ / ~* (AND/OR on one indexed column)
  SIMILARITY_FILTER = 1,    // WHERE similarity(col, q) >= / > thresh (unordered)
  SIMILARITY_TOPK = 2,      // ORDER BY similarity(col, q) DESC [LIMIT K [OFFSET O]]
};

struct TrigramPatternPred {
  BinaryOp op = BinaryOp::LIKE;  // LIKE, ILIKE, REGEX_MATCH, REGEX_IMATCH
  std::unique_ptr<PhysicalExpr> pattern_expr;
  // Optional statically extracted DNF when `pattern_expr` is a non-NULL constant.
  std::optional<trigram_query::TrigramDnfQuery> static_dnf;
};
```

`PhysicalTrigramIndexScanNode` carries:
- `table`, `index` (`IndexCatalogEntry` with `trigram_spec`), `indexed_col_idx`
- `mode` (`TrigramScanMode`)
- For `PATTERN_FILTER`: `std::vector<std::vector<TrigramPatternPred>> pattern_dnf` (OR of AND-groups of pattern predicates, all targeting `indexed_col_idx`).
- For `SIMILARITY_FILTER` / `SIMILARITY_TOPK`: `query_expr`, `threshold_expr` (nullable), `threshold_inclusive` (`>=` vs `>`), `require_match` (true when a positive threshold filter was absorbed or `!ordered`; false for bare `ORDER BY similarity(...) DESC LIMIT K` without `WHERE`, allowing zero-similarity padding parity!), `limit`, `offset`, `emit_similarity_col`.
- `projected_col_indices`, `residual_filter` (for `PATTERN_FILTER`, **ALWAYS** includes the original `LIKE`/`ILIKE`/`~`/`~*` predicate(s) plus any other `WHERE` conjuncts!), `trigram_selectivity`, `filter_selectivity`.

#### 2. Candidate Matching Rules
1. **Pattern Filter Candidate (`TryBuildTrigramFilterCandidate`)**:
   - Inspects `AND` conjuncts of `enclosing_filter`.
   - Eligible conjuncts targeting a single `TEXT` column `col_idx` with a visible `USING trigram` index (`idx.created_commit_ts <= snapshot_read_ts`):
     - Direct binary predicate: `col LIKE pat`, `col ILIKE pat`, `col ~ pat`, `col ~* pat` where `pat` has no column references (`!BoundExprReferencesAnyColumn`) and is non-volatile/no-subquery.
     - Disjunction (`OR`): `P1 OR P2 OR ... OR Pm` (`m <= 16`) where every `Pi` is a direct eligible pattern predicate (or AND of them) on the **same** `col_idx`.
   - **Static constant pre-check**: for every constant `pat`, extract trigrams at plan time using `idx.trigram_spec`. If ANY disjunctive branch yields `match_all == true` (e.g., `LIKE '%'`, `LIKE '%a%'` on 3-gram, `LIKE '%foo%' OR LIKE '%x%'`, malformed regex), reject that conjunct as non-indexable!
   - If multiple `AND` conjuncts target the same indexed column (e.g., `col LIKE '%err%' AND col ILIKE '%timeout%'`), intersect their DNF predicates together into one tighter `PhysicalTrigramIndexScanNode`!
   - **Critical correctness invariant**: NEVER remove `LIKE`/`ILIKE`/`~`/`~*` from `residual_filter`! All original predicates remain in `residual_filter` for exact MVCC row verification.
   - Supports `zero_output_cols` optimization ONLY when `residual_filter == nullptr` (never for `PATTERN_FILTER` since `residual_filter` always checks the exact pattern; eligible for `SIMILARITY_FILTER` when `similarity` is the sole filter and no columns are needed).
2. **Similarity Filter & Top-K Candidates (`TryBuildTrigramSimilarityFilterCandidate`, `TryBuildTrigramSimilarityTopKCandidate`)**:
   - Matches `similarity(col, query_expr)` (either argument order: `similarity(col, q)` or `similarity(q, col)` since Jaccard similarity is symmetric!).
   - Requires a visible `USING trigram` index on `col` with **`gram_size == 3`** (`gram_size == 2` indexes are skipped for `similarity()`).
   - **Filter**: matches `similarity(col, q) > thresh` or `>= thresh` (and flipped `thresh < similarity(col, q)` / `<=`), where `thresh` is column-free and non-volatile. If `thresh` is constant and `<= 0.0` (with `>=`) or `< 0.0` (with `>`), every non-NULL row matches -> skip index!
   - **Top-K**: matches `LogicalLimit(LogicalSort(ORDER BY similarity(col, q) DESC [NULLS LAST]))`, **gated identically to `TryBuildVectorIndexCandidate` (`!order_by[0].nulls_first || col_is_not_null`)** because `similarity(NULL, q)` is NULL-strict and PostgreSQL/RockSQL `DESC` defaults to `NULLS FIRST`:
    - `col_is_not_null` is `true` when the column is declared `NOT NULL` in the table schema OR the `WHERE` predicate provably rejects `col IS NULL` (e.g., `WHERE similarity(col, q) >= 0.3`, `WHERE col IS NOT NULL`, `WHERE col LIKE ...`).
    - Explicit `ORDER BY similarity(col, q) DESC NULLS LAST LIMIT K` is always eligible even on nullable columns without a `WHERE` filter (with `require_match = false` so fallback pads zero-similarity and `NULL` rows at the end in exact `DESC NULLS LAST` order).
    - Bare `ORDER BY similarity(col, q) DESC LIMIT K` on a nullable column with no null-rejecting `WHERE` declines `TrigramIndexScan` so `SeqScan + TopN` returns `NULL` rows first, preserving 100% PostgreSQL `DESC NULLS FIRST` parity!
    - Optionally emits the exact `similarity` column directly (`emit_similarity_col = true`) to avoid recomputing trigrams in a wrapper `Projection`.

#### 3. CBO Cost Model (`src/optimizer/cbo/cost_model_physical.cpp`)
Add `CostModel::EstimateTrigramIndexScanCost(table_rows, mode, k, trigram_selectivity, residual_selectivity, num_grams, params)`:
- For `PATTERN_FILTER`:
  - Estimates trigram candidate selectivity based on the number of extracted required grams $G$ (when statically known: e.g., heuristic $\text{sel} = \max(0.005, 0.35^{\min(G, 6)})$ capped against existing `SelectivityEstimator` bounds; for runtime `$1` patterns: conservative `0.05`).
  - Costs posting-list leapfrog work (`num_grams * index_seek_cost + cand_docs * cpu_tuple_cost`) + batched RocksDB PK verification (`cand_docs * random_page_cost * batch_discount`), where `SeqScan` competes fairly on small tables or very broad patterns, and B-tree prefix scan (`col LIKE 'abc%'`) naturally beats Trigram when a B-tree index exists on `col` because B-tree has contiguous sequential range cost and zero false-positive rechecks!
- For `SIMILARITY_FILTER` / `SIMILARITY_TOPK`:
  - Mirrors `EstimateBm25IndexScanCost` with `text_selectivity` derived from threshold (higher threshold -> lower selectivity) and WAND candidate verification cost.

#### 4. Plan Infrastructure, Plan Cache, DDL & `EXPLAIN`
Wire `PhysicalPlanKind::TRIGRAM_INDEX_SCAN` across all switch sites:
- `src/plan/physical_plan.hpp` (`ForEachChildExpr`)
- `src/plan/explain.cpp` (text + JSON `EXPLAIN` output: `TrigramIndexScan on <table> using <idx> [mode=pattern|similarity]`)
- `src/optimizer/physical/physical_optimizer.cpp` & `src/server/plan_cache_manager.cpp`
- `src/execution/aqe_safety_gates.cpp` (mark leaf scan AQE-safe like `BM25_INDEX_SCAN`)
- `src/execution/pipeline_builder.cpp` & `src/execution/pipeline_builder_scans.cpp`
- Keep `src/optimizer/physical/trigram_scan_candidates.{hpp,cpp}` compliant with `scripts/check_layer_deps.py` Rule 2ac (and `alter_table_columns.cpp` / `alter_table_rewrite.cpp` handling `ALTER COLUMN TYPE` via `IsTextInverted()`).

---

### 4.6 Execution Operator (`src/execution/operators/trigram_index_scan.{hpp,cpp}`)

Mirrors `PhysicalBm25IndexScan`'s proven MVCC/RYOW/fallback execution pattern:

1. **Runtime Query Preparation (`EnsureInitialized`)**:
   - Evaluates runtime `pattern_expr`(s) or `query_expr` + `threshold_expr` once against an empty chunk (supporting prepared statement `$1` parameters!).
   - **NULL / unsatisfiable fast paths**:
     - `PATTERN_FILTER`: if all OR branches contain a `NULL` pattern (SQL `col LIKE NULL` is `NULL`/false), emit 0 rows immediately!
     - `SIMILARITY_FILTER`: if `query` or `threshold` is `NULL`, or `threshold > 1.0`, or (`threshold == 1.0 && !inclusive`), emit 0 rows immediately! If `threshold < 0.0` or (`threshold == 0.0 && !require_positive`), fall back to exact scan!
   - **Static/runtime `match_all` fallback**: if any required branch yields `match_all == true` (e.g., runtime `$1 = '%a%'` on 3-gram or malformed regex), immediately engage `InitExactFallbackScan()`!
2. **Bounded Catch-Up & Snapshot Capture**:
   - Calls `text_index_mgr->WaitForVisibleTs(index_.index_id, artifact_id, read_ts, trigram_catchup_timeout_ms, activity, cancel_flag)`.
   - Collects uncommitted caller writes via `txn_->HasWritesInPrefix(...)` + `txn_->NewCommittedDataIterator(...)` / pending write inspection (matching `PhysicalBm25IndexScan`'s exact `Transaction` RYOW APIs) into `ryow_superseded_pks` and evaluates uncommitted `PUT` rows directly (exact `residual_filter` / exact `similarity`).
   - Calls `text_index->SnapshotForTrigramDnf(...)` or `SnapshotForTrigramSimilarity(...)`.
   - If catch-up timed out, index is `EVICTED`/`RESYNCING`/`DROPPING`, or `read_ts < min_visible_snapshot_ts()`, cleanly falls back to `InitExactFallbackScan()` (exact `TxnIterator` full-table scan — zero errors, 100% MVCC exact!).
3. **Batched Candidate Verification**:
   - Pulls batches of `logical_pk` candidates (`kCandidateBatchSize = 256`) from `TrigramDnfCursor` (deduplicating against `superseded_pks`), plus `delta_matches`, plus `ryow_matches`.
   - Fetches live MVCC rows via batched `txn_->MultiGet(cf_data, keys)` (matching `PhysicalBm25IndexScan::VerifyCandidateBatch`), decodes full row, evaluates `residual_filter` (exact `MatchLike` / `CompiledPosixRegex` / extra `WHERE` predicates), and emits projected `DataChunk`s!
   - **Top-K `SIMILARITY_TOPK`**:
     - Streams candidates from `TrigramSimilarityCursor` + `delta_matches` + `ryow_matches`, maintains a bounded `limit + offset` max-heap ordered by `(similarity DESC NULLS LAST, logical_pk ASC)`, raises `cursor.UpdateMinSimilarityThreshold(heap_floor)` after each verified batch, and if `!require_match` and fewer than `limit + offset` positive-similarity rows exist, falls back to exact scan to pad zero-similarity / `NULL` rows identically to `SeqScan + TopN`!

---

## 5. Testing, Verification & Demo Plan

1. **Unit Tests (`tests/unit/trigram_query_test.cpp`, `tests/unit/text_index_test.cpp`, `tests/unit/virtual_catalog_test.cpp`)**:
   - Tagged gram encoding for ASCII, punctuation, UTF-8, CJK (`cjk_bigram = true` vs `false`), `gram_size = 2` vs `3`, 1-char, 2-char, empty string, and Unicode fold edge cases (`ſ` `U+017F`, `K` `U+212A`).
   - `LIKE` / `ILIKE` extraction (`%foo%`, `foo%`, `%foo`, `%a%b%`, `\_`, `\%`, `\\`, `_`, malformed UTF-8).
   - POSIX ERE regex extraction (`~`, `~*`, `^`, `$`, `|`, `+`, `*`, `?`, `{m,n}`, `(...)`, `[...]`, escapes, non-ASCII in `~*`, malformed regex returning `match_all = true` without erroring).
   - `Bm25Segment` Trigram mode: 0-byte `positions_blob_`, Leapfrog AND intersection, multi-branch DNF deduplication, `TrigramSimilarityCursor` WAND exactness, `.bm25` + `manifest.bin` round-trip & backward compatibility with v1 BM25 files, zero-retokenization compaction.
   - `pg_am` (`5` rows including `trigram`), `pg_get_indexdef`, and `rocksql_text_indexes` (`access_method` column).
2. **Integration Tests (`tests/integration/trigram_index_integration_test.cpp`)**:
   - DDL validation errors (`UNIQUE`, multi-column, non-TEXT, `DESC`, bad `WITH` options, inside `BEGIN...COMMIT`).
   - Online non-blocking `CREATE INDEX ... USING trigram` with concurrent DML, `DROP INDEX`, `DROP TABLE`, `TRUNCATE`, `ALTER TABLE DROP COLUMN` & rewrite.
   - Full **SeqScan vs TrigramIndexScan exact parity suite** (`SET enable_indexscan = off` vs `on`) across:
     - `LIKE` / `ILIKE` (prefix, suffix, substring, multi-segment, `_`, escapes, `AND`, `OR`, `NOT LIKE`, `NULL`, empty string, prepared `$1` params).
     - Chinese 2-char (`LIKE '%北京%'`) & 3+ char (`LIKE '%人工智能%'`) with default `gram_size = 3, cjk_bigram = true`, and ASCII 2-char (`LIKE '%ab%'`) with `gram_size = 2`.
     - POSIX regex `~` and `~*` (including alternation, anchors, `ſ`/`K`, non-ASCII `É`, and invalid regex `2201B` parity on empty vs non-empty tables).
     - `similarity()` filter (`>=`, `>`) and `ORDER BY similarity(...) DESC LIMIT K OFFSET O` (both with and without `WHERE`, verifying zero-similarity padding parity) and `show_trgm()`.
     - MVCC `REPEATABLE READ` snapshot isolation, RYOW uncommitted `INSERT`/`UPDATE`/`DELETE`, memory eviction & single-flight cold reload, and `EXPLAIN` plan verification (`TrigramIndexScan` chosen over `SeqScan`; `IndexScan` still wins for `LIKE 'abc%'` when B-tree exists).
     - Crash / reopen recovery test (`RecoverOnOpen` preserves trigram segments and catches up RocksDB delta).
3. **Interactive Example (`examples/13_trigram_like_regex_similarity.sql` + `examples/README.md`)**:
   - Isolated schema (no `ex_` prefix!), clean teardown, showcasing `USING trigram` on log/product/Chinese text with `EXPLAIN`, `LIKE '%...%'`, `ILIKE`, Chinese 2-char `LIKE '%北京%'`, regex `~`, and `similarity()` Top-K fuzzy search!

---

## 6. Architectural Calls Made by Author (for User Review)

1. **`gram_size` options**: supported values `{2, 3}`, default `3`; `cjk_bigram` defaults to `true` for `gram_size = 3` and is rejected if explicitly set `true` with `gram_size = 2`.
2. **Single-column trigram index**: `CREATE INDEX ... USING trigram (col)` indexes exactly 1 `TEXT` column (coexisting cleanly with `USING btree` and `USING bm25` on the same column).
3. **No `%` operator overload**: similarity uses explicit `similarity(col, query)` (and `show_trgm(text)`) to avoid breaking SQL modulo `%`.
4. **Canonical `similarity()` definition**: `similarity(a, b)` uses 4-namespace canonical 3-grams (`0x01`, `0x03`, `0x04`, `0x05`) excluding CJK 2-grams (`0x02`) so results are invariant regardless of `cjk_bigram`, and `USING trigram` accelerates `similarity()` when `gram_size = 3`.
5. **Telemetry reuse**: Trigram indexes appear alongside BM25 indexes in `pg_catalog.rocksql_text_indexes` with a new trailing `access_method` column (`'bm25'` / `'trigram'`), plus GUC `trigram.catchup_timeout_ms`.
6. **`ORDER BY similarity(...) DESC` NULLS FIRST safety**: `similarity(a, b)` stays 100% PostgreSQL `pg_trgm` NULL-strict (`similarity(NULL, x) IS NULL`). Because SQL `DESC` defaults to `NULLS FIRST`, `SIMILARITY_TOPK` activates only when `!nulls_first` (`DESC NULLS LAST`) OR `col` is provably non-NULL (`NOT NULL` column or null-rejecting `WHERE` such as `WHERE similarity(col, q) >= 0.3` / `WHERE col IS NOT NULL`), mirroring RockSQL's `TryBuildVectorIndexCandidate` rule.
7. **Regex `2201B` error parity**: at execution time, `PhysicalTrigramIndexScan` pre-checks `~`/`~*` patterns with `CompiledPosixRegex::Compile`; any invalid regex falls back to exact scan (`match_all = true`) rather than raising eagerly, preserving 100% empty-table / all-NULL parity.
