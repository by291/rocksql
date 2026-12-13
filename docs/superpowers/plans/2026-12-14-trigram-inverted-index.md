# Native Trigram (`USING trigram`) Inverted Index Implementation Plan

> **For agentic workers:** Execute task-by-task in order, running build + tests + `format-check` + `clang-tidy --warnings-as-errors='*'` + `scripts/check_layer_deps.py` at each milestone and making one logical conventional commit per milestone.

**Goal:** Implement a native `USING trigram` inverted index in RockSQL that reuses and upgrades `src/text_index/` to accelerate `LIKE`, `ILIKE`, POSIX ERE regex (`~`, `~*`), Chinese 2-character patterns (`LIKE '%北京%'`), and `pg_trgm`-compatible `similarity()` / `show_trgm()` queries with exact MVCC/RYOW parity.

**Architecture:** Add `IndexAccessMethod::TRIGRAM` and `TrigramIndexSpec` alongside `BM25`, reusing `TextIndexManager`, `TextIndex`, `Bm25Segment` (extended via zero-breaking v1 reserved bytes `[14..16)` with position-less postings + Leapfrog/Galloping intersection & WAND similarity cursors), `TextDeltaStore`, `RootMemoryPool::TEXT_INDEX`, and `DeferredDropQueue`. Add a Tier-2 `src/common/types/trigram_query.{hpp,cpp}` codec/extractor, `PhysicalTrigramIndexScanNode` + `trigram_scan_candidates.{hpp,cpp}` in the optimizer, and `PhysicalTrigramIndexScan` in execution.

**Tech Stack:** C++20, RocksDB, Protobuf (`catalog.proto`), Google RE2 (existing `CompiledPosixRegex`), GoogleTest, `clang-format`, `clang-tidy`, `scripts/check_layer_deps.py`.

**Spec:** `docs/superpowers/specs/2026-12-14-trigram-inverted-index-design.md`

## Global Constraints
- Zero `dynamic_cast<...>`; canonical `src/`-relative `#include "..."`; logical blank lines and detailed English comments.
- `src/common/types/trigram_query.{hpp,cpp}` stays Tier 2 (zero `<re2/...>` or upper-layer includes).
- `src/text_index/` strictly obeys Rule 3e firewall (zero `execution/`, `optimizer/`, `parser/`, `binder/`, `ddl/`, `server/`, `columnar/`, `vector_index/`, `storage/rocks_engine.hpp`, `<rocksdb/...>`).
- `txn/lock_manager.hpp` fan-in remains `<= 20.0%`; new optimizer/execution code stays modular (`< 2,500` lines per TU).
- Backward compatibility with existing v1 `.bm25` segments and `manifest.bin` files on disk (`[14..16) == 0`).
- Full verification gate on every milestone: `cmake --build`, `format-check`, `check_layer_deps.py`, `clang-tidy --warnings-as-errors='*'`, and unit/integration tests.

## Review Focus
1. `ORDER BY similarity(col, q) DESC LIMIT K` on nullable columns without `NULLS LAST` or null-rejecting `WHERE` must NOT use `TrigramIndexScan` (must preserve PG `DESC NULLS FIRST`).
2. Malformed/RE2-unsupported regexes (e.g., `[unclosed`, backreference `\1`) must fall back to exact scan so `2201B` raises iff a non-NULL row exists (exact empty-table/all-NULL parity).
3. `LIKE`/`ILIKE` escape handling (`\%`, `\_`, `\\`, trailing `\`, malformed UTF-8) and `~*` Unicode case folding (`ſ` `U+017F`, `K` `U+212A`, non-ASCII letters like `É`) must never produce false negatives.
4. `similarity(a, b)` must produce bit-identical `FLOAT8` values regardless of whether a `USING trigram` index exists or whether `cjk_bigram` is `true` or `false`.
5. Concurrent MVCC (`REPEATABLE READ`), uncommitted RYOW `INSERT`/`UPDATE`/`DELETE`, `EVICTED -> RELOADING -> READY` cold reload, `DROP COLUMN` / `TRUNCATE` / `ALTER COLUMN TYPE`, and crash reopen recovery must maintain 100% `SeqScan` parity.

---

### Task 1: Tier-2 Trigram Codec, Query Extractors & Built-In Functions
**Files:**
- Create: `src/common/types/trigram_query.hpp`, `src/common/types/trigram_query.cpp`, `tests/unit/trigram_query_test.cpp`
- Modify: `src/function/builtins/fulltext.cpp`, `CMakeLists.txt`

**Deliverables:**
- `NormalizeTrigramCodepoint`, 4-namespace tagged gram extraction (`0x01`, `0x02`, `0x03`, `0x04`, `0x05`), `ExtractTrigramDocument(text, gram_size, cjk_bigram)` returning `text_query::TokenizedDocument` (with `weighted_doc_len` = canonical non-`0x02` count and empty `positions`).
- `ExtractCanonicalTrigrams(text)` + `ComputeTrigramSimilarity(a, b)` + `FormatTrigramForShow(tagged_gram)`.
- `TrigramBranch`, `TrigramDnfQuery`, `ExtractTrigramsFromLike(pattern, gram_size, cjk_bigram)`, `ExtractTrigramsFromRegex(pattern, case_insensitive, gram_size, cjk_bigram)`, `IntersectTrigramDnf`, `UnionTrigramDnf`.
- Register `similarity(text, text) -> float8` and `show_trgm(text) -> text[]` in `src/function/builtins/fulltext.cpp`.
- Unit tests covering ASCII, punctuation, CJK 2-gram, `gram_size = 2 | 3`, `ſ`/`K`, malformed UTF-8, `LIKE`/`ILIKE` escapes, POSIX ERE regexes, and `similarity()`/`show_trgm()`.

### Task 2: Catalog Metadata, Online DDL, MDL, `pg_catalog`, Telemetry & GUC
**Files:**
- Modify: `src/catalog/catalog_types.hpp`, `src/catalog/proto/catalog.proto`, `src/catalog/catalog_codec.cpp`, `src/catalog/catalog_store.cpp`, `src/catalog/catalog_ddl_table.cpp`, `src/catalog/catalog_ddl_index_seq.cpp`, `src/binder/bind_ddl.cpp`, `src/server/mdl_extractor.cpp`, `src/ddl/ddl_executor.cpp`, `src/ddl/alter_table_columns.cpp`, `src/ddl/alter_table_rewrite.cpp`, `src/server/session_utility.cpp`, `src/catalog/pg_catalog_virtual.hpp`, `src/catalog/pg_catalog/static_tables.cpp`, `src/catalog/pg_catalog/live_tables.cpp`, `src/catalog/pg_catalog/pg_formatters.cpp`, `src/common/engine_telemetry.hpp`, `src/common/base/config.hpp`, `src/server/session_config.hpp`, `src/execution/exec_context.hpp`, `src/server/guc_registry.cpp`, `src/server/session.cpp`, `tests/unit/virtual_catalog_test.cpp`

**Deliverables:**
- `IndexAccessMethod::TRIGRAM`, `TrigramIndexSpec`, `IndexCatalogEntry::IsTrigram()`, `IsTextInverted()`, `TextArtifactId()`.
- `CREATE INDEX ... USING trigram (col) [WITH (gram_size = 2|3, cjk_bigram = true|false)]` validation and online non-blocking pre-build/activate DDL lifecycle.
- `pg_am` (`kTrigramAmOid = 602`), `pg_class` reloptions, `pg_get_indexdef`, `rocksql_text_indexes.access_method`, and `trigram.catchup_timeout_ms` GUC.

### Task 3: `src/text_index/` Engine Upgrade (Compact Trigram Mode + Leapfrog & WAND Cursors)
**Files:**
- Modify: `src/text_index/bm25_format.hpp`, `src/text_index/bm25_format.cpp`, `src/text_index/bm25_segment.hpp`, `src/text_index/bm25_segment.cpp`, `src/text_index/text_delta_store.hpp`, `src/text_index/text_delta_store.cpp`, `src/text_index/text_index.hpp`, `src/text_index/text_index.cpp`, `src/text_index/text_index_manager.hpp`, `src/text_index/text_index_manager.cpp`, `tests/unit/text_index_test.cpp`

**Deliverables:**
- Zero-breaking reserved bytes `[14..16)` in `.bm25` and `manifest.bin` carrying `TextIndexMode` (`BM25` vs `TRIGRAM`), `gram_size`, and `cjk_bigram`.
- Position-less posting block storage (`positions_blob_` empty) for `TRIGRAM` segments + zero-retokenization compaction support.
- `TrigramDnfCursor` (rarest-first Leapfrog / Galloping intersection + multi-branch DNF deduplicating merge) and `TrigramSimilarityCursor` (exact Jaccard WAND/t-occurrence skipping with tie-safe `UpdateMinSimilarityThreshold`).
- Upgraded `Bm25SearchCursor::NextUnorderedCandidate` Leapfrog fast path for all-required BM25 queries.
- `TextIndex::SnapshotForTrigramDnf` / `SnapshotForTrigramSimilarity`, `TextDeltaStore` trigram matchers, and unified `TextIndexManager` recovery/prebuild/activate/sync/compaction/telemetry for both `BM25` and `TRIGRAM`.

### Task 4: Optimizer Candidates, CBO Costing & `PhysicalTrigramIndexScan` Operator
**Files:**
- Create: `src/optimizer/physical/trigram_scan_candidates.hpp`, `src/optimizer/physical/trigram_scan_candidates.cpp`, `src/execution/operators/trigram_index_scan.hpp`, `src/execution/operators/trigram_index_scan.cpp`
- Modify: `src/plan/physical_plan.hpp`, `src/plan/explain.cpp`, `src/optimizer/physical/physical_scan_candidates.cpp`, `src/optimizer/physical/physical_optimizer.cpp`, `src/optimizer/cbo/cost_model.hpp`, `src/optimizer/cbo/cost_model_physical.cpp`, `src/server/plan_cache_manager.cpp`, `src/execution/aqe_safety_gates.cpp`, `src/execution/pipeline_builder.cpp`, `src/execution/pipeline_builder_scans.cpp`, `CMakeLists.txt`

**Deliverables:**
- `PhysicalTrigramIndexScanNode` supporting `PATTERN_FILTER`, `SIMILARITY_FILTER`, and `SIMILARITY_TOPK`.
- Optimizer matching for `LIKE`, `ILIKE`, `~`, `~*` (including `AND`/`OR` combinations & `$1` parameters), `similarity(col, q) >= / > thresh`, and `ORDER BY similarity(col, q) DESC [NULLS LAST] LIMIT K` gated on `!nulls_first || col_is_not_null`.
- CBO cost model `EstimateTrigramIndexScanCost` competing fairly against `SeqScan` and B-tree prefix `IndexScan`.
- `PhysicalTrigramIndexScan` operator with bounded catch-up, RYOW, batched `txn->MultiGet` row verification, runtime RE2 `2201B` fallback pre-check, and exact `TxnIterator` fallback.

### Task 5: Integration Tests, Interactive Demo, Full Verification Gate & Whole-Branch Review
**Files:**
- Create: `tests/integration/trigram_index_integration_test.cpp`, `examples/13_trigram_like_regex_similarity.sql`
- Modify: `CMakeLists.txt`, `examples/README.md`

**Deliverables:**
- Comprehensive end-to-end integration test suite validating `SeqScan` vs `TrigramIndexScan` exact parity across `LIKE`, `ILIKE`, CJK 2-char, `gram_size = 2`, regex `~`/`~*` (including `2201B` empty-table parity), `similarity()` filter & Top-K (`NULLS FIRST` vs `NULLS LAST`), MVCC `REPEATABLE READ`, RYOW, eviction/cold-reload, DDL lifecycle, and reopen crash recovery.
- Clean isolated-schema interactive SQL demo + updated `examples/README.md`.
- Fresh whole-branch adversarial code review + fix pass + full build/format/deps/clang-tidy/ctest/pytest verification.
