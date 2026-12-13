# Native Full-Text Search (BM25 Inverted Index) & Hybrid Vector/Text Search (RRF) Implementation Plan

> **For agentic workers:** Implement milestone-by-milestone with grouped conventional commits (never `phase*` messages), running build + targeted tests + `clang-format` + `clang-tidy --warnings-as-errors='*'` + `scripts/check_layer_deps.py` at every commit gate.

**Goal:** Deliver RockSQL's native Okapi BM25/BM25F inverted index engine (`USING bm25`), built-in multilingual UTF-8/CJK + English tokenizers, Block-Max WAND Top-K search, 3-way CBO integration, full MVCC/RYOW/Zero-WAL/single-flight cold-reload lifecycle, and Reciprocal Rank Fusion (`rrf_score` / `rrf_score_weighted`) for hybrid Vector + Full-Text RAG search.

**Spec:** [2026-12-13-bm25-fulltext-and-hybrid-rrf-design.md](../specs/2026-12-13-bm25-fulltext-and-hybrid-rrf-design.md)

---

## Global Invariants
- Zero new `vcpkg.json` dependencies; zero `dynamic_cast<...>`; canonical `src/`-relative `#include "..."`.
- Strict module boundaries enforced by `scripts/check_layer_deps.py`:
  - `src/common/types/text_{tokenizer,query}.{hpp,cpp}` strictly inside `rocksql_common` tier 2 (`types/`).
  - `src/text_index/` strictly isolated by Rule 3e (and bidirectional Rule 3d) from upper/columnar/vector_index/function/rocksdb/asio layers.
- Strict plan invariance: tokenizer parity across `Bm25IndexScan` / `B-Tree + Filter` / `SeqScan` via `__bm25_match_tok`; non-match padding via `require_match` when `ORDER BY bm25_score(...) DESC LIMIT K` has no `WHERE ... @@@ ...`.
- Zero `clang-tidy --warnings-as-errors='*'` warnings, `.clang-format` clean, detailed English comments and logical blank lines throughout.

---

### Milestone 1: Multilingual Tokenizer, BM25 Query Parser & Built-In SQL Functions
**Files:**
- Create: `src/common/types/text_tokenizer.{hpp,cpp}`, `src/common/types/text_query.{hpp,cpp}`
- Create: `src/function/builtins/fulltext.cpp`
- Modify: `src/function/builtins/builtin_registration.hpp`, `src/function/function_registry.cpp`
- Modify: `src/parser/ast.hpp`, `src/parser/ast_format.cpp`, `src/parser/parse_expr.cpp`, `src/binder/bind_expr_ops.cpp`
- Modify: `CMakeLists.txt`
- Create Test: `tests/unit/text_tokenizer_query_test.cpp`

**Key Deliverables:**
- UTF-8 safe tokenizer (`STANDARD` with CJK unigram+bigram indexing & bigram-precision querying, `ENGLISH` with stopwords + Porter stemmer, `SIMPLE` ASCII lowercase), `+1024` inter-column position gap, byte offsets for snippet extraction.
- `ParsedBm25Query` (`AND`/`OR`/`+`/`-`/`NOT`/`"phrase"`/`"foo foo"`/unclosed quote fallback, `unique_positive_terms` deduplication).
- Operator `@@@` (`ast::BinaryOp::TEXT_BM25_MATCH`, `PropagateParamType(..., TypeId::TEXT)`), plus `bm25_match`, internal `__bm25_match_tok`, `bm25_score`, `bm25_snippet`, `rrf_score`, `rrf_score_weighted`.
- Build, run `TextTokenizerQueryTest.*`, format, `clang-tidy`, `check_layer_deps.py`, commit.

---

### Milestone 2: Persistent `.bm25` Inverted Segment, Block-Max WAND & `TextDeltaStore`
**Files:**
- Create: `src/text_index/bm25_segment.{hpp,cpp}`, `src/text_index/bm25_format.{hpp,cpp}`, `src/text_index/text_delta_store.{hpp,cpp}`
- Modify: `CMakeLists.txt`
- Create Test: `tests/unit/bm25_segment_test.cpp`

**Key Deliverables:**
- `Bm25Segment`: immutable multi-version inverted segment with 128-doc delta-varint blocks, per-block `(block_max_tf, block_min_dl)`, separate lazy-decoded phrase position streams, `live_pk_to_doc_id_` + `versioned_doc_ids_` exact MVCC corpus stats `(N, avgdl, df[t])`, dynamic per-query Block-Max WAND (strict `< threshold` pruning preserving PK tie-breaks), unordered filter cursor, and `safe_gc_ts`-gated `Compact()`.
- `bm25_format`: 80B `.bm25` header + 72B atomic `manifest.bin`, XXH3-64 checksums, overflow-safe load validation.
- `TextDeltaStore`: multi-version per-PK tokenized delta chains with `CollectVisibleMatches`, `ResolveVisible`, `PruneAtOrBelow`, `EstimatedMemoryBytes`.
- Build, run `Bm25SegmentTest.*`, format, `clang-tidy`, `check_layer_deps.py`, commit.

---

### Milestone 3: Catalog, Protobuf, DDL (`USING bm25`), `pg_catalog`, `TEXT_INDEX` Memory Pool & GUC
**Files:**
- Modify: `src/common/base/config.hpp`, `src/common/memory_pool.{hpp,cpp}`, `src/common/engine_telemetry.hpp`
- Modify: `src/catalog/catalog_types.hpp`, `src/catalog/proto/catalog.proto`, `src/catalog/catalog_codec.cpp`, `src/catalog/catalog_store.cpp`
- Modify: `src/catalog/deferred_drop_queue.{hpp,cpp}`, `src/catalog/catalog_ddl_index_seq.cpp`, `src/catalog/catalog_ddl_table.cpp`
- Modify: `src/catalog/pg_catalog_virtual.hpp`, `src/catalog/pg_catalog/static_tables.cpp`, `src/catalog/pg_catalog/pg_formatters.cpp`, `src/catalog/pg_catalog/live_tables.cpp`, `src/catalog/pg_catalog/registry.cpp`
- Modify: `src/parser/parse_ddl.cpp`, `src/binder/bind_ddl.cpp`, `src/server/mdl_extractor.cpp`
- Modify: `src/txn/txn_ddl_journal.hpp`, `src/txn/txn_manager.{hpp,cpp}`, `src/txn/txn_commit_barrier.cpp`
- Modify: `src/ddl/ddl_context.hpp`, `src/ddl/ddl_executor.cpp`, `src/ddl/alter_table_columns.cpp`, `src/ddl/alter_table_rewrite.cpp`
- Modify: `src/execution/exec_context.hpp`, `src/server/session_config.hpp`, `src/server/session.cpp`, `src/server/guc_registry.cpp`

**Key Deliverables:**
- `IndexAccessMethod::BM25`, `Bm25IndexSpec`, `kBm25AmOid = 601`, `rocksql_text_indexes` virtual view, `MemoryPoolKind::TEXT_INDEX = 9` (25%/25% combined 50% sidecar default ceiling), `bm25.catchup_timeout_ms` GUC, `SHARE_UPDATE_EXCLUSIVE` MDL, `DeferredDropQueue` text artifact IDs + `CatalogStore` ID recovery, `ALTER TABLE` protection/rotation, and conflicting-tokenizer guard on identical column lists.
- Build, run catalog/virtual-catalog/GUC tests, format, `clang-tidy`, `check_layer_deps.py`, commit.

---

### Milestone 4: `TextIndex` & `TextIndexManager` Lifecycle, Cold Reload, `Database` Wiring & Firewall
**Files:**
- Create: `src/text_index/text_index.{hpp,cpp}`, `src/text_index/text_index_manager.{hpp,cpp}`
- Modify: `CMakeLists.txt`, `scripts/check_layer_deps.py` (Rule 3d + Rule 3e)
- Modify: `src/server/database.{hpp,cpp}`, `src/server/session_utility.cpp`, `src/ddl/ddl_executor.cpp`

**Key Deliverables:**
- `TextIndex` (`READY`/`RESYNCING`/`EVICTED`/`RELOADING`/`DROPPING`, `mu_`-guarded `EvictFromMemory`, CAS `InstallReloadedSegment`/`InstallResyncedSegment`, crash-safe `CompactAndCheckpoint`).
- `TextIndexManager` (Zero-WAL `RecoverOnOpen`, online `PrebuildIndexSnapshotToDir` + `ActivatePrebuiltIndex`, `ChangeStream` sync with `sync_mutex()` TOCTOU re-check, `try_to_lock` LRU eviction, single-flight cold reload with Dekker fence + off-lock tail replay + anti-thrash cap, `Database::RunGcPass` watermark & `VACUUM` wiring).
- Build, run unit/DDL tests, format, `clang-tidy`, `check_layer_deps.py`, commit.

---

### Milestone 5: `PhysicalBm25IndexScan`, 3-Way CBO, Plan Cache, AQE, `EXPLAIN` & Operator
**Files:**
- Modify: `src/plan/physical_plan.hpp`, `src/plan/explain.cpp`
- Modify: `src/optimizer/cbo/cost_model.hpp`, `src/optimizer/cbo/cost_model_physical.cpp`
- Modify: `src/optimizer/physical/physical_scan_candidates.cpp`, `src/optimizer/physical/physical_optimizer.cpp`
- Modify: `src/server/plan_cache_manager.cpp`, `src/execution/aqe_safety_gates.cpp`
- Create: `src/execution/operators/bm25_index_scan.{hpp,cpp}`
- Modify: `src/execution/pipeline_builder.cpp`, `src/execution/pipeline_builder_scans.cpp`, `src/execution/pipeline_telemetry.{hpp,cpp}`, `CMakeLists.txt`
- Create Test: `tests/unit/bm25_optimizer_test.cpp`

**Key Deliverables:**
- `TryBuildBm25TopKCandidate` (recursive compound `bm25_score` substitution, `require_match`, 3-way CBO), `LowerGetLeaf` unordered `@@@`/`bm25_match` scan + `zero_output_cols` + `__bm25_match_tok` rewrite on non-BM25 paths.
- `PhysicalBm25IndexScan` operator with live Block-Max WAND threshold updates, RYOW + Delta exact corpus stats merge, `!require_match` non-match fallback, `SERIALIZABLE` SSI prefix lock, and telemetry counters.
- Build, run `Bm25OptimizerTest.*` & existing optimizer/execution tests, format, `clang-tidy`, `check_layer_deps.py`, commit.

---

### Milestone 6: Integration/Concurrency Tests, `SIGKILL` Recovery, Live E2E, Example & Benchmarks
**Files:**
- Create: `tests/integration/bm25_hybrid_search_integration_test.cpp`
- Modify: `tests/integration/sigkill_crash_recovery_test.cpp`, `tests/e2e/test_pg_ecosystem.py`
- Create: `examples/10_hybrid_search_rag.sql`, `benchmarks/micro/bench_bm25_search.cpp`
- Modify: `CMakeLists.txt`

**Key Deliverables:**
- Full SQL parity (single & multi-column weighted BM25F, CJK+English, `'english'` tokenizer plan invariance, `!require_match` padding, phrase/AND/NOT, `bm25_snippet`), MVCC/RYOW, online DDL, 8-thread cold reload + post-eviction DML (`reload_count == 1`), anti-thrash sibling protection, concurrent `DROP INDEX` during reload, Hybrid `SQ8` HNSW + `BM25F` RRF queries, `SIGKILL` Zero-WAL recovery, live `psql`/`psycopg3` E2E, runnable `hybrid_rag` example, and WAND/Hybrid micro-benchmarks.

---

### Milestone 7: Full Verification Gate & Whole-Branch Code Review
- Run `format-check`, `clang-tidy --warnings-as-errors='*'` on all new/modified `src/` TUs, `scripts/check_layer_deps.py`, full `ctest -LE e2e`, `AsioServerTest`, live `pytest`, and `rocksql_bench_bm25_search`.
- Dispatch ONE fresh whole-branch code reviewer (`research` subagent), fix all Critical/Important findings with regression tests, re-verify full gate, and commit.
