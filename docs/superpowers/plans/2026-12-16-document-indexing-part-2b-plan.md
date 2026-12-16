# RockSQL Stage 2 Part 2B — Inline GIN Inverted Index & JSONB Structural CBO Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (or superpowers:subagent-driven-development) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver inline transactional `USING gin` inverted indexes (`jsonb_ops` and `jsonb_path_ops`, plain/expression/partial) stored in RocksDB `cf_index`, streaming Zig-Zag `Seek()` execution via `PhysicalGinIndexScan`, unified inline DML/DDL maintenance, and compact off-snapshot `JsonbColumnStats` CBO selectivity & costing.

**Architecture:** Extends Part 2A's unified `IsInlineIndex()` pipeline (`CompiledInlineIndex` + `inline_index_eval` + `index_backfill`) with prefix-free GIN posting entries `[0x02][sid:4B][iid:4B][gin_key][pk_cols]`, adds forward-only monotonic `Seek()` across `SortedSpillFile` → `SpillMergeCursor` → `TxnWriteBuffer::Iterator` → `TxnIterator` so `AndCursor` runs $O(\log N)$ Leapfrog intersections without buffering posting lists, and integrates `PhysicalGinIndexScan` + `JsonbColumnStats` directly into `LowerGetLeaf` and `selectivity_extended.cpp`.

**Tech Stack:** C++20, RocksDB (User-Defined Timestamps), Protobuf, XXH3 (`<xxh3.h>`), `ankerl::unordered_dense`, GoogleTest, CMake/CTest, Python `psycopg` E2E, `scripts/check_layer_deps.py`.

**Spec:** [2026-12-16-document-indexing-part-2b-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-12-16-document-indexing-part-2b-design.md)

## Global Constraints
- Follow RockSQL C++20 code style: logical blank lines, detailed doc/inline comments, `.clang-format` clean, zero `src/` compiler warnings.
- Strict compile-firewall compliance (`python3 scripts/check_layer_deps.py`: 0 errors, 0 cycles, 0 oversized TUs). Watch `src/catalog/catalog_codec.cpp` (currently 2,477 lines vs 2,500 soft LOC limit — split out a focused helper TU if needed to stay under 2,500 lines).
- Zero `std::unordered_map` / `std::unordered_set` inside `src/optimizer/` (use `ankerl::unordered_dense` or sorted `std::vector`).
- Every new `cf_index` GIN posting write MUST use `WriteIntent::INSERT` (never `UPDATE_OR_DELETE`).
- Never truncate `OR` arms in `SimplifyGinQueryNode`; only `AND` may be capped at `kMaxGinQueryTerms = 64` (any `OR` > 64 or total cursor budget > 64 degrades to `FULL_SCAN_REQUIRED`).
- Grouped, meaningful semantic commits per task — never `phase*` commit messages or test filenames.

## Review Focus
1. **2-Row PK Swap with Shared GIN Term (`UPDATE t SET id = 3 - id`)**: Must execute Step C1 (delete ALL old GIN posting keys across buffered plans) before Step C2 (put ALL new GIN posting keys) so row 2's delete cannot clobber row 1's newly written `(term, pk=2)` entry (pinned in Task 4).
2. **Spilled `TxnWriteBuffer::Iterator::Seek()` with Eager `AdvanceMerge()` & `ROLLBACK TO SAVEPOINT`**: `Seek()` must check `merge_->cur_key`, seek `merge_->cursor`, and unconditionally invoke `AdvanceMerge()` so `ERASED` tombstones are skipped and cached keys never go stale (pinned in Task 3).
3. **`REPEATABLE READ` / `SERIALIZABLE` Plan Cache Snapshot Safety**: `PlanCacheManager::CollectPlanMaxIndexCreatedCommitTs` must inspect `GIN_INDEX_SCAN` so older snapshots never reuse a cached plan referencing a newer GIN index (pinned in Task 5 & Task 6).
4. **Prepared Statement `$1` Runtime `FULL_SCAN_REQUIRED` / `EMPTY_MATCH` + Legacy `TEXT` Array Literal (`'{a,b}'`)**: `$1 = '{}'::jsonb`, `$1 = NULL`, malformed `'{bad'` (`22P02` via `residual_filter`), and `?& ARRAY['a', NULL]` must match `SeqScan` bit-for-bit (pinned in Task 1 & Task 6).
5. **Unindexed `doc->>'k' = '42'` / `'true'` Selectivity & Partial GIN `IndexStats::indexed_frac`**: `ANALYZE` must compile partial GIN predicates in `CompileAnalyzeIndexSpecs`, `EstimateGinIndexScanCost` must not double-count partial predicates, and `doc->>'k' = '42'` must probe both `STRING` and canonical `NUMBER`/`BOOL` leaf hashes in `top_path_vals` (pinned in Task 6).

---

### Task 1: Prefix-Free GIN Key Codecs & `GinQueryNode` Builder

**Files:**
- Modify: `src/common/base/hash_utils.hpp` (add `HashRawBytes128` / `HashBytes128` via `XXH3_128bits_withSeed`)
- Modify: `src/common/types/jsonb_internal.hpp` & `src/common/types/jsonb_key_codec.cpp` (expose `EncodeBytesChunked` and `EncodeJsonbNumberCanonical` in `rocksql::jsonb::detail`)
- Create: `src/common/types/jsonb_gin.hpp` & `src/common/types/jsonb_gin.cpp`
- Modify: `CMakeLists.txt` (add `src/common/types/jsonb_gin.cpp` to `rocksql_common` and `tests/unit/jsonb_gin_test.cpp` to `rocksql_storage_txn_tests`)
- Modify: `scripts/check_layer_deps.py` (allow `common/types/jsonb_gin.cpp` to include `jsonb_internal.hpp`)
- Create: `tests/unit/jsonb_gin_test.cpp`

**Interfaces:**
- Produces (`src/common/base/hash_utils.hpp`):
  - `std::pair<uint64_t, uint64_t> HashRawBytes128(const void* data, size_t len, uint64_t seed = 0) noexcept`
  - `std::pair<uint64_t, uint64_t> HashBytes128(std::string_view data, uint64_t seed = 0) noexcept`
- Produces (`src/common/types/jsonb_gin.hpp` in namespace `rocksql::jsonb`):
  - `enum class GinQueryNodeKind : uint8_t { TERM = 0, AND = 1, OR = 2, EMPTY_MATCH = 3, FULL_SCAN_REQUIRED = 4 };`
  - `struct GinQueryNode { GinQueryNodeKind kind = GinQueryNodeKind::FULL_SCAN_REQUIRED; std::string key; std::vector<GinQueryNode> children; };`
  - `constexpr size_t kMaxGinStringKeyBytes = 1024;`, `constexpr size_t kMaxGinQueryTerms = 64;`
  - `std::string EncodeGinKeyOrElemString(std::string_view s);` (`0x01` + chunked, or `0x02` + 16B XXH3_128)
  - `std::string EncodeGinObjectValueString(std::string_view s);` (`0x03` + chunked, or `0x04` + 16B XXH3_128)
  - `uint64_t ComputeJsonbPathLeafHash(std::span<const std::string_view> object_path, BinaryTag leaf_tag, std::string_view canonical_payload);`
  - `void ExtractGinKeys(GinOpClassKind opclass, std::string_view jsonb_bin, std::vector<std::string>* out_sorted_unique);`
  - `void ExtractJsonbTopLevelExistsKeys(std::string_view jsonb_bin, size_t max_key_bytes, std::vector<std::string>* out_sorted_unique);`
  - `void ExtractJsonbPathLeafHashes(std::string_view jsonb_bin, std::vector<uint64_t>* out_sorted_unique);`
  - `GinQueryNode SimplifyGinQueryNode(GinQueryNode node);`
  - `GinQueryNode ExtractGinQueryPlan(GinOpClassKind opclass, BinaryOp op, const Value& rhs_val);`
  - `uint32_t CountGinQueryTerms(const GinQueryNode& node) noexcept;`
  - `bool ParsePgTextArrayLiteral(std::string_view text, std::vector<std::optional<std::string>>* out_elements);`

- [ ] **Step 1: Write failing unit tests in `tests/unit/jsonb_gin_test.cpp`**
  - Cover `jsonb_ops` tags (`0x01..0x07`), `> 1024B` `XXH3_128bits` hashed fallback (`0x02`/`0x04`), canonical number equivalence (`1 == 1.0 == 1e0`, `0 == -0.0`), top-level array vs nested object string containment soundness (`Keys(rhs) ⊆ Keys(lhs)` across all `BinaryContains == true` cases), `jsonb_path_ops` 9B `[0x10][8B]` hashes, randomized prefix-freedom property check, `ExtractGinQueryPlan` for `@>`, `<@`, `?`, `?|`, `?&` (including `ARRAY<TEXT>` and legacy PG `TEXT` literals `'{a,b}'`, malformed `'{bad'` → `FULL_SCAN_REQUIRED`, `?&` with `NULL` → `EMPTY_MATCH`, `?& ARRAY[]` → `FULL_SCAN_REQUIRED`), and `SimplifyGinQueryNode` (truncating `AND > 64` while degrading `OR > 64` to `FULL_SCAN_REQUIRED`).
- [ ] **Step 2: Register files in `CMakeLists.txt` & `scripts/check_layer_deps.py`, verify build fails (RED)**
  - Run: `cmake --build build --target rocksql_storage_txn_tests`
- [ ] **Step 3: Implement `hash_utils.hpp`, `jsonb_internal.hpp`/`jsonb_key_codec.cpp` exports, and `src/common/types/jsonb_gin.{hpp,cpp}`**
- [ ] **Step 4: Build & run `jsonb_gin_test` + `check_layer_deps.py` (GREEN)**
  - Run: `cmake --build build --target rocksql_storage_txn_tests && ./build/rocksql_storage_txn_tests --gtest_filter='JsonbGin*'`
- [ ] **Step 5: Commit**
  - Commit message: `feat(jsonb): add prefix-free GIN key codecs and query plan builder`

---

### Task 2: GIN Access Method Registration, Catalog Metadata, Parser/Binder & `DROP TABLE` Cleanup

**Files:**
- Modify: `src/common/base/index_enums.hpp` (add `IndexAccessMethod::GIN = 5`, `GinOpClassKind`)
- Modify: `src/catalog/index_am.hpp` & `src/catalog/index_am.cpp` (add `kIndexAmOidGin = 2742`, `GinIndexSpec`, 6th `IndexAmDescriptor`)
- Modify: `src/catalog/catalog_types.hpp` (add `IndexCatalogEntry::IsGin()`)
- Modify: `src/catalog/pg_catalog_virtual.hpp` & `src/catalog/pg_catalog/static_tables.cpp` (add `kGinAmOid = 2742` + `static_assert`)
- Modify: `src/catalog/proto/catalog.proto` (add `INDEX_AM_GIN = 5`, `GinIndexSpecPb`, tag `15` on `IndexCatalogEntryPb`)
- Modify: `src/catalog/catalog_codec.cpp` (serialize/deserialize `INDEX_AM_GIN` + `GinIndexSpecPb`; ensure LOC stays clean)
- Modify: `src/catalog/catalog_ddl_table.cpp:42` (`!idx.IsBtree()` → `!idx.IsInlineIndex()`)
- Modify: `src/parser/parse_ddl.cpp` (allow `"gin"` AM and custom opclass when `is_hnsw || is_gin`)
- Modify: `src/binder/bind_ddl_index.cpp` (allow expression/partial GIN, validate `JSONB` key type and `jsonb_ops`/`jsonb_path_ops` → `42704` on invalid type/opclass)
- Modify: `src/binder/bound_stmt.hpp` & `src/binder/bind_ddl_alter.cpp` (add `gin_opclass` to `BoundInlineIndex` + copy in `Clone()` and `BindSingleInlineIndex`)
- Modify: `src/plan/physical_expr.hpp` & `src/optimizer/physical/physical_expr_lowering.cpp` (add `gin_opclass` to `CompiledInlineIndex` + copy in `LowerSimpleInlineIndex`/`LowerInlineIndexes`)
- Modify: `tests/unit/index_am_test.cpp`, `tests/unit/virtual_catalog_test.cpp`, `tests/integration/pg_catalog_test.cpp`, `tests/sqllogictest/suites/pg_catalog.test`

**Interfaces:**
- Consumes: `GinOpClassKind` (`src/common/base/index_enums.hpp`)
- Produces: `IndexAccessMethod::GIN`, `kIndexAmOidGin = 2742`, `GinIndexSpec`, `IndexCatalogEntry::IsGin()`, `BoundInlineIndex::gin_opclass`, `CompiledInlineIndex::gin_opclass`.

- [ ] **Step 1: Update & extend unit tests in `tests/unit/index_am_test.cpp` (and catalog codec round-trip test)**
  - Assert `all.size() == 6u`, `ParseIndexAccessMethod("gin") == IndexAccessMethod::GIN`, `pg_am_oid == 2742`, `IsSidecarIndex(GIN) == false`, `GinIndexSpec` equality & `format_key_column_suffix` (`""` for `JSONB_OPS`, `"jsonb_path_ops"` for `JSONB_PATH_OPS`).
- [ ] **Step 2: Implement catalog/AM/Protobuf/parser/binder/lowering updates across the files above**
- [ ] **Step 3: Update the remaining 3 `pg_am` test assertions (`virtual_catalog_test.cpp`, `pg_catalog_test.cpp`, `pg_catalog.test`)**
- [ ] **Step 4: Build & run targeted unit/integration/SLT tests + `check_layer_deps.py`**
  - Run: `cmake --build build && ctest --test-dir build --output-on-failure -R "IndexAm|VirtualCatalog|PgCatalog|ParserTest|DmlIndexParserBinder"`
- [ ] **Step 5: Commit**
  - Commit message: `feat(catalog): register GIN access method, opclass metadata, and DDL validation`

---

### Task 3: Forward-Only Monotonic `Seek()` Across Spill Runs, `TxnWriteBuffer`, and `TxnIterator`

**Files:**
- Modify: `src/storage/key_codec.hpp` & `src/storage/key_codec.cpp` (add `EncodeGinTermPrefix`, `EncodeGinIndexKey`, `BuildTableLogicalKeyFromGinEntry`)
- Modify: `src/runtime/sorted_spill_file.hpp` & `src/runtime/sorted_spill_file.cpp` (retain `fwd_run_`/`fwd_fd_` on `RunCursor`; implement `RunCursor::Seek`, `SpillMergeCursor::MemorySource::Seek` with default linear fallback, `SpillMergeCursor::Seek`)
- Modify: `src/txn/txn_write_buffer.hpp` & `src/txn/txn_write_buffer.cpp` (store `const CommittedMap*` + `end_key` on `CommittedMemSource` and override `Seek` via `lower_bound`; implement `TxnWriteBuffer::Iterator::Seek` handling both fast-path and spilled `MergeState` with `cur_key` check + unconditional `AdvanceMerge()`)
- Modify: `src/txn/txn_iterator.hpp` & `src/txn/txn_iterator.cpp` (implement `TxnIterator::Seek(std::string_view target_key)`)
- Create: `tests/unit/txn_iterator_seek_test.cpp`
- Modify: `CMakeLists.txt` (add `tests/unit/txn_iterator_seek_test.cpp` to `rocksql_storage_txn_tests`)

**Interfaces:**
- Produces (`src/storage/key_codec.hpp`):
  - `std::string KeyCodec::EncodeGinTermPrefix(uint32_t storage_id, uint32_t index_id, std::string_view gin_key);`
  - `std::string KeyCodec::EncodeGinIndexKey(uint32_t storage_id, uint32_t index_id, std::string_view gin_key, std::span<const Value> pk_vals);`
  - `std::string KeyCodec::BuildTableLogicalKeyFromGinEntry(uint32_t table_storage_id, std::string_view encoded_pk_suffix);`
- Produces: `Status RunCursor::Seek(std::string_view target_key);`, `Status SpillMergeCursor::Seek(std::string_view target_key);`, `Status TxnWriteBuffer::Iterator::Seek(std::string_view target_key);`, `void TxnIterator::Seek(std::string_view target_key);`

- [ ] **Step 1: Write failing unit tests in `tests/unit/txn_iterator_seek_test.cpp`**
  - Test `KeyCodec::EncodeGinIndexKey` / `EncodeGinTermPrefix` / `BuildTableLogicalKeyFromGinEntry`.
  - Test `TxnIterator::Seek()` across: (a) pure RocksDB keys, (b) in-memory `TxnWriteBuffer` RYOW puts/overwrites/deletes, (c) **spilled** `TxnWriteBuffer` (`memory_budget_bytes` small enough to trigger multi-run `SortedSpillFile` with `> 64 KiB` sparse-index anchor jumps!), (d) `ROLLBACK TO SAVEPOINT` `ERASED` shadowing inside spilled runs, (e) monotonic no-op when `target_key <= LogicalKey()`, and (f) `[start_key, end_key)` boundary exhaustion.
- [ ] **Step 2: Verify build fails (RED)**
- [ ] **Step 3: Implement `KeyCodec` GIN helpers and the `Seek()` stack across `sorted_spill_file`, `txn_write_buffer`, and `txn_iterator`**
- [ ] **Step 4: Build & run `txn_iterator_seek_test` + existing storage/txn tests (GREEN)**
  - Run: `cmake --build build --target rocksql_storage_txn_tests && ./build/rocksql_storage_txn_tests --gtest_filter='TxnIteratorSeek*:SortedSpill*:TxnWriteBuffer*'`
- [ ] **Step 5: Commit**
  - Commit message: `feat(txn): add forward monotonic Seek across spill runs, write buffer, and TxnIterator`

---

### Task 4: Unified Inline GIN Maintenance Across DML, `UpdatePlanBuffer`, FK, and DDL

**Files:**
- Modify: `src/execution/inline_index_eval.hpp` & `src/execution/inline_index_eval.cpp` (add `EvalGinIndexKeys` and `EmitGinIndexDiff` using `WriteIntent::INSERT`)
- Modify: `src/execution/operators/insert.cpp` (plain `INSERT`, `COPY`, and `ON CONFLICT DO UPDATE` GIN maintenance)
- Modify: `src/execution/operators/delete.cpp` (GIN key deletion)
- Modify: `src/execution/operators/update_plan_buffer.hpp` & `src/execution/operators/update_plan_buffer.cpp` (optional `old_encoded_row` serialized when `has_affected_gin_indexes_`, skip `EvalBtreeIndexRecord` for GIN in `Append`)
- Modify: `src/execution/operators/update.cpp` (streaming fast-path `EmitGinIndexDiff`; `FinalizeSlowPath` two-phase Step C1 deletes ALL old GIN keys before Step C2 puts ALL new GIN keys when `modifies_pk_`, or single-pass `EmitGinIndexDiff` when `!modifies_pk_`)
- Modify: `src/execution/operators/lock_rows.cpp` (`RecordRowIndexConflictTs` GIN dispatch)
- Modify: `src/execution/fk_enforcer.cpp` (`ApplyChildWaveDelete` and `ApplyChildWaveUpdate` GIN dispatch with two-phase PK-change safety)
- Modify: `src/ddl/ddl_executor.cpp:533`, `src/catalog/catalog_ddl_index_seq.cpp`, `src/ddl/index_backfill.cpp` (route all `GIN` `CREATE INDEX` through `BackfillInlineIndexInTxn`, emit GIN keys with `WriteIntent::INSERT`)
- Modify: `src/ddl/alter_table_columns.cpp:1259-1455` & `src/ddl/alter_table_rewrite.cpp:488,725` (validate plain + expression GIN on `ALTER COLUMN TYPE`; rebuild GIN keys in both rewrite paths)
- Create: `tests/integration/jsonb_gin_dml_ddl_test.cpp` (registered in `CMakeLists.txt`)

**Interfaces:**
- Consumes: `jsonb::ExtractGinKeys` (Task 1), `KeyCodec::EncodeGinIndexKey` (Task 3), `CompiledInlineIndex::gin_opclass` (Task 2)
- Produces (`src/execution/inline_index_eval.hpp`):
  - `Result<std::vector<std::string>> EvalGinIndexKeys(const CompiledInlineIndex& idx, std::span<const LogicalType> user_schema_types, std::span<const Value> row, const ExecContext* exec_ctx, DataChunk* reusable_row_chunk = nullptr);`
  - `Status EmitGinIndexDiff(const CompiledInlineIndex& idx, uint32_t write_storage_id, std::span<const Value> old_pk_vals, std::span<const Value> new_pk_vals, std::span<const std::string> old_keys, std::span<const std::string> new_keys, Transaction* txn);`

- [ ] **Step 1: Write failing integration tests in `tests/integration/jsonb_gin_dml_ddl_test.cpp`**
  - Verify `CREATE INDEX ... USING gin` (plain, `jsonb_path_ops`, expression, partial, rollback, `SAVEPOINT`), `INSERT`, `COPY FROM`, `ON CONFLICT DO UPDATE`, `UPDATE` (PK-unchanged symmetric diff + **2-row PK-swap `UPDATE t SET id = 3 - id` with low `work_mem` spill**!), `DELETE`, `FkEnforcer` `ON DELETE/UPDATE CASCADE`, `ALTER TABLE` (`ADD`/`DROP`/`RENAME`/`ALTER TYPE` rejection & rebuild), `DROP INDEX`/`DROP TABLE`/`TRUNCATE` zero leftover `cf_index` keys (verified directly via storage prefix scan!).
- [ ] **Step 2: Implement `EvalGinIndexKeys` / `EmitGinIndexDiff` and wire all 8 DML/DDL paths**
- [ ] **Step 3: Build & run `jsonb_gin_dml_ddl_test` + Part 2A regression tests + `check_layer_deps.py`**
  - Run: `cmake --build build --target rocksql_integration_tests && ./build/rocksql_integration_tests --gtest_filter='JsonbGinDmlDdl*:ExprPartialIndex*:GeneratedColumn*'`
- [ ] **Step 4: Commit**
  - Commit message: `feat(index): add inline GIN maintenance across DML, UpdatePlanBuffer, FK, and DDL`

---

### Task 5: `PhysicalGinIndexScan` Streaming Zig-Zag Operator & Exhaustive Plan Plumbing

**Files:**
- Modify: `src/plan/physical_plan.hpp` (`GinScanExprKind`, `GinScanExpr`, `PhysicalPlanKind::GIN_INDEX_SCAN`, `PhysicalGinIndexScanNode`, `OperatorTelemetry` GIN counters, `Clone`, `ForEachChild`, `ForEachPhysicalNodeExpr`)
- Modify: `src/plan/explain.cpp` (`FormatNodeLine`, `is_storage_op`, `EXPLAIN ANALYZE` GIN telemetry)
- Modify: `src/execution/pipeline.hpp` & `src/execution/telemetry.cpp` (`AddGinIndexStats`)
- Create: `src/execution/operators/gin_index_scan.hpp` & `src/execution/operators/gin_index_scan.cpp` (`GinPkCursor`, `TermCursor`, `AndCursor` Leapfrog/Zig-Zag, `OrCursor` min-heap, `PhysicalGinIndexScan` with `$1` dynamic eval, `EMPTY_MATCH`/`FULL_SCAN_REQUIRED` fallback, batched `MultiGet` + vectorized `residual_filter`)
- Modify: `src/execution/pipeline_builder.cpp` & `src/execution/pipeline_builder_scans.cpp`
- Modify: `src/execution/aqe_safety_gates.cpp` (`IsSubtreeSafeForEmptyBuildSkip`)
- Modify: `src/server/plan_cache_manager.cpp` (`ComputePhysicalPlanShapeHash`, `CollectPlanTableDependencies`, and **`CollectPlanMaxIndexCreatedCommitTs`**)
- Modify: `src/optimizer/physical/physical_optimizer.cpp` (`MarkSubtreePreserveOrder`)
- Modify: `src/optimizer/cbo/cost_model.hpp` & `src/optimizer/cbo/cost_model_physical.cpp` (`EstimateGinIndexScanCost`, `ResolvePhysicalColumnSourcesImpl`, `EstimatePhysicalNode`, `PhysicalSubtreeHasParallelSource`)
- Modify: `CMakeLists.txt` (add `src/execution/operators/gin_index_scan.cpp` to `rocksql_execution`)

**Interfaces:**
- Consumes: `TxnIterator::Seek` (Task 3), `jsonb::ExtractGinQueryPlan` / `SimplifyGinQueryNode` (Task 1), `KeyCodec::EncodeGinTermPrefix` / `BuildTableLogicalKeyFromGinEntry` (Task 3)
- Produces: `PhysicalGinIndexScanNode`, `PhysicalGinIndexScan`, `CostModel::EstimateGinIndexScanCost`.

- [ ] **Step 1: Add `PhysicalGinIndexScanNode`, `GinScanExpr`, `OperatorTelemetry`, and all exhaustive switches (`physical_plan.hpp`, `explain.cpp`, `pipeline.hpp`, `telemetry.cpp`, `aqe_safety_gates.cpp`, `plan_cache_manager.cpp`, `physical_optimizer.cpp`, `cost_model*.cpp`)**
- [ ] **Step 2: Implement `src/execution/operators/gin_index_scan.{hpp,cpp}` and wire `pipeline_builder*.cpp`**
  - Verify zero-copy PK slicing, 1,024-seek cooperative cancellation check inside `AndCursor`, deduplicated `OrCursor`, batched `kGinBatchSize = 1024` `MultiGet`, loop until non-empty chunk or exhausted, and transparent `cf_data` range-scan fallback on `FULL_SCAN_REQUIRED`.
- [ ] **Step 3: Build entire workspace (`cmake --build build`) with 0 warnings and run `check_layer_deps.py`**
- [ ] **Step 4: Commit**
  - Commit message: `feat(execution): add PhysicalGinIndexScan streaming Zig-Zag operator and plan plumbing`

---

### Task 6: Optimizer GIN Discovery, Off-Snapshot `JsonbColumnStats`, & Unified CBO

**Files:**
- Modify: `src/catalog/catalog_types.hpp` (add `JsonbKeyFreq`, `JsonbPathValFreq`, `JsonbColumnStats`, `ColumnStats::jsonb_stats` + `operator==`)
- Modify: `src/catalog/proto/catalog.proto` (add `JsonbKeyFreqPb`, `JsonbPathValFreqPb`, `JsonbColumnStatsPb`, tag `9` on `ColumnStatsPb`)
- Modify: `src/catalog/catalog_codec.cpp` (serialize/deserialize `jsonb_stats`; if approaching 2,500 LOC, split stats serialization cleanly into `src/catalog/catalog_stats_codec.cpp` so every TU stays well under the soft limit!)
- Modify: `src/execution/stats/stats_analyzer.hpp` & `src/execution/stats/stats_analyzer.cpp` (bounded per-column `JsonbDocReservoir` independent of 1 KiB scalar cap: 4096 docs, 64 KiB max doc, <= 16 MiB soft cap; off-snapshot Top-128 `top_keys` + Top-128 `top_path_vals` + `avg_keys_per_doc`)
- Modify: `src/server/session_utility.cpp:87-135` (`CompileAnalyzeIndexSpecs`: include `idx.IsGin() && idx.HasPredicate()` with `expr_keys = {}` so partial GIN populates `IndexStats::indexed_frac`)
- Modify: `src/optimizer/cbo/selectivity_extended.cpp` (templatized JSONB selectivity over `Traits` for `?`, `?|`, `?&`, `@>`, `<@`, unindexed `doc->>'k' = 'v'` probing both `STRING` and `NUMBER`/`BOOL` leaf hashes, `$1` heuristic fallback)
- Create: `src/optimizer/physical/physical_gin_candidates.hpp` & `src/optimizer/physical/physical_gin_candidates.cpp`
- Modify: `src/optimizer/physical/physical_optimizer_internal.hpp` & `src/optimizer/physical/physical_scan_candidates.cpp` (wire Candidate `2e` `TryBuildGinFilterCandidate` into `LowerGetLeaf`)
- Modify: `CMakeLists.txt` & `scripts/check_layer_deps.py` (register `physical_gin_candidates.cpp` in `rocksql_frontend`, `CORE_PRIVATE_HEADER_RULES`, and `phys_lowering_tus`; register new integration tests)
- Create: `tests/integration/jsonb_gin_index_test.cpp` & `tests/integration/jsonb_gin_cbo_test.cpp`

**Interfaces:**
- Consumes: `PhysicalGinIndexScanNode`, `CostModel::EstimateGinIndexScanCost` (Task 5), `ExtractJsonbTopLevelExistsKeys`, `ExtractJsonbPathLeafHashes`, `ComputeJsonbPathLeafHash` (Task 1)
- Produces: End-to-end SQL `USING gin` query acceleration + `ANALYZE` `JsonbColumnStats` + CBO plan selection.

- [ ] **Step 1: Write failing integration tests in `tests/integration/jsonb_gin_index_test.cpp` and `tests/integration/jsonb_gin_cbo_test.cpp`**
  - `jsonb_gin_index_test.cpp`: `jsonb_ops` & `jsonb_path_ops` plan selection (`EXPLAIN`), expression GIN, partial GIN, **randomized differential parity** (`GinIndexScan` vs `enable_indexscan = off` across `@>`, `<@`, `?`, `?|`, `?&`, nested `AND`/`OR`, empty `{}`/`[]`, NULLs, `> 1024B` strings, numeric scale equivalence), prepared `$1` runtime `FULL_SCAN_REQUIRED` (`$1 = '{}'`) + `EMPTY_MATCH` (`$1 = NULL`) + malformed text array `22P02`, `REPEATABLE READ` snapshot gating + PlanCache safety, `SERIALIZABLE` SSI rw-antidependency (`40001` including empty posting list `doc ? 'missing'`), `DROP INDEX` plan-cache invalidation, and `EXPLAIN ANALYZE` GIN telemetry counters.
  - `jsonb_gin_cbo_test.cpp`: `ANALYZE` collecting `JsonbColumnStats` on > 1 KiB docs + persistence across DB reopen, top-level-only `top_keys` accuracy, selective `@>`/`?`/`?|`/`?&` choosing `GinIndexScan` vs high-frequency `doc ? 'common'` choosing `SeqScan`, `jsonb_path_ops` beating `jsonb_ops` on `@>`, partial GIN (`indexed_frac`) beating full GIN, and unindexed `doc->>'k' = '42'` / `'true'` / `'rare'` selectivity accuracy.
- [ ] **Step 2: Implement `JsonbColumnStats` (Catalog + Protobuf + `stats_analyzer` + `CompileAnalyzeIndexSpecs`)**
- [ ] **Step 3: Implement JSONB selectivity in `selectivity_extended.cpp` and `physical_gin_candidates.{hpp,cpp}` wired into `LowerGetLeaf`**
- [ ] **Step 4: Build & run `jsonb_gin_index_test` + `jsonb_gin_cbo_test` + `check_layer_deps.py` (GREEN)**
  - Run: `cmake --build build --target rocksql_integration_tests && ./build/rocksql_integration_tests --gtest_filter='JsonbGin*'`
- [ ] **Step 5: Commit**
  - Commit message: `feat(optimizer): add GIN candidate matching and JSONB structural CBO statistics`

---

### Task 7: Live Wire E2E, SQL Reference, Full Verification & Whole-Branch Review

**Files:**
- Modify: `tests/e2e/test_document_indexing.py` (add `test_jsonb_gin_indexes_e2e` covering `USING gin`, `jsonb_path_ops`, expression/partial GIN, prepared `$1` with `Jsonb({})` fallback, `ANALYZE`, `EXPLAIN`, `pg_am` `oid = 2742`, `pg_get_indexdef`)
- Modify: `docs/sql-reference.md` (document `USING gin`, `jsonb_ops`, `jsonb_path_ops`, expression/partial GIN, and `ANALYZE` JSONB structural stats)

- [ ] **Step 1: Add `test_jsonb_gin_indexes_e2e` to `tests/e2e/test_document_indexing.py` and update `docs/sql-reference.md`**
- [ ] **Step 2: Run full verification suite**
  - `python3 scripts/check_layer_deps.py` (0 errors, 0 SCCs, 0 oversized TUs)
  - Full `ctest --test-dir build --output-on-failure` (plus unsandboxed `AsioServerTest` if sandbox blocks sockets)
  - Live Wire E2E: `pytest tests/e2e/test_document_indexing.py -v`
  - ASan+UBSan build & targeted GIN/txn/spill/DML/CBO suite in `build-asan/`
- [ ] **Step 3: Commit E2E & docs**
  - Commit message: `test(index): add Part 2B live wire E2E coverage and update SQL reference`
- [ ] **Step 4: Dispatch independent whole-branch code reviewer (`research`, `Model: "pro"`), fix any findings via TDD, re-verify, and present concise final report**
