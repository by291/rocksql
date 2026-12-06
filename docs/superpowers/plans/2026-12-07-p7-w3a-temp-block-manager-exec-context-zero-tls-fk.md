# TempBlockManager, Split ExecContext, Zero Session TLS & FkEnforcer Decoupling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the unified `TempBlockManager` (`LZ4` + `Zstd level 1`) & `XXH3_64bits` hashing foundation, split `ExecContext` + add `DataChunk::DetachSharedBuffers()`, eliminate all 4 session/execution `thread_local` clusters via `CatalogView` & explicit `TimeZoneSpec*`/`ViewExpandState*`, and pre-bind transitive FK cascade expressions to eliminate `Parser`/`Binder` from `src/execution/`.

**Architecture:** Lower-layer spill and compression (`lz4::lz4`, `zstd::libzstd`) live `PRIVATE` inside `rocksql_common` (`src/common/io/temp_block_manager.{hpp,cpp}`) with per-`MemoryTracker` LRU eviction and framed `TempBlockStream` backing both `SequentialSpillFile` and DDL's `SpillableRowStream`. `ExecContext` splits cleanly into `EngineServices`, self-contained immutable `QueryConfig` (holding `timezone`, `search_path`, `spill_compression`), and `QueryState`; `CatalogView` replaces `ScopedCatalogTxnView` and `ScopedSearchPath` while preserving `SET search_path = ''`; and `Binder::BindFkCascadeExprs` pre-binds transitive referencing-FK `CHECK`/`DEFAULT` expressions into `std::shared_ptr<const FkCascadeExprMap>` carried on DML plans.

**Tech Stack:** C++20, CMake (acyclic static libs `rocksql_common -> rocksql_storage -> rocksql_txn -> rocksql_catalog -> rocksql_core`), `lz4::lz4`, `zstd::libzstd`, `xxHash::xxhash`, `ankerl::unordered_dense`, GoogleTest, Python (`scripts/check_layer_deps.py`).

**Spec:** `docs/superpowers/specs/2026-12-07-p7-w3a-temp-block-manager-exec-context-zero-tls-fk-design.md`

## Global Constraints
- `rocksql_common -> rocksql_storage -> rocksql_txn -> rocksql_catalog -> rocksql_core` remains strictly acyclic; `lz4::lz4` and `zstd::libzstd` link `PRIVATE` to `rocksql_common` with zero compression headers in `.hpp` files.
- Zero legacy dual paths or compatibility shims (`ScopedCatalogTxnView`, `ScopedSearchPath`, `ScopedTimeZone`, `CurrentTimeZone()`, `ScopedViewExpandState`, and raw POSIX spill in `src/ddl/` are deleted outright).
- `MemoryTracker` remains single-owner (non-atomic): `TempBlockManager` eviction strictly scopes to unpinned blocks bound to the caller's `MemoryTracker*`, and callers destroy all bound blocks strictly before `~MemoryTracker()`.
- Code style: maintain clear logical blank lines separating phases/steps and thorough comments explaining invariants, lifetimes, and concurrency contracts.
- Commit incrementally per task using clean conventional commit messages (no meaningless `phasexxx` / wave numbering labels).
- Zero compiler/linker warnings under `-Wall -Wextra -Wpedantic` across `default`, `asan-ubsan`, and `tsan`.

## Review Focus
1. `SET search_path = ''` (explicitly empty `search_path`) vs omitted default `search_path`: `CatalogReadContext` / `CatalogView` must resolve zero user schemas for empty spans (`current_schema() -> NULL`, unqualified `CREATE TABLE -> 3F000`) while defaulting omitted calls to `{"$user", "public"}` — pinned in Task 5.
2. `TempBlockManager::PinBlock` under tight `work_mem` when 2 simultaneous pins exceed `work_mem`: must evict all unpinned blocks of the same tracker and fall back to unconditional `tracker->Reserve(raw_len)` without returning `53200` — pinned in Task 1.
3. Multi-hop FK cascade (`A -> ON DELETE CASCADE B -> ON DELETE SET DEFAULT C` with `CHECK` on `C`) plus `INSERT ... ON CONFLICT DO UPDATE` triggering `ON UPDATE CASCADE`/`SET DEFAULT` and child `ALTER TABLE` invalidating cached parent DML plans — pinned in Task 3.
4. `RowLayout` `XXH3_64bits` hash bit-for-bit parity across all 5 hash entry points (`HashChunkRowRange`, `HashVectorTuple`, `HashVectorTupleBatch`, `HashCompactRowRange`, `HashCompactRowCols`) and `MixCompositeValue`, including `-0.0`/`+0.0`, `NaN`, `NULL`, `TEXT`, `JSONB`, `ARRAY`, `STRUCT` — pinned in Task 2.
5. Concurrent sessions under TSan running interleaved `TimeZone` conversions, `search_path` view expansions, uncommitted transactional DDL RYOW, and `ParallelExecutor` parallel scans + `pg_catalog` virtual scans with zero cross-session bleed — pinned in Task 5.

---

### Task 1: Unified `TempBlockManager` (`LZ4` + `Zstd L1`), `spill_compression` GUC & DDL Spill Migration

**Files:**
- Modify: `CMakeLists.txt` (move `lz4::lz4` to `rocksql_common PRIVATE`, add `find_package(zstd CONFIG REQUIRED)` + `zstd::libzstd PRIVATE`, register `src/common/io/temp_block_manager.cpp` and `tests/unit/temp_block_manager_test.cpp`)
- Create: `src/common/io/temp_block_manager.hpp`, `src/common/io/temp_block_manager.cpp`
- Modify: `src/txn/spill_store.hpp`, `src/txn/spill_store.cpp` (back `SequentialSpillFile` directly with `TempBlockStream`, add `SpillCompressionCodec` overloads, forward `CleanupStaleSpillFiles`)
- Modify: `src/ddl/ddl_context.hpp`, `src/ddl/alter_table_executor.cpp` (replace raw POSIX `SpillableRowStream` with `TempBlockStream`)
- Modify: `src/server/session_config.hpp`, `src/server/guc_registry.cpp`, `src/server/database.hpp`, `src/server/database.cpp`, `src/server/session_utility.cpp`, `src/execution/exec_context.hpp`, `src/execution/spill_partition_set.hpp` (wire `TempBlockManager` ownership + `spill_compression` GUC synced with `enable_spill_compression`)
- Test: `tests/unit/temp_block_manager_test.cpp`

**Interfaces:**
- Produces:
  - `enum class SpillCompressionCodec : uint8_t { NONE = 0, LZ4 = 1, ZSTD = 2 };`
  - `TempBlockManager::{CreateBlock(std::vector<uint8_t>, MemoryTracker*, SpillCompressionCodec), PinBlock(TempBlockId), EvictBlock(TempBlockId), DestroyBlock(TempBlockId), GetStats(), spill_dir()}`
  - `PinnedBlockGuard::{data(), id(), Reset()}`
  - `TempBlockStream::{Configure(spill_dir, prefix, codec, mgr), AppendRecord, Flush, CurrentWriteOffset, NewReader, NewRangeReader, TotalDiskBytes, TotalUncompressedBytes, RecordCount, Reset}`
  - `CleanupStaleSpillFiles(const std::string& spill_dir)`
  - `Database::temp_block_manager() -> TempBlockManager*`
  - Session GUC `spill_compression` (`'lz4'` | `'zstd'` | `'none'`) synced with `enable_spill_compression`

- [ ] **Step 1: Write unit tests in `tests/unit/temp_block_manager_test.cpp`**
  Cover:
  1. `CreateBlock` / `PinBlock` / `EvictBlock` / `DestroyBlock` round-trip under `NONE`, `LZ4`, and `ZSTD` level 1 (including compressible data verifying `disk_bytes < raw_bytes` and random incompressible data verifying raw fallback).
  2. Tight `MemoryTracker` budget forcing automatic per-tracker LRU eviction and `<= 2` simultaneous `PinBlock` forward progress (unconditional `Reserve` fallback without `53200`) while verifying zero mutation of an unrelated second `MemoryTracker*`.
  3. `TempBlockStream` multi-range `NewRangeReader` across `LZ4`/`ZSTD`/`NONE` frames and zero orphaned `*.spill` files after destruction.
  4. SQL GUC tests for `SET spill_compression = 'zstd' | 'lz4' | 'none'`, invalid value `22023`, sync with `enable_spill_compression`, and `ALTER TABLE` PK-changing spill rewrite under `ZSTD`.
- [ ] **Step 2: Wire `CMakeLists.txt` and implement `src/common/io/temp_block_manager.{hpp,cpp}`**
- [ ] **Step 3: Back `SequentialSpillFile` with `TempBlockStream`, migrate `alter_table_executor.cpp::SpillableRowStream`, and wire `Database` + `spill_compression` GUC**
- [ ] **Step 4: Build and run targeted tests**
  Run: `cmake --build --preset default -j8 && ctest --preset default -R 'TempBlockManagerTest|SpillStoreTest|AlterTable|MemorySortDistinct|AggJoinSpill|Phase6_3' --output-on-failure -j4`
  Expected: 100% PASS, 0 compiler warnings.
- [ ] **Step 5: Commit**
  `git commit -m "feat(common,ddl,server): add TempBlockManager with LZ4/Zstd and migrate spill streams"`

---

### Task 2: Unify `RowLayout` Hashing on `XXH3_64bits` & Add `DataChunk::DetachSharedBuffers()`

**Files:**
- Modify: `src/execution/tuple_data_collection.cpp` (upgrade `SplitMix64` helpers to `HashRawBytes64` / `XXH3_64bits_withSeed`)
- Modify: `src/execution/vector.hpp`, `src/execution/vector.cpp` (add `Vector::DetachSharedBuffer(size_t nrows)`)
- Modify: `src/execution/data_chunk.hpp`, `src/execution/data_chunk.cpp` (add `DataChunk::DetachSharedBuffers()`)
- Modify: `src/execution/pipeline.cpp` (replace ad-hoc detach loop at L2602–2622 with `out_chunk.DetachSharedBuffers()`)
- Test: `tests/unit/vector_data_chunk_test.cpp` (or `tests/unit/tuple_data_collection_test.cpp` — verify exact test file names before editing)

**Interfaces:**
- Produces:
  - `void Vector::DetachSharedBuffer(size_t nrows)`
  - `void DataChunk::DetachSharedBuffers()`
  - Uniform `XXH3_64bits`-backed `RowLayout::{HashChunkRowRange, HashVectorTuple, HashVectorTupleBatch, HashCompactRowRange, HashCompactRowCols}`

- [ ] **Step 1: Add unit tests for all-type 5-path `RowLayout` hash bit-for-bit parity (`NULL`, `-0.0`/`+0.0`, `NaN`, `DECIMAL`, `TEXT`, `BYTEA`, `JSONB`, `ARRAY`, `STRUCT`) and `DataChunk::DetachSharedBuffers()` (`FLAT`, `CONSTANT`, `DICTIONARY`, `TEXT`, `ARRAY`, `STRUCT`)**
- [ ] **Step 2: Upgrade `src/execution/tuple_data_collection.cpp` hash primitives to `HashRawBytes64` (`XXH3_64bits_withSeed`)**
- [ ] **Step 3: Implement `Vector::DetachSharedBuffer` and `DataChunk::DetachSharedBuffers`, and replace `pipeline.cpp`'s manual detach loop**
- [ ] **Step 4: Build and run targeted tests**
  Run: `cmake --build --preset default -j8 && ctest --preset default -R 'TupleDataCollection|Vector|DataChunk|HashJoin|HashAgg|RuntimeFilter|Parallel|Phase6_2' --output-on-failure -j4`
  Expected: 100% PASS, 0 compiler warnings.
- [ ] **Step 5: Commit**
  `git commit -m "refactor(execution): unify RowLayout hashing on XXH3_64bits and add DataChunk::DetachSharedBuffers"`

---

### Task 3: Pre-Bind Transitive FK Cascade Expressions & Remove `Parser`/`Binder` from `FkEnforcer`

**Files:**
- Modify: `src/binder/bound_stmt.hpp` (add `FkCascadeTableExprs`, `FkCascadeExprMap`, and `fk_cascade_exprs` on `BoundInsert`, `BoundUpdate`, `BoundDelete`)
- Modify: `src/binder/binder.hpp`, `src/binder/bind_dml.cpp` (implement `Binder::BindFkCascadeExprs` BFS closure and wire `BindInsert`, `BindUpdate`, `BindDelete`)
- Modify: `src/planner/logical_plan.hpp`, `src/planner/logical_planner.cpp`, `src/planner/physical_plan.hpp`, `src/optimizer/physical_optimizer.cpp`, `src/execution/pipeline_builder.cpp` (propagate `std::shared_ptr<const FkCascadeExprMap>`)
- Modify: `src/execution/operators/dml_operators.hpp`, `src/execution/operators/insert.cpp`, `src/execution/operators/update.cpp`, `src/execution/operators/delete.cpp`, `src/execution/fk_enforcer.hpp`, `src/execution/fk_enforcer.cpp` (pass `fk_cascade_exprs`, delete `#include "parser/parser.hpp"` and `#include "binder/binder.hpp"`, evaluate pre-bound checks/defaults directly)
- Test: `tests/integration/foreign_key_test.cpp` (or equivalent FK integration test file)

**Interfaces:**
- Produces:
  - `struct FkCascadeTableExprs { std::vector<BoundCheckConstraint> check_constraints; ankerl::unordered_dense::map<uint32_t, std::unique_ptr<BoundExpr>> col_defaults; };`
  - `using FkCascadeExprMap = ankerl::unordered_dense::map<uint32_t, FkCascadeTableExprs>;`
  - `Binder::BindFkCascadeExprs(const TableCatalogEntry&, const Catalog&, bool root_triggers_delete, bool root_triggers_update) -> Result<std::shared_ptr<const FkCascadeExprMap>>` (signature upgraded to `CatalogView` in Task 5)

- [ ] **Step 1: Add integration tests for multi-hop FK cascades (`A -> ON DELETE CASCADE B -> ON DELETE SET DEFAULT C` with `CHECK`, `INSERT ... ON CONFLICT DO UPDATE` cascade, self-FK cycle, and child `ALTER TABLE` invalidating cached parent DML plans)**
- [ ] **Step 2: Define `FkCascadeTableExprs` / `FkCascadeExprMap`, implement `Binder::BindFkCascadeExprs`, and propagate through Logical/Physical plans & DML operators**
- [ ] **Step 3: Refactor `FkEnforcer` to consume `fk_cascade_exprs_` and remove `#include "parser/parser.hpp"` and `#include "binder/binder.hpp"`**
- [ ] **Step 4: Build and run targeted tests**
  Run: `cmake --build --preset default -j8 && ctest --preset default -R 'ForeignKey|Fk|Dml|InsertSelectReturning|OnConflict|Phase5_4|Phase6_4a' --output-on-failure -j4`
  Expected: 100% PASS, 0 compiler warnings.
- [ ] **Step 5: Commit**
  `git commit -m "refactor(binder,execution): pre-bind FK cascade expressions and remove Parser/Binder from FkEnforcer"`

---

### Task 4: Split `ExecContext` & Eliminate `ScopedTimeZone` + `tls_view_expand_state`

**Files:**
- Modify: `src/execution/exec_context.hpp`, `src/execution/exec_context.cpp` (split into `EngineServices`, `QueryConfig`, `QueryState`; add `WithParams`, `TimeZone()`, `MemoryClassForQuery()`; remove flat fields)
- Modify: `src/common/timezone.hpp`, `src/common/timezone.cpp` (delete `ScopedTimeZone`, `CurrentTimeZone()`, `g_thread_timezone`)
- Modify: `src/common/value.hpp`, `src/common/value.cpp` (add `const TimeZoneSpec* tz = nullptr` to `CastTo`, `ParseFromText`, propagate to all TZ helpers)
- Modify: `src/execution/expr/vector_cast.{hpp,cpp}`, `src/execution/expression_executor.cpp`, `src/execution/subquery_executor.cpp`, `src/function/{datetime,string,array,jsonb}_functions.cpp`, `src/server/wire/wire_codec.{hpp,cpp}`, `src/server/session*.{hpp,cpp}`, `src/server/wire/pg_connection.cpp` (pass `tz` explicitly, including `BindWithDecoder` callback)
- Modify: `src/binder/binder_internal.hpp`, `src/binder/bind_select.cpp`, `src/binder/bind_ddl.cpp`, `src/binder/binder.cpp` (delete `ScopedViewExpandState` / `tls_view_expand_state`, move `ViewExpandState*` onto `BindContext`)
- Modify: remaining `src/` (~88 files) and `tests/` (~19 files) for `services.*` / `config.*` / `state.*` field migration, plus remove `ScopedTimeZone` from `parallel_executor.cpp` and tests.

**Interfaces:**
- Consumes: `TempBlockManager`, `SpillCompressionCodec` (Task 1)
- Produces:
  - `struct EngineServices`, `struct QueryConfig`, `struct QueryState`, `struct ExecContext`
  - `Value::CastTo(LogicalType, const TimeZoneSpec* tz = nullptr)`
  - `Value::ParseFromText(std::string_view, LogicalType, const TimeZoneSpec* tz = nullptr)`
  - `wire_detail::DecodeBindParams(..., const TimeZoneSpec* tz)`
  - `BindContext::view_expand_state`

- [ ] **Step 1: Split `ExecContext` into `EngineServices` / `QueryConfig` / `QueryState` and migrate all `src/` and `tests/` references cleanly**
- [ ] **Step 2: Delete `ScopedTimeZone` / `CurrentTimeZone()` / `g_thread_timezone`, propagate `const TimeZoneSpec*` explicitly through `Value`, `function/`, `execution/`, `wire_codec`, and `Session`**
- [ ] **Step 3: Delete `ScopedViewExpandState` / `tls_view_expand_state` and carry `ViewExpandState*` explicitly on `BindContext`**
- [ ] **Step 4: Build and run targeted tests**
  Run: `cmake --build --preset default -j8 && ctest --preset default -R 'TimeZone|DateTime|ExtendedWire|ExtendedTypes|View|StreamingPortal|SessionTimeouts|Parallel|Phase5_|Phase6_' --output-on-failure -j4`
  Expected: 100% PASS, 0 compiler warnings.
- [ ] **Step 5: Commit**
  `git commit -m "refactor(execution,common,binder): split ExecContext and remove timezone and view-expand TLS"`

---

### Task 5: Introduce `CatalogReadContext` / `CatalogView` & Eliminate `ScopedCatalogTxnView` + `ScopedSearchPath` + `ParallelExecutor` TLS

**Files:**
- Modify: `src/catalog/catalog.hpp`, `src/catalog/catalog.cpp` (delete `ScopedCatalogTxnView`, `ScopedSearchPath`, `tls_catalog_viewer_txn`, `tls_has_search_path`, `tls_search_path`; add `CatalogReadContext` with `search_path = DefaultSearchPath()` and `CatalogView` + `Catalog::View`; thread `CatalogReadContext` across all 37 read methods and `Transaction*` across `NextVal`/`SetVal`/`AllocateRowId`/`UpdateTableStats`/`GetTableStats`)
- Modify: `src/execution/exec_context.hpp`, `src/execution/exec_context.cpp` (add `ExecContext::CatalogView()`)
- Modify: `src/binder/{binder,binder_internal,bind_select,bind_ddl,bind_dml,bind_expr,binder}.*` (take `const CatalogView&`, use `catalog.WithSearchPath(view->created_search_path)` during view expansion)
- Modify: `src/planner/*`, `src/optimizer/*`, `src/execution/*`, `src/catalog/pg_catalog/*`, `src/ddl/*`, `src/server/*` (thread `CatalogView` explicitly across `MetadataLockPlanner`, `PlanCacheManager`, `Optimizer`, `CostModel`, `DdlContext`, `PhysicalVirtualScan`, `TxnStatementScope`, `Session`)
- Modify: `src/execution/parallel_executor.cpp` (delete all remaining TLS snapshot/restore code)
- Modify: `tests/` (migrate 39 `ScopedCatalogTxnView` & 9 `ScopedSearchPath` test guards to `catalog->View(txn, sp)` and add multi-thread TSan concurrency test)

**Interfaces:**
- Consumes: `ExecContext::QueryConfig::search_path` / `timezone` (Task 4)
- Produces:
  - `struct CatalogReadContext { static const std::vector<std::string>& DefaultSearchPath() noexcept; Transaction* txn = nullptr; std::span<const std::string> search_path = DefaultSearchPath(); };`
  - `class CatalogView` (`Catalog::View`, `WithSearchPath`, forwarding all 37 read lookups)
  - `ExecContext::CatalogView() const noexcept`

- [ ] **Step 1: Add `CatalogReadContext` & `CatalogView` to `src/catalog/catalog.{hpp,cpp}` and delete `ScopedCatalogTxnView` / `ScopedSearchPath` and all catalog `thread_local` variables**
- [ ] **Step 2: Thread `CatalogView` through `Binder`, `MetadataLockPlanner`, `Planner`, `Optimizer`, `DdlContext`, `ExecContext`, `pg_catalog`, `TxnStatementScope`, and `Session`; clean `ParallelExecutor`**
- [ ] **Step 3: Migrate test guards and add multi-session TSan test covering interleaved `TimeZone`, `search_path` (including `''`), view expansion, transactional DDL RYOW, parallel execution, and `pg_catalog` scans**
- [ ] **Step 4: Build and run full non-E2E suite**
  Run: `cmake --build --preset default -j8 && ctest --preset default -LE e2e --output-on-failure -j4`
  Expected: 100% PASS, 0 compiler warnings.
- [ ] **Step 5: Commit**
  `git commit -m "refactor(catalog,server,execution): replace catalog and search_path TLS with explicit CatalogView"`

---

### Task 6: Compile-Firewall Rules (`2m`/`2n`/`2o`), Whole-Branch Review, Sanitizer Gate & Doc Sync

**Files:**
- Modify: `scripts/check_layer_deps.py` (add checks **2m**, **2n**, **2o**)
- Modify: `docs/superpowers/specs/2026-12-07-p7-w3a-temp-block-manager-exec-context-zero-tls-fk-design.md` (`Status: Completed` + `## 6. Verification Summary`)
- Modify: `docs/superpowers/specs/2026-12-06-architecture-clean-slate-htap-roadmap.md` (add Wave 3a/3b/3c ledger split and mark Wave 3a `[x]` Complete)

- [ ] **Step 1: Add compile-firewall checks `2m` (`src/execution/` zero `parser.hpp`/`binder.hpp`), `2n` (zero session TLS + exact `thread_local` allowlist), and `2o` (zero raw POSIX spill syscalls in `src/ddl/` & `src/execution/`) to `scripts/check_layer_deps.py`, verify pass, and commit**
- [ ] **Step 2: Dispatch fresh whole-branch adversarial reviewer subagent across the full diff, fix any findings, and commit**
- [ ] **Step 3: Run complete fresh verification gate after the final code edit**:
  - `python3 scripts/check_layer_deps.py`
  - `cmake --build --preset default -j8` (0 warnings) + `ctest --preset default -LE e2e --output-on-failure -j4` (100% PASS) + `ctest --preset default -L e2e --output-on-failure` (100% PASS)
  - `cmake --build --preset asan-ubsan -j8` (0 warnings) + `ctest --preset asan-ubsan` targeted suite (0 errors)
  - `cmake --build --preset tsan -j8` (0 warnings) + `ctest --preset tsan` targeted suite (0 races)
- [ ] **Step 4: Update spec + roadmap ledger with exact fresh verification counts and commit**
  `git commit -m "docs: record TempBlockManager, ExecContext split, zero session TLS, and FkEnforcer completion"`
