# Phase 7 Wave 1c Implementation Plan: Option B MVCC-Native Protobuf Catalog, Catalog Decomposition & Lower-Layer CMake Split

> **For agentic workers:** Implement task-by-task following strict code style (logical blank lines, thorough doc/inline comments, zero compiler warnings under `-Wall -Wextra -Wpedantic`) and clean subsystem-scoped conventional commits (`feat(storage):`, `refactor(catalog):`, `chore(build):`, etc. — NEVER `feat(phase...)`).

**Goal:** Complete Wave 1c per [2026-12-06-p7-w1c-mvcc-protobuf-catalog-cmake-split-design.md](../specs/2026-12-06-p7-w1c-mvcc-protobuf-catalog-cmake-split-design.md): switch `cf_meta` to RocksDB UDT (`0x03`) via `TxnWriteBuffer` + `TxnDdlJournal`, replace 2,821L JSON `catalog_codec.cpp` with `catalog.proto` (deleting `nlohmann-json`), delete `TxnCatalogOverlay` + 7 legacy non-transactional DDL paths, decompose `Catalog` into `CatalogStore`/`SequenceManager`/`StatsManager`/`DeferredDropQueue`, bound `CreateIndex` backfill, hide RocksDB behind `RocksEngine::Impl` + `StorageWriteBatch`, and split `CMakeLists.txt` into acyclic `rocksql_common -> rocksql_storage -> rocksql_txn -> rocksql_catalog -> rocksql_core`.

**Tech Stack:** C++20, RocksDB 11.8.1 UDT (`BytewiseComparatorWithU64Ts`), Protobuf (`protoc` + `protobuf::libprotobuf` `PRIVATE` in `rocksql_catalog`), `ankerl::unordered_dense`, CMake, GoogleTest, ASan/UBSan, TSan.

---

## Task 1: Storage Encapsulation (`RocksEngine::Impl` Pimpl, `StorageWriteBatch`, 3-UDT-CF `cf_meta`, `KeyCodec::kMetaPrefix`, `StoragePerf`) & `MemoryManager` Move

**Why First:** Isolates RocksDB completely inside `src/storage/` and prepares UDT `cf_meta` + `cf_sys` prefix scan + `StorageWriteBatch` so Tasks 2–4 build cleanly with zero `<rocksdb/...>` leaks.

**Files:**
- Move: `src/execution/memory_manager.{hpp,cpp}` -> `src/common/memory_manager.{hpp,cpp}` + leave 2-line forwarding header at `src/execution/memory_manager.hpp`
- Create: `src/storage/storage_perf.{hpp,cpp}`, `src/storage/rocks_engine_test_access.hpp` (private test-only white-box hook)
- Modify: `src/storage/key_codec.{hpp,cpp}`, `src/storage/rocks_engine.{hpp,cpp}`, `src/execution/perf_profiler.cpp`, `src/server/database.cpp`, `src/txn/txn_manager.{hpp,cpp}`, `src/txn/txn_commit_participant.hpp`, `src/catalog/catalog.{hpp,cpp}`, `src/catalog/catalog_sequence.cpp`, `src/catalog/catalog_txn_overlay.cpp`, `CMakeLists.txt`
- Tests: All 19 white-box test files referencing `<rocksdb/...>` (`storage_codec_test`, `mvcc_gc_test`, `phase6_1_test`, `phase5_1b_storage_exec_test`, `phase5_4a_native_parallel_test`, `phase5_4b_test`, `catalog_test`, `catalog_index_test`, `index_codec_range_test`, `txn_mvcc_test`, `stats_analyze_test`, `types_codec_test`, `stats_cost_test`, plus 6 integration tests: `txn_concurrency_test`, `transactional_ddl_test`, `table_mdl_deferred_drop_test`, `phase5_1b_integration_test`, `phase5_4a_integration_test`, `parallel_runtime_filter_test`) updated to `StorageWriteBatch` or `rocks_engine_test_access.hpp`.

**Steps:**
1. Move `MemoryManager` to `src/common/memory_manager.{hpp,cpp}` with forwarding `src/execution/memory_manager.hpp`.
2. Add `KeyCodec::kMetaPrefix = 0x03` and `[0x03][kind][id BE]` encode/decode helpers (`EncodeMetaTableKey`, `EncodeMetaSchemaKey`, `EncodeMetaViewKey`, `EncodeMetaTypeKey`, `EncodeMetaSequenceKey`, `EncodeMetaPrefix`, `EncodeMetaPrefixUpperBound`).
3. Create `src/storage/storage_perf.{hpp,cpp}` isolating `<rocksdb/perf_context.h>` & `<rocksdb/perf_level.h>`, and update `src/execution/perf_profiler.cpp` to consume `storage_perf.hpp`.
4. Introduce `StorageWriteBatch` (opaque Pimpl wrapper around `rocksdb::WriteBatch` supporting `PutUdt`, `DeleteUdt`, `DeleteRangeUdt`, `PutSys`, `DeleteSys`, `SetSavePoint`, `RollbackToSavePoint`, `PopSavePoint`, `Clear`, `Count`, `ApproximateDataSize`).
5. Hide `rocksdb::DB*` and `rocksdb::ColumnFamilyHandle*` inside `RocksEngine::Impl` (zero `<rocksdb/...>` in `rocks_engine.hpp`). Add `PutSys`, `DeleteSys`, `NewSysPrefixIterator`, and 4 `BlockCache*` / `WriteBuffer*` getters (eliminating `<rocksdb/...>` from `src/server/database.cpp`).
6. Keep `cf_meta` temporarily non-UDT during Task 1 (or add a clean transitional `PutMetaRaw`/`GetMetaRaw` removed in Task 3) so Task 1 compiles and passes 100% of existing tests cleanly before Task 3 flips `cf_meta` to UDT atomically!
7. Update `TxnManager`, `TxnCommitParticipant`, and `Catalog` to use `StorageWriteBatch` instead of `rocksdb::WriteBatch*`.
8. Build (`cmake --build --preset default -j8`, 0 warnings) and run storage + txn + catalog unit tests; commit:
   `refactor(storage): encapsulate RocksEngine behind Pimpl, StorageWriteBatch, and StoragePerf`

---

## Task 2: Protobuf Binary Catalog Codec (`catalog.proto`) & `nlohmann-json` Deletion

**Why Second:** Replaces the 2,821L JSON `catalog_codec.cpp` and deletes `nlohmann-json` completely while existing tests still exercise every serialization/validation round-trip.

**Files:**
- Modify: `vcpkg.json` (add `"protobuf"`, remove `"nlohmann-json"`), `CMakeLists.txt` (add lowercase `find_package(protobuf CONFIG REQUIRED)` + `file(MAKE_DIRECTORY ...)` + `protoc` codegen target with `SYSTEM PRIVATE` include dir and `-w` on `catalog.pb.cc`, remove `nlohmann_json`)
- Create: `src/catalog/proto/catalog.proto` (recursive `LogicalTypePb`, `DefaultSequenceRefPb`, full `TableCatalogEntryPb` including `next_col_id`/`next_fk_id`/`pk_constraint_name`, binary `TableStatsPb`, raw-bytes `DeferredDropEntryPb`)
- Modify: `src/catalog/catalog_types.hpp` (add `DefaultSequenceRef` / `std::vector<DefaultSequenceRef> default_seq_refs` + transient `pending_*_commit_ts_stamp` flags), `src/catalog/catalog_codec.{hpp,cpp}` (full Protobuf binary encode/decode + structural validation), `src/binder/bind_ddl.cpp` & `src/server/session_alter_table.cpp` (`HandleAddColumn` + `HandleSetOrDropDefault` populate/clear `default_seq_refs`), `src/server/session_mdl.cpp` (resolve `col.default_seq_refs` by `seq_id` with `(schema_name, seq_name)` fallback, removing runtime `Parser::Parse("SELECT " + *col.default_expr_sql)`), `src/catalog/catalog*.cpp` (update codec calls)
- Tests: `tests/unit/catalog_test.cpp`, `tests/unit/catalog_index_test.cpp`, `tests/unit/catalog_fk_overlay_test.cpp`, `tests/unit/stats_analyze_test.cpp`, `tests/unit/types_codec_test.cpp`, `tests/unit/stats_cost_test.cpp` (replace JSON payload injections and M1/M2 legacy JSON tests with Protobuf round-trip, recursive `ARRAY<STRUCT<...>>`, timezone-independent binary `TableStats`, raw-bytes `DeferredDropEntry`, `default_seq_refs`, and corrupt Protobuf error tests); run `tsan` smoke test on `CatalogCodecTest`.

**Steps:**
1. Update `vcpkg.json` and `CMakeLists.txt` (`protoc` generates `catalog.pb.h` / `catalog.pb.cc` into `${CMAKE_CURRENT_BINARY_DIR}/generated/catalog/proto/`).
2. Author `src/catalog/proto/catalog.proto` covering all 8 persisted catalog/sys record types with clean binary `StatValuePb` `oneof` and raw `bytes` `KeyRangePb`.
3. Implement `src/catalog/catalog_codec.{hpp,cpp}` using Protobuf (deleting all `nlohmann::json` code and M1/M2 shims).
4. Wire `ColumnDef::default_seq_ids` population in `Binder` (`bind_ddl.cpp`) / `Catalog` (`SERIAL`/`IDENTITY`) / `session_alter_table.cpp` and switch `session_mdl.cpp` to consume `col.default_seq_ids`.
5. Update affected codec unit tests, build (0 warnings), run full non-E2E `ctest` on catalog/stats/binder/mdl suites, and commit:
   `refactor(catalog): replace JSON catalog codec with Protobuf and remove nlohmann-json`

---

## Task 3: Option B Atomic Switch — UDT `cf_meta` (`0x03`), `TxnWriteBuffer` Meta Tracking, `TxnDdlJournal`, `Catalog` Decomposition & Legacy DDL Deletion

**Why Atomic:** Switching `cf_meta` to UDT, moving `seq:*`/`stats:*`/`gc_drop:*` to `cf_sys`, deleting `TxnCatalogOverlay` + 7 legacy DDL paths, and decomposing `Catalog` into `CatalogStore` / `SequenceManager` / `StatsManager` / `DeferredDropQueue` are one cohesive format + lifecycle cut with zero throwaway shims.

**Files:**
- Modify:
  - `src/storage/rocks_engine.{hpp,cpp}`: flip `cf_meta` to `BytewiseComparatorWithU64Ts()` + Whole-Key Full Bloom + `LZ4`; route `0x03 -> cf_meta_` in `DataCfForKey`; harmonize `full_history_ts_low`, `AdvanceFullHistoryTsLow`, and `CompactData()` across all 3 UDT CFs (`cf_data`, `cf_index`, `cf_meta`); remove transitional `PutMetaRaw`/`GetMetaRaw`.
  - Create `src/txn/txn_ddl_journal.hpp`
  - Modify `src/txn/txn_write_buffer.{hpp,cpp}`, `src/txn/txn.{hpp,cpp}`, `src/txn/txn_commit_participant.hpp`, `src/txn/txn_manager.{hpp,cpp}`:
    - Track `HasMetaWrites()` + `MetaMutationEpoch()` and expose `ForEachMetaWriteIncludingStatement` on `TxnWriteBuffer` (undo-safe across statement/savepoint rollbacks, keeping `0x01`/`0x02` DML Halloween-safe).
    - Embed `TxnDdlJournal` (with `deferred_drops`, `dropped_data_prefixes`, `table_write_effects`, coalesced `staged_seq_runtimes`, and coalesced `staged_rowid_next`) in `Transaction` (auto-synced with `CommitStatement`, `RollbackStatement`, `Savepoint`, `RollbackToSavepoint`, `ReleaseSavepoint`, `Abort`).
    - Route `has_ddl = txn->HasMetaWrites() || !txn->ddl_journal().Empty()` to `ExecuteBarrierDdlCommit`, always bumping `commit_ts` on surviving UDT `cf_meta` writes.
    - Intercept `kMetaPrefix (0x03)` in `StageAndValidateTxnWrites` (skipping `read_ts_` FCW, `SsiManager` write-key tracking, and `TableWriteTsTracker` / `AUTO-ANALYZE`), delegating to `TxnCommitParticipant::ValidateAndStageDdlCommit` (suppressing ghost tombstones, checking cross-namespace name collisions, stamping `pending_*_commit_ts_stamp`, holding sorted `SequenceManager` `slot->mu` across `WriteBatch + OnMetaCommitted`, and pruning orphaned `ExtendedStatData`).
  - Create:
    - `src/catalog/sequence_manager.{hpp,cpp}` (`cf_sys` monotonic ID chunk allocators, `_rowid`, `seq_val:*` + uncommitted txn staging + sorted `slot->mu` commit serialization without `pending_ddl_barriers`)
    - `src/catalog/stats_manager.{hpp,cpp}` (`cf_sys` binary `TableStats` + `AUTO-ANALYZE` counters + orphaned `ExtendedStatData` pruning)
    - `src/catalog/deferred_drop_queue.{hpp,cpp}` (`cf_sys` `gc_drop:*` + `ReclaimDeferredDrops`)
    - `src/catalog/catalog_store.{hpp,cpp}` (UDT `cf_meta` bootstrap + `cf_sys["meta:schemas_initialized"] = "1"`, startup load, immutable `ankerl::unordered_dense` `CatalogSnapshot`, mutex-guarded per-txn `0x03` RYOW overlay cache for `ParallelExecutor` TSan safety, all transactional DDL mutations, bounded `CreateIndex` backfill via `HasPendingStatementWrite` + cancellation check)
  - Modify: `src/catalog/catalog.{hpp,cpp}` (slim facade delegating to the 4 components; update `ScopedCatalogTxnView` to store non-const `Transaction*` while preserving `CurrentTxnId()`; delete all 7 legacy non-transactional DDL methods, `TxnCatalogOverlay`, `CatalogCommitPlan`, `pending_ddl_barriers`, `ddl_cv`, `meta_seq_persist_mu_`, `OnTxnSavepoint`/`OnTxnRollbackToSavepoint`/`OnTxnReleaseSavepoint`/`AbortTxnOverlay`)
  - Delete: `src/catalog/catalog_txn_overlay.cpp`, `src/catalog/catalog_schema_view.cpp`, `src/catalog/catalog_sequence.cpp`
  - Modify callers: `src/server/session.{hpp,cpp}` (add `active_txn()`), `src/server/session_ddl.cpp` (delete legacy non-txn `ExecuteDdl` branches & redundant overlay savepoint/abort calls), `src/server/session_alter_table.cpp` (also bound `HandleAddUnique` via `HasPendingStatementWrite`), `src/server/session_extended.cpp`, `src/server/session_plan_cache.cpp`, `src/server/session_streaming.cpp`, `src/execution/parallel_executor.cpp` (propagate `Transaction*` in `ScopedCatalogTxnView`)
- Tests:
  - Create: `tests/unit/catalog_test_helpers.hpp` (tiny transactional DDL helper for unit/integration fixtures)
  - Update the 20 test files calling legacy DDL, `transactional_ddl_test.cpp` (`SnapshotColumnFamily` UDT timestamp for `cf_meta` + `s->active_txn()`), `table_mdl_deferred_drop_test.cpp` (`gc_drop:` scan on `cf_sys` + `s->active_txn()`), and `txn_mvcc_test.cpp` / `group_commit_test.cpp` / `catalog_index_test.cpp` (remove `CommitExternalBatch` tests)
  - Add new regression tests in `tests/unit/catalog_test.cpp` and `tests/unit/mvcc_gc_test.cpp` covering:
    1. Option B `cf_meta` UDT commit, restart recovery, and `VACUUM` reclaiming old `cf_meta` versions via `IncreaseFullHistoryTsLow`.
    2. Nested `SAVEPOINT` / `ROLLBACK TO SAVEPOINT` across mixed `CREATE/DROP TABLE`, `TRUNCATE`, `CREATE SEQUENCE`, and DML proving zero leaked `gc_drop`, zero cleared stats, zero leaked rows.
    3. Bounded `CreateIndex` `UNIQUE` backfill under tight `spill_bytes` proving O(1)-RAM duplicate detection (`23505`) and cancellation (`57014`).
    4. `SequenceManager` chunk persistence across aborted DDL & restart, `StatsManager` `cf_sys` persistence, and `DeferredDropQueue` `cf_sys` reclamation.

**Steps:**
1. Flip `cf_meta` to UDT in `RocksEngine` (`0x03` routing + 3-CF `full_history_ts_low` harmonization + `CompactData`).
2. Add `HasMetaWrites`/`MetaMutationEpoch` to `TxnWriteBuffer`, add `TxnDdlJournal` to `Transaction`, and streamline `TxnCommitParticipant` + `TxnManager::Commit` (deleting `CommitExternalBatch`).
3. Implement `SequenceManager`, `StatsManager`, `DeferredDropQueue`, `CatalogStore`, and slim `Catalog` facade; delete `catalog_txn_overlay.cpp`, `catalog_schema_view.cpp`, `catalog_sequence.cpp`.
4. Update `Session` / `ParallelExecutor` callers and migrate all 20 test files + add new Option B / bounded backfill / GC tests.
5. Build (0 warnings) and run full non-E2E `ctest`; commit:
   `refactor(catalog): migrate to UDT cf_meta via TxnWriteBuffer, decompose Catalog, and delete legacy DDL`

---

## Task 4: Lower CMake Static Library Split, Strict Compile Firewall & Full Verification

**Why Fourth:** Locks in the compiler-enforced acyclic library DAG (`rocksql_common -> rocksql_storage -> rocksql_txn -> rocksql_catalog -> rocksql_core`) with every heavy third-party dependency `PRIVATE`, tightens `scripts/check_layer_deps.py`, runs full verification (default, E2E, ASan/UBSan, TSan), and runs whole-branch code review.

**Files:**
- Modify: `CMakeLists.txt`, `scripts/check_layer_deps.py`
- Docs sync (after review & final verification): `docs/superpowers/specs/2026-12-06-p7-w1c-mvcc-protobuf-catalog-cmake-split-design.md` (`Status: Completed`), `docs/superpowers/specs/2026-12-06-architecture-clean-slate-htap-roadmap.md` (`Wave 1c [x] Complete`)

**Steps:**
1. Split `CMakeLists.txt` into:
   - `rocksql_common` (`PUBLIC`: `fmt::fmt`, `spdlog::spdlog`, `xxHash::xxhash`; `PRIVATE`: `simdjson::simdjson`, `re2::re2`)
   - `rocksql_storage` (`PUBLIC`: `rocksql_common`; `PRIVATE`: `RocksDB::rocksdb`)
   - `rocksql_txn` (`PUBLIC`: `rocksql_storage`, `unordered_dense::unordered_dense`; `PRIVATE`: `lz4::lz4`)
   - `rocksql_catalog` (`PUBLIC`: `rocksql_txn`; `PRIVATE`: `protobuf::libprotobuf`)
   - `rocksql_core` (`PUBLIC`: `rocksql_catalog`; `PRIVATE`: `asio::asio`, `CLI11::CLI11`, `unofficial::libpg-query::libpg-query`)
   - Ensure `rocksql_core` has **zero** link dependency on `RocksDB::rocksdb`, `protobuf::libprotobuf`, `simdjson`, `re2`, `lz4`, or `nlohmann_json`.
2. Tighten `scripts/check_layer_deps.py`:
   - `ROCKSDB_FAN_IN_CEILING_PCT = 2.5` (expected actual: `2/155 = 1.3%`)
   - Zero `<rocksdb/...>` outside `src/storage/{rocks_engine,storage_perf}.cpp`
   - Zero `nlohmann/json.hpp` across `src/` and `tests/`
   - Zero `.pb.h` / `<google/protobuf/...>` outside `src/catalog/catalog_codec.cpp`
   - Zero upward includes in `src/common/`, `src/storage/`, `src/txn/`, `src/catalog/`
3. Commit CMake + firewall changes (`chore(build): split lower CMake libraries and enforce PRIVATE third-party isolation`).
4. Run full verification gates:
   - `python3 scripts/check_layer_deps.py`
   - `cmake --build --preset default -j8` (0 warnings)
   - `ctest --preset default -LE e2e --output-on-failure -j4` (100% pass)
   - `ctest --preset default -L e2e --output-on-failure` (100% pass)
   - `cmake --build --preset asan-ubsan --target rocksql_unit_tests -j8` + run storage/txn/catalog/GC/Phase6 suites (0 errors)
   - `cmake --build --preset tsan --target rocksql_unit_tests -j8` + run concurrency/GC/SSI/LockManager/DDL/server suites (0 races)
5. Dispatch whole-branch code reviewer (`research` subagent), fix any real findings, re-verify fresh, and sync roadmap + spec status (`docs: mark Wave 1c completed in HTAP roadmap ledger and spec`).
