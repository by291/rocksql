# Phase 7 Wave 1c Design Spec: Option B MVCC-Native Protobuf Catalog, Catalog Decomposition & Lower-Layer CMake Split

- **Date**: 2026-12-06
- **Status**: Completed
- **Parent Roadmap**: [2026-12-06-architecture-clean-slate-htap-roadmap.md](2026-12-06-architecture-clean-slate-htap-roadmap.md)
- **Targets**: `R1-lower`, `R6`, `R15-catalog`, `R17-codec`, `R11-backfill` (completes all of Wave 1)

---

## 1. Intent & Why Now

Wave 1a landed tiered compression (`LZ4`/`ZSTD`), `simdjson`-backed Binary `JSONB`, `RowCodec v2` schema-version evolution, and `StorageAccess`. Wave 1b completed the atomic 4-CF UDT switch on `cf_data` + `cf_index`, native `DB::Get` / batched `DB::MultiGet`, RocksDB-free `StorageIterator`, single-pass `WriteBatch::SetSavePoint()` commits, and `ankerl::unordered_dense` scaling in `SsiManager` / `LockManager` — eliminating the `storage <-> txn <-> catalog` cycle at the `#include` level.

**Wave 1c** completes the lower-engine clean-slate reset (**Option B**) with five tightly coupled deliverables:
1. **Protobuf Binary Catalog (`catalog.proto`) & `nlohmann-json` Deletion**: Explicitly declare `"protobuf"` in `vcpkg.json` and replace the 2,821-line hand-rolled JSON `src/catalog/catalog_codec.cpp` with schema-versioned Protobuf serialization (`src/catalog/proto/catalog.proto`, `PRIVATE` to `rocksql_catalog`), binary timezone-independent `TableStats`, raw `bytes` `DeferredDropEntry` key intervals, persisted `ColumnDef::default_seq_ids`, and zero M1/M2 compatibility shims. Delete `nlohmann-json` completely from `vcpkg.json`, `CMakeLists.txt`, `src/`, and `tests/`.
2. **UDT `cf_meta` & MVCC-Native Catalog via `TxnWriteBuffer` (Option B)**: Flip `cf_meta` to `rocksdb::BytewiseComparatorWithU64Ts()` (Whole-Key Full Bloom Filter, `LZ4`), harmonize `full_history_ts_low` and `CompactData()` across all 3 UDT CFs (`cf_data`, `cf_index`, `cf_meta`), introduce `KeyCodec::kMetaPrefix = 0x03`, and move all non-transactional high-water runtime state (`seq:next_*_id`, `seq:rowid:<tid>`, `seq_val:<sid>`, `stats:<tid>`, `gc_drop:<drop_id>`) into non-UDT `cf_sys`. Transactional catalog definitions (`table`, `schema`, `view`, `type`, `seq_def`) are written through `TxnWriteBuffer` and committed atomically with user rows at `commit_ts`.
3. **Delete `TxnCatalogOverlay`, 7 Legacy Non-Transactional DDL Paths & `pending_ddl_barriers`**: Delete all 28 overlay hash maps and deep-copy savepoint logic in `TxnCatalogOverlay`, delete `CatalogCommitPlan`, `pending_ddl_barriers`/`ddl_cv`, `meta_seq_persist_mu_`, `TxnManager::CommitExternalBatch`, and all 7 standalone non-transactional DDL methods (`CreateTable`, `DropTable`, `CreateIndex`, `DropIndex`, `CreateSequence`, `AlterSequence`, `DropSequence`, plus dead branches in `session_ddl.cpp`). Replace them with native `TxnWriteBuffer` savepoints + a tiny ~100-line append-only `TxnDdlJournal` on `Transaction` for the 4 non-`cf_meta` DDL side effects, and an immutable `ankerl::unordered_dense`-backed `CatalogSnapshot` cache.
4. **Decompose `Catalog` (18.2k LOC) & Bound `CreateIndex` Backfill**: Decompose `Catalog` cleanly into `CatalogStore` (UDT `cf_meta` + immutable `CatalogSnapshot` + DDL staging), `SequenceManager` (`cf_sys` monotonic ID chunk allocators, `_rowid`, `seq_val:*`), `StatsManager` (`cf_sys` binary `TableStats` + `AUTO-ANALYZE` tracking), `DeferredDropQueue` (`cf_sys` `gc_drop:*` + reclamation), and `CatalogCodec` (Protobuf), retaining `Catalog` as a slim facade so upper layers do not churn before Wave 2/3. Eliminate the unbounded `seen_unique_keys` set in `CreateIndex` backfill by probing `TxnWriteBuffer::HasPendingStatementWrite` (already bounded/spillable under `TxnWriteMemoryCounter`) with cooperative cancellation checks.
5. **Compiler-Enforced Lower CMake Library DAG**: Move `MemoryManager` (`execution/memory_manager.*`) to `common/memory_manager.*` (keeping a temporary forwarding header in `execution/memory_manager.hpp` until Wave 3), hide `<rocksdb/...>` behind `RocksEngine::Impl` (Pimpl) + `StorageWriteBatch` + `storage/storage_perf.{hpp,cpp}`, and split the lower stack in `CMakeLists.txt` into acyclic static libraries:
   - `rocksql_common` (`PRIVATE`: `simdjson`, `re2`)
   - `rocksql_storage` (`PUBLIC`: `rocksql_common`; `PRIVATE`: `RocksDB::rocksdb`, `zstd`, `lz4`)
   - `rocksql_txn` (`PUBLIC`: `rocksql_storage`, `unordered_dense`; `PRIVATE`: `lz4::lz4`)
   - `rocksql_catalog` (`PUBLIC`: `rocksql_txn`; `PRIVATE`: `protobuf::libprotobuf`)
   - `rocksql_core` (`PUBLIC`: `rocksql_catalog`, ...) — zero `RocksDB::rocksdb`, zero `protobuf`, zero `nlohmann-json`.

### Explicit Non-Goals (Deferred to Wave 2 / Wave 3 / Wave 4)
- Removing ambient `ScopedCatalogTxnView` / `ScopedSearchPath` TLS globals — belongs in **Wave 3** (Wave 1c updates `ScopedCatalogTxnView` to carry `const Transaction*` so `TxnWriteBuffer` RYOW works with zero global overlay map).
- Moving `session_ddl.cpp` / `session_alter_table.cpp` to `src/ddl/` or implementing O(1) metadata-only `ALTER TABLE ADD/DROP COLUMN` — belongs in **Wave 2**.
- Caching pre-bound `BoundExpr` for `CHECK`/`DEFAULT` inside `FkEnforcer` (deleting `Parser`/`Binder` from `FkEnforcer`) — belongs in **Wave 3** (`src/catalog/` must stay strictly below `src/parser/` and `src/binder/`; Wave 1c persists `ColumnDef::default_seq_ids` so `session_mdl.cpp` drops its runtime `Parser::Parse` hack immediately).
- Splitting upper CMake libraries (`parser`, `binder`, `planner`, `optimizer`, `execution`, `ddl`, `server`) and consolidating `phase*` test files — belongs in **Wave 4**.

---

## 2. Approaches Considered

- **Approach A (Chosen — Full `PRIVATE` Third-Party Isolation + Protobuf `cf_meta` UDT + `StorageWriteBatch`)**:
  - Encapsulates RocksDB inside `RocksEngine::Impl` + `StorageWriteBatch` + `storage/storage_perf.{hpp,cpp}` so `RocksDB::rocksdb` is 100% `PRIVATE` to `rocksql_storage` (`<rocksdb/...>` fan-in drops from `10/155 = 6.5%` to **`2/155 = 1.3%`**).
  - Keeps `protobuf::libprotobuf` (and transitive `abseil`) 100% `PRIVATE` to `rocksql_catalog` (`catalog_codec.cpp` + generated `.pb.cc` only), while retaining lightweight single-header `ankerl::unordered_dense` for hot-path control-plane hash tables across `txn/` and `catalog/` (fast contiguous iteration, zero `abseil` header fan-in).
  - Moves transactional catalog definitions into UDT `cf_meta` (`0x03`) via `TxnWriteBuffer` + tiny `TxnDdlJournal` (zero `TxnCatalogOverlay`, zero 28-map deep copy, zero `pending_ddl_barriers`, zero `meta_seq_persist_mu_`, zero legacy DDL paths).
- **Approach B (Keep `RocksDB::rocksdb` `PUBLIC` on `rocksql_storage`)**:
  - Avoids `StorageWriteBatch` / Pimpl in Wave 1c, but leaves `RocksDB::rocksdb` leaking `PUBLIC` across `rocksql_txn`, `rocksql_catalog`, and `rocksql_core`, violating guardrail **A-G1** and forcing rework later. Rejected.

---

## 3. Detailed Design

### 3.1 Storage Layer: UDT `cf_meta`, `KeyCodec::kMetaPrefix`, `StorageWriteBatch` & Pimpl

1. **`KeyCodec` (`src/storage/key_codec.{hpp,cpp}`)**:
   - Add `static constexpr uint8_t kMetaPrefix = 0x03;`.
   - Define fixed-length binary catalog key codecs under `0x03` (`cf_meta`):
     - `[0x03]['T'][table_id: 4B BE]` (`EncodeMetaTableKey` / `DecodeMetaTableKey`)
     - `[0x03]['S'][schema_id: 4B BE]` (`EncodeMetaSchemaKey` / `DecodeMetaSchemaKey`)
     - `[0x03]['V'][view_id: 4B BE]` (`EncodeMetaViewKey` / `DecodeMetaViewKey`)
     - `[0x03]['Y'][type_id: 4B BE]` (`EncodeMetaTypeKey` / `DecodeMetaTypeKey`)
     - `[0x03]['Q'][seq_id: 4B BE]` (`EncodeMetaSequenceKey` / `DecodeMetaSequenceKey`)
   - Prefix helper `EncodeMetaPrefix()` -> `"\x03"` and `EncodeMetaPrefixUpperBound()` -> `"\x04"` (and per-kind prefixes `"\x03T"` .. `"\x03U"`).

2. **`RocksEngine` 3-UDT-CF Layout & Pimpl (`src/storage/rocks_engine.{hpp,cpp}`)**:
   - **UDT CFs** (`BytewiseComparatorWithU64Ts()`):
     - `cf_data` (`0x01`): 16 KiB blocks, 10-bit Whole-Key Full Bloom, L0-L1 `LZ4` + L2..L6 & bottommost `ZSTD`.
     - `cf_index` (`0x02`): 4 KiB blocks, 14-bit Whole-Key Full Bloom, `LZ4`.
     - `cf_meta` (`0x03`): 4 KiB blocks, 10-bit Whole-Key Full Bloom, `LZ4`.
   - **Non-UDT CFs** (`BytewiseComparator()`):
     - `default`: `LZ4` (unused RocksDB sentinel).
     - `cf_sys`: `LZ4`, 10-bit Whole-Key Full Bloom — hosts `meta:last_commit_ts`, `seq:next_*_id`, `seq:rowid:<tid>`, `seq_val:<sid>`, `stats:<tid>`, `gc_drop:<20-digit-id>`.
   - `DataCfForKey(std::string_view lk)`:
     - `lk[0] == 0x03` -> `cf_meta_`
     - `lk[0] == 0x02` -> `cf_index_`
     - else -> `cf_data_`
   - **3-CF UDT Harmonization**:
     - `RocksEngine::Open()`: harmonize `full_history_ts_low` across `max(cf_data, cf_index, cf_meta)` and advance any lagging CF during startup.
     - `AdvanceFullHistoryTsLow(ts)`: advance all 3 UDT CFs (`cf_data`, `cf_index`, `cf_meta`).
     - `CompactData()`: flush + compact all 3 UDT CFs (`cf_data`, `cf_index`, `cf_meta`) so dropped/updated catalog versions are also reclaimed by `VACUUM` / background GC.
   - **Sys CF Accessors**:
     - `GetSys(std::string_view key)`
     - `PutSys(std::string_view key, std::string_view value, bool sync_wal = false)`
     - `DeleteSys(std::string_view key, bool sync_wal = false)`
     - `NewSysPrefixIterator(std::string_view prefix)` -> returns `std::unique_ptr<StorageIterator>` (reuses `StorageIterator` for `cf_sys` startup scans of `stats:*`, `gc_drop:*`, `seq_val:*`, `seq:rowid:*` with zero `<rocksdb/...>` in `catalog/`!).
   - **Opaque `StorageWriteBatch` (`src/storage/storage_write_batch.hpp` or inside `rocks_engine.hpp`, implemented in `rocks_engine.cpp`)**:
     - Owns a Pimpl `rocksdb::WriteBatch` + `const RocksEngine* engine_`.
     - Methods:
       - `PutUdt(std::string_view logical_key, uint64_t ts, std::string_view value)`
       - `DeleteUdt(std::string_view logical_key, uint64_t ts)`
       - `DeleteRangeUdt(std::string_view start_key, std::string_view end_key, uint64_t ts)`
       - `PutSys(std::string_view key, std::string_view value)`
       - `DeleteSys(std::string_view key)`
       - `SetSavePoint()`, `RollbackToSavePoint()`, `PopSavePoint()`, `Clear()`
       - `Count() const`, `ApproximateDataSize() const`
     - `RocksEngine::WriteBatch(StorageWriteBatch* batch, bool sync_wal)` executes the batch.
   - **Cache/WBM Telemetry & Perf Isolation**:
     - Add `BlockCacheCapacityBytes()`, `BlockCacheUsageBytes()`, `WriteBufferCapacityBytes()`, `WriteBufferUsageBytes()` on `RocksEngine` (eliminating `<rocksdb/advanced_cache.h>` and `<rocksdb/write_buffer_manager.h>` from `src/server/database.cpp`).
     - Add `src/storage/storage_perf.{hpp,cpp}` exposing RocksDB-free `StoragePerfSnapshot` + `SetStoragePerfEnabled(bool)` + `ReadStoragePerfCounters()` (replacing `<rocksdb/perf_context.h>` / `<rocksdb/perf_level.h>` in `src/execution/perf_profiler.cpp`).
     - Add `RocksEngine::FlushAllUdtCfsForTest()` / `GetCfTableStatsSummary()` helpers plus a tiny private test-only accessor (`src/storage/rocks_engine_test_access.hpp`, linked only by test targets that explicitly inspect `rocksdb::DB*`) so production `rocks_engine.hpp` has **zero `#include <rocksdb/...>`**.

---

### 3.2 Protobuf Binary Catalog (`src/catalog/proto/catalog.proto`) & `CatalogCodec`

1. **Dependencies (`vcpkg.json` + `CMakeLists.txt`)**:
   - Add `"protobuf"` to `vcpkg.json`; remove `"nlohmann-json"`.
   - In `CMakeLists.txt`: replace `find_package(nlohmann_json CONFIG REQUIRED)` with lowercase `find_package(protobuf CONFIG REQUIRED)` (matching `share/protobuf/protobuf-config.cmake` for Linux case-sensitivity). Create `${CMAKE_CURRENT_BINARY_DIR}/generated/catalog/proto` via `file(MAKE_DIRECTORY ...)` and run `$<TARGET_FILE:protobuf::protoc>` to generate `catalog.pb.h` / `catalog.pb.cc`. Include the generated directory as `SYSTEM PRIVATE` on `rocksql_catalog`, apply `-w` via `set_source_files_properties(catalog.pb.cc ...)` so `-Wall -Wextra -Wpedantic` stays at 0 warnings, and link `protobuf::libprotobuf` `PRIVATE` on `rocksql_catalog`.
   - Zero `.pb.h` includes outside `src/catalog/catalog_codec.cpp`.

2. **Schema (`src/catalog/proto/catalog.proto`, `syntax = "proto3"; package rocksql.catalog.pb;`)**:
   - **Recursive `LogicalTypePb`** (preserving nested `ARRAY<ARRAY<...>>`, `ARRAY<STRUCT<...>>`, and `STRUCT`, enforcing `LogicalType::kMaxNestingDepth` on decode):
     - `uint32 type_id`, `int32 precision`, `int32 scale`, `LogicalTypePb elem_type`, `string struct_type_name`, `uint32 struct_type_oid`, `repeated StructFieldPb struct_fields` (`name`, `LogicalTypePb type`).
   - `DefaultSequenceRefPb`: `uint32 seq_id`, `string schema_name`, `string seq_name`.
   - `ColumnDefPb`: `name`, `type`, `nullable`, `has_default`, `default_expr_sql`, `identity_kind`, `identity_seq_id`, `not_null_commit_ts`, `pending_not_null_commit_ts_stamp` (transient in-buffer flag, always cleared before disk commit), `repeated DefaultSequenceRefPb default_seq_refs`, `uint32 col_id`.
   - `IndexColumnDefPb`, `IndexCatalogEntryPb` (with `created_commit_ts`, `pending_commit_ts_stamp`).
   - `CheckConstraintDefPb` (with `created_commit_ts`, `pending_commit_ts_stamp`).
   - `ForeignKeyConstraintDefPb` (with `created_commit_ts`, `pending_commit_ts_stamp`).
   - `ExtendedStatDefPb`.
   - `TableCatalogEntryPb`: `table_id`, `schema_name`, `table_name`, `columns`, `pk_column_indices`, `pk_constraint_name`, `has_hidden_rowid`, `next_col_id`, `next_fk_id`, `indexes`, `check_constraints`, `foreign_keys`, `extended_stats`, `min_compatible_read_ts`, `pending_min_compatible_read_ts_stamp`, `schema_version`.
   - `SchemaCatalogEntryPb`, `ViewColumnDefPb`, `ViewCatalogEntryPb`, `CompositeTypeEntryPb`, `SequenceCatalogEntryPb`.
   - `SequenceValueStatePb` (`int64 last_val`, `bool is_called`) -> stored in `cf_sys["seq_val:<sid>"]`.
   - `KeyRangePb { bytes start = 1; bytes end = 2; }` + `DeferredDropEntryPb { uint64 drop_id = 1; uint64 drop_ts = 2; repeated KeyRangePb ranges = 3; }` -> stored in `cf_sys["gc_drop:<20-digit-id>"]` (zero hex encoding!).
   - **Binary `TableStatsPb`** -> stored in `cf_sys["stats:<tid>"]`:
     - `StatValuePb` using a compact `oneof`: `bool_val`, `int32_val` (INT32 / DATE days), `int64_val` (INT64 / TIMESTAMP / TIMESTAMPTZ usecs), `double_val` (FLOAT64), `bytes_val` (TEXT / BYTEA / JSONB / UUID / NUMERIC 16B / INTERVAL 16B / COMPOSITE / ARRAY — using `common/composite_codec` or raw fixed-width little-endian bytes, 100% timezone-independent!).
     - `McvEntryPb`, `ColumnStatsPb`, `NdistinctEntryPb`, `DependencyEntryPb`, `MultiColMcvEntryPb`, `ExtendedStatDataPb`, `TableStatsPb`.

3. **Pre-Extracted `default_seq_refs`**:
   - Add `struct DefaultSequenceRef { uint32_t seq_id = 0; std::string schema_name; std::string seq_name; };` and `std::vector<DefaultSequenceRef> default_seq_refs;` to `ColumnDef` in `src/catalog/catalog_types.hpp`.
   - Populated on `CREATE TABLE` (`Binder::BindCreateTable` + `Catalog` for `SERIAL`/`IDENTITY`), `ALTER TABLE ADD COLUMN` (`HandleAddColumn`), `ALTER TABLE ALTER COLUMN SET DEFAULT` (`HandleSetOrDropDefault`), and cleared on `DROP DEFAULT`.
   - Update `src/server/session_mdl.cpp:1469-1481` to read `col.default_seq_refs` directly: resolve by `seq_id` first (automatically tracking `ALTER SCHEMA RENAME`), falling back to `(schema_name, seq_name)` if a non-owned sequence was dropped and recreated with a new `seq_id` — eliminating runtime `Parser::Parse("SELECT " + *col.default_expr_sql)` completely!

---

### 3.3 Option B MVCC-Native Catalog via `TxnWriteBuffer` + `TxnDdlJournal`

1. **`TxnWriteBuffer` Meta-Write Tracking & Statement-Inclusive Meta Scan (`src/txn/txn_write_buffer.{hpp,cpp}`)**:
   - Track two lightweight counters in `TxnWriteBuffer` (automatically saved/restored by `CommitStatement`, `RollbackStatement`, `Savepoint`, `RollbackToSavepoint`):
     - `uint32_t committed_meta_write_count_` & `uint32_t stmt_meta_write_count_` -> `bool HasMetaWrites() const noexcept` (`committed_meta_write_count_ > 0 || stmt_meta_write_count_ > 0`).
     - `uint64_t meta_mutation_epoch_` -> incremented whenever any `KeyCodec::kMetaPrefix (0x03)` key is buffered, committed, rolled back, or restored via savepoint.
   - **Statement-Inclusive Meta Visibility (`ForEachMetaWriteIncludingStatement`)**: Multi-action `ALTER TABLE` (`session_alter_table.cpp`), `ADD COLUMN ... SERIAL`, `CREATE TABLE AS`, `DROP CASCADE`, and direct unit tests read back staged `0x03` metadata *before* `txn->CommitStatement()`. `TxnWriteBuffer` exposes `ForEachMetaWriteIncludingStatement(callback)` (iterating `[0x03, 0x04)` via `NewIncludingStatementIterator`, merging `committed_` overlaid with `stmt_mem_` + `stmt_spill_`) strictly for `0x03` keys, while keeping DML (`0x01`/`0x02`) scans strictly Halloween-safe on `committed_` only.
   - Add `Transaction::HasMetaWrites() const noexcept`, `Transaction::MetaMutationEpoch() const noexcept`, and `Transaction::ForEachMetaWriteIncludingStatement(...)`.

2. **Lightweight `TxnDdlJournal` Inside `Transaction` (`src/txn/txn_ddl_journal.hpp`)**:
   Replaces the 28-map deep-copy `TxnCatalogOverlay` and `CatalogCommitPlan` with a ~150-line pure-value append-only journal (zero `catalog/` includes, zero hash-map copies on `SAVEPOINT`):
   - Five small `std::vector`s with statement (`stmt_base_*`) and savepoint (`std::vector<Watermark>`) rollback indices:
     1. `deferred_drops`: `{std::vector<std::pair<std::string, std::string>> ranges; uint32_t dropped_committed_table_id;}` (for `DROP TABLE`, `DROP INDEX`, `ALTER TABLE` old-index drop -> serialized to `cf_sys["gc_drop:<id>"]` at `COMMIT` with `drop_ts = effective_commit_ts`).
     2. `dropped_data_prefixes`: `uint32_t table_id` or `(table_id, index_id)` for **all** tables/indexes dropped in `txn` (both same-txn created AND pre-existing committed tables that had earlier DML writes in `txn`!) -> filters orphaned `0x01`/`0x02` buffered rows during `StageAndValidateTxnWrites`.
     3. `table_write_effects`: `{uint32_t table_id; bool clear_stats; bool mark_rewritten;}` (for `TRUNCATE`, `DROP TABLE`, destructive `ALTER TABLE` -> updates `TableWriteTsTracker` and deletes `cf_sys["stats:<tid>"]` atomically at `COMMIT`; suppresses `AUTO-ANALYZE` mutation count strictly when `clear_stats && !mark_rewritten` (pure `TRUNCATE`), NOT on row-rewriting `ALTER TABLE`).
     4. `staged_seq_runtimes`: `{uint32_t seq_id; int64_t last_val; bool is_called; bool is_reset; bool altered_committed_without_restart;}` (coalesced in-place when updating the same `seq_id` within the current statement/savepoint watermark so 1M `nextval()` calls in one txn stay O(1); also marks `ALTER SEQUENCE` without `RESTART` on a committed sequence so commit re-validates `cur_val` against `[min_value, max_value]` and flushes `cf_sys["seq_val:<sid>"]` if direction flipped or HWM fell out of bounds).
     5. `staged_rowid_next`: `{uint32_t table_id; int64_t next_rowid;}` (coalesced per savepoint watermark for keyless tables created in `txn`, flushed to `cf_sys["seq:rowid:<tid>"]` ONLY on `COMMIT` so aborted `CREATE TABLE` leaves zero disk residue).
   - Synchronized automatically inside `Transaction::CommitStatement()`, `RollbackStatement()`, `Savepoint()`, `RollbackToSavepoint()`, `ReleaseSavepoint()`, and `TxnManager::Abort()`.
   - **Result**: `Session` NO LONGER calls `catalog->OnTxnSavepoint()`, `OnTxnRollbackToSavepoint()`, `OnTxnReleaseSavepoint()`, or `catalog->AbortTxnOverlay()`!

3. **UDT `cf_meta` Commit Pipeline, Conflict Rules & Lock-Free DAG (`TxnManager` <-> `TxnCommitParticipant`)**:
   - **Routing in `TxnManager::Commit`**: Set `const bool has_ddl = txn->HasMetaWrites() || !txn->ddl_journal().Empty();` so pure-journal DDL (`TRUNCATE` on an empty table, `ClearTableStatsInTxn`) never falls into `ExecuteReadOnlyCommitFastPath` or `ExecuteDmlGroupBatch`.
   - **Mandatory `commit_ts` Bump on UDT `cf_meta` Writes**: Because `cf_meta` is now a UDT CF governed by `full_history_ts_low`, any DDL commit with surviving `0x03` writes (or `deferred_drops` / `rewritten` / `clear_stats`) MUST set `bump_global_ts = true`, allocate `commit_ts = current_ts + 1`, and persist `cf_sys["meta:last_commit_ts"]` (guaranteeing `write_ts > full_history_ts_low` after `VACUUM`/GC and preventing identical-ts overwrites across consecutive DDLs).
   - **Intercepting `0x03` Keys (Preserving `SnapshotCatalog` Semantics)**:
     - Inside `StageAndValidateTxnWrites`, `KeyCodec::kMetaPrefix (0x03)` keys are **NOT** subjected to `txn.read_ts_` FCW validation (which would spuriously raise `40001` when a `REPEATABLE READ` transaction runs DDL after an unrelated DDL committed under `SnapshotCatalog`), are skipped by `SsiManager` write-key tracking (DDL coordinates via `AccessExclusiveLock` MDL + `dropped_committed_table_ids`), and are skipped by `TableWriteTsTracker` / `AUTO-ANALYZE` (`0x01` only).
     - Instead, inside `ExecuteBarrierDdlCommit` (holding `[Active Leader Role]`), `StageAndValidateTxnWrites` passes collected `0x03` writes to `TxnCommitParticipant::ValidateAndStageDdlCommit(...)`, which:
       1. Suppresses `is_delete` tombstones for `0x03` IDs absent from the committed `CatalogSnapshot` (`CREATE X; DROP X; COMMIT;` produces zero ghost tombstones and zero wasted WAL writes).
       2. Re-checks cross-namespace `(schema, name)` uniqueness against committed `CatalogSnapshot` (catching concurrent name collisions across distinct numeric IDs even in MDL-less unit tests).
       3. Stamps any `pending_*_commit_ts_stamp` flags on surviving `TableCatalogEntry` payloads to `effective_commit_ts`, clears the transient flags, re-encodes Protobuf, and calls `batch->PutUdt(meta_key, effective_commit_ts, stamped_bytes)` / `batch->DeleteUdt(meta_key, effective_commit_ts)`.
       4. Acquires affected `SequenceManager` `slot->mu` locks in sorted ID order (strictly for dropped/altered committed sequences and dropped committed `_rowid` tables, protecting against dynamic `nextval(col)` without `pending_ddl_barriers` / `ddl_cv`), re-validates `ALTER SEQUENCE` without `RESTART` against committed `cur_val`, and writes `cf_sys["gc_drop:<id>"]`, `cf_sys["stats:<tid>"]` deletes, `cf_sys["seq_val:<sid>"]`, and `cf_sys["seq:rowid:<tid>"]` into the **same `StorageWriteBatch`**.
       5. Executes `write_batch_fn()`, publishes `watermark_->Complete()`, invokes `OnMetaCommitted(effective_commit_ts, ...)` (updating `CatalogStore`'s immutable `CatalogSnapshot`, `DeferredDropQueue`, `StatsManager` — including pruning orphaned `ExtendedStatData` and advancing `stats_versions_[tid]` — and `SequenceManager` in strictly monotonic `commit_ts` order), releases the sorted `slot->mu` locks, and hands off `[Active Leader Role]`.
   - **Lock-Order DAG Proof**:
     - `CatalogStore::snapshot_mu_`, `DeferredDropQueue::mu_`, `StatsManager::mu_`, and `SequenceManager::mu_ -> slot->mu` (sorted ID order) are **pure leaf locks** (never acquire `LockManager`, `TxnManager`, or `[Active Leader Role]`).
     - Therefore `[Active Leader Role] -> SequenceManager::mu_ -> slot->mu` and `[Active Leader Role] -> snapshot_mu_` are 100% acyclic, completely eliminating `cache_mu_ -> [Active Leader Role]` lock inversion and all `pending_ddl_barriers` / `ddl_cv`!

4. **Immutable `CatalogSnapshot` (`ankerl::unordered_dense`), `ScopedCatalogTxnView` & Parallel-Worker TSan Safety**:
   - `CatalogSnapshot` stores immutable committed metadata in `ankerl::unordered_dense::map`:
     - `tables_by_id`, `table_id_by_name` (`(schema_name, table_name)`), `index_loc_by_name` (`(schema_name, index_name)` -> `(table_id, index_id)`), `ext_stat_loc_by_name`
     - `schemas_by_id`, `schema_id_by_name`
     - `views_by_id`, `view_id_by_name`
     - `types_by_id`, `type_id_by_name`
     - `sequences_by_id`, `seq_id_by_name`
     - `referencing_fks_by_target_id` (derived reverse FK index)
     - `commit_ts`, `ddl_epoch`
   - **Lookup Fast Path**: When `txn == nullptr || !txn->HasMetaWrites()`, lookups read `std::shared_ptr<const CatalogSnapshot>` under `snapshot_mu_` in O(1) with **zero RocksDB I/O**.
   - **Active DDL RYOW Path & TSan Safety**:
     - `ScopedCatalogTxnView` stores non-const `Transaction*` in TLS (needed so `NextVal`/`SetVal`/`AllocateRowId` can update `txn->ddl_journal()`, while keeping `CurrentTxnId()` alongside `CurrentTxn()`, and adding `Session::active_txn()` for integration tests and `ParallelExecutor` propagation).
     - When `txn != nullptr && txn->HasMetaWrites()`, `CatalogStore` overlays `txn->ForEachMetaWriteIncludingStatement(...)` onto `latest_snapshot` to produce an immutable `std::shared_ptr<const CatalogSnapshot>`, cached per `(txn_id, meta_mutation_epoch, committed_ddl_epoch)` under a mutex (`ryow_cache_mu_`) so concurrent `ParallelExecutor` worker threads sharing one uncommitted DDL `Transaction*` are 100% TSan-safe!
   - **PostgreSQL `SnapshotCatalog` Parity**: Preserves 100% of `created_commit_ts`, `not_null_commit_ts`, `min_compatible_read_ts`, `CheckTableSnapshotCompatible`, and `PlanCache` semantics across all existing unit, integration, and E2E tests.

---

### 3.4 `Catalog` Decomposition & Bounded `CreateIndex` Backfill

Split the 18.2k-LOC `src/catalog/` monolith into 5 focused, cohesive modules (keeping `Catalog` in `src/catalog/catalog.{hpp,cpp}` as a slim facade delegating to them):

1. **`src/catalog/catalog_codec.{hpp,cpp}` + `src/catalog/proto/catalog.proto`**:
   - Protobuf encode/decode + strict structural validation for all catalog objects, binary `TableStats`, `DeferredDropEntry`, and `SequenceValueState`.
2. **`src/catalog/sequence_manager.{hpp,cpp}`**:
   - Owns all 7 monotonic object-ID chunk allocators (`seq:next_table_id`, `seq:next_index_id`, `seq:next_seq_id`, `seq:next_schema_id`, `seq:next_view_id`, `seq:next_type_id`, `seq:next_stat_id` — chunk size 64 persisted directly to `cf_sys` on rollover, surviving aborted DDL & crashes with zero `meta_seq_persist_mu_`!).
   - Owns per-table `_rowid` allocators (`cf_sys["seq:rowid:<tid>"]`, chunk size 64).
   - Owns sequence runtime `NextVal` / `SetVal` (`cf_sys["seq_val:<sid>"]`) plus uncommitted-sequence runtime evaluation (reading `txn`'s `TxnDdlJournal` for sequences created or restarted inside `txn`, zero `pending_ddl_barriers`).
3. **`src/catalog/stats_manager.{hpp,cpp}`**:
   - Owns `cf_sys["stats:<tid>"]` binary `TableStats` persistence, `ankerl::unordered_dense` in-memory stats cache, per-table `AUTO-ANALYZE` modification counters (`RecordCommittedTableMutations`, `GetTablesDueForAutoAnalyze`, `SnapshotTableModificationCount`, `UpdateTableStats`), and post-commit `ClearTableStats`.
4. **`src/catalog/deferred_drop_queue.{hpp,cpp}`**:
   - Owns `cf_sys["gc_drop:<20-digit-id>"]` persistence (raw `bytes` Protobuf), monotonic `drop_id` allocation, `HasReclaimableDeferredDrops(safe_gc_ts)`, and `ReclaimDeferredDrops(safe_gc_ts)` (routing each `[start, end)` range to `cf_data` / `cf_index` via `StorageWriteBatch::DeleteRangeUdt` and deleting `cf_sys["gc_drop:<id>"]`).
5. **`src/catalog/catalog_store.{hpp,cpp}`**:
   - Owns UDT `cf_meta` bootstrap (`schema:1 "public"` at `ts = 0` + sentinel `cf_sys["meta:schemas_initialized"] = "1"` so `DROP SCHEMA public; COMMIT; VACUUM;` + restart never resurrects `"public"`), startup load, immutable `CatalogSnapshot` cache (`ankerl::unordered_dense`), mutex-guarded per-txn RYOW view builder, all transactional DDL mutations (`Table`, `Index`, `ExtendedStat`, `Schema`, `View`, `CompositeType`, `Sequence`), and bounded streaming `CreateIndex` backfill.

**Bounded `CreateIndex` Backfill**:
- Delete `std::unordered_set<std::string> seen_unique_keys` from `CreateIndexInTxn` (and similarly replace `seen_unique` in `session_alter_table.cpp::HandleAddUnique` where a fresh `index_id` writes only `0x02` puts; leave `CommitRewrittenTableAndIndexes::seen_pks` untouched because it mixes `BufferDelete(old_pk)` + `BufferPut(new_pk)` in the same statement).
- For each scanned table row:
  - Periodically check `SessionActivity` / cancellation (`57014` / `57P01`) every 256 rows.
  - Encode `(idx_key, idx_val)`. If `req.is_unique` and the key has non-NULL columns, check `txn->HasPendingStatementWrite(idx_key)` (which queries `stmt_mem_` + `stmt_spill_` in bounded memory governed by `TxnWriteMemoryCounter`) -> if true, return `23505 UNIQUE_VIOLATION` immediately!
  - Call `txn->BufferPut(idx_key, idx_val, WriteIntent::INSERT)` (automatically spilling via `TxnWriteBuffer` if larger than `txn_buffer_config.spill_bytes`).
- Zero unbounded RAM growth, zero extra sort pass, 100% cancellation-safe.

**Hard Deletions**:
- Delete all 7 legacy non-transactional DDL methods (`CreateTable`, `DropTable`, `CreateIndex`, `DropIndex`, `CreateSequence`, `AlterSequence`, `DropSequence`) and dead branches in `src/server/session_ddl.cpp`.
- Delete `TxnCatalogOverlay`, `CatalogCommitPlan`, `CatalogCommitPlanAdapter`, `pending_ddl_barriers`, `ddl_cv`, `meta_seq_persist_mu_`, `TxnManager::CommitExternalBatch`, and `src/catalog/catalog_txn_overlay.cpp`.
- Migrate all 20 test files calling legacy DDL to a lightweight transactional helper `tests/unit/catalog_test_helpers.hpp`.

---

### 3.5 Lower CMake Library Split (`common -> storage -> txn -> catalog -> core`)

1. **Move `MemoryManager` to `src/common/`**:
   - Move `src/execution/memory_manager.{hpp,cpp}` -> `src/common/memory_manager.{hpp,cpp}` (its only `#include` is `common/memory_accounting.hpp`).
   - Keep a 2-line forwarding header at `src/execution/memory_manager.hpp` (`#pragma once\n#include "common/memory_manager.hpp"`) so `src/execution/` and `tests/` need zero churn until Wave 3.

2. **Acyclic Static Library Targets in `CMakeLists.txt`**:
   ```cmake
   rocksql_common   # PUBLIC: fmt, spdlog, xxHash; PRIVATE: simdjson, re2
   rocksql_storage  # PUBLIC: rocksql_common; PRIVATE: RocksDB::rocksdb
   rocksql_txn      # PUBLIC: rocksql_storage, unordered_dense; PRIVATE: lz4::lz4
   rocksql_catalog  # PUBLIC: rocksql_txn; PRIVATE: protobuf::libprotobuf
   rocksql_core     # PUBLIC: rocksql_catalog; PRIVATE: asio::asio, CLI11::CLI11, unofficial::libpg-query::libpg-query
   ```
   - All 5 libraries compile with `-Wall -Wextra -Wpedantic` (generated `catalog.pb.cc` isolated with `-w` and `SYSTEM PRIVATE` include dir).
   - `rocksql-server`, `rocksql_unit_tests`, `rocksql_integration_tests`, `sqllogictest_suite` link `rocksql_core` (only `rocksql_unit_tests` / `rocksql_integration_tests` link `RocksDB::rocksdb` `PRIVATE` for the white-box RocksDB inspection tests).
   - `nlohmann_json` is deleted completely.

3. **Tighten `scripts/check_layer_deps.py`**:
   - Lower `ROCKSDB_FAN_IN_CEILING_PCT` from `8.0%` to **`2.5%`** (expected actual: **`2/155 = 1.3%`**, strictly `src/storage/rocks_engine.cpp` and `src/storage/storage_perf.cpp`!).
   - Enforce **zero `<rocksdb/...>`** anywhere in `src/common/`, `src/txn/`, `src/catalog/`, `src/execution/`, `src/server/`.
   - Enforce **zero `nlohmann/json.hpp`** anywhere in `src/` or `tests/`.
   - Enforce **zero `.pb.h` / `<google/protobuf/...>`** outside `src/catalog/catalog_codec.cpp`.
   - Enforce **zero upward includes** in `src/common/`, `src/storage/`, `src/txn/`, `src/catalog/`.

---

## 4. Verification Plan

1. **Compile-Firewall & Layer DAG**:
   - `python3 scripts/check_layer_deps.py` passes with `<rocksdb/...>` `<= 2.5%` (2 TUs), zero `nlohmann/json.hpp`, zero `protobuf` leaks, zero `storage <-> txn <-> catalog` cycle, and strict CMake static library linkage.
2. **New & Updated Targeted Unit Tests**:
   - `CatalogCodecTest` (Protobuf round-trip + corrupt payload handling for `Table`, `Schema`, `View`, `CompositeType`, `Sequence`, binary `TableStats` across all 13 types timezone-independently, raw-bytes `DeferredDropEntry`, and `ColumnDef::default_seq_ids`).
   - `MvccCatalogOptionBTest`: `cf_meta` UDT commit + restart recovery, nested `SAVEPOINT` / `ROLLBACK TO SAVEPOINT` across mixed DML + DDL + `DROP TABLE` + `TRUNCATE` + `CREATE SEQUENCE` (verifying `TxnWriteBuffer` + `TxnDdlJournal` unwind atomically with zero leaked `gc_drop`, zero cleared stats, zero leaked rows), `CreateIndex` `UNIQUE` backfill with low `spill_bytes` proving bounded RAM + `23505` duplicate detection + cancellation, and `VACUUM` reclaiming old `cf_meta` versions via `IncreaseFullHistoryTsLow`.
   - `CatalogComponentTest`: `SequenceManager` chunk persistence across aborted DDL & restart, `StatsManager` `cf_sys` persistence, `DeferredDropQueue` `cf_sys` reclamation.
3. **Full Regression & Sanitizer Gate**:
   - Default build (`0` warnings under `-Wall -Wextra -Wpedantic`).
   - Full non-E2E `ctest --preset default -LE e2e` (`100%` pass).
   - Full live PG wire E2E `ctest --preset default -L e2e` (`100%` pass).
   - `asan-ubsan` on storage, txn, catalog, MVCC GC, MDL, and Phase 6 suites (`0` errors).
   - `tsan` on concurrency, MVCC GC, SSI, LockManager, transactional DDL, and server suites (`0` races).

---

## 5. Verification Summary

All Wave 1c deliverables landed across commits `d4e5287`, `675859e`, `b3489e7`, `5851ec9`, and `d9deba3` and cleared every verification gate after the final code edit:

- **Compile-Firewall & Layer DAG (`python3 scripts/check_layer_deps.py`)**: **PASSED** — `<rocksdb/...>` fan-in dropped from `10/155 (6.5%)` to **`2/157 (1.3%)`** (strictly `storage/rocks_engine.cpp` and `storage/storage_perf.cpp`), zero `nlohmann-json` across `src/` + `tests/`, `.pb.h` / `<google/protobuf/...>` confined exclusively to `catalog/catalog_codec.cpp`, zero upward includes in `common/`, `storage/`, `txn/`, `catalog/`, and 5 acyclic static CMake libraries (`rocksql_common -> rocksql_storage -> rocksql_txn -> rocksql_catalog -> rocksql_core`) with strict `PRIVATE` third-party isolation.
- **Compiler & Linker Warnings**: **0 warnings** across `default`, `asan-ubsan`, and `tsan` presets under `-Wall -Wextra -Wpedantic`.
- **Full Non-E2E Regression (`ctest --preset default -LE e2e -j4`)**: **859 / 859 (100%) PASSED** (`578` unit + `261` integration + `20` SLT, `58.90s`).
- **Live PostgreSQL Wire E2E (`ctest --preset default -L e2e`)**: **1 / 1 (100%) PASSED** (`e2e_pytest`).
- **ASan + UBSan (`ctest --preset asan-ubsan`)**: **187 / 187 (100%) PASSED** (`0` memory/UB errors, `22.24s`; `PROTOBUF_MESSAGE_GLOBALS_TEMPORARY_OPTOUT` applied on `rocksql_catalog` to match prebuilt non-ASan vcpkg `libprotobuf.a` ABI).
- **TSan (`ctest --preset tsan`)**: **149 / 149 (100%) PASSED** (`0` data races, `25.78s`).
