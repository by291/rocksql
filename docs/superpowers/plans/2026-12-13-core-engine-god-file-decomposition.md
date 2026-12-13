# Core Engine God-File Decomposition (Part A) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decompose the 8 Core Engine god files (≥ 2,500 LOC each, totaling 26,394 LOC across `catalog`, `txn`, `storage`, `columnar`, and `common`) into cohesive, well-commented translation units strictly ≤ 1,500 LOC (target ≤ 1,200–1,350 LOC), with zero public `.hpp` API breakage, zero new CMake micro-libraries, and strict compile-firewall enforcement for every private `*_internal.hpp` header and third-party dependency.

**Architecture:** Each of the 8 monolithic `.cpp` files is split in place along existing domain seams inside its existing CMake static library (`rocksql_catalog`, `rocksql_txn`, `rocksql_storage`, `rocksql_columnar`, `rocksql_common` — keeping the exact 14-library acyclic DAG unchanged). Shared TU-local helpers previously in anonymous namespaces move into a strictly confined private `*_internal.hpp` header (guarded by new private-header confinement rules in `scripts/check_layer_deps.py`). Third-party library isolation (`<rocksdb/...>`, `<lz4.h>`/`<zstd.h>`, `<simdjson.h>`, `.pb.h`, `thread_local`) stays confined to the exact single (or strictly bounded) implementation file(s) that need it — never leaking into public headers or unrelated split TUs.

**Tech Stack:** C++20, CMake + Ninja, RocksDB (4-CF UDT), Protobuf, LZ4/ZSTD, simdjson, GoogleTest (`ctest`), Python 3 (`scripts/check_layer_deps.py`).

**Spec:** [`docs/superpowers/specs/2026-12-13-full-repo-modularization-design.md`](../specs/2026-12-13-full-repo-modularization-design.md) (§5.4 Batch-1 items #1, #5, #8, #9, #10, #11, #13, #14).

**Global Constraints:**
- **Zero behavior change & zero public API breakage**: Public headers (`catalog_store.hpp`, `txn_manager.hpp`, `rocks_engine.hpp`, `pax_codec.hpp`, `tuple_data_collection.hpp`, `spill_engine.hpp`, `jsonb_utils.hpp`, `cooperative_scheduler.hpp`) remain unchanged unless a private `friend` or out-of-line helper declaration is strictly required (prefer `namespace *_detail` in private `*_internal.hpp` so public headers stay completely untouched!).
- **Strict line-count ceiling**: Every resulting `.cpp` file MUST be strictly ≤ 1,500 LOC (target ≤ 1,200–1,350 LOC), verified via `wc -l` at the end of every task.
- **No new CMake micro-libraries**: Keep the exact 14 coarse static libraries; only update source file lists in `CMakeLists.txt`.
- **RockSQL C++20 style conventions** (`docs/development-and-conventions.md`): Accurate file-header banners explaining module scope, logical blank lines between distinct logic phases, clear section comments, alphabetically sorted canonical `src/`-relative `#include "..."` directives (enforced by Rule 2ab), zero `dynamic_cast`, zero unauthorized `thread_local`.
- **Grouped conventional commits**: 1 commit per decomposed god file (plus 1 final spec-sync commit if needed). NEVER use `phase*` labels in commit messages or filenames.
- **Sandbox command note**: `python3 scripts/check_layer_deps.py`, `wc -l`, and non-socket `ctest` run sandboxed; `cmake --build` (vcpkg outside workspace) and `git add`/`git commit` run with `BypassSandbox: true`.

**Review Focus (5 Concrete Failure Modes Pinned to Tasks):**
1. **Private `*_internal.hpp` leakage across modules or tests (Tasks 1–8):** Every new private internal header (`catalog_store_internal.hpp`, `txn_manager_internal.hpp`, `rocks_engine_internal.hpp`, `pax_codec_internal.hpp`, `tuple_data_internal.hpp`, `spill_internal.hpp`, `jsonb_internal.hpp`, `scheduler_internal.hpp`) MUST be locked in `scripts/check_layer_deps.py` so only its exact sibling `.cpp` TUs can include it, verified with a quick RED→GREEN firewall check where applicable.
2. **RocksDB header isolation & 2.5% fan-in ceiling (Task 3):** `rocks_engine_internal.hpp` carries `<rocksdb/...>` for `RocksEngine::Impl` and `StorageWriteBatch::Impl`. `ROCKSDB_HPP_ALLOWLIST` + `ROCKSDB_CPP_ALLOWLIST` in `scripts/check_layer_deps.py` Rule 2e MUST confine `rocks_engine_internal.hpp` strictly to `storage/rocks_engine{,_io,_range}.cpp`, preserve `rocks_engine_test_access.hpp` confinement to `storage/rocks_engine.cpp`, and keep total `<rocksdb/...>` `.cpp` fan-in strictly ≤ 2.5% (`4 / >=217 = 1.84%`).
3. **Third-party & `thread_local` allowlist drift (Tasks 4, 6, 7, 8):** Never widen third-party or TLS allowlists unnecessarily — `<lz4.h>`/`<zstd.h>` move strictly to `pax_bitpack.cpp` and `spill_io_helpers.cpp`; `columnar.pb.h` moves strictly to `pax_encoder.cpp`; `<simdjson.h>` and its `thread_local` parser/buffer move strictly to `jsonb_codec.cpp`; `g_tls_state` stays strictly in `cooperative_scheduler.cpp` (accessed via an out-of-line helper declared in `scheduler_internal.hpp`, keeping `tls_allowlist` at zero net expansion).
4. **`src/common/` 5-tier firewall registration (Tasks 5, 6, 7, 8):** Any new root file in `src/common/` (`spill_internal.hpp`, `spill_io_helpers.cpp`, `spill_stream.cpp`, `scheduler_internal.hpp`, `scheduler_workers.cpp`) MUST be registered in `COMMON_RES_FILES` in `scripts/check_layer_deps.py` Rule 2d; files under `src/common/types/` and `src/common/vector/` must never violate the `base -> types -> observability -> resource -> vector` acyclic hierarchy.
5. **ODR / anonymous-namespace symbol duplication & missing `static` linkage (Tasks 1–8):** Moving helpers from an anonymous namespace into `*_internal.hpp` must use `inline` (for tiny header-defined utilities) or out-of-line definitions in a single designated `.cpp` TU inside a dedicated `namespace rocksql::<module>_detail` — never non-inline definitions in headers and never duplicate copies across sibling `.cpp` files.

---

## Target File Inventory Summary (8 Tasks, 26,394 LOC → 24 Cohesive `.cpp` Files)

| Task | Current God File | Current LOC | Split `.cpp` Files (Target LOC) | Private Header | CMake Library |
|---|---|---:|---|---|---|
| 1 | `src/catalog/catalog_store.cpp` | 5,645 | `catalog_store.cpp` (~1,130), `catalog_snapshot.cpp` (~770), `catalog_ddl_table.cpp` (~1,360), `catalog_ddl_objects.cpp` (~1,330), `catalog_ddl_commit.cpp` (~1,020) | `catalog_store_internal.hpp` | `rocksql_catalog` |
| 2 | `src/txn/txn_manager.cpp` | 3,353 | `txn_manager.cpp` (~950), `txn_commit_pipeline.cpp` (~1,230), `txn_commit_barrier.cpp` (~1,150) | `txn_manager_internal.hpp` | `rocksql_txn` |
| 3 | `src/storage/rocks_engine.cpp` | 3,009 | `rocks_engine.cpp` (~1,180), `rocks_engine_io.cpp` (~1,150), `rocks_engine_range.cpp` (~630) | `rocks_engine_internal.hpp` | `rocksql_storage` |
| 4 | `src/columnar/pax_codec.cpp` | 3,066 | `pax_bitpack.cpp` (~730), `pax_encoder.cpp` (~1,060), `pax_decoder.cpp` (~1,240) | `pax_codec_internal.hpp` | `rocksql_columnar` |
| 5 | `src/common/vector/tuple_data_collection.cpp` | 3,043 | `row_layout.cpp` (~1,150), `row_layout_codec.cpp` (~800), `tuple_data_collection.cpp` (~1,120) | `tuple_data_internal.hpp` | `rocksql_common` |
| 6 | `src/common/spill_engine.cpp` | 2,948 | `spill_io_helpers.cpp` (~640), `spill_engine.cpp` (~980), `spill_stream.cpp` (~1,360) | `spill_internal.hpp` | `rocksql_common` |
| 7 | `src/common/types/jsonb_utils.cpp` | 2,726 | `jsonb_codec.cpp` (~1,350), `jsonb_ops.cpp` (~1,350) | `jsonb_internal.hpp` | `rocksql_common` |
| 8 | `src/common/cooperative_scheduler.cpp` | 2,604 | `cooperative_scheduler.cpp` (~1,350), `scheduler_workers.cpp` (~1,270) | `scheduler_internal.hpp` | `rocksql_common` |

---

## Task 1: Decompose `src/catalog/catalog_store.cpp` (5,645 LOC → 5 Cohesive `.cpp` Files)

**Files:**
- Create: `src/catalog/catalog_store_internal.hpp`
- Create: `src/catalog/catalog_snapshot.cpp`
- Create: `src/catalog/catalog_ddl_table.cpp`
- Create: `src/catalog/catalog_ddl_objects.cpp`
- Create: `src/catalog/catalog_ddl_commit.cpp`
- Modify: `src/catalog/catalog_store.cpp` (shrink from 5,645 LOC to lifecycle, startup load, MVCC snapshot history, RYOW cache, and shared static helpers)
- Modify: `CMakeLists.txt` (update `rocksql_catalog` source list)
- Modify: `scripts/check_layer_deps.py` (enforce `catalog/catalog_store_internal.hpp` privacy)

**Exact Symbol Ownership:**
- `src/catalog/catalog_store_internal.hpp` (`namespace rocksql::catalog_detail`):
  - Declarations for cross-TU helpers currently in `catalog_store.cpp` anonymous namespace (L51–828): `DeduplicateAndSort<T>` (inline template), key/range builders (`AppendRangeForTablePrefix`, etc.), table/column/check schema validation (`ValidateTableSchema`, etc.), SQL dependency scanner (`SqlReferencesObject`), object name generators, and `DecodeMetaValueToDelta` / `DecodeMetaRecord` helpers.
- `src/catalog/catalog_snapshot.cpp` (~770 LOC):
  - `catalog_detail` delta-decoding helpers (`DecodeMetaValueToDelta`, etc. from L630–828).
  - All `CatalogSnapshot` methods (L829–1271): `RebuildDerivedIndexes`, `RelationNameExists`, `RemoveTableFromDerivedIndexes`, `RemoveObjectFromDerivedIndexes`, `InsertObjectIntoDerivedIndexes`, `ApplyIncrementalMetaDelta`, `ApplyObjectDelta`.
- `src/catalog/catalog_store.cpp` (~1,130 LOC):
  - Shared `catalog_detail` validation/range/SQL-ref helpers (from L51–629).
  - `CatalogStore` lifecycle, startup load & MVCC snapshot/RYOW management (L1272–1950): constructor, `LoadFromDisk`, `SnapshotForReadTsLocked`, `PruneSnapshotHistory*`, `QuerySafeGcTsForCommit`, `SetOldestActiveReadTsCallback`, `CommittedSnapshot`, `IsHistoricalSnapshot`, `CheckTableWriteCompatible`, epoch/replica-ID queries (`ddl_epoch`, `schema_ddl_epoch`, `GetTableSchemaEpoch`, `GetTableReplicaEpoch`, `AllocateColumnarReplicaId`, `GetViewSchemaEpoch`), RYOW snapshot builder & cache (`BuildRyowSnapshot`, `GetOrBuildRyowSnapshot`, `VisibleAndCommittedSnapshots`, `LatestSnapshotWithRyow`, `VisibleSnapshot`, `OnTxnAborted`, `RyowCacheSize`), and Shared Static Helpers (L1845–1950).
- `src/catalog/catalog_ddl_table.cpp` (~1,360 LOC):
  - Transactional Table & Index DDL staging (L1951–3309): `CreateTableInTxn`, `DropTableInTxn`, `TruncateTableInTxn`, `CreateIndexInTxn`, `DropIndexInTxn`, `StageTableMutationInTxn`.
- `src/catalog/catalog_ddl_objects.cpp` (~1,330 LOC):
  - Transactional Extended Statistics, Sequence, Schema, View & Composite Type DDL staging (L3310–4636): `ClearTableStatsInTxn`, `CreateExtendedStatInTxn`, `DropExtendedStatInTxn`, `CreateSequenceInTxn`..`DropSequenceInTxn` (L3471–3741), and Schema/View/Composite-Type DDL staging (L3742–4636).
- `src/catalog/catalog_ddl_commit.cpp` (~1,020 LOC):
  - Commit-time validation, stamping, staging & atomic publication (L4637–5645).

- [ ] **Step 1: Read anonymous-namespace helpers in `src/catalog/catalog_store.cpp` (L1–830)**
  Identify the exact helper signatures shared across multiple split TUs vs helpers used only by a single TU (keep single-TU helpers in that TU's anonymous namespace so `catalog_store_internal.hpp` stays minimal and crisp).

- [ ] **Step 2: Create `src/catalog/catalog_store_internal.hpp` and the 4 new `.cpp` files, and trim `src/catalog/catalog_store.cpp`**
  - Write clean file-header banners on every file explaining its exact responsibility and private scope.
  - Use canonical `src/`-relative `#include "..."` directives sorted alphabetically per group.
  - Keep `src/catalog/catalog_store.hpp` untouched.

- [ ] **Step 3: Update `CMakeLists.txt` (`rocksql_catalog` sources)**
  Add `src/catalog/catalog_snapshot.cpp`, `src/catalog/catalog_ddl_table.cpp`, `src/catalog/catalog_ddl_objects.cpp`, `src/catalog/catalog_ddl_commit.cpp` right alongside `src/catalog/catalog_store.cpp` in alphabetical order.

- [ ] **Step 4: Add `catalog/catalog_store_internal.hpp` privacy rule in `scripts/check_layer_deps.py`**
  Add a unified private-internal-header table (e.g., `CORE_PRIVATE_INTERNAL_HEADERS` checked in a new rule `2ac`) mapping:
  - `"catalog/catalog_store_internal.hpp"` → `re.compile(r"catalog/catalog_(?:store|snapshot|ddl_table|ddl_objects|ddl_commit)\.cpp")`
  Verify that any include from outside the owner regex (including `catalog/catalog_store.hpp` or any file in `tests/`) fails the check.

- [ ] **Step 5: Verify line counts, firewall, build, and catalog tests**
  Run:
  ```bash
  wc -l src/catalog/catalog_store_internal.hpp src/catalog/catalog_store.cpp src/catalog/catalog_snapshot.cpp src/catalog/catalog_ddl_table.cpp src/catalog/catalog_ddl_objects.cpp src/catalog/catalog_ddl_commit.cpp
  python3 scripts/check_layer_deps.py
  cmake --build build -j --target rocksql_storage_txn_tests rocksql_engine_unit_tests
  ctest --test-dir build --output-on-failure -R "CatalogTest|CatalogIndexTest|CatalogSequenceTest|CatalogFkOverlayTest|PgCatalogTest|VirtualCatalogTest"
  ```
  Expected: every `.cpp` ≤ 1,500 LOC, `check_layer_deps.py` PASS (0 SCCs), 0 build warnings, 100% tests PASS.

- [ ] **Step 6: Commit Task 1**
  ```bash
  git add src/catalog/ CMakeLists.txt scripts/check_layer_deps.py
  git commit -m "refactor(catalog): decompose catalog_store into snapshot, lifecycle, and DDL units"
  ```

---

## Task 2: Decompose `src/txn/txn_manager.cpp` (3,353 LOC → 3 Cohesive `.cpp` Files)

**Files:**
- Create: `src/txn/txn_manager_internal.hpp`
- Create: `src/txn/txn_commit_pipeline.cpp`
- Create: `src/txn/txn_commit_barrier.cpp`
- Modify: `src/txn/txn_manager.cpp` (shrink from 3,353 LOC to ~950 LOC)
- Modify: `CMakeLists.txt` (update `rocksql_txn` source list)
- Modify: `scripts/check_layer_deps.py` (add `txn/txn_manager_internal.hpp` to `CORE_PRIVATE_INTERNAL_HEADERS`)

**Exact Symbol Ownership:**
- `src/txn/txn_manager_internal.hpp`:
  - Out-of-line nested private struct definitions `TxnManager::CommitRequest`, `TxnManager::InBatchKeyState`, `TxnManager::StagedTxnWrites` (L222–268; note `TxnManager` already forward-declares these nested structs in `txn_manager.hpp`!).
  - Shared `namespace rocksql::txn_detail` helper declarations moved out of L1–217 anonymous namespace (only those called across > 1 TU; single-TU helpers stay local).
- `src/txn/txn_manager.cpp` (~950 LOC):
  - Shared `txn_detail` helper definitions.
  - `TxnManager` constructor (L269–355), `Begin`, `SetTransactionCharacteristics`, `AcquireSafeSnapshot`, `BeginStatement` (L356–541).
  - Hook invokers & small commit helpers (`InvokeBeforeWriteBatchHook`, `InvokeBeforeStage2Hook`, `InvokeBeforeWalSyncHook`, `InvokeLargeTxnChunkHook`, `InvokeRecoveryChunkHook`, `UpdateMaxBatchSizeStat`, `CompleteCommittedTransaction`, `ExecuteReadOnlyCommitFastPath`, L661–764).
  - Public `Commit` dispatcher, `Abort`, active/watermark/GC/stats/callback/test-hook methods (L3090–3353).
- `src/txn/txn_commit_pipeline.cpp` (~1,230 LOC):
  - Group-commit leader election & follower handoff (`AcquireLeadershipOrWait`, `ReleaseOrHandoffLeader`, `NotifyFollowerLocked`, L542–660).
  - Write staging & conflict/SSI validation (`StageAndValidateTxnWrites`, L765–1230).
  - 3-stage DML group-commit pipeline (`ExecuteDmlGroupBatch`: Stage 1 queue drain/validate/WAL append, Stage 2 decoupled coalesced `SyncWAL`, Stage 3 strictly ordered publication, L1231–1991).
- `src/txn/txn_commit_barrier.cpp` (~1,150 LOC):
  - Large-transaction chunked commit & crash recovery (`CommitChunkedWriteStream`, `RollbackPendingLargeTxn`, `RecoverPendingLargeTxns`, `ExecuteLargeTxnChunkedCommit`, L1992–2574).
  - Barrier DDL commit (`ExecuteBarrierDdlCommit`, L2575–3089).

- [ ] **Step 1: Read `src/txn/txn_manager.cpp` L1–275 to verify anonymous helpers and nested struct definitions**
  Confirm exact helper boundaries and verify `src/txn/txn_manager.hpp` needs zero edits.

- [ ] **Step 2: Create `src/txn/txn_manager_internal.hpp`, `src/txn/txn_commit_pipeline.cpp`, `src/txn/txn_commit_barrier.cpp`, and trim `src/txn/txn_manager.cpp`**
  Preserve exact synchronization comments (`mu_`, `wal_sync_mu_`, `publish_mu_`, lock ordering invariants) and logical blank lines.

- [ ] **Step 3: Update `CMakeLists.txt` (`rocksql_txn`) and `scripts/check_layer_deps.py`**
  - Add `src/txn/txn_commit_barrier.cpp` and `src/txn/txn_commit_pipeline.cpp` to `rocksql_txn`.
  - Add `"txn/txn_manager_internal.hpp"` → `re.compile(r"txn/txn_(?:manager|commit_pipeline|commit_barrier)\.cpp")` to `CORE_PRIVATE_INTERNAL_HEADERS`.

- [ ] **Step 4: Verify line counts, firewall, build, and txn tests**
  Run:
  ```bash
  wc -l src/txn/txn_manager_internal.hpp src/txn/txn_manager.cpp src/txn/txn_commit_pipeline.cpp src/txn/txn_commit_barrier.cpp
  python3 scripts/check_layer_deps.py
  cmake --build build -j --target rocksql_storage_txn_tests rocksql_integration_tests
  ctest --test-dir build --output-on-failure -R "TxnMvccTest|TxnConcurrencyTest|TxnSavepointReadOnlyTest|TxnWriteBufferTest|SerializableSsiTest|LargeTxnSpillTest|GroupCommitIntegrationTest|CommitWatermarkTrackerTest"
  ```
  Expected: every `.cpp` ≤ 1,500 LOC, `check_layer_deps.py` PASS, 0 warnings, 100% tests PASS.

- [ ] **Step 5: Commit Task 2**
  ```bash
  git add src/txn/ CMakeLists.txt scripts/check_layer_deps.py
  git commit -m "refactor(txn): split txn_manager into lifecycle, group-commit pipeline, and barrier commit"
  ```

---

## Task 3: Decompose `src/storage/rocks_engine.cpp` (3,009 LOC → 3 Cohesive `.cpp` Files)

**Files:**
- Create: `src/storage/rocks_engine_internal.hpp`
- Create: `src/storage/rocks_engine_io.cpp`
- Create: `src/storage/rocks_engine_range.cpp`
- Modify: `src/storage/rocks_engine.cpp` (shrink from 3,009 LOC to ~1,180 LOC)
- Modify: `CMakeLists.txt` (update `rocksql_storage` source list)
- Modify: `scripts/check_layer_deps.py` (update Rule 2e `ROCKSDB_CPP_ALLOWLIST`, `ROCKSDB_HPP_ALLOWLIST`, and enforce `rocks_engine_internal.hpp` privacy)

**Exact Symbol Ownership:**
- `src/storage/rocks_engine_internal.hpp` (~220 LOC):
  - Private Pimpl struct definitions `RocksEngine::Impl` (L299–447) and `StorageWriteBatch::Impl` (L448–500) plus shared `storage_detail::*` RocksDB helpers (timestamp encoding/decoding, status mapping, `ColumnFamilyHandle*` lookup, `StorageIterator` wrapper declarations if shared).
  - Only included by `rocks_engine.cpp`, `rocks_engine_io.cpp`, and `rocks_engine_range.cpp`. NEVER included by `rocks_engine.hpp`, any other header, or any test!
- `src/storage/rocks_engine.cpp` (~1,180 LOC):
  - RocksDB diagnostics bridge (`TeeRocksLogger`, `RocksEventListener`, L57–298).
  - `RocksEngineTestAccess` white-box handle inspector (L958–1120 — keeps `rocks_engine_test_access.hpp` strictly confined to `storage/rocks_engine.cpp`).
  - `RocksEngine` constructor, destructor, `Open` (L1121–1504).
  - Cache/WriteBuffer telemetry, watermark advancement (`AdvanceFullHistoryTsLow`), and compaction (`CompactData`, `CompactKeyRanges`, L1505–1753).
- `src/storage/rocks_engine_io.cpp` (~1,150 LOC):
  - `StorageWriteBatch` implementation (L448–957, excluding `Impl` struct header definition).
  - Plain CF (`cf_sys`) reads/writes & atomic `WriteBatch`/`SyncWAL` persistence (L1754–1850).
  - Native RocksDB UDT point, batch, delta, and range reads (`GetAtTimestamp`, `MultiGetAtTimestamp`, `HasPutInTimestampRange`, `BatchHasPutInTimestampRange`, `ForEachRawDataDeltaInRange`, `NewStorageIterator`, L1851–2389).
- `src/storage/rocks_engine_range.cpp` (~630 LOC):
  - SST split-key discovery (`CollectTableSplitKeys`, `CollectRangeSplitKeys`, L2390–2577).
  - Table-scoped approximate range sizing & random SST/MemTable sampling (`EstimateRangesApproximateBytesPerRange`, `EstimateRangesApproximateBytes`, `PlanTableSampleRanges`, L2578–3009).

- [ ] **Step 1: Read `src/storage/rocks_engine.cpp` L290–520 and L950–1135**
  Confirm exact `RocksEngine::Impl` and `StorageWriteBatch::Impl` fields/helpers and verify which `<rocksdb/...>` headers are needed by `rocks_engine_internal.hpp` vs each `.cpp`.

- [ ] **Step 2: Create `src/storage/rocks_engine_internal.hpp`, `src/storage/rocks_engine_io.cpp`, `src/storage/rocks_engine_range.cpp`, and trim `src/storage/rocks_engine.cpp`**
  Keep `src/storage/rocks_engine.hpp` and `src/storage/rocks_engine_test_access.hpp` untouched (zero `<rocksdb/...>` leakage outside the strict allowlist).

- [ ] **Step 3: Update `CMakeLists.txt` (`rocksql_storage`) and `scripts/check_layer_deps.py` Rule 2e**
  - Add `src/storage/rocks_engine_io.cpp` and `src/storage/rocks_engine_range.cpp` to `rocksql_storage`.
  - In `scripts/check_layer_deps.py`:
    - Update `ROCKSDB_CPP_ALLOWLIST` to `{"storage/rocks_engine.cpp", "storage/rocks_engine_io.cpp", "storage/rocks_engine_range.cpp", "storage/storage_perf.cpp"}`.
    - Update `ROCKSDB_HPP_ALLOWLIST` to `{"storage/rocks_engine_internal.hpp", "storage/rocks_engine_test_access.hpp"}`.
    - Add `"storage/rocks_engine_internal.hpp"` → `re.compile(r"storage/rocks_engine(?:|_io|_range)\.cpp")` to `CORE_PRIVATE_INTERNAL_HEADERS` (also verifying `tests/` never includes `rocks_engine_internal.hpp`).
    - Keep `ROCKSDB_FAN_IN_CEILING_PCT = 2.5` UNCHANGED (`4 / >=217 = 1.84% <= 2.5%`).

- [ ] **Step 4: Verify line counts, firewall (including `<rocksdb/...>` fan-in ≤ 2.5%), build, and storage tests**
  Run:
  ```bash
  wc -l src/storage/rocks_engine_internal.hpp src/storage/rocks_engine.cpp src/storage/rocks_engine_io.cpp src/storage/rocks_engine_range.cpp
  python3 scripts/check_layer_deps.py
  cmake --build build -j --target rocksql_storage_txn_tests
  ctest --test-dir build --output-on-failure -R "StorageCodecTest|RocksEngineHtapTuningTest|RocksEngineTest|IndexCodecRangeTest"
  ```
  Expected: every `.cpp` ≤ 1,500 LOC, `<rocksdb/...>` fan-in ~1.8% ≤ 2.5%, `check_layer_deps.py` PASS, 0 warnings, 100% tests PASS.

- [ ] **Step 5: Commit Task 3**
  ```bash
  git add src/storage/ CMakeLists.txt scripts/check_layer_deps.py
  git commit -m "refactor(storage): decompose rocks_engine into lifecycle, UDT I/O, and range/sampling units"
  ```

---

## Task 4: Decompose `src/columnar/pax_codec.cpp` (3,066 LOC → 3 Cohesive `.cpp` Files)

**Files:**
- Create: `src/columnar/pax_codec_internal.hpp`
- Create: `src/columnar/pax_bitpack.cpp`
- Create: `src/columnar/pax_encoder.cpp`
- Create: `src/columnar/pax_decoder.cpp`
- Delete: `src/columnar/pax_codec.cpp`
- Modify: `CMakeLists.txt` (update `rocksql_columnar` source list and comment on L52)
- Modify: `scripts/check_layer_deps.py` (update `PROTOBUF_CPP_ALLOWLIST`, `lz4_zstd_allowlist`, and `CORE_PRIVATE_INTERNAL_HEADERS`)

**Exact Symbol Ownership:**
- `src/columnar/pax_codec_internal.hpp` (~150 LOC):
  - Private `namespace rocksql::pax_detail` declarations shared across bitpack, encoder, and decoder: type-width/classification helpers, portable little-endian readers/writers, tight `0..64`-bit packing primitives, and outer compression wrappers (`ApplyOuterCompression`, `DecompressOuterBlock` using the existing opaque `ZstdDCtxDeleter`).
  - **CRITICAL:** Zero `<lz4.h>`, zero `<zstd.h>`, zero `columnar.pb.h` in `pax_codec_internal.hpp`!
- `src/columnar/pax_bitpack.cpp` (~730 LOC):
  - Type width & classification helpers (L57–143).
  - Portable little-endian fixed-width element serialization & word loaders (L144–364).
  - Tight bit-packing primitives (`0..64` bits via `UInt128` accumulator, L365–621).
  - Outer block compression & decompression (`ZSTD`, `LZ4`, `NONE`, L860–1017) + `ZstdDCtxDeleter::operator()`.
  - **`<lz4.h>` and `<zstd.h>` strictly confined here!**
- `src/columnar/pax_encoder.cpp` (~1,060 LOC):
  - Plain encoding helpers (L622–712).
  - Adaptive dictionary candidate builder (L713–859).
  - Mini-Block Encoder (`EncodeMiniBlock`, L1898–2218).
  - Protobuf enum mapping helpers (L1647–1897) & Protobuf footer serialization (`SerializeFooter`, `DeserializeFooter`, L2822–2974).
  - Exact RowGroup ZoneMap & RuntimeFilter pruning (L2975–3066).
  - **`columnar/proto/columnar.pb.h` strictly confined here!**
- `src/columnar/pax_decoder.cpp` (~1,240 LOC):
  - Mini-Block dense-index mapping for optional null bitmaps & selections (L1018–1192).
  - Hoisted fixed-width & bit-packed mini-block decoders (L1193–1646).
  - Public Mini-Block Decoders (L2219–2821).

- [ ] **Step 1: Verify `ZstdDCtxDeleter` definition location and helper boundaries in `src/columnar/pax_codec.cpp`**
  Check `src/columnar/pax_codec.hpp` and `pax_codec.cpp` around `ZstdDCtxDeleter` and L1647–1897 to ensure zero `<zstd.h>` or `.pb.h` leaks into `pax_decoder.cpp` or `pax_codec_internal.hpp`.

- [ ] **Step 2: Create `pax_codec_internal.hpp`, `pax_bitpack.cpp`, `pax_encoder.cpp`, `pax_decoder.cpp`, and delete `pax_codec.cpp`**
  Keep `src/columnar/pax_codec.hpp` untouched.

- [ ] **Step 3: Update `CMakeLists.txt` (`rocksql_columnar`) and `scripts/check_layer_deps.py`**
  - Replace `src/columnar/pax_codec.cpp` with `src/columnar/pax_bitpack.cpp`, `src/columnar/pax_decoder.cpp`, `src/columnar/pax_encoder.cpp` in `CMakeLists.txt` (and update the comment referencing `pax_codec.cpp`).
  - In `scripts/check_layer_deps.py`:
    - `PROTOBUF_CPP_ALLOWLIST`: replace `"columnar/pax_codec.cpp"` → `"columnar/pax_encoder.cpp"` (and update the OK print message).
    - `lz4_zstd_allowlist`: replace `"columnar/pax_codec.cpp"` → `"columnar/pax_bitpack.cpp"`.
    - `CORE_PRIVATE_INTERNAL_HEADERS`: add `"columnar/pax_codec_internal.hpp"` → `re.compile(r"columnar/pax_(?:bitpack|encoder|decoder)\.cpp")`.

- [ ] **Step 4: Verify line counts, firewall, build, and columnar tests**
  Run:
  ```bash
  wc -l src/columnar/pax_codec_internal.hpp src/columnar/pax_bitpack.cpp src/columnar/pax_encoder.cpp src/columnar/pax_decoder.cpp
  python3 scripts/check_layer_deps.py
  cmake --build build -j --target rocksql_execution_tests rocksql_integration_tests
  ctest --test-dir build --output-on-failure -R "ColumnarPaxTest|ColumnarManagerTest|ColumnarDdlTest|ColumnarReplicaIntegrationTest"
  ```
  Expected: every `.cpp` ≤ 1,500 LOC, `check_layer_deps.py` PASS, 0 warnings, 100% tests PASS.

- [ ] **Step 5: Commit Task 4**
  ```bash
  git add src/columnar/ CMakeLists.txt scripts/check_layer_deps.py
  git commit -m "refactor(columnar): decompose pax_codec into bitpack, encoder, and decoder units"
  ```

---

## Task 5: Decompose `src/common/vector/tuple_data_collection.cpp` (3,043 LOC → 3 Cohesive `.cpp` Files)

**Files:**
- Create: `src/common/vector/tuple_data_internal.hpp`
- Create: `src/common/vector/row_layout.cpp`
- Create: `src/common/vector/row_layout_codec.cpp`
- Modify: `src/common/vector/tuple_data_collection.cpp` (shrink from 3,043 LOC to ~1,120 LOC)
- Modify: `CMakeLists.txt` (update `rocksql_common` source list)
- Modify: `scripts/check_layer_deps.py` (add `common/vector/tuple_data_internal.hpp` to `CORE_PRIVATE_INTERNAL_HEADERS`)

**Exact Symbol Ownership:**
- `src/common/vector/tuple_data_internal.hpp` (~120 LOC):
  - Private `namespace rocksql::tuple_data_detail` declarations for shared cell helpers (`MixNonNull*`, `MixBytes`, `MixJsonb`, `DecodeCompactComposite`, `CompareCompactCells`, etc. used by both `row_layout.cpp`/`row_layout_codec.cpp` and `tuple_data_collection.cpp`).
  - Strictly inside `common/vector` tier (zero upward deps).
- `src/common/vector/row_layout.cpp` (~1,150 LOC):
  - `CompactStringSlot` (`WriteInline`, `WriteOutOfLine`, `ReadLength`, `ReadView`, L434–478).
  - `RowLayout` layout calculation & fixed/string getters (`FixedColumnSize`, constructor, `Get*`, L479–550).
  - Row comparison & sort-prefix encoding (`CompareColumn`, `CompareNonNullCells`, `CompareRows`, `BuildSortPrefixPlan`, `EncodeSortPrefix16`, `CompareVectorsToCompactRow`, `CompareVectorColumns`, L551–1068).
  - Row equality (`EqualCompactRowToChunk`, `EqualCompactRowRangeToVectors`, `EqualCompactRowRangeToUnified`, `EqualCompactRows`, `EqualCompactRowRanges`, L1383–1610).
- `src/common/vector/row_layout_codec.cpp` (~800 LOC):
  - Canonical 64-bit SplitMix64 + SIMD XXH3 hashing helpers (L60–433, shared hashing primitives) and all `RowLayout::Hash*` methods (`HashChunkRow*`, `HashVectorTuple*`, `HashCompactRow*`, L1155–1382).
  - Compact row packing & chunk transfer (`PackVectorTupleToBuffer`, `WriteCompactRowToChunk`, `WriteCompactRowToChunkAt`, L1069–1154 & L1611–1631).
  - Binary serialization & deserialization (`SerializeRow`, `SerializeChunkRow`, `SerializeVectorTuple`, `DeserializeRowToBuffer`, `DeserializeRowToChunk`, `DeserializeRowToChunkAt`, L1632–1933).
- `src/common/vector/tuple_data_collection.cpp` (~1,120 LOC):
  - `TupleDataCollection` lifecycle, memory tracking, block/arena allocation, `Append*`, `Gather*`, `RebindTracker`, `Reset` (L1934–3043).

- [ ] **Step 1: Read `src/common/vector/tuple_data_collection.cpp` L1–435 to verify shared anonymous-namespace helpers**
  Confirm which helpers are hot inline templates (`MixFixed`, etc. — keep `inline` in `tuple_data_internal.hpp` to preserve zero-overhead inlining on hash/compare hot paths!).

- [ ] **Step 2: Create `tuple_data_internal.hpp`, `row_layout.cpp`, `row_layout_codec.cpp`, and trim `tuple_data_collection.cpp`**
  Keep `src/common/vector/tuple_data_collection.hpp` untouched.

- [ ] **Step 3: Update `CMakeLists.txt` (`rocksql_common`) and `scripts/check_layer_deps.py`**
  - Add `src/common/vector/row_layout.cpp` and `src/common/vector/row_layout_codec.cpp` to `rocksql_common`.
  - Add `"common/vector/tuple_data_internal.hpp"` → `re.compile(r"common/vector/(?:row_layout|row_layout_codec|tuple_data_collection)\.cpp")` to `CORE_PRIVATE_INTERNAL_HEADERS`.

- [ ] **Step 4: Verify line counts, firewall, build, and vector/row-layout tests**
  Run:
  ```bash
  wc -l src/common/vector/tuple_data_internal.hpp src/common/vector/row_layout.cpp src/common/vector/row_layout_codec.cpp src/common/vector/tuple_data_collection.cpp
  python3 scripts/check_layer_deps.py
  cmake --build build -j --target rocksql_execution_tests
  ctest --test-dir build --output-on-failure -R "CompactAggJoinUnitTest|CompositeTypeCodecTest|MemorySortDistinctUnitTest|VectorExecTest|AggJoinSpillTest|SortDistinctSpillTest"
  ```
  Expected: every `.cpp` ≤ 1,500 LOC, `check_layer_deps.py` PASS, 0 warnings, 100% tests PASS.

- [ ] **Step 5: Commit Task 5**
  ```bash
  git add src/common/vector/ CMakeLists.txt scripts/check_layer_deps.py
  git commit -m "refactor(vector): split tuple_data_collection into row_layout, row_layout_codec, and collection"
  ```

---

## Task 6: Decompose `src/common/spill_engine.cpp` (2,948 LOC → 3 Cohesive `.cpp` Files)

**Files:**
- Create: `src/common/spill_internal.hpp`
- Create: `src/common/spill_io_helpers.cpp`
- Create: `src/common/spill_stream.cpp`
- Modify: `src/common/spill_engine.cpp` (shrink from 2,948 LOC to ~980 LOC)
- Modify: `CMakeLists.txt` (update `rocksql_common` source list)
- Modify: `scripts/check_layer_deps.py` (update `COMMON_RES_FILES`, `lz4_zstd_allowlist`, and `CORE_PRIVATE_INTERNAL_HEADERS`)

**Exact Symbol Ownership:**
- `src/common/spill_internal.hpp` (~120 LOC):
  - Private `namespace rocksql::spill_detail` declarations for compression helpers (`CompressSpillFrame`, `DecompressSpillFrame`, frame header constants) and POSIX helpers (`OpenUniqueSpillFile`, `UnlinkSpillPath`, `CloseAndUnlink`, `PwriteAll`, `PreadAll`, `FtruncateAll`, `PreadBuffer` + `PreadBuf*`).
  - **CRITICAL:** Zero `<lz4.h>` and zero `<zstd.h>` in `spill_internal.hpp`!
- `src/common/spill_io_helpers.cpp` (~640 LOC):
  - LZ4/ZSTD frame compression/decompression + shared POSIX spill I/O helpers + `ParseSpillCompressionCodec` + `CleanupStaleSpillFiles` (L1–634).
  - **`<lz4.h>` and `<zstd.h>` strictly confined here!**
- `src/common/spill_engine.cpp` (~980 LOC):
  - `PinnedBlockGuard` (L635–670), `SpillBlockHandle` (L671–698), and `SpillEngine` (LRU eviction, disk quota reservation, write rate limiting, pin/evict/unpin/destroy, stats, open/close counters, L699–1599).
- `src/common/spill_stream.cpp` (~1,360 LOC):
  - `SpillStream` & `SpillStream::Reader` (L1600–2094).
  - `SpillBackingFile` (L2095–2210).
  - `SpillPartitionHandle` & `SpillPartitionHandle::Reader` (L2211–2565).
  - `PartitionedSpillWriter` (L2566–2948).

- [ ] **Step 1: Read `src/common/spill_engine.cpp` L1–295 to verify compression helpers and `io_detail` namespace**
  Note: check whether `sorted_spill_file.cpp` already uses any symbols declared in `spill_engine.hpp` (`io_detail::*`) — keep any symbol declared in `spill_engine.hpp` defined in `spill_io_helpers.cpp` without altering `spill_engine.hpp`!

- [ ] **Step 2: Create `spill_internal.hpp`, `spill_io_helpers.cpp`, `spill_stream.cpp`, and trim `spill_engine.cpp`**
  Keep `src/common/spill_engine.hpp` untouched.

- [ ] **Step 3: Update `CMakeLists.txt` (`rocksql_common`) and `scripts/check_layer_deps.py`**
  - Add `src/common/spill_io_helpers.cpp` and `src/common/spill_stream.cpp` to `rocksql_common`.
  - In `scripts/check_layer_deps.py`:
    - Add `"spill_internal.hpp"`, `"spill_io_helpers.cpp"`, `"spill_stream.cpp"` to `COMMON_RES_FILES` (Rule 2d).
    - Replace `"common/spill_engine.cpp"` → `"common/spill_io_helpers.cpp"` in `lz4_zstd_allowlist` (Rule 2ab).
    - Add `"common/spill_internal.hpp"` → `re.compile(r"common/spill_(?:io_helpers|engine|stream)\.cpp")` to `CORE_PRIVATE_INTERNAL_HEADERS`.

- [ ] **Step 4: Verify line counts, firewall, build, and spill tests**
  Run:
  ```bash
  wc -l src/common/spill_internal.hpp src/common/spill_io_helpers.cpp src/common/spill_engine.cpp src/common/spill_stream.cpp
  python3 scripts/check_layer_deps.py
  cmake --build build -j --target rocksql_storage_txn_tests rocksql_execution_tests
  ctest --test-dir build --output-on-failure -R "SpillStoreTest|SpillEngineTest|TempBlockManagerTest|WindowPagedSpillTest"
  ```
  Expected: every `.cpp` ≤ 1,500 LOC, `check_layer_deps.py` PASS, 0 warnings, 100% tests PASS.

- [ ] **Step 5: Commit Task 6**
  ```bash
  git add src/common/ CMakeLists.txt scripts/check_layer_deps.py
  git commit -m "refactor(common): decompose spill_engine into I/O helpers, block manager, and streams"
  ```

---

## Task 7: Decompose `src/common/types/jsonb_utils.cpp` (2,726 LOC → 2 Cohesive `.cpp` Files)

**Files:**
- Create: `src/common/types/jsonb_internal.hpp`
- Create: `src/common/types/jsonb_codec.cpp`
- Create: `src/common/types/jsonb_ops.cpp`
- Delete: `src/common/types/jsonb_utils.cpp`
- Modify: `CMakeLists.txt` (update `rocksql_common` source list)
- Modify: `scripts/check_layer_deps.py` (update `tls_allowlist`, `simdjson_allowlist`, and `CORE_PRIVATE_INTERNAL_HEADERS`)

**Exact Symbol Ownership:**
- `src/common/types/jsonb_internal.hpp` (~120 LOC):
  - Private `namespace rocksql::jsonb_detail` declarations for shared binary encoding/decoding primitives (`ReadBe32`, `AppendBinaryString`, `AppendBinaryNumber`, `AppendBinaryObjectFromEntries`, `EncodeNodeToBinaryRec`, `DecodeBinaryToNodeRec`, `AppendEscapedJsonString`, `ParseSignedIndex`, binary entry accessors used by both codec and operators).
  - **CRITICAL:** Zero `<simdjson.h>` and zero `thread_local` in `jsonb_internal.hpp`!
- `src/common/types/jsonb_codec.cpp` (~1,350 LOC):
  - Endian/chunk helpers, binary primitive writers, `simdjson` error mapping & On-Demand ingestion (`<simdjson.h>`, `tls_parser`, `tls_padded` strictly confined here!).
  - `JsonbNode` factory methods, `PgJsonbKeyLess`, `ParseJsonbNumber`, `ParseTextToBinary`.
  - PG text/pretty formatting (`FormatBinaryToText*`, `FormatBinaryPretty*`), `EncodeNodeToBinary*`, `DecodeBinaryToNode*`.
  - MemComparable `KeyCodec` encoding, decoding & inverted-DESC span scanner (`EncodeJsonbAsc`, `DecodeJsonbAsc`, `ScanInvertedJsonbPayloadSpan` and helpers).
- `src/common/types/jsonb_ops.cpp` (~1,350 LOC):
  - Zero-DOM read-only binary JSONB operators (`BinaryTypeOf`, `BinaryArrayLength`, `BinaryExtractPath`, `BinaryToText`, `BinaryExists`, `BinaryContains`, `BinaryReadScalarBool`, `BinaryReadScalarNumberRaw`, and their binary traversal helpers).
  - Recursive tree mutation helpers (`JsonbDeletePath`, `JsonbSet`) and PostgreSQL JSONB mutating operators & builders (`JsonbConcat`, `JsonbDeleteKey`, `JsonbDeleteIndex`, `JsonbStripNulls`, `ValueToJsonbNode`, etc.).

- [ ] **Step 1: Read `src/common/types/jsonb_utils.cpp` L250–625 and L1580–1760 to map exact shared helpers**
  Verify exact line count balance between `jsonb_codec.cpp` and `jsonb_ops.cpp` so both stay strictly ≤ 1,400 LOC.

- [ ] **Step 2: Create `jsonb_internal.hpp`, `jsonb_codec.cpp`, `jsonb_ops.cpp`, and delete `jsonb_utils.cpp`**
  Keep `src/common/types/jsonb_utils.hpp` untouched.

- [ ] **Step 3: Update `CMakeLists.txt` (`rocksql_common`) and `scripts/check_layer_deps.py`**
  - Replace `src/common/types/jsonb_utils.cpp` with `src/common/types/jsonb_codec.cpp` and `src/common/types/jsonb_ops.cpp` in `CMakeLists.txt`.
  - In `scripts/check_layer_deps.py`:
    - `tls_allowlist` (Rule 2n): replace `"common/types/jsonb_utils.cpp"` → `"common/types/jsonb_codec.cpp"`.
    - `simdjson_allowlist` (Rule 2ab): replace `"common/types/jsonb_utils.cpp"` → `"common/types/jsonb_codec.cpp"`.
    - `CORE_PRIVATE_INTERNAL_HEADERS`: add `"common/types/jsonb_internal.hpp"` → `re.compile(r"common/types/jsonb_(?:codec|ops)\.cpp")`.

- [ ] **Step 4: Verify line counts, firewall, build, and JSONB tests**
  Run:
  ```bash
  wc -l src/common/types/jsonb_internal.hpp src/common/types/jsonb_codec.cpp src/common/types/jsonb_ops.cpp
  python3 scripts/check_layer_deps.py
  cmake --build build -j --target rocksql_storage_txn_tests rocksql_execution_tests rocksql_integration_tests
  ctest --test-dir build --output-on-failure -R "Jsonb|ExtendedTypesFunctions"
  ```
  Expected: both `.cpp` ≤ 1,500 LOC, `check_layer_deps.py` PASS, 0 warnings, 100% tests PASS.

- [ ] **Step 5: Commit Task 7**
  ```bash
  git add src/common/types/ CMakeLists.txt scripts/check_layer_deps.py
  git commit -m "refactor(types): split jsonb_utils into binary codec and JSONB operator units"
  ```

---

## Task 8: Decompose `src/common/cooperative_scheduler.cpp` (2,604 LOC → 2 Cohesive `.cpp` Files) + Spec Sync & Full Verification

**Files:**
- Create: `src/common/scheduler_internal.hpp`
- Create: `src/common/scheduler_workers.cpp`
- Modify: `src/common/cooperative_scheduler.cpp` (shrink from 2,604 LOC to ~1,350 LOC)
- Modify: `CMakeLists.txt` (update `rocksql_common` source list)
- Modify: `scripts/check_layer_deps.py` (update `COMMON_RES_FILES`, `CORE_PRIVATE_INTERNAL_HEADERS`)
- Modify: `docs/superpowers/specs/2026-12-13-full-repo-modularization-design.md` (mark Part A 8 core engine god files resolved with actual split names & line counts)

**Exact Symbol Ownership:**
- `src/common/scheduler_internal.hpp` (~100 LOC):
  - `WorkerTlsState` struct definition and `scheduler_detail::TlsState()` accessor declaration (backed by `thread_local WorkerTlsState g_tls_state{}` defined strictly in `cooperative_scheduler.cpp` — **zero expansion of `tls_allowlist`**!).
  - Any shared helper constants/functions (e.g., `SteadyNowNs`, `CpuRelax`, `kHandoffSlots` if moved from L1–261 anonymous namespace).
- `src/common/cooperative_scheduler.cpp` (~1,350 LOC):
  - `thread_local WorkerTlsState g_tls_state{}` & `scheduler_detail::TlsState()` definition (keeps `tls_allowlist` unchanged!).
  - `WorkloadTier` helpers (L262–279), `FairRing` (L280–338), configuration resolution & lifecycle (L339–529), lock-free queries & stats (L530–643), submission & parallel execution APIs (L644–987), runtime demotion & cooperative yield (L988–1199), `ScopedBlockingWait` hooks (L1200–1345).
- `src/common/scheduler_workers.cpp` (~1,270 LOC):
  - Direct-handoff compute-token & spin helpers (`TryAcquireComputeToken`, `HasSpinnerSlotAvailable`, `TryDirectHandoffL0Oltp`, `SpinForHandoff`, L1350–1606).
  - Internal accounting, eligibility & elastic spawn planning under `mu_` (L1607–2064).
  - Thread spawning & worker-side zero-wait reaping (`FinishSpawnWorker`, `ReapExitedThreads`, L2065–2244).
  - `GeneralWorkerLoop` & `ControlWorkerLoop` (L2245–2604).

- [ ] **Step 1: Read `src/common/cooperative_scheduler.cpp` L1–265 to map `WorkerTlsState` and anonymous helpers**
  Verify `scheduler_detail::TlsState()` can return `WorkerTlsState&` with zero performance regression (or check if hot-path TLS reads in `scheduler_workers.cpp` are cold/once-per-task vs tight loop — `GeneralWorkerLoop` / `ControlWorkerLoop` touch `g_tls_state` on worker entry/exit & per-task boundary, never inside a spin loop!).

- [ ] **Step 2: Create `src/common/scheduler_internal.hpp`, `src/common/scheduler_workers.cpp`, and trim `src/common/cooperative_scheduler.cpp`**
  Keep `src/common/cooperative_scheduler.hpp` untouched.

- [ ] **Step 3: Update `CMakeLists.txt` (`rocksql_common`) and `scripts/check_layer_deps.py`**
  - Add `src/common/scheduler_workers.cpp` to `rocksql_common`.
  - In `scripts/check_layer_deps.py`:
    - Add `"scheduler_internal.hpp"`, `"scheduler_workers.cpp"` to `COMMON_RES_FILES` (Rule 2d).
    - Keep `tls_allowlist` strictly unchanged (`"common/cooperative_scheduler.cpp"` only).
    - Add `"common/scheduler_internal.hpp"` → `re.compile(r"common/(?:cooperative_scheduler|scheduler_workers)\.cpp")` to `CORE_PRIVATE_INTERNAL_HEADERS`.

- [ ] **Step 4: Verify RED→GREEN private-header confinement probe + scheduler tests**
  - Verify Rule 2ac catches an unauthorized include of a private `*_internal.hpp` (e.g., temporary test probe or unit check of the regex table, then restore cleanly).
  - Run:
    ```bash
    wc -l src/common/scheduler_internal.hpp src/common/cooperative_scheduler.cpp src/common/scheduler_workers.cpp
    python3 scripts/check_layer_deps.py
    cmake --build build -j --target rocksql_storage_txn_tests rocksql_engine_unit_tests
    ctest --test-dir build --output-on-failure -R "CooperativeSchedulerTest|ResourceSchedulerTest|PgStatActivityAndSchedulerStatsTest"
    ```
  Expected: both `.cpp` ≤ 1,500 LOC, `check_layer_deps.py` PASS, 0 warnings, 100% tests PASS.

- [ ] **Step 5: Commit Task 8 (`cooperative_scheduler`)**
  ```bash
  git add src/common/ CMakeLists.txt scripts/check_layer_deps.py
  git commit -m "refactor(common): split cooperative_scheduler into API/lifecycle and worker loops"
  ```

- [ ] **Step 6: Sync design spec & run full-repository verification gate**
  - Update `docs/superpowers/specs/2026-12-13-full-repo-modularization-design.md` §5.4 table to mark the 8 Part-A core engine files as *(Resolved)* with actual split filenames and verified line counts.
  - Commit spec sync:
    ```bash
    git add docs/superpowers/specs/2026-12-13-full-repo-modularization-design.md
    git commit -m "docs(architecture): record core engine god-file decompositions in modularization spec"
    ```
  - Run full verification suite:
    ```bash
    # 1. Confirm zero Part-A files remain above 1,500 LOC
    wc -l \
      src/catalog/catalog_{store,snapshot,ddl_table,ddl_objects,ddl_commit}.cpp \
      src/txn/txn_{manager,commit_pipeline,commit_barrier}.cpp \
      src/storage/rocks_engine{,_io,_range}.cpp \
      src/columnar/pax_{bitpack,encoder,decoder}.cpp \
      src/common/vector/{row_layout,row_layout_codec,tuple_data_collection}.cpp \
      src/common/spill_{io_helpers,engine,stream}.cpp \
      src/common/types/jsonb_{codec,ops}.cpp \
      src/common/{cooperative_scheduler,scheduler_workers}.cpp

    # 2. Compile firewall & module SCC check
    python3 scripts/check_layer_deps.py

    # 3. Full build including benchmarks (zero warnings)
    cmake --build build -j --target all rocksql_benchmarks

    # 4. Full unit + integration test suite (excluding e2e & known pre-existing MergeJoinTest)
    ctest --test-dir build --output-on-failure -LE e2e -E "MergeJoinTest\.VolatileKeyDisqualifiesMergeJoinWideningCastAndConstAlign"
    ```
  Expected: ALL 24 split `.cpp` files ≤ 1,500 LOC, `check_layer_deps.py` PASS (0 SCCs, `<rocksdb/...>` fan-in ≤ 2.5%), full build 0 warnings, 100% of unit & integration tests PASS.
