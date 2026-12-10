# RockSQL Phase 8: Dual-Engine HTAP Architecture & Foundation Overhaul Roadmap (Master Ledger)

- **Date**: 2026-12-08
- **Status**: Living Roadmap (Phase 8 Master Ledger — broken down per stage into dedicated Design Specs & TDD Plans and checked off incrementally)
- **Baseline**: Phases 1–7 complete (`HEAD 8862a69`, 907 non-E2E tests + 100 live wire E2E tests passing, 14-library 0-SCC acyclic CMake DAG, 4-CF UDT RocksDB, MVCC-native Protobuf `cf_meta`, unified `TempBlockManager`, `PhysicalExpr`, and pure logical IR + unified property-enforced `PhysicalOptimizer`).
- **Origin & Purpose**: First-principles HTAP architectural audit (`2026-12-08`) across all 14 libraries. While Phases 6–7 established clean layering and initial HTAP isolation, six **root-level architectural designs** still actively fight true HTAP goals (OLTP tail-latency stability under heavy OLAP, zero-overhead OLTP point operations, real-time analytics on freshly written operational data, and wide-table analytical throughput):
  1. **Voluntary per-operator memory tracking + static 35%/15%/50% memory silos + unthrottled 30s full-DB exclusive GC compaction** (`MemoryManager`, `TempBlockManager`, `RocksEngine`, `MvccGc`).
  2. **Compile-time static OLTP/OLAP classification + blocking admission gate + uncoordinated dual thread pools** (`OlapPlanClassifier`, `OlapAdmissionGate`, `WorkerPool`, `ParallelExecutor`).
  3. **Heavyweight OLAP vectorized pipeline forced onto 1-row OLTP point operations** (`Binder`, `Optimizer`, `PhysicalOptimizer`, `PipelineBuilder`, `PipelineDriver`, unbuffered PG wire).
  4. **Monolithic single-leader commit serialization + full-in-memory `WriteBatch` rematerialization + unbounded 2PL heap row locks** (`TxnManager`, `LockManager`, `SsiManager`, `SequenceManager`).
  5. **Offline full-table-scan `ANALYZE` + by-value `TableStats` $O(C^2)$ deep copies + unused `cf_meta` UDT history + half-wired AQE** (`StatsManager`, `StatsAnalyzer`, `CatalogStore`, `AdaptiveJoin`).
  6. **Single-format row-store physical ceiling + byte-ordered row-at-a-time `StorageIterator` boundary** (`StorageAccess`, `TableCatalogEntry::storage_format`, 151 execution-layer `KeyCodec`/`RowCodec` couplings).
- **Locked Core Architectural Direction**:
  1. **Dual-Engine Per-Table Native PAX Columnar Replica (`rocksql_columnar`)**: RocksDB (`cf_data` + `cf_index`) remains the primary transactional row store for all OLTP writes and point lookups. Any table may optionally enable a **persistent, disk-backed native PAX columnar replica** (reusing existing `zstd`/`lz4`/`protobuf`/`DataChunk`/`Vector` — zero external columnar database engine). The optimizer evaluates both RowStore and ColumnarReplica access paths per query and routes AP scans automatically to the columnar replica.
  2. **Strong Snapshot Consistency (`read_ts` Parity)**: OLTP commits push change records **asynchronously** to enabled columnar replicas (zero commit-path slowdown for OLTP). Analytical queries reading a columnar replica at snapshot `read_ts` observe the exact same MVCC snapshot (including same-transaction RYOW) via millisecond catch-up to `read_ts` or checkpoint + RocksDB delta merge.
  3. **Crash Recovery Without a Separate Columnar WAL**: Columnar replicas persist immutable `.pax` segment files + a Protobuf Manifest recording `applied_ts`. On crash recovery (`SIGKILL`), the replica reloads committed segments up to `applied_ts` and replays only the tail `(applied_ts, recovered_ts]` from RocksDB UDT `cf_data`.
  4. **Five Ground-Up Foundation Replacements Before Columnar Engine Build-Out**: Replace voluntary memory accounting, static-classification dual-pool scheduling, pipeline-taxed point OLTP, single-leader blocking commit/locks, and offline-only stats/single-snapshot catalog in strict dependency order (`8.1 -> 8.2 -> 8.3 -> 8.4 -> 8.5 -> 8.6`) so `rocksql_columnar` mounts onto clean, proven HTAP primitives without rework.

---

## 0. Non-Negotiable HTAP v2 Guardrails (Hard Constraints)

Every Stage `8.1`–`8.6` Spec and PR MUST enforce eight anti-drift invariants:

1. **D-G1 — Runtime-Enforced Isolation Over Compile-Time Guessing**: Workload isolation MUST NOT rely solely on optimizer cardinality guesses (`OlapPlanClassifier`). Every query starts in the OLTP fast lane and is **dynamically demoted at runtime** (on CPU quantum, row-scan threshold, or first spill) inside a single core-aligned cooperative scheduler so unanalyzed tables, skewed `$1` params, subqueries, and bulk DML can never masquerade as OLTP.
2. **D-G2 — Allocator-Enforced & Elastic Memory Governance**: Memory accounting MUST be enforced at the allocator / buffer-pool level (not voluntary `tracker.Reserve()` calls sprinkled by hand). Standalone `rocksql-server` MUST boot with active memory governance, active `TempBlockManager` disk quota + I/O throttling, protected `OLTP_SHIELDED` headroom (`oltp_shield_bytes_`), and elastic sharing between RocksDB `BlockCache` and query memory.
3. **D-G3 — Zero Unthrottled Background I/O Storms**: Periodic MVCC GC MUST NEVER run exclusive full-DB `CompactRange(nullptr, nullptr)`. Background compactions, flushes, and spill writes MUST be rate-limited (`rocksdb::RateLimiter` + `TempBlockManager` I/O throttle), index/filter blocks MUST reside in RocksDB's high-priority cache pool, and all cold/wide scans (`SeqScan`, wide `IndexScan`, `MultiIndexScan`, OLAP `MultiGet`, DDL rewrites, `FkEnforcer`, `ANALYZE`) MUST bypass the shared BlockCache (`fill_cache = false`).
4. **D-G4 — Zero Vectorized Pipeline Tax on Point-Op OLTP**: Single-table PK / unique-index point `SELECT`, `UPDATE`, `DELETE`, and `INSERT VALUES` MUST execute through a dedicated zero-pipeline `PointExecutor` with coalesced userspace wire I/O (1 read + 1 write syscall), per-table schema-epoch plan caching, and immutable `std::shared_ptr<const TableStats>` — never paying 4-stage optimizer search, $O(C^2)$ stats copies, or 1024-slot `DataChunk`/`StringHeap` allocation.
5. **D-G5 — Non-Blocking Commit Path & Bounded Concurrency State**: No single bulk DML or DDL transaction may stall unrelated OLTP commits behind a single global leader doing disk spill merges, `MultiGet` validation, and 256 MiB in-memory `WriteBatch` assembly. Row locks, weak MDLs, and SSI state MUST stay bounded in memory and $O(1)$ amortized under long-running OLAP snapshots.
6. **D-G6 — Strong Snapshot Parity & Format-Agnostic Scan Boundary**: All reads through a columnar replica MUST match RowStore MVCC visibility at `read_ts` (including RYOW and transactional DDL). Execution scan operators MUST consume a vectorized `TableScanSession` (`DataChunk`-batch interface) with zero direct `KeyCodec`/`RowCodec` leaks in analytical scan coordinators.
7. **D-G7 — Strictly Acyclic 15-Library CMake DAG (`0` SCCs)**: Adding `rocksql_columnar` MUST preserve a strictly acyclic CMake library DAG (`0` cross-module SCCs, `-Wall -Wextra -Wpedantic` zero warnings, enforced by `scripts/check_layer_deps.py`). No third-party columnar database engines (`DuckDB`, `Arrow/Parquet`, Rust FFI) are introduced.
8. **D-G8 — Observable & Empirically Verified HTAP Gates**: Every stage MUST surface its live runtime metrics via SQL (`pg_catalog` virtual views / `SHOW`) and clear both Sanitizer gates (`ASan+UBSan`, `TSan`) and empirical HTAP gates (mixed OLTP P95/P99 latency under OLAP storm + real `SIGKILL` crash recovery).

---

## 1. Root Architectural Misalignments & Hard Replacements Matrix (D1–D6)

| ID | Target Stage | Root Design Flaw Today | Verified Code Evidence | Concrete HTAP Failure Mode | Hard Replacement / Target Architecture |
| :---: | :---: | :--- | :--- | :--- | :--- |
| **D1** | **8.1** | Voluntary `MemoryManager` accounting (OFF by default), static 35/15/50 RAM silos, unthrottled 30s exclusive full-DB GC, cache-polluting scans & unquoted spill disk | `src/common/config.hpp:178,225`<br>`src/common/memory_manager.cpp:259-297`<br>`src/common/io/temp_block_manager.cpp:500-578,888`<br>`src/storage/rocks_engine.cpp:600-726,940-990`<br>`src/execution/operators/{index_scan,multi_index_scan,nested_loop_join}.cpp`<br>`src/ddl/{ddl_executor,alter_table_executor}.cpp` | Default server disables all memory caps; `NON_SPILLABLE` overshoots >2× and leaves OLTP only 64 KiB grace; 9 operators leak untracked RAM; 30s `CompactData` stalls L0 flushes & saturates NVMe; wide `IndexScan`/`MultiGet`/DDL flush OLTP BlockCache; unbounded `.spill` can `ENOSPC` WAL | Allocator/BufferPool-enforced `MemoryPool`; elastic `BlockCache::SetCapacity()` sharing; RocksDB `RateLimiter` + high-pri index/filter pool + per-CF memtable/prefix bloom tuning; decouple `AdvanceFullHistoryTsLow` from `CompactData`; universal `ScanReadOptions` propagation; `TempBlockManager` per-pool LRU + disk quota + I/O throttle + zero-copy eviction; CLI default HTAP budgets & SQL telemetry |
| **D2** | **8.2** | Static compile-time `OlapPlanClassifier` + blocking `OlapAdmissionGate` + uncoordinated `WorkerPool` & `ParallelExecutor` | `src/execution/olap_plan_classifier.cpp:61-169`<br>`src/execution/olap_admission_gate.hpp:57-290`<br>`src/server/worker_pool.cpp:346-369`<br>`src/server/wire/pg_connection.cpp:260-267,625`<br>`src/execution/parallel_gather.cpp:624-627`<br>`src/server/concurrency_policy.hpp:91-135` | Unanalyzed tables (`1000 < 1024`), subqueries, TVFs, recursive CTEs & skewed `$1` bypass isolation and steal `OLTP_SHIELDED`; `BEGIN; <OLAP>` + streaming continuations exhaust reserved-high threads (deadlock risk); `ParallelGather` workers outlive gate release; 26 runnable threads oversubscribe 8 cores (>3.2×) | Single core-aligned **Cooperative MLFQ Task Scheduler** unifying `WorkerPool` + `ParallelExecutor`; every query starts in L0 OLTP lane and **dynamically demotes** to L1/L2 OLAP lane on CPU quantum / row-scan / spill threshold (synchronously demoting `MemoryClass`); bounded OLAP core share; `pg_stat_activity` `wait_event` + auto-commit `xact_start`/`read_ts` |
| **D3** | **8.3** | Heavyweight vectorized OLAP compilation & execution pipeline forced onto 1-row OLTP point queries/DML + unbuffered wire I/O + global `ddl_epoch` plan cache | `src/optimizer/{optimizer,physical_optimizer}.cpp`<br>`src/execution/{pipeline_builder_scans,pipeline_driver}.cpp`<br>`src/execution/operators/{index_scan,update,lock_rows}.cpp`<br>`src/server/{plan_cache_manager,metadata_lock_planner}.cpp`<br>`src/server/wire/{pg_wire,pg_connection}.cpp`<br>`src/binder/binder.cpp:238,283` | 1-row PK `SELECT`/`UPDATE`/`DELETE` pays libpg_query `CHECK`/`DEFAULT` re-parse, 4-stage optimizer, Candidate 1 discard, expr cloning, 2× 4 KiB `StringHeap`, unconditional 2× `DB::Get` (`CheckPostLockRow`), double MDL extraction, 3 read + 3 write syscalls; `LIMIT $1` permanently misses Generic Plan; `INSERT VALUES` pays 5 warmups; tiny `SeqScan` spawns parallel workers; unrelated DDL wipes all OLTP plans | Dedicated zero-pipeline **`PointExecutor`** for single-table PK/unique-index point `SELECT`/`UPDATE`/`DELETE` and `INSERT VALUES`; `CheckPostLockRow` O(1) `HasTableWritesAfter` fast skip; coalesced connection read/write buffers (1 read + 1 write syscall); per-table schema-epoch `PlanCache` + prorated `LIMIT $1` + cached pre-bound `CHECK`/`DEFAULT` ASTs; `min_parallel_rows` gate on `SeqScan` |
| **D4** | **8.4** | Single global `active_leader_` serializing validation + 256 MiB in-memory `WriteBatch` + WAL fsync; unbounded 2PL heap row locks; `SsiManager` $O(N^2)$ freeze; global `SequenceManager` lock/fsync | `src/txn/txn_manager.cpp:330-361,482-1012`<br>`src/txn/lock_manager.cpp:353-508`<br>`src/txn/ssi_manager.cpp:365-453,1116-1136`<br>`src/catalog/sequence_manager.cpp:593-657`<br>`src/ddl/ddl_executor.cpp:1080-1132` | Bulk ETL/DDL freezes all unrelated OLTP commits for seconds & spikes 256–512 MiB untracked RAM; `TRUNCATE`/`CREATE INDEX` fail at 256 MiB cap; 5M-row DML blows >1.5 GiB in `LockManager`; hot-table MDL convoys on 1 shard; long `SERIALIZABLE` OLAP causes unbounded SSI growth & $O(N^2)$ freeze; `INSERT` does serialized `sync_wal` every 32/64 rows | **3-Stage Pipelined Commit Engine** (concurrent pre-validation -> short WAL Group Commit -> watermark-driven parallel publish) + **Async Change Stream** interface for columnar replicas; streaming pre-write for large txns/DDL (lifting 256 MiB cap); O(1) `DeferredDropQueue` `TRUNCATE`; Per-Session Fast-Path weak MDL + row-lock escalation; bounded `SsiManager` ($O(1)$ front-pruning + `RO_SAFE`); lock-free/batched `SequenceManager` |
| **D5** | **8.5** | By-value `TableStats` $O(C^2)$ deep-copy storm; offline full-table-scan `ANALYZE` causing out-of-bounds `0.0` selectivity; unused `cf_meta` UDT history + full-DB `CatalogSnapshot` rebuild; half-wired AQE | `src/catalog/stats_manager.cpp:298-305`<br>`src/optimizer/{cost_model.hpp,psp_dispatcher.cpp,selectivity_scalar.cpp}`<br>`src/execution/stats/stats_analyzer.cpp:757-904`<br>`src/catalog/catalog_store.cpp:862-1049,3424-3525`<br>`src/execution/operators/adaptive_join.cpp` | 1-row PK compile triggers 9 locked `GetTableStats` + ~120 full table-stats copies (and fires on every PSP hit); recent OLTP inserts fall past `bounds.back()` -> `0.0` rows -> catastrophic INLJ unrescued by AQE-2; `ANALYZE` pins GC & scans full table; `REPEATABLE READ` OLAP sees concurrent DDL mid-txn; DDL rebuilds all 14 catalog maps under Commit Leader; CostModel/AQE contradictions | Immutable `std::shared_ptr<const TableStats>` + pre-encoded histogram keys (zero-copy compile & PSP); **Online Incremental Stats** (per-table atomic row delta + hot-column live `min/max` bounds eliminating `0.0` cliff); **O(1) SST Random Block Sampling `ANALYZE`**; true **MVCC Versioned `CatalogStore`** serving per-object snapshots at `txn->read_ts()` via `cf_meta` UDT; reconcile CostModel/Parallel/DynamicRangeQueue & prune/harden AQE |
| **D6** | **8.6** | Pure RocksDB row-store analytical ceiling (10×–50× wide-table read amplification) + byte-ordered row-at-a-time `StorageAccess`/`StorageIterator` + exclusive either/or `storage_format` | `src/storage/storage_access.hpp:36-113`<br>`src/catalog/catalog_types.hpp:452`<br>`src/optimizer/{cost_model_logical.cpp:432,physical_properties.cpp:633}`<br>`src/execution/operators/{seq_scan,index_scan}.cpp` (151 `KeyCodec`/`RowCodec` call sites) | Wide-table AP queries must decompress/scan/copy all columns from RocksDB row KV; no columnar compression, ZoneMaps, or late materialization across row groups; `DeriveSeqScanProperties` unsoundly emits PK order for `COLUMNAR_PAX`; optimizer cannot compare RowStore vs ColumnarReplica on the same table | **Vectorized `TableScanSession`** (`DataChunk` batch interface pushing projection, predicates & RuntimeFilters into storage providers); replace exclusive `storage_format` with **Primary RowStore + Optional Per-Table Columnar Replica** catalog metadata & DDL; new **`rocksql_columnar`** library (persistent `.pax` RowGroup segments, Dictionary/RLE/BitPack + Zstd/LZ4, Min/Max/Null ZoneMaps, Deletion Bitmap, Protobuf Manifest `applied_ts`, async Change Stream ingestion, `read_ts` strong-consistency catch-up/delta merge, background compaction) + dual-path `PhysicalOptimizer` routing |

---

## 2. Authorized Breaking Changes & Hard Deletions Ledger

Phase 8 explicitly authorizes internal API, catalog protobuf, on-disk columnar directory, and execution-engine breaking changes so zero dual/legacy paths survive:

### A. Hard Deletions (Retired Outright)
1. **Exclusive `TableCatalogEntry::storage_format` Either/Or Model (Stage 8.6)**: Delete single-format `StorageFormat::COLUMNAR_PAX` replacement semantics; replace with primary `ROW_ROCKSDB` + optional `ColumnarReplicaSpec` metadata (tag evolution in `catalog.proto`).
2. **Static Hard-Admission Gate & Dual Thread Pools (Stage 8.2)**: Delete `OlapAdmissionGate` blocking queue + `thread_local ThreadOlapSlotDepth()`, retire `OlapPlanClassifier` as a hard resource-isolation gate (kept only as a soft optimizer/hint heuristic if needed), and retire separate `WorkerPool` + `ParallelExecutor` silos in favor of the unified `CooperativeScheduler`.
3. **Periodic Full-DB Exclusive GC Compaction (Stage 8.1)**: Delete `GcLoop -> MvccGc::RunOnce -> RocksEngine::CompactData(nullptr, nullptr)` periodic trigger and `exclusive_manual_compaction = true` default; retain `CompactRange` strictly for explicit `VACUUM` and targeted `[start, end)` `DeferredDropQueue` reclamation.
4. **Legacy Spill & Voluntary-Only Memory Paths (Stage 8.1)**: Retire remaining `txn/spill_store.hpp` usage in `UpdatePlanBuffer` and `DmlTargetPkSet` (`check_layer_deps.py:788-806`), eliminate global-lock O(N) eviction + in-lock `raw_data` deep copy in `TempBlockManager`, and migrate containers off untracked raw `std::vector` allocations.
5. **Monolithic Commit Leader & Per-Row `TRUNCATE` (Stage 8.4)**: Delete single-thread `active_leader_` full-pipeline blocking for large txns and delete row-by-row `BufferDelete` `TRUNCATE TABLE` (replaced by O(1) `DeferredDropQueue` range swap).
6. **Full-DB `CatalogSnapshot` Rebuild & Half-Wired AQE Complexity (Stage 8.5)**: Delete full-catalog 14-map deep rebuild per DDL commit, delete by-value `TableStats` copying, and retire or replace half-wired AQE-2/AQE-3 paths that disable parallelism while failing to guard streaming outers.
7. **5-Method KV `StorageAccess` Stub (Stage 8.6)**: Replace the split-key-only `StorageAccess` + execution-layer `KeyCodec`/`RowCodec` coupling with the vectorized `TableScanSession` + `TableStorageProvider` contract.

### B. New Core Architectural Components
1. **`TrackedMemoryPool` & `ElasticCacheCoordinator` (`src/common/`)** *(Stage 8.1)*: Allocator-enforced memory pool hierarchy (`Root -> {OltpShielded, OlapSpillable, NonSpillable, LockTable, PlanCache, ColumnarBuffer}`) plus dynamic `BlockCache::SetCapacity()` coordination.
2. **`CooperativeScheduler` (`src/server/` or `src/runtime/`)** *(Stage 8.2)*: Single core-aligned MLFQ task/morsel scheduler with runtime quantum/row/spill demotion (`L0_OLTP -> L1_INTERACTIVE -> L2_OLAP`) and bounded OLAP core budget.
3. **`PointExecutor` (`src/execution/point_executor.*`)** *(Stage 8.3)*: Zero-pipeline fast executor for PK/unique-index point `SELECT`/`UPDATE`/`DELETE` and `INSERT VALUES`, paired with userspace connection read/write buffers (`src/server/wire/`).
4. **`ChangeStream` (`src/txn/change_stream.hpp`)** *(Stage 8.4)*: Ordered, backpressure-aware post-commit row-mutation stream (`(table_id, commit_ts, pk, op_kind, row_payload)`) emitted by the pipelined commit engine for asynchronous consumption by columnar replicas (and extensible to CDC/logical replication).
5. **`TableScanSession` (`src/storage/table_scan_session.hpp`)** *(Stage 8.6)*: Vectorized storage-format-agnostic scan contract pushing projection lists, simple predicates, RuntimeFilters, `read_ts`, and `ScanHint` down to either `RowStoreScanProvider` or `ColumnarScanProvider`, outputting `DataChunk` batches.
6. **`rocksql_columnar` (`src/columnar/`, 15th CMake library)** *(Stage 8.6)*: Native persistent PAX columnar replica engine (`DeltaStore`, `PaxSegmentWriter`/`PaxSegmentReader`, `ZoneMap`, `Dictionary`/`RLE`/`BitPack` codecs, `DeletionBitmap`, `ColumnarManifest` protobuf, `ReplicaSyncWorker`, `ColumnarCompactor`, `ReadTsSynchronizer`).

---

## 3. Master Capability Checklist (Stages 8.1 – 8.6)

### Stage 8.1: Enforced Memory Pool, Storage I/O Isolation & Out-of-the-Box HTAP Governance *(Resolves D1)*
- [x] **GC & RocksDB I/O Isolation**:
  - [x] Decouple `AdvanceFullHistoryTsLow()` from `CompactData()`; periodic `GcLoop` advances UDT timestamp low watermark only, letting RocksDB incremental auto-compaction prune old versions
  - [x] Switch `DeferredDropQueue` reclamation to targeted non-exclusive `CompactRange(exclusive = false, &start, &end)` per dropped table/index range
  - [x] Attach `rocksdb::RateLimiter` (configurable via `DbConfig`/CLI) and enable `bytes_per_sync` / `wal_bytes_per_sync` on `RocksEngine`
  - [x] Configure `LRUCache` `high_pri_pool_ratio` (e.g. `0.2`–`0.25`) + `cache_index_and_filter_blocks_with_high_priority = true` on all 4 active CFs; enable `WriteBufferManager` `allow_stall = true` with per-CF tuned `write_buffer_size` / `max_write_buffer_number` and `>= 2` background flush threads
  - [x] Add `prefix_extractor` on `cf_index` so non-unique secondary index equality lookups & FK probes use SST Prefix Bloom Filters
- [x] **Universal Cache-Bypass (`ScanReadOptions`) Closure**:
  - [x] Plumb `ScanReadOptions` into `Transaction::Get`, `Transaction::MultiGet`, and `Transaction::ForEachPrefixIncludingLatest`
  - [x] Wire `kOlapScanReadOptions` (`fill_cache = false`, `auto_readahead = true`) into wide/parallel `PhysicalIndexScan`, `MultiIndexScan`, OLAP non-covering `MultiGet`/BKA, all 9 DDL full scans (`TRUNCATE`, `ALTER TABLE`, `ADD UNIQUE`), `FkEnforcer` unindexed child scans, and AQE-2 fallback inner scans
- [x] **Allocator-Enforced Memory Pool & Elastic Cache Sharing**:
  - [x] Introduce `TrackedAllocator<T>` / `MemoryPool` enforced on `VectorBuffer`, `TupleDataCollection`, `SwissTable`, `ParallelGatherState`, `TempBlockStream`, `SeqScan::RawRowArena`, `NestedLoopJoin` (`RIGHT`/`FULL` output), `FkEnforcer` buffers, `StatsAnalyzer` accumulators (with varlen cap), and `MultiIndexScan` (removing silent cap bypass)
  - [x] Fix `MemoryManager::TryReserveNonSpillable` to enforce unified `TotalTrackedBytes()` + `olap_cap = max_query_memory - oltp_shield` so `OLTP_SHIELDED` receives full `oltp_shield_bytes_` headroom (not 64 KiB shared grace)
  - [x] Add `ElasticCacheCoordinator` adjusting RocksDB `BlockCache::SetCapacity()` dynamically between `[min_oltp_cache, max_cache]` based on live query memory pressure
- [x] **`TempBlockManager` Hardening**:
  - [x] Track live on-disk spill bytes (decrement on `DestroyBlock`/`Reset`) and enforce configurable `temp_file_limit` (`53100 disk_full`) to protect RocksDB WAL volume
  - [x] Add spill write I/O rate limiting and replace global-mutex O(N) eviction scan + in-lock `raw_data` deep copy with per-tracker O(1) intrusive LRU + lock-free/moved spill writeback
  - [x] Migrate `UpdatePlanBuffer` and `DmlTargetPkSet` off legacy `txn/spill_store.hpp` onto `TempBlockManager` (removing `check_layer_deps.py:788-806` allowlist)
- [x] **Out-of-the-Box Defaults, CLI Fixes & SQL Telemetry**:
  - [x] Enable safe default `total_memory_budget_bytes` and `idle_in_transaction_session_timeout` in standalone `rocksql-server` CLI (keeping embedded C++ unit tests deterministic)
  - [x] Fix 5 missing `ValidateUnconsumedEnvVars()` checks in `cli_config.cpp` (`ROCKSQL_PORT`, `ROCKSQL_LOG_LEVEL`, `ROCKSQL_STATEMENT_TIMEOUT_MS`, `ROCKSQL_IDLE_IN_TRANSACTION_TIMEOUT_MS`, `ROCKSQL_LOCK_TIMEOUT_MS`) and expose `parallel_query_threads`, `max_parallel_workers_per_gather`, `enable_runtime_filter`, `spill_compression`, `temp_file_limit`, and RocksDB rate-limit knobs
  - [x] Expose SQL system views / `SHOW` parameters for memory buckets (`GetMemorySnapshot`), RocksDB cache hit rate / L0 count / write-stall / pending compaction bytes, `TempBlockManager` live spill usage, and MVCC GC watermark lag

### Stage 8.2: Unified Cooperative MLFQ Scheduler & Runtime Workload Demotion *(Resolves D2)*
- [x] **Single Core-Aligned Cooperative Scheduler**:
  - [x] Unify `WorkerPool` and `ParallelExecutor` into one `CooperativeScheduler` sized strictly to physical core budget (`N = hw_cores`, eliminating >3.2× OS thread oversubscription)
  - [x] Express OLTP requests, OLAP pipeline morsels, streaming gather bursts, and background `ANALYZE`/compaction work as interruptible, bounded-quantum tasks (`1–5 ms` / single morsel)
  - [x] Separate blocking I/O / lock waits cleanly from compute slots without unbounded elastic thread storms or reserved-high lane starvation
- [x] **Runtime MLFQ Dynamic Demotion (Retiring Static Hard-Isolation Gate)**:
  - [x] Implement 3-tier priority queues: `L0_OLTP` (strict priority, full core access), `L1_INTERACTIVE`, and `L2_OLAP` (hard-capped core share, e.g. `<= 50%–70%` cores)
  - [x] Start every query in `L0_OLTP` with `MemoryClass::OLTP_SHIELDED`; automatically demote at chunk/morsel checkpoints once actual CPU time `> 5ms`, scanned rows `> 4096`, or first spill occurs — atomically transitioning both scheduler queue (`L0 -> L1/L2`) and `MemoryClass` (`OLTP_SHIELDED -> OLAP_SPILLABLE`)
  - [x] Retire `OlapAdmissionGate` blocking queue, `thread_local ThreadOlapSlotDepth()`, `ParallelGatherState` post-release runaway worker race, and `OlapPlanClassifier`'s hard-isolation responsibility (fixing `BEGIN; <OLAP>`, unanalyzed tables, subqueries, TVFs, recursive CTEs, and streaming continuations in one architectural sweep)
- [x] **Scheduler Observability & Mixed-Workload P99 Gate**:
  - [x] Add `wait_event_type`, `wait_event`, `workload_tier` (`L0`/`L1`/`L2`), and `backend_xmin` / snapshot `read_ts` to `pg_stat_activity`, and populate `xact_start`/`backend_xid` for long auto-commit OLAP snapshots
  - [x] Expose live `CooperativeScheduler` queue depths, active cores per tier, demotion counts, and `WorkerPool` stats via SQL virtual view
  - [x] Land the automated **Mixed-Workload OLTP P95/P99 Isolation Benchmark Gate** (`tests/integration/` + script): concurrent OLTP point reads/writes (`sync_wal = true`) under heavy multi-table OLAP + `AUTO-ANALYZE` + GC storm asserting bounded OLTP P99 latency

### Stage 8.3: OLTP `PointExecutor` Fast Path, Wire Buffering & Per-Table PlanCache *(Resolves D3)*
- [x] **Zero-Pipeline `PointExecutor` Fast Path**:
  - [x] Introduce lightweight `PointPlan` recognition (single-table PK or unique-index equality `SELECT`, `UPDATE`, `DELETE`, and `INSERT VALUES`, supporting `IS NULL`, `<>`, `CAST`, and simple residual filters) bypassing 4-stage OLAP `Optimizer` and `PhysicalOptimizer`
  - [x] Implement `PointExecutor`: direct `txn->Get()` / `RowCodec` projected-offset decode -> direct output row emission (zero `PipelineBuilder`, `PipelineDriver`, `ExecContext` registry setup, `DataChunk`, `QueryResultSink`, `PhysicalExpr` cloning, or 4 KiB `StringHeap` allocation)
  - [x] Fix `CheckPostLockRow` / `GetLatestCommittedRow` to short-circuit in O(1) when `visible_ts <= read_ts_` or `!txn->HasTableWritesAfter(table_id)` (eliminating 2× `DB::Get` on uncontended OLTP writes)
  - [x] Add `min_parallel_rows` gate on `PhysicalSeqScan::SupportsParallel()` so small-table OLTP scans never spawn parallel workers; skip Candidate 1 `SeqScan+Filter` lowering in `LowerGetLeaf` when PK point lookup wins immediately; deduplicate `CollectPlanFeatures` walks
- [x] **Per-Table `PlanCacheManager` & Pre-Bound Constraints**:
  - [x] Replace global `catalog->ddl_epoch()` plan invalidation with per-table `(table_id -> schema_epoch)` validation so OLAP temp/staging table DDL never invalidates OLTP prepared plans; add bounded LRU eviction & memory accounting on `Session::prepared_statements_`
  - [x] Fix `EstimateLimitCostT` dynamic `LIMIT $1` cost proration so paginated OLTP queries adopt Generic Plans instead of permanently missing cache; cache `INSERT VALUES` immediately (0 custom warmups, immune to `AUTO-ANALYZE` stats bumps)
  - [x] Cache pre-parsed/pre-bound `CHECK` and `DEFAULT` ASTs on table catalog metadata (eliminating per-`SELECT`/DML `libpg_query` `Parser::ParseExpr` calls inside `Binder`)
- [x] **Wire I/O Coalescing & Fast MDL Caching**:
  - [x] Add per-connection userspace read buffer (eliminating 3× `async_read` syscalls per PG message) and coalesced write buffer (1× `async_write` per 1-row query with `TCP_NODELAY`), plus fused pipelined `Bind + Execute + Sync` execution (1 scheduler hop instead of 2)
  - [x] Cache canonicalized MDL targets on prepared plans per table schema epoch (eliminating redundant double `ExtractMdlTargets` / view expansion on every OLTP execute)

### Stage 8.4: Pipelined Commit Engine, Async Change Stream, Large-Txn Pre-Write & Lock/SSI Scaling *(Resolves D4)*
- [x] **3-Stage Pipelined Commit Engine & Async `ChangeStream`**:
  - [x] Split monolithic `active_leader_` commit path into: (1) concurrent conflict pre-validation & `WriteBatch` encoding -> (2) minimal serialized WAL Group Commit append/fsync overlapping with next batch's validation via `CommitWatermarkTracker` -> (3) parallel post-commit watermark/SSI/stats publication
  - [x] Deduplicate `TableWriteTsTracker` locking per group-commit batch and batch `UPDATE_OR_DELETE` validation fallbacks (removing per-key `rocksdb::Iterator` allocation)
  - [x] Emit an ordered, lock-free/ring-buffered post-commit **`ChangeStream`** (`(table_id, commit_ts, pk, op, payload)`) from the commit pipeline (zero overhead when a table has no columnar replica; durable tail recovery guaranteed by RocksDB UDT `cf_data`)
- [x] **Large-Txn / Bulk-DDL Streaming Pre-Write & O(1) `TRUNCATE`**:
  - [x] Replace commit-time 256 MiB single-`WriteBatch` rematerialization with chunked streaming pre-write (WriteUnprepared-style staged chunks with small atomic commit record + tracked commit-buffer memory), lifting the 256 MiB `txn_max_write_bytes` ceiling for bulk ETL, `CREATE INDEX`, and `ALTER TABLE` rewrites
  - [x] Re-implement `TRUNCATE TABLE` as O(1) metadata generation/range swap handing old data & index prefixes to `DeferredDropQueue` (zero row-by-row `BufferDelete` scan)
  - [x] Replace `SortedSpillStore::Contains()` per-row `pread()` during unique index backfill with sorted merge-dedup over `TempBlockManager`
- [x] **Lock, SSI & Sequence Scalability**:
  - [x] Add PostgreSQL-style **Per-Session Fast-Path Weak Lock Slots** for `ACCESS_SHARE` / `ROW_EXCLUSIVE` table MDLs (removing hot-table single-`KeyShard::mu` convoy)
  - [x] Add per-transaction row-lock memory tracking and automatic **row-to-table/intent lock escalation** above threshold (preventing multi-GB `LockManager` OOM on bulk DML)
  - [x] Fix `SsiManager` under long `SERIALIZABLE` OLAP: O(1) commit-ordered deque `pop_front` (eliminating $O(N^2)$ freeze), separate active vs committed readers in `ValidateCommit`, bound retained conflict pool via predicate granularity escalation, implement `RO_SAFE` fast path for `SERIALIZABLE READ ONLY` OLAP, and scope `active_deferrable_waiters` pruning pause instead of global freeze
  - [x] Refactor `SequenceManager`: shard/lock-free lookup eliminating `CatalogStore::snapshot_mu_` + global `SequenceManager::mu_` per inserted row, enlarge chunk rollover size, and move `PutSys` persistence off `slot->mu` / onto batched async/group-commit sync
- [x] **Real `SIGKILL` Crash-Recovery Suite**:
  - [x] Add automated `SIGKILL` crash-recovery E2E harness testing mid-group-commit (`sync_wal = true`), mid-transactional DDL (`cf_meta` + `cf_data` + `cf_index` + `cf_sys`), mismatched `full_history_ts_low` harmonization across 3 UDT CFs, mid-sequence rollover, and orphaned `.spill` cleanup

### Stage 8.5: Online Incremental Statistics, True MVCC Catalog & Optimizer/AQE Cleanup *(Resolves D5)*
- [x] **Zero-Copy `TableStats`, Online Incremental Bounds & Fast Random Sampling**:
  - [x] Store immutable `std::shared_ptr<const TableStats>` in `StatsManager` and `ColumnStatSource` (eliminating $O(C^2)$ deep copies during OLTP compile and restoring true zero-allocation `PspDispatcher::ClassifyPspBucket`), plus pre-encoded canonical histogram/MCV keys and sharded atomic `mutation_counters_` (persisted periodically to `cf_sys` without `sync_wal` so restart never loses dirty counts)
  - [x] Maintain lightweight **online per-table row-count deltas and live hot-column `min/max` watermarks** on commit; fix `EstimateColumnRangeSelectivity` out-of-bounds histogram decay so freshly inserted rows past `bounds.back()` NEVER evaluate to `0.0` selectivity
  - [x] Replace single-threaded full-table-scan `StatsAnalyzer` (long `REPEATABLE_READ` snapshot pinning GC) with **O(1) RocksDB SST random key-range / block sampling** completing in milliseconds with bounded tracked memory
- [x] **True MVCC Catalog (`cf_meta` UDT) & Schema History Hygiene**:
  - [x] Replace global single-snapshot 14-map full rebuild under Commit Leader with single-path versioned `CatalogSnapshot` history ring (`committed_history_`) + incremental derived-index maintenance (`ApplyObjectDelta`) so `REPEATABLE_READ` OLAP transactions observe strict schema + data snapshot isolation and DDL commit cost is $O(\text{changed objects})$
  - [x] Fix `CatalogStore::ryow_cache_` leak on aborted DDL, cap/prune `TableCatalogEntry::schema_history`, and replace $O(V \times C^2)$ `RefreshEvolutionLayouts` with $O(V \times C)$ hash map
- [x] **Optimizer, Parallel Scan & AQE Reconciliation**:
  - [x] Fix `PhysicalSeqScan` `preserve_order` parallel cost bug (`cost_model_physical.cpp:661`), DPhyp `idx_e.parallel_eligible` contradiction (`join_order.cpp:1039`), LSM non-covering secondary index crossover calibration (including `cf_index` width), `PartitionedTopN` cost/order check (with single-operator streaming pre-sorted mode), and `PspDispatcher` `IN`-list / trailing composite index coverage
  - [x] Fix `RuntimeFilterState::FilterChunkComposite` per-chunk throwaway `VectorBuffer` allocation, INLJ dropped `rf_probes`, `DynamicRangeQueue` `splits_done` reset + INT8 skew midpoint splitting, and `SeqScan` Mode A/B SST-count cliff + weighted SST split sampling
  - [x] Memoize `BoundSubqueryExpr` physical compilation across competing candidates and retire parallelism-blocking AQE-3 (`AdaptiveHashJoinSource`) while keeping zero-copy AQE-2 (`AdaptiveInljProbeOp`), AQE-1, and AQE-4
  - [x] Close remaining `CheckCancelled()` gaps (`FkEnforcer` callbacks, `WindowPageSegmentTree::Build`, tombstone-heavy `TxnIterator` loops)

### Stage 8.6: Vectorized `TableScanSession` Boundary & Native PAX Per-Table Columnar Replica (`rocksql_columnar`) *(Resolves D6)*
- [x] **Vectorized Storage-Execution Boundary (`TableScanSession`)**:
  - [x] Define format-agnostic `TableScanSession` (`NextChunk(DataChunk*)` + pushed projection col IDs, simple column predicates, RuntimeFilters, `read_ts`, `ScanReadOptions`, parallel morsel/row-group split API)
  - [x] Refactor `PhysicalSeqScan` onto `TableScanSession` and encapsulate RocksDB `KeyCodec`/`RowCodec` inside `RowStoreScanSession` (eliminating direct KV/row codec leaks from analytical scan coordinators and upgrading `SeqScan` late materialization to avoid copying unprojected wide columns)
- [x] **Per-Table Columnar Replica Catalog & DDL**:
  - [x] Replace exclusive `TableCatalogEntry::storage_format` with primary `ROW_ROCKSDB` + optional `ColumnarReplicaSpec` (`replica_id`, `state`: `BACKFILLING` / `READY` / `DROPPING`, `row_group_target_rows`, `compression`) in `catalog.proto`
  - [x] Add PostgreSQL-native DDL surface (`CREATE TABLE ... WITH (columnar_replica = on, ...)`, `ALTER TABLE ... SET/RESET (columnar_replica ...)`, `SET enable_columnar_scan`) and 18-column `pg_catalog.rocksql_columnar_replicas` virtual view reporting `applied_ts`, `visible_ts`, `lag_ts`, segment/row-group counts, live/deleted/delta rows, compressed/uncompressed bytes, and compaction count
  - [x] Handle schema evolution (`ADD COLUMN`, `DROP COLUMN`, `TRUNCATE`, `DROP TABLE`, all 5 full-table rewrite paths) cleanly across primary row store and columnar replica via `schema_version`, unified `TableEpochPair`, and `DeferredDropQueue`
- [x] **Native PAX Columnar Engine (`src/columnar/` -> `rocksql_columnar` 15th CMake Library)**:
  - [x] **On-Disk `.pax` Segment Format**: Immutable RowGroup-oriented PAX files (`<data_dir>/columnar/r_<replica_id>/seg_<id>.pax`) with 4K Mini-Blocks storing per-column adaptive encodings (`RLE` / `DICTIONARY` / `FOR_BITPACK` / `DELTA_BITPACK` / `PLAIN` + conditional `Zstd`/`LZ4` across all 15 PG types including `NUMERIC`, binary `JSONB`, `ARRAY`, `STRUCT`, `UUID`, and keyless `_rowid`), per-RowGroup 128B-capped `Min`/`Max`/`NullCount` ZoneMaps, `XXH3-64` checksums, and system `_pk_bytes` / `_commit_ts` columns
  - [x] **Memory `DeltaStore` & Timestamped `SegmentDeleteMap`**: `RootMemoryPool` (`COLUMNAR_CACHE`)-tracked delta buffer consuming Stage 8.4's async `ChangeStream` via cooperative `ReplicaSyncWorker`; updates/deletes mark old RowGroup row-IDs in MVCC timestamped `SegmentDeleteMap` (`.del` persisted) and append new versions to `DeltaStore`; flush into immutable `.pax` segments on RowGroup/byte threshold
  - [x] **Protobuf `ColumnarManifest` & Zero-WAL Crash Recovery**: Atomic `manifest.pb` tracking active `.pax` segments, `.del` files, and durable `applied_ts`; on restart (`SIGKILL`), reload Manifest up to `applied_ts` and replay `(applied_ts, recovered_ts]` from RocksDB UDT `cf_data` via `ForEachRawDataDeltaInRange` (`rocksdb::ParseEntry`)
  - [x] **Strong Snapshot Consistency (`read_ts` Catch-Up, SSI & RYOW)**: When an AP query opens a `ColumnarScanSession` at `read_ts`, register mandatory SSI range lock, run bounded catch-up wait for `visible_ts >= read_ts` (with transparent `RowStoreScanSession` fallback on lag/resync/historical truncate), and overlay current transaction's Halloween-safe spill-aware `NewCommittedDataIterator` for exact RYOW parity
  - [x] **Background Columnar Compactor**: 3-phase lock-free cooperative `L2_OLAP` compactor merging small `.pax` segments and purging deleted rows with `deleted_at_ts <= safe_gc_ts` while carrying over concurrent deletes
- [x] **Dual-Path Optimizer Routing (`RowStore` vs `ColumnarReplica`)**:
  - [x] Fix `DeriveSeqScanProperties` to emit PK order **only** for `ROW_ROCKSDB` scans (never for `COLUMNAR_PAX`); run `PruneColumnsInPlan` before DPhyp `ReorderJoinsInPlan` so columnar projected-width costing is accurate during join ordering
  - [x] Extend `PhysicalOptimizer::LowerGetLeaf` and DPhyp `SeedLeaves()` to compete **both** RowStore access paths (`IndexScan` / `MultiIndexScan` / `RowSeqScan`) **and** `ColumnarScan` on any table with a `READY` columnar replica (forcing `ROW_ROCKSDB` for `LOCK_ROWS`/`UPDATE`/`DELETE`), pricing projected-column I/O, ZoneMap skip ratio, and parallel RowGroup morsels
  - [x] Add `[columnar_replica]` / ZoneMap & RF pruned row-group / Mini-Block late-materialization / `pax_bytes` counters to `EXPLAIN (ANALYZE, BUFFERS)` and verify end-to-end mixed HTAP benchmark (50-column wide table AP speedup & >5× I/O reduction + concurrent `sync_wal=true` OLTP P99)

---

## 4. Phased Delivery Roadmap (Stage 8.1 – 8.6)

Each stage gets its own dedicated Design Spec in `docs/superpowers/specs/` and TDD Implementation Plan in `docs/superpowers/plans/`, followed by full verification before starting the next stage.

### Stage 8.1 — Enforced Memory Pool, Storage I/O Isolation & Governance *(Resolves D1)*
- **Primary Modules**: `src/common/{config,memory_manager,io/temp_block_manager}.*`, `src/storage/rocks_engine.*`, `src/txn/{mvcc_gc,txn}.*`, `src/execution/operators/{index_scan,multi_index_scan,nested_loop_join,seq_scan,adaptive_join}.*`, `src/ddl/`, `src/server/{database,cli_config,guc_registry}.*`, `src/catalog/pg_catalog/live_tables.cpp`
- **Anti-Drift Focus**: Immediately stop real-world OLTP tail-latency bleed (30s exclusive GC, cache pollution, untracked OOM, unquoted spill disk) and make HTAP governance active and observable out of the box.

### Stage 8.2 — Unified Cooperative MLFQ Scheduler *(Resolves D2)*
- **Primary Modules**: `src/server/{resource_scheduler,concurrency_policy,worker_pool}.*`, `src/execution/{parallel_executor,olap_admission_gate,olap_plan_classifier,pipeline_driver,parallel_gather}.*`, `src/server/wire/pg_connection.*`, `src/common/session_activity.*`, `src/catalog/pg_catalog/live_tables.cpp`
- **Anti-Drift Focus**: Eliminate static-guessing admission failures and thread oversubscription by unifying execution onto a single core-aligned MLFQ scheduler with runtime OLTP->OLAP demotion, proved by the first real mixed-workload OLTP P99 benchmark gate.

### Stage 8.3 — OLTP `PointExecutor` Fast Path, Wire Buffering & PlanCache *(Resolves D3)*
- **Primary Modules**: new `src/execution/point_executor.*`, `src/server/{session*,plan_cache_manager,metadata_lock_planner}.*`, `src/server/wire/{pg_wire,pg_connection}.*`, `src/binder/`, `src/optimizer/{optimizer,physical_optimizer,cost_model_logical}.*`, `src/execution/operators/{lock_rows,scan_operators}.*`
- **Anti-Drift Focus**: Deliver textbook OLTP point-lookup/DML latency and QPS without dirtying the logical/physical optimizer IR, keeping OLTP completely insulated from vectorized pipeline allocations.

### Stage 8.4 — Pipelined Commit Engine, Async `ChangeStream` & Lock/SSI Scaling *(Resolves D4)*
- **Primary Modules**: `src/txn/{txn_manager,lock_manager,ssi_manager,txn,txn_write_buffer}.*`, new `src/txn/change_stream.hpp`, `src/catalog/sequence_manager.*`, `src/ddl/{ddl_executor,alter_table_executor}.*`
- **Anti-Drift Focus**: Remove global commit/lock/SSI/sequence bottlenecks under concurrent OLTP+OLAP+bulk DML, establish the `ChangeStream` contract that feeds Stage 8.6's columnar replicas, and verify durability with a real `SIGKILL` crash-recovery suite.

### Stage 8.5 — Online Statistics, True MVCC Catalog & Optimizer/AQE Cleanup *(Resolves D5)*
- **Primary Modules**: `src/catalog/{stats_manager,catalog_store,catalog_types}.*`, `src/execution/stats/stats_analyzer.*`, `src/optimizer/{cost_model*,selectivity*,psp_dispatcher,join_order,physical_properties,partitioned_topn}.*`, `src/execution/{runtime_filter,range_split_utils,aqe_safety_gates,operators/adaptive_join}.*`
- **Anti-Drift Focus**: Eliminate the HTAP "fresh-write histogram `0.0`" plan collapse, $O(C^2)$ `TableStats` copy storm, full-table `ANALYZE` GC pinning, and mid-transaction DDL visibility leaks so optimizer routing for Stage 8.6 rests on trustworthy, real-time statistics.

### Stage 8.6 — Vectorized `TableScanSession` & Native PAX Columnar Replica (`rocksql_columnar`) *(Resolves D6)*
- **Primary Modules**: new `src/storage/table_scan_session.hpp`, new `src/columnar/` (`rocksql_columnar`), `src/catalog/{catalog.proto,catalog_types,catalog_codec,catalog_store}.*`, `src/ddl/ddl_executor.*`, `src/optimizer/{physical_optimizer,cost_model_logical,cost_model_physical,physical_properties}.*`, `src/execution/operators/seq_scan.*`, `CMakeLists.txt`, `scripts/check_layer_deps.py`
- **Anti-Drift Focus**: Deliver true dual-engine HTAP — per-table persistent native PAX columnar replicas with strong `read_ts` snapshot consistency, zero-WAL crash recovery from RocksDB UDT tail, ZoneMap/column-pruned vectorized execution, and automatic cost-based Row-vs-Columnar routing.

---

## 5. Dependency Graph & Target 15-Library CMake DAG

### Stage Dependency Graph

```mermaid
flowchart TD
    S81["Stage 8.1: Enforced MemoryPool, RocksDB I/O Isolation & Smart GC"]
    S82["Stage 8.2: Unified Cooperative MLFQ Scheduler & Runtime Demotion"]
    S83["Stage 8.3: OLTP PointExecutor Fast Path, Wire Buffering & Per-Table PlanCache"]
    S84["Stage 8.4: Pipelined Commit, Async ChangeStream, Pre-Write & Lock/SSI Scaling"]
    S85["Stage 8.5: Online Stats, SST Sampling, True MVCC Catalog & Optimizer Cleanup"]
    S86["Stage 8.6: Vectorized TableScanSession & Native PAX Columnar Replica (rocksql_columnar)"]

    S81 --> S82
    S81 --> S83
    S81 --> S84
    S82 --> S83
    S82 --> S86
    S83 --> S85
    S84 --> S85
    S84 --> S86
    S85 --> S86
```

### Target 15-Library Strictly Acyclic CMake DAG (Adding `rocksql_columnar`)

```mermaid
flowchart TD
    COMMON["rocksql_common (MemoryPool, TempBlockManager, Value, LZ4/Zstd/XXH3)"]
    RUNTIME["rocksql_runtime (DataChunk, Vector, SwissTable, TupleDataCollection)"]
    FUNC["rocksql_function (Metadata/Signatures)"]
    PARSER["rocksql_parser (PRIVATE libpg-query)"]
    STORAGE["rocksql_storage (TableScanSession, RocksEngine 4-CF UDT, PRIVATE RocksDB)"]
    COLUMNAR["rocksql_columnar (Native PAX Segments, DeltaStore, ZoneMap, Manifest, PRIVATE Protobuf)"]
    TXN["rocksql_txn (Pipelined TxnManager, ChangeStream, LockManager, SSI, MvccGc)"]
    CATALOG["rocksql_catalog (True MVCC CatalogStore, Online Stats, SequenceManager, PRIVATE Protobuf)"]
    PPLAN["rocksql_physical_plan (PhysicalPlan, PhysicalExpr, PointPlan)"]
    EXEC["rocksql_execution (PipelineDriver, PointExecutor, CooperativeScheduler, Operators)"]
    BINDER["rocksql_binder"]
    PLANNER["rocksql_planner"]
    OPT["rocksql_optimizer (Dual-Path Row/Columnar CostModel & PhysicalOptimizer)"]
    DDL["rocksql_ddl (O(1) ALTER/TRUNCATE, Columnar Replica DDL)"]
    SERVER["rocksql_server (Session, PlanCache, Buffered PG Wire, PRIVATE Asio/CLI11)"]

    COMMON --> RUNTIME
    COMMON --> FUNC
    COMMON --> PARSER
    COMMON --> STORAGE
    RUNTIME --> COLUMNAR
    STORAGE --> COLUMNAR
    STORAGE --> TXN
    TXN --> CATALOG
    COLUMNAR --> CATALOG
    CATALOG --> PPLAN
    FUNC --> PPLAN
    PPLAN --> EXEC
    RUNTIME --> EXEC
    COLUMNAR --> EXEC
    PARSER --> BINDER
    CATALOG --> BINDER
    FUNC --> BINDER
    BINDER --> PLANNER
    PPLAN --> PLANNER
    PLANNER --> OPT
    OPT --> DDL
    EXEC --> DDL
    DDL --> SERVER
```

> [!NOTE]
> `rocksql_columnar` depends strictly on `rocksql_runtime` (native `DataChunk`/`Vector` layout) and `rocksql_storage` (`TableScanSession` + `StorageAccess` contracts) — NEVER on `rocksql_execution`, `rocksql_optimizer`, or `RocksDB` internals — preserving 0 SCCs across all 15 static libraries.

---

## 6. Quantitative Verification, Mixed-Workload P99 & Crash-Recovery Gates

Every stage MUST pass all five gates before merge:

1. **Build & Layer-DAG Gate**:
   - `0` warnings under `-Wall -Wextra -Wpedantic` across `default`, `asan-ubsan`, and `tsan`.
   - `python3 scripts/check_layer_deps.py` passes with `0` cross-module SCCs (enforcing new firewall rules for `MemoryPool`, `CooperativeScheduler`, `PointExecutor`, `TableScanSession`, and `rocksql_columnar`).
2. **Sanitizer Gate**:
   - `asan-ubsan` clean on all touched unit + integration suites (including `PointExecutor`, `TempBlockManager`, `ChangeStream`, `rocksql_columnar`).
   - `tsan` clean on all concurrency/scheduling/txn/columnar-sync stress tests.
3. **Zero-Regression Functional Gate**:
   - `100%` non-E2E unit, integration, and SLT suites passing.
   - `100%` live PostgreSQL wire protocol E2E suite passing.
   - Stage 8.6 parity gate: randomized SQL differential tests asserting bit-for-bit identical query results between RowStore execution and ColumnarReplica execution across `READ COMMITTED`, `REPEATABLE READ`, `SERIALIZABLE`, active `TxnWriteBuffer` RYOW, concurrent `INSERT`/`UPDATE`/`DELETE`, and `ALTER TABLE ADD/DROP COLUMN`.
4. **Empirical HTAP Mixed-Workload Benchmark Gate (Introduced in Stage 8.2, Expanded in 8.3 & 8.6)**:
   - Run sustained concurrent OLTP point `SELECT`/`UPDATE`/`INSERT` (`sync_wal = true`) alongside heavy multi-table OLAP scans/joins/aggregations, `AUTO-ANALYZE`, and background GC/compaction:
     - **OLTP P99 Stability**: OLTP P99 latency under OLAP storm stays bounded (no multi-second GC/commit/scheduler stalls); BlockCache OLTP hit ratio remains high.
     - **Memory & Disk Closure**: `MemoryPool::CurrentBytes() == 0` at idle, zero orphaned `.spill` files, `OLTP_SHIELDED` never OOMs or spills due to concurrent OLAP, and spill volume respects `temp_file_limit`.
     - **Stage 8.6 Analytical Speedup**: Wide-table (50–100 col) selective aggregation/scan on a `READY` columnar replica demonstrates clear multi-fold speedup and >5× I/O reduction over RowStore `SeqScan` while preserving OLTP P99.
5. **Unclean `SIGKILL` Crash-Recovery Gate (Introduced in Stage 8.4, Expanded in 8.6)**:
   - Automated `SIGKILL` loop killing live `rocksql-server` under active `sync_wal = true` OLTP writes, concurrent transactional DDL, `DeferredDropQueue` GC, and (in 8.6) active columnar replica sync + compaction — verifying zero committed-data loss, zero catalog corruption, clean `full_history_ts_low` harmonization, and exact RowStore-vs-ColumnarReplica consistency after restart.

---

## 7. Living Progress Ledger

| Stage | Milestone | Targets | Status | Spec / Plan | Notes |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **8.1** | Enforced Memory Pool, Storage I/O Isolation & Out-of-the-Box HTAP Governance | D1 | `[x]` Complete | [Spec](2026-12-08-p8-1-memory-pool-storage-io-isolation-design.md) / [Plan](../plans/2026-12-08-p8-1-memory-pool-storage-io-isolation.md) | Hierarchical `RootMemoryPool`/`QueryMemoryPool`/`OperatorMemoryPool` + `TrackedByteBuffer`/`TrackedReservation` & elastic `BlockCache::SetCapacity()` sharing; unified `SpillEngine` (O(1) per-pool LRU, zero-copy eviction, `temp_file_limit` `53100`, write rate limiter, migrated `SortedSpillFile`/`UndoSpillLog`, deleting `memory_manager.*`, `memory_accounting.hpp`, `temp_block_manager.*`, and `txn/spill_store.*`); closure of all 9 untracked memory blind spots; RocksDB `RateLimiter`, `bytes_per_sync`, high-pri index/filter pool, `WriteBufferManager(allow_stall=true)`, `cf_data`/`cf_index` prefix bloom, live stats & non-exclusive two-mode Smart GC (`CompactKeyRanges`); universal `ScanReadOptions` cache-bypass closure; `rocksql-server` CLI safe defaults, env-var validation & 8 `POSTMASTER_RO` GUCs; `EngineTelemetryProvider` + 3 live `pg_catalog` views (`rocksql_memory_pools`, `rocksql_storage_stats`, `rocksql_spill_stats`); and `check_layer_deps.py` Rule `3a` + Rule `2w` (`rocksql_engine_unit_tests`) isolation (`0` warnings across default/ASan/TSan; `948/948` non-E2E + `102/102` `e2e_pytest` + `455/455` ASan/UBSan + `455/455` TSan + `check_layer_deps` PASS) |
| **8.2** | Unified Cooperative MLFQ Scheduler & Runtime Workload Demotion | D2 | `[x]` Complete | [Spec](2026-12-09-p8-2-cooperative-mlfq-scheduler-design.md) / [Plan](../plans/2026-12-09-p8-2-cooperative-mlfq-scheduler.md) | Single core-aligned `CooperativeScheduler` (`src/common/cooperative_scheduler.*`) owned by `ResourceScheduler` unifying wire `PgServer`, `Pipeline`, `DagScheduler`, `ParallelGather`, and `AUTO-ANALYZE` under 4-tier MLFQ (`L0_TXN_CONTROL > L0_OLTP > L1_INTERACTIVE > L2_OLAP`), DRR fairness rings, strict `olap_max_cores`/`interactive_max_cores` caps, non-blocking `OnExitBlocking` + `ScopedBlockingWait` elastic compensation, and `2ms` cooperative yield; hard-deleted all 7 legacy files (`server/worker_pool.*`, `execution/parallel_executor.*`, `execution/olap_admission_gate.hpp`, `execution/olap_plan_classifier.*`, dropping TLS allowlist from 6 to 5 files); runtime `QueryExecutionBudget` demotion (`5ms/4K -> L1` + `ReparentToOlap()` + dynamic `fill_cache=false`, `25ms/64K/spill -> L2`) + demoted streaming continuations bypassing queue cap; replaced legacy CLI flags with `--olap-max-cores`/`ROCKSQL_OLAP_MAX_CORES` + `SHOW olap_max_cores`/`worker_threads`; upgraded `pg_stat_activity` to 17 columns (`wait_event_type`, `wait_event`, `workload_tier`, `backend_xmin`, autocommit `xact_start`/`backend_xid`) across all 5 `ScopedWaitEvent` wait sites + 20-column `pg_catalog.rocksql_scheduler_stats`; landed mixed-workload OLTP P95/P99 latency isolation gate (`htap_p99_isolation_test.cpp`) and `check_layer_deps.py` Rule `3b` (`0` warnings across default/ASan/TSan; `967/967` non-E2E + `102/102` `e2e_pytest` + `744/744` ASan/UBSan + `744/744` TSan + `check_layer_deps` PASS) |
| **8.3** | OLTP `PointExecutor` Fast Path, Wire Buffering & Per-Table PlanCache | D3 | `[x]` Complete | [Spec](2026-12-09-p8-3-oltp-fast-path-wire-plancache-design.md) / [Plan](../plans/2026-12-09-p8-3-oltp-fast-path-wire-plancache.md) | Binder-free `PointPlan` (`src/planner/point_plan.hpp`), `PointPlanner` (`src/optimizer/point_planner.*`) bypassing the 4-stage optimizer for single-table PK/unique-index `SELECT`/`UPDATE`/`DELETE` and `INSERT VALUES`, and zero-pipeline `PointExecutor` (`src/execution/point_executor.*`) with `PgWireBatchSink::ConsumeSingleRow` direct row encoding (zero `PipelineBuilder`/`DataChunk`/`4 KiB StringHeap`); single-path `PhysicalDML` in-place slimming via O(1) `CheckPostLockRow` (`VisibleTs() <= read_ts() || !HasTableWritesAfter`), adaptive `256 B` `StringHeap`, `PhysicalValues::PreferredBatchCapacity()`, `PhysicalSeqScan::SupportsParallel()` `min_parallel_rows` gate, `LowerGetLeaf` PK short-circuit, and dirty-flag `CollectPlanFeatures` deduplication; per-table/per-view `schema_epoch` in `CatalogSnapshot` + `PlanDependencySet` (with `UnqualifiedNameDep` shadowing checks), bounded session LRU plan-payload eviction (`256` plans / `8 MiB`), prorated `EstimateLimitCostT` `LIMIT $1`, `0`-warmup stats-immune `PointPlan`/`PointDML` caching, `ParsedExprCache` for `CHECK`/`DEFAULT` ASTs, and `CachedStmtMdl` reuse in `TxnStatementScope`; unified `BufferedAsyncStream` (`8 KiB` read/write buffers, `TCP_NODELAY`, `pq_flush()` semantics) + 1-hop/1-write fused `Bind+[Describe]+Execute(0)+Sync` in `PgConnection`; end-to-end OLTP fast-path wire + concurrent staging-DDL gate (`oltp_fast_path_integration_test.cpp`: `16,835.8 ops/s`, `P50=56.0us`/`P95=90.0us`/`P99=124.0us`, `800/800` fused 1-hop/1-write, `0` invalidations across `301` concurrent staging DDL cycles & `151` `AUTO-ANALYZE` ticks, `idle_query_bytes=0`; `0` warnings across default/ASan/TSan; `996/996` non-E2E + `102/102` `e2e_pytest` + `749/749` ASan/UBSan + `749/749` TSan + `check_layer_deps` `0` SCCs / 5-file `tls_allowlist` PASS) |
| **8.4** | Pipelined Commit Engine, Async `ChangeStream`, Large-Txn Pre-Write & Lock/SSI Scaling | D4 | `[x]` Complete | [Spec](2026-12-09-p8-4-commit-pipeline-lock-ssi-crash-design.md) / [Plan](../plans/2026-12-09-p8-4-commit-pipeline-lock-ssi-crash-plan.md) | 3-stage overlapping pipelined `TxnManager` (`Stage 1 Write(sync=false) + handoff -> Stage 2 coalesced RocksEngine::SyncWAL() -> Stage 3 ordered publish` with deduplicated `TableWriteTsTracker`, `BatchHasPutInTimestampRange`, SSI exclusion gate, and fail-stop `wal_sync_poisoned_`) + async post-commit `ChangeStream` (`src/txn/change_stream.{hpp,cpp}`, zero-subscriber atomic fast path, bounded 64 MiB ring + `RESYNC_REQUIRED`/`PublishOversized` + `SubscriptionEpoch` Dekker fence); lifted default `txn_max_write_bytes = 0` via unified DML/DDL `CommitChunkedWriteStream` (`16 MiB` chunks, `StorageWriteBatch::AppendFrom`, `pending_large_txn:<ts>:<chunk>` manifests covering both `Put` & `Delete`, idempotent `RollbackPendingLargeTxn`, `CommitWatermarkTracker::CompleteContiguous`, Pass 1 O(1)-RAM SSI write-set escalation); O(1) `TRUNCATE TABLE` via `TableCatalogEntry::storage_id` + MVCC `storage_history` swap (`effective_storage_id_for_read_ts`, logical `table_id` SSI keying & whole-table `TRUNCATE` write, `DeferredDropQueue` reclamation, `ChangeOp::TRUNCATE`, `PhysicalInsert`/`FkEnforcer`/`CheckPostLockRow` post-snapshot `40001` guards) + streaming `SortedSpillFile` merge-dedup in `CreateIndexInTxn`; unified `LockManager` `FastPathStrongRelationLocks` (16 per-txn weak MDL/intent slots + lazy strong transfer + non-blocking row-to-table lock escalation at default `5,000` rows with non-destructive `undo_log` & `stmt_escalation_base_mark` protection); `SsiManager` scoped deferrable pruning with `wait_set` pinning + `RO_SAFE` fast path (`SIRead` shedding & `active_read_ts_counts` unpinning); 64-shard lock-free packed-CAS (`[ver:32|rem:31|active:1]`) `SequenceManager` (`_rowid` lease `1024`, user sequence `256`, eager `_rowid` slot registration closing `DROP TABLE` resurrection race); and 6-scenario real POSIX `fork()+execve()+SIGKILL` crash-recovery harness (`sigkill_crash_recovery_test.cpp`, running natively on `build`, `build-asan`, and `build-tsan`; `0` warnings across all 3 builds; `1044/1044` non-E2E CTest + `198/198` ASan/UBSan + `198/198` TSan + `102/102` E2E pytest + `check_layer_deps` `0` SCCs PASS) |
| **8.5** | Online Incremental Statistics, True MVCC Catalog & Optimizer/AQE Cleanup | D5 | `[x]` Complete | [Spec](2026-12-09-p8-5-online-stats-mvcc-catalog-optimizer-design.md) / [Plan](../plans/2026-12-09-p8-5-online-stats-mvcc-catalog-optimizer-plan.md) | Immutable `std::shared_ptr<const TableStats>` + pre-encoded canonical MCV/histogram keys & O(1) `col_id_to_idx` lookup; 64-shard `AtomicTableMutationSlot` with `persist_mu_`-serialized non-sync `cf_sys["stats_mut:<tid>"]` persistence + `reset_generation`/`dropped_tids` resurrection guards; online `TableCommitStatsDelta` (`commit_ts`, `net_row_delta` with same-txn `INSERT->DELETE` net-0 accuracy, leading-PK min/max watermarks) + linearizable `AnalyzeStatsScope` handoff + out-of-bounds histogram selectivity fix (forwarded through `PspDispatcher::ClassifyPspBucket`); shared `KeyCodec::ComputeMidpointKey` + table-scoped `RocksEngine::PlanTableSampleRanges`/`EstimateRangesApproximateBytes` (`INCLUDE_FILES | INCLUDE_MEMTABLES` + L0/MemTable bisection fallback) + unified single-path `StatsAnalyzer` 16-bucket bounded range sampling with exact PostgreSQL Haas-Stokes NDV extrapolation; true MVCC `CatalogStore` (`committed_history_` deque with `OldestActiveReadTs()` GC pruning, `ApplyObjectDelta` incremental derived-index maintenance with full cross-namespace uniqueness parity, `CheckTableWriteCompatible` + `ValidateStageAndCommitDdl` cross-object/schema optimistic concurrency guards, `IsTableStatsVisibleForTxn` historical stats isolation, `PlanCacheManager` historical bypass, `READ COMMITTED` `LatestSnapshotWithRyow` + `out_verified_ddl_epoch` MDL freshness loop, historical `RENAME` dual-locking, `PostAbortCallback` `ryow_cache_` zero-leak eviction, `O(V*C)` `RefreshEvolutionLayouts`, `schema_history` cap `256` + `TRUNCATE` clear); hard-deleted parallelism-blocking AQE-3 (`AdaptiveHashJoinSource`), calibrated `PhysicalSeqScan` `preserve_order` / DPhyp `IndexScan` `parallel_eligible` / non-covering `cf_index` width costs, added single-operator streaming pre-sorted `PhysicalPartitionedTopNNode::input_presorted`, extended `PspDispatcher` for `IN`/`= ANY` (deduplicated) & composite trailing columns, memoized `BoundSubqueryExpr` compilation with isolated nested lifetimes, zero-alloc `FilterChunkComposite`, end-to-end INLJ `rf_probes` (preserving `BKA-INLJ` via non-slicing `RunRuntimeFilterCascadeMask` + non-BKA `EnsureBoundsEvaluated` fix), `DynamicRangeQueue` `splits_done` reset + byte-weighted `CollectTableSplitKeys` + single-SST Mode A, and `CheckCancelled()` closure across `FkEnforcer`, `WindowPageSegmentTree::Build`, and `TxnIterator` (`0` warnings across `build`/`build-asan`/`build-tsan`; `1078/1078` non-E2E CTest + `223/223` ASan/UBSan + `223/223` TSan + `102/102` E2E pytest + `check_layer_deps` `0` SCCs PASS) |
| **8.6** | Vectorized `TableScanSession` & Native PAX Per-Table Columnar Replica (`rocksql_columnar`) | D6 | `[x]` Complete | [Spec](2026-12-09-p8-6-columnar-replica-pax-engine-design.md) / [Plan](../plans/2026-12-09-p8-6-columnar-replica-pax-engine-plan.md) | 15th strictly acyclic CMake library `rocksql_columnar` (`0` SCCs, zero new third-party deps, `PROTOBUF_MESSAGE_GLOBALS_TEMPORARY_OPTOUT` ASan ABI parity, `check_layer_deps.py` Rule `3c`); deleted exclusive `TableCatalogEntry::storage_format` in favor of primary RocksDB + per-table `ColumnarReplicaSpec`, unified `TableEpochPair` (`schema_epoch` vs `replica_epoch` isolating online replica DDL from `40001` OLTP write fencing while invalidating `PlanCacheManager`), `DeferredDropQueue` crash-safe columnar directory reclamation, `RocksEngine::ForEachRawDataDeltaInRange` (`rocksdb::ParseEntry`), `Transaction::HasCommittedDataWrites` / `NewCommittedDataIterator`, and bulk-rewrite `suppress_change_capture_tids`; PostgreSQL-native manual DDL (`CREATE TABLE ... WITH (columnar_replica = on, ...)`, `ALTER TABLE ... SET/RESET (columnar_replica ...)`, `SHARE_UPDATE_EXCLUSIVE` non-blocking online backfill, full `ADD/DROP COLUMN` O(1) evolution + all 5 full-table rewrites + `TRUNCATE` + `DROP` lifecycle); native `.pax` format (64K RowGroups + 4K Mini-Blocks, 5 adaptive encodings `RLE`/`DICTIONARY`/`FOR_BITPACK`/`DELTA_BITPACK`/`PLAIN` with bit-exact `FLOAT8` `-0.0` + conditional `Zstd`/`LZ4`, 128B-capped ZoneMaps, `XXH3-64` checksums, all 15 PG types + keyless `_rowid`, O(1) Mini-Block Late Materialization, `RootMemoryPool` `COLUMNAR_CACHE` accounting); timestamped `.del` `SegmentDeleteMap`, evolution-aware `DeltaStore`, atomic `manifest.pb`, cooperative `ReplicaSyncWorker` over `ChangeStream`, 3-phase lock-free `L2_OLAP` Compactor, Zero-WAL `SIGKILL` recovery (`ForEachRawDataDeltaInRange` + GC watermark clamp), and 18-column `pg_catalog.rocksql_columnar_replicas`; unified `TableScanSession` (`ColumnarScanSession` with mandatory SSI range lock + bounded catch-up + Halloween-safe RYOW + `NeedsRowStoreFallback()`, and `RowStoreScanSession` moved out of `seq_scan.cpp` with SQL 3VL fault-preserving pushdown), `PruneColumnsInPlan` pre-DPhyp, dual-path `LowerGetLeaf` / DPhyp `SeedLeaves` routing + `LowerContext::force_row_store` + `enable_columnar_scan` GUC + `EXPLAIN (ANALYZE, BUFFERS)` columnar telemetry; 50-col wide-table HTAP benchmark (`34.85x` selective AP speedup / `11,648x` I/O reduction, `27.23x` full-table narrow AP speedup / `2,949x` I/O reduction, `sync_wal=true` OLTP P99 `8.08 ms`, `0` memory leaks), 7th real `SIGKILL` crash-recovery scenario, randomized differential parity suite, and live wire E2E (`0` warnings across `build`/`build-asan`/`build-tsan`; `1123/1123` non-E2E CTest + `212/212` ASan/UBSan + `212/212` TSan + `104/104` E2E pytest + `check_layer_deps` `0` SCCs PASS) |
