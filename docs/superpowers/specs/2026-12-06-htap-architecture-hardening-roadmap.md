# RockSQL HTAP Architecture Hardening, Resource Isolation & OLTP Fast-Path Roadmap (Phase 6 Ledger)

- **Date**: 2026-12-06
- **Status**: Living Roadmap (Phase 6 Master Ledger — broken down per sub-phase into dedicated English Specs & Plans and checked off incrementally)
- **Baseline**: Phases 1–5 complete (`100%` of Core IR, OLTP Production Completeness, OLAP Deep Capabilities, Optimizer v2 `4.1a`–`4.5b`, and Executor v2 `5.1a`–`5.5b`; `809` non-E2E tests + live PostgreSQL wire E2E suite passing).
- **Origin & Purpose**: Whole-repository HTAP architectural audit (`2026-12-06`) inspecting Storage/MVCC/Transactions, Server/Scheduling/Memory Isolation, and Optimizer/Execution Hot Paths strictly for **structural OLTP-vs-OLAP conflicts and architectural misalignments** (NOT missing SQL features).
- **Core Architectural Choice**: **Single-Node Row-Store HTAP Isolation & Dual-Path Hardening** — keep RockSQL's proven RocksDB LSM row-store + vectorized Push-Pipeline architecture intact (no separate column-store engine), and systematically eliminate the 9 structural HTAP conflicts where analytical workloads interfere with OLTP tail latency or force OLTP point operations to pay OLAP compilation/allocation taxes.

---

## 0. HTAP First-Principles Guardrails (Hard Constraints)

Every Phase 6 sub-phase is governed by five non-negotiable HTAP invariants:

1. **H-G1 — Cache Isolation (OLAP Never Evicts OLTP Working Set)**: Cold full-table scans (`PhysicalSeqScan`, `ANALYZE`, `AUTO-ANALYZE`, DDL backfills) MUST bypass RocksDB's shared Block Cache (`fill_cache = false`) and use bounded readahead so OLTP point-lookup index/data blocks stay cache-resident.
2. **H-G2 — CPU & Admission Isolation (OLAP Never Starves OLTP)**: Short OLTP transactions and auto-commit point operations MUST NEVER queue behind CPU-saturated OLAP queries or sleeper coordinator threads holding compute slots; analytical concurrency MUST be explicitly bounded relative to OLTP worker lanes.
3. **H-G3 — Metadata & Compaction Non-Blocking (No Global Stop-the-World)**: Background GC compaction, `ANALYZE`/`AUTO-ANALYZE`, `CREATE INDEX`, and sequence/`_rowid` chunk rollovers MUST NEVER hold global exclusive catalog locks across disk I/O or force exclusive full-DB compactions when OLAP snapshots pin GC watermarks.
4. **H-G4 — Zero OLAP Tax on OLTP Hot Paths**: Single-row PK lookups (`WHERE pk = $1`), simple PK DML (`INSERT VALUES`, `UPDATE/DELETE WHERE pk = $1`), and small joins MUST NEVER trigger parallel admission probes, double bound evaluation, 1024-slot `DataChunk` pre-allocation, full-table wide-row boxing, or multi-hop empty thread-pool round-trips.
5. **H-G5 — Bounded & Partitioned Memory Governance**: Global memory governance MUST coordinate execution memory, non-spillable result/portal buffers, `TxnWriteBuffer`, and RocksDB caches/memtables, while shielding tiny OLTP operators (e.g., `TopN LIMIT 10`) from being forced to disk by concurrent heavy OLAP workers.

---

## 1. Nine Structural HTAP Misalignments & Refactoring Targets (H1–H9)

| ID | HTAP Misalignment | Current Code | Concrete Failure Mechanism | Targeted Refactor | Target Phase |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **H1** | **Block Cache pollution & unconfigured RocksDB memory** | `src/storage/rocks_engine.cpp:123-141, 285-293`<br>`src/txn/txn_iterator.cpp:70-78`<br>`src/execution/operators/seq_scan.cpp:619, 991, 1255` | `BlockBasedTableOptions` leaves `block_cache`, `WriteBufferManager`, write buffers, and background compaction threads at defaults; `TxnIterator` defaults `fill_cache = true` across `SeqScan`, `ANALYZE`, `AUTO-ANALYZE`, and DDL backfills, flushing hot OLTP index/data blocks out of Block Cache on every analytical scan | Configure explicit `BlockCache` + `WriteBufferManager` + background thread budgets in `DbConfig`/`RocksEngine`; plumb `ScanOptions{fill_cache, readahead_size}` through `Transaction::ScanRange*` so OLAP scans & `ANALYZE` run with `fill_cache = false` + `auto_readahead_size` | Phase 6.1 |
| **H2** | **Destructive 30s full-DB `CompactData()` & disabled OLTP conflict Prefix Bloom** | `src/server/database.cpp:201-259`<br>`src/storage/rocks_engine.cpp:175-243`<br>`src/txn/mvcc_gc.cpp:132-145`<br>`src/txn/txn_manager.cpp:700, 1008` | `GcLoop` triggers exclusive single-threaded full-DB bottommost `CompactRange` every 30s whenever `current_global_ts` advances — even when a long OLAP query pins `safe_gc_ts` so `MvccCompactionFilter` must `kKeep` all versions; meanwhile `ValidateTxnMvccWrites` calls `NewDataIterator()` (`total_order_seek = true`) instead of `NewPointDataIterator()`, disabling `MvccLogicalKeyPrefixTransform` Bloom on OLTP commit conflict checks | Gate `GcLoop` compaction strictly on `safe_gc_ts` advancement (or deferred drop reclamation) with tombstone/version-debt heuristics and non-exclusive compaction where possible; switch `ValidateTxnMvccWrites` to `NewPointDataIterator()` | Phase 6.1 |
| **H3** | **Inverted CPU priority, dual-pool oversubscription & missing `ScopedBlockingWait`** | `src/server/wire/pg_connection.cpp:182-189`<br>`src/server/wire/worker_pool.cpp:300-329, 544-596`<br>`src/execution/parallel_executor.cpp:107-113, 340-341`<br>`src/execution/pipeline.cpp:2961, 3106-3110, 3628-3643`<br>`src/txn/txn_manager.cpp:420-422` | `CurrentTaskPriority()` maps `IDLE` (all auto-commit OLTP + `BEGIN`) to `NORMAL` and `IN_TXN` (including `BEGIN; <heavy OLAP>`) to `HIGH`, letting `core_threads_` OLAP queries starve auto-commit OLTP; `WorkerPool` and `ParallelExecutor` oversubscribe CPU independently; 4 `cv.wait` sites (parallel coordinator, streaming gather, DAG wait, group-commit wait) omit `ScopedBlockingWait`, pinning `general_running_` compute slots while asleep | Wrap all 4 `cv.wait` sites in `ScopedBlockingWait`; introduce explicit OLTP-vs-OLAP admission/priority lanes (bounding analytical concurrency separately from OLTP fast lane so `IN_TXN` OLAP cannot hijack OLTP priority) and coordinate total runnable concurrency across `WorkerPool` + `ParallelExecutor` | Phase 6.1 |
| **H4** | **Global exclusive `Catalog::cache_mu_` across I/O & full-table scans** | `src/catalog/catalog.cpp:1531-1706, 1935-1971, 2296-2361`<br>`src/catalog/catalog_sequence.cpp:1421-1504`<br>`src/execution/operators/update.cpp:218-234` | `CreateIndex` holds unique `cache_mu_` across full-table scan backfill and barrier WAL commit; `UpdateTableStats` (including 5s `AUTO-ANALYZE`) holds unique `cache_mu_` across synchronous WAL fsync; `AllocateRowId`/`NextVal` hold `shared_lock(cache_mu_)` + global `seq_mu_` across WAL fsyncs; every `UPDATE`/`DELETE` calls `ListReferencingForeignKeys -> Catalog::ListTables()`, copying & sorting all tables in the DB under `cache_mu_` | Decouple disk I/O & index backfill from `Catalog::cache_mu_` (copy-on-write snapshot / short lock-swap on commit); shard per-table/per-sequence chunk allocation locks outside `cache_mu_`; maintain an O(1) reverse FK index (`referencing_fks_by_target_id_`) inside `Catalog` | Phase 6.1 |
| **H5** | **Double bound evaluation, wasted parallel admission & inverted PK range cost** | `src/execution/operators/scan_operators.hpp:329-332`<br>`src/execution/operators/index_scan.cpp:598-690, 1129-1169, 2199-2319`<br>`src/optimizer/cost_model_logical.cpp:339-354, 1638`<br>`src/optimizer/runtime_filter_pushdown.cpp:525-632`<br>`src/optimizer/psp_dispatcher.cpp:58-63`<br>`src/server/session_plan_cache.cpp:258-273` | `PhysicalIndexScan::SupportsParallel()` returns `true` for 1-row `WHERE pk = 1`, creating & tearing down `IndexScanGlobalState`, double-evaluating bounds, and double-encoding `point_keys`; `CostModel` prices PK range scans 20% higher than `SeqScan` (`1.2` vs `1.0`) and hardcodes `INDEX_SCAN` non-parallel in logical costing; `AttachRuntimeFiltersRec` attaches RFs with zero probe-row threshold; `PspDispatcher` skips unique PK columns (no MCV), and single-table `AUTO-ANALYZE` wipes the entire session `PlanCacheState` | Gate `PhysicalIndexScan::SupportsParallel()` statically on range/multi-key eligibility (single-point lookup never enters `ExecuteParallel`, uses direct `txn_->Get()`); align PK range cost (`1.0`) and `LogicalSubtreeHasParallelSource`; gate RF attachment on minimum probe rows (`>= 256`); enable immediate generic/cached fast path for unique-PK equality & per-table selective plan-cache invalidation | Phase 6.2 |
| **H6** | **OLAP compilation, allocation & wire-hop tax on 1-row OLTP & wide-table DML** | `src/optimizer/optimizer.cpp:779-884`<br>`src/execution/pipeline.cpp:2057-2067, 3178-3190`<br>`src/execution/pipeline_builder.cpp:87-100`<br>`src/txn/txn_write_buffer.cpp:547-550`<br>`src/server/wire/pg_connection.cpp:710-791`<br>`src/planner/logical_planner.cpp:2072-2141`<br>`src/execution/operators/{update,delete,insert}.cpp` | 1-row OLTP queries run full 4-stage OLAP optimizer, eagerly allocate 4 `ExecContext` registries + 4 `TxnWriteBuffer` spill stores (even read-only), initialize 1024-slot `DataChunk`/`ExpressionState` buffers per stage, and bounce 4x across `WorkerPool` for Simple `SELECT` (4th hop pure EOF check); `UPDATE`/`DELETE WHERE pk = 1` force `MakeFullTableGet` (50+ col decode + `std::vector<Value>` boxing + full re-encode); `SeqScan` two-stage late-mat copies full raw row strings before filtering | Add OLTP simple-query fast-path bypass (single-table PK point lookup/DML) + eliminate Simple Query 4th empty hop & double `Parse`/`Execute` MDL/bind work; lazy-init `TxnWriteBuffer` spill stores on first write & `ExecContext` registries on demand; size `Pipeline`/`ExpressionState` buffers adaptively for point/small-limit sources; prune untouched columns on `DELETE` (no `RETURNING`/indexes) and stream-copy unchanged fields on `UPDATE`; avoid pre-filter string copies in `SeqScan` two-stage path | Phase 6.2 |
| **H7** | **Unified memory budget & OLTP-shielded arbitration** | `src/common/config.hpp:49-58, 153`<br>`src/execution/memory_manager.{hpp,cpp}`<br>`src/execution/pipeline.cpp:178-181, 237-246`<br>`src/execution/operators/topn.cpp:99-109, 335-384`<br>`src/execution/operators/dml_operators.hpp:225, 286` | `max_query_memory_bytes` defaults to `0` and ignores RocksDB BlockCache/MemTables, `TxnWriteBuffer`, `SubqueryExecCache`, and `seen_target_pks_`; parallel OLAP workers inflate `active_spillable_trackers_`, forcing concurrent OLTP `TopN LIMIT 10` to spill at 64 KiB; `QueryResultSink` uses `ForceReserve` (driving spillable pool to `0`) and `TakeChunks()` releases memory while chunks stay resident on `Portal`; `MemoryManager` atomics share one cache line (false sharing) | Pad `MemoryManager` hot atomics (`alignas(64)`); register one operator-level spillable slot per stage (not per worker) and reserve a protected small-operator OLTP floor so `TopN`/small queries never spill under OLAP pressure; retain `MemoryTracker` ownership across `Portal::materialized_result` transfer; account `SubqueryExecCache`, `seen_target_pks_` (with spill fallback), and global `TxnWriteBuffer` bytes in unified memory accounting | Phase 6.3 |
| **H8** | **Coarse 2-mode MDL, unsharded `LockManager`/`ActiveTxnRegistry`, and `SERIALIZABLE` SSI blowup** | `src/txn/lock_manager.{hpp,cpp}`<br>`src/txn/active_txn_registry.hpp:44-92`<br>`src/txn/ssi_manager.{hpp,cpp}`<br>`src/server/session.cpp:1543-1608` | 2-mode (`SHARE`/`EXCLUSIVE`) strict writer-fair MDL lets `OLAP + queued DDL` block all OLTP on a table; single global `LockManager::State::mu` + `cv.notify_all()` handles all row locks & MDLs; `ActiveTxnRegistry` scans all txns under one mutex per RC statement; under `SERIALIZABLE`, a long OLAP scan blocks `SsiManager::CleanupCommittedLocked`, causing unbounded RW-txn retention and $O(\text{retained txns})$ checks under single global `state_->mu` | Shard `LockManager` (striped hash buckets with per-bucket CVs, separating MDL from row locks) and upgrade MDL to multi-granularity modes (so `ANALYZE` / online `CREATE INDEX` / `CREATE STATISTICS` do not block OLTP reads/writes); make `ActiveTxnRegistry` sharded/min-heap tracked; shard `SsiManager` per-table lock tables and bound historical RW-txn conflict checks (with safe read-only OLAP snapshot guidance/promotion) | Phase 6.4a |
| **H9** | **Monolithic `cf_data` MVCC/tombstone amplification & `AutoAnalyze` snapshot pinning** | `src/storage/rocks_engine.cpp:110-141`<br>`src/txn/txn.cpp:385-481`<br>`src/txn/txn_iterator.cpp:206-288`<br>`src/server/database.cpp:449-457`<br>`src/server/session_ddl.cpp:1444-1499` | Base tables & secondary indexes share one `cf_data` (`max_subcompactions = 1`); long OLAP or single-threaded `REPEATABLE READ` `AUTO-ANALYZE` pins `OldestActiveReadTs()`, causing full-row MVCC chains and `[0x02]` index tombstone runs to degrade both OLTP seeks and OLAP scans; `Txn::MultiGet` runs serial `Seek`s instead of native RocksDB `DB::MultiGet` | Upgrade `AutoAnalyze` to bounded-duration / per-table short snapshots (Phase 6.4a); introduce dedicated `cf_index` column family (isolating secondary index tombstones & compaction from base tables) paired with native RocksDB `DB::MultiGet` batching (Phase 6.4b) | Phase 6.4a / 6.4b |

---

## 2. Master Capability Checklist

### 1. HTAP Isolation Bleed-Stop: Storage Cache, GC, CPU & Catalog Locks (Phase 6.1)
- [x] Explicit RocksDB `BlockCache` + `WriteBufferManager` + background compaction/flush thread configuration in `DbConfig` & `RocksEngine`
- [x] `ScanReadOptions{fill_cache, readahead_size}` plumbed through `Transaction::ScanRange*` / `TxnIterator` (`fill_cache = false` + `auto_readahead_size` on OLAP `SeqScan`, `ANALYZE`, `AUTO-ANALYZE`, and DDL backfills)
- [x] Smart `GcLoop` compaction trigger (skip full-DB `CompactData()` when `safe_gc_ts` has not advanced and no deferred drops are reclaimable; cooperative shutdown cancellation while keeping `exclusive_manual_compaction = true` for deterministic tombstone purging)
- [x] Switch `TxnManager::ValidateTxnMvccWrites` (`ExecuteDmlGroupBatch` & `ExecuteBarrierDdlCommit`) from `NewDataIterator()` to `NewPointDataIterator()` so OLTP write-conflict checks use `MvccLogicalKeyPrefixTransform` Bloom
- [x] Wrap all 4 missing blocking waits (`ParallelExecutor::RunParallel`, `Pipeline` gather/idle wait, `PipelineExecutor::RunStages` DAG wait, `TxnManager::AcquireLeadershipOrWait` & `delay_us`) in `ScopedBlockingWait`
- [x] HTAP-aware `OlapAdmissionGate` concurrency & bounded waiter isolation (with nested pipeline re-entrancy safety, `PortalSuspended` burst release, `LIMIT` row-cap classification, and coordinated `ParallelExecutor` DOP cap)
- [x] Decouple `Catalog::CreateIndex` full-table scan/backfill and `Catalog::UpdateTableStats` WAL fsync from global exclusive `Catalog::cache_mu_`
- [x] Add O(1) reverse foreign-key index cache (`referencing_fks_by_target_id_`) in `Catalog` (eliminating full-catalog `ListTables()` copy+sort on every `UPDATE`/`DELETE`) and decouple `AllocateRowId`/`NextVal`/`SetVal` WAL persistence into per-object slots outside `cache_mu_`

### 2. Zero-Overhead OLTP Hot Path, Cost Calibration & PlanCache/RF Gates (Phase 6.2)
- [x] Fix `PhysicalIndexScan::SupportsParallel()` to reject single-point / small-list lookups upfront (zero `IndexScanGlobalState` churn, zero double bound evaluation, direct `txn_->Get()` for 1-key lookup)
- [x] Calibrate `CostModel` for RocksDB clustered PK scans (`index_covering_row_cost` for PK range aligned with `SeqScan` `1.0`, `LogicalSubtreeHasParallelSource` aligned with physical `INDEX_SCAN` parallelism)
- [x] Gate `AttachRuntimeFiltersRec` with an explicit minimum probe-row threshold (`>= 256`) so tiny OLTP `HashJoin`s skip RF allocation/locking/probing
- [x] Fix `PspDispatcher` / `PlanCache` for unique-PK parameterized equality (`WHERE pk = $1` skips 5x custom warmup penalty) and replace full-session `PlanCacheState` wipe with per-table selective invalidation on `AUTO-ANALYZE`
- [x] Eliminate Simple Query 4th empty `WorkerPool` hop and Extended Query `Parse` double-bind / double-MDL acquisition
- [x] Lazy-initialize `TxnWriteBuffer` spill stores on first write (zero spill setup on read-only OLTP `SELECT`s) and lazy-allocate `ExecContext` registries (`SubqueryExecCache`, `CteExecRegistry`, `WorkTableRegistry`, `RuntimeFilterRegistry`) only when referenced by the plan
- [x] Adaptive initial `DataChunk` / `ExpressionState` capacity (`cap <= 16` or exact bound size) on point-lookup / small-`LIMIT` OLTP pipelines (eliminating 1024-slot `Vector` pre-allocation on 1-row queries)
- [x] Simple-query OLTP fast path for single-table PK point lookup and PK point `DELETE`/`UPDATE` (pruning untouched columns on `DELETE`, avoiding full 50-col `std::vector<Value>` boxing, and eliminating unnecessary full-row string copies in `PhysicalSeqScan` two-stage late materialization)

### 3. Unified Memory Governance & OLTP-Shielded Arbitration (Phase 6.3)
- [x] Cache-line align (`alignas(64)`) hot `MemoryManager` atomics and count spillable arbitration slots per operator stage (not per parallel worker)
- [x] Protected OLTP small-operator memory floor in `MemoryManager` so concurrent OLAP workers never force tiny OLTP `TopN LIMIT K` / small `HashAgg` to spill to disk
- [x] Fix `Portal` memory accounting handoff (`TakeChunks()` transfers `MemoryTracker` bytes to `Portal` instead of releasing early) and enforce bounded backpressure on non-spillable `QueryResultSink` / `SubqueryExecCache` / `seen_target_pks_`
- [x] Unified global memory budget coordinating `MemoryManager`, `TxnWriteBuffer` global cap, and RocksDB `BlockCache` + `WriteBufferManager`

### 4. High-Concurrency Locks, Multi-Granularity MDL & Short-Snapshot Stats (Phase 6.4a)
- [x] Sharded `LockManager` (striped lock buckets + per-bucket CVs) and sharded/O(1)-min `ActiveTxnRegistry`
- [x] Multi-granularity MDL (separating `DML_READ`/`DML_WRITE` from `ONLINE_INDEX_BUILD`/`STATS_UPDATE`/`SCHEMA_EXCLUSIVE`) so long OLAP + concurrent `CREATE INDEX` / `CREATE STATISTICS` never stall OLTP
- [x] Sharded `SsiManager` per-table conflict tables + bounded historical RW-txn pruning / read-only OLAP safe-snapshot optimization under `SERIALIZABLE`
- [x] Per-table short-snapshot `ANALYZE` / `AUTO-ANALYZE` (eliminating cross-table single-snapshot GC pinning in bare `ANALYZE;`)

### 5. Dual-CF Storage Isolation & Native RocksDB `MultiGet` (Phase 6.4b)
- [ ] Dedicated `cf_index` column family separating secondary index `[0x02]` keys, tombstones, Bloom policies, and compaction queues from base-table `cf_data` (with clean persistence/recovery compatibility)
- [ ] Upgrade `Transaction::MultiGet` from serial single-iterator `Seek()` loops to native RocksDB `DB::MultiGet` batching (preserving MVCC visibility, RYOW overlay, and SSI `SIRead` locks)

---

## 3. Phased Delivery Roadmap (Phase 6.1 – 6.4)

Each milestone is sized for one balanced, self-contained engineering iteration with its own English Spec in `docs/superpowers/specs/` and bite-sized TDD Plan in `docs/superpowers/plans/`, followed by an independent `pro` whole-branch code review and the full regression + HTAP mixed-workload benchmark gate.

### Phase 6.1: HTAP Isolation Bleed-Stop — Storage Cache, GC, CPU Priority & Non-Blocking Catalog (Resolves **H1, H2, H3, H4**) — *Highest ROI*
- **Modules**: `src/common/config.{hpp,cpp}`, `src/storage/rocks_engine.{hpp,cpp}`, `src/txn/{txn,txn_iterator,txn_manager,mvcc_gc}.{hpp,cpp}`, `src/server/database.cpp`, `src/server/wire/{pg_connection,worker_pool}.{hpp,cpp}`, `src/execution/{parallel_executor,pipeline}.cpp`, `src/execution/operators/{seq_scan,update,delete}.cpp`, `src/catalog/{catalog,catalog_sequence}.cpp`, `src/server/stats_analyzer.cpp`
- **Deliverables**:
  - Explicit RocksDB `BlockCache` + `WriteBufferManager` + `fill_cache = false` / `auto_readahead_size` for OLAP `SeqScan` & `ANALYZE`.
  - `safe_gc_ts`-gated smart `GcLoop` compaction + `NewPointDataIterator()` in `ValidateTxnMvccWrites` (restoring Prefix Bloom on OLTP write conflicts).
  - `ScopedBlockingWait` on all 4 missing `cv.wait` sites + HTAP workload-aware `WorkerPool`/`ParallelExecutor` admission & priority lanes.
  - Lock-free-I/O `Catalog::CreateIndex` backfill & `UpdateTableStats` WAL flush + O(1) reverse FK cache + decoupled sequence/`_rowid` chunk persistence.

### Phase 6.2: Eliminating OLAP Compilation, Allocation & Wire Taxes on OLTP (Resolves **H5, H6**)
- **Modules**: `src/execution/operators/{scan_operators.hpp,index_scan.cpp,seq_scan.cpp,update.cpp,delete.cpp,insert.cpp}`, `src/optimizer/{optimizer,cost_model_logical,optimizer_context,runtime_filter_pushdown,psp_dispatcher}.cpp`, `src/server/{session_plan_cache,session_streaming,session_extended}.cpp`, `src/server/wire/pg_connection.cpp`, `src/execution/{pipeline,pipeline_builder,expression_executor}.cpp`, `src/txn/txn_write_buffer.cpp`, `src/planner/logical_planner.cpp`
- **Deliverables**:
  - Static `PhysicalIndexScan::SupportsParallel()` gate + direct `txn_->Get()` for 1-key lookups (eliminating double bound evaluation & parallel-state churn).
  - Aligned PK range cost (`1.0`) & logical/physical `INDEX_SCAN` parallel parity; `>= 256` probe-row gate on `AttachRuntimeFiltersRec`; unique-PK instant plan reuse & per-table selective `PlanCacheState` invalidation.
  - Remove Simple Query 4th empty hop & Extended Query double-bind/MDL; lazy `TxnWriteBuffer` spill stores & lazy `ExecContext` registries; adaptive small-capacity `DataChunk`/`ExpressionState` on point/small-limit queries; column-pruned PK `DELETE`, low-boxing PK `UPDATE`, and zero-pre-filter-copy `SeqScan` late materialization.

### Phase 6.3: Unified Memory Governance & OLTP-Shielded Arbitration (Resolves **H7**)
- **Modules**: `src/common/config.hpp`, `src/execution/{memory_manager,pipeline}.{hpp,cpp}`, `src/execution/operators/{topn,sort,window,update,delete}.cpp`, `src/server/session_streaming.cpp`, `src/txn/txn_write_buffer.{hpp,cpp}`
- **Deliverables**:
  - `alignas(64)` `MemoryManager` hot atomics + stage-level arbitration slots + protected OLTP mini-breaker floor (`TopN LIMIT K` never forced to spill by OLAP workers).
  - Accurate `Portal` byte ownership handoff on `TakeChunks()`; tracked/spillable `seen_target_pks_` & `SubqueryExecCache`; unified global memory coordination across `MemoryManager`, `TxnWriteBuffer`, and RocksDB.

### Phase 6.4: High-Concurrency Scalability & Dual-CF Storage Isolation (Resolves **H8, H9**)
- **6.4a Sharded Locks/SSI/Registry, Multi-Granularity MDL & Short-Snapshot `ANALYZE`**
  - **Modules**: `src/txn/{lock_manager,active_txn_registry,ssi_manager}.{hpp,cpp}`, `src/server/{session_mdl,session_ddl,database}.cpp`
  - **Deliverables**: Striped `LockManager` & `ActiveTxnRegistry`; multi-granularity online MDL allowing `CREATE INDEX`/`ANALYZE`/`CREATE STATISTICS` alongside OLTP; table-sharded `SsiManager` with bounded OLAP retention; per-table short-snapshot `ANALYZE` / `AUTO-ANALYZE`.
- **6.4b Dedicated `cf_index` Column Family & Native RocksDB `DB::MultiGet`**
  - **Modules**: `src/storage/rocks_engine.{hpp,cpp}`, `src/txn/{txn,txn_iterator,txn_manager,mvcc_gc}.{hpp,cpp}`, `src/catalog/catalog_txn_overlay.cpp`
  - **Deliverables**: Separate `cf_index` column family isolating secondary index `[0x02]` tombstones, Bloom settings, and compaction queues from `cf_data` (with clean restart/recovery compatibility); native RocksDB `DB::MultiGet` batching inside `Transaction::MultiGet`.

---

## 4. Dependency Graph

```mermaid
flowchart TD
    P61["6.1 HTAP Isolation Bleed-Stop: Cache/GC/Bloom + CPU Lanes + Non-Blocking Catalog (H1-H4)"]
    P62["6.2 OLTP Fast Path: IndexScan/Cost/PlanCache + Adaptive Buffers & Point DML (H5-H6)"]
    P63["6.3 Unified Memory Governance & OLTP-Shielded Arbitration (H7)"]
    P64a["6.4a Sharded Locks/SSI/Registry + Multi-Granularity MDL + Short-Snapshot ANALYZE (H8, H9-a)"]
    P64b["6.4b Dedicated cf_index Column Family & Native RocksDB DB::MultiGet (H9-b)"]

    P61 --> P62
    P61 --> P63
    P61 --> P64a
    P61 --> P64b
    P62 --> P63
    P64a --> P64b
```

---

## 5. HTAP Verification & Benchmark Gates

Beyond the standard unit/integration/SLT/E2E gates, Phase 6 introduces a dedicated **HTAP Mixed-Workload Verification Gate**:

1. **OLTP P99 Stability Under OLAP Storm**: Run `N` concurrent OLTP PK point-read + point-update sessions alongside heavy multi-table OLAP `SeqScan` / `HashJoin` / `Sort` queries (and background `AUTO-ANALYZE` + `GcLoop`), asserting:
   - OLTP P99 latency degradation stays bounded (no multi-second stalls from `CompactData()`, `cache_mu_` WAL fsyncs, or `WorkerPool` starvation).
   - OLTP Block Cache hit ratio stays high while OLAP scans stream with `fill_cache = false`.
2. **Zero Memory/Handle Leaks Under Mixed Arbitration**: `MemoryManager::CurrentBytes() == 0`, `ActiveSpillableTrackers() == 0`, zero orphaned `.spill` files, and OLTP `TopN LIMIT 10` performs `0` spills while concurrent OLAP operators spill cooperatively.
3. **Strict Zero-Regression Gate**: `0` compiler warnings (`-Wall -Wextra -Wpedantic`), `0` `dynamic_cast` in `src/execution/pipeline.cpp`, `100%` non-E2E PASS, `100%` live wire E2E PASS.

---

## 6. Progress Ledger

| Phase | Milestone | Targets | Status | Spec / Plan | Notes |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **6.1** | HTAP Isolation Bleed-Stop: Cache/GC/Bloom, CPU Priority Lanes & Non-Blocking Catalog | H1–H4 | `[x]` Complete | [Spec](2026-12-06-p6-1-htap-isolation-bleed-stop-design.md) / [Plan](../plans/2026-12-06-p6-1-htap-isolation-bleed-stop.md) | Explicit `BlockCache`/`WriteBufferManager`, `fill_cache=false` + `auto_readahead` for OLAP/`ANALYZE`/backfill, `safe_gc_ts`-gated `GcLoop` + shutdown cancel, `NewPointDataIterator()` in conflict validation, 4 missing `ScopedBlockingWait` sites, `OlapAdmissionGate` (bounded queue + re-entrancy + `PortalSuspended` burst release), lock-free-I/O `CreateIndex`/`UpdateTableStats`/per-object sequence slots, O(1) reverse FK cache |
| **6.2** | Zero-Overhead OLTP Hot Path, RocksDB Cost Calibration & Smart PlanCache/RF Gates | H5–H6 | `[x]` Complete | [Spec](2026-12-06-p6-2-oltp-fast-path-design.md) / [Plan](../plans/2026-12-06-p6-2-oltp-fast-path.md) | Static `IndexScan::SupportsParallel()` `< 256` gate & 1-key direct `txn_->Get()`, clustered PK range `1.0` + parallel parity, `kMinRfProbeRows = 256` RF gate preserving empty-build short-circuit, instant unique-PK Generic Plan (`0` warmups) + smart `AUTO-ANALYZE` material-change version gate, single-table OLTP optimizer fast path, single-hop `ExecuteSimpleQueryFirstStep` + `PlanCacheState::CachedParseBind` reuse, lazy `TxnWriteBuffer` spill & `ExecContext` registries, adaptive `<= 16`-row `DataChunk` / lazy `ExpressionState` (zero `dynamic_cast`), column-pruned `DELETE`, storage-decoupled `RowCodec::LiveRowBuilder` + low-boxing `UPDATE`, contiguous `PhysicalSeqScan` arena + inline zero-copy early decode |
| **6.3** | Unified Memory Governance & OLTP-Shielded Cooperative Arbitration | H7 | `[x]` Complete | [Spec](2026-12-06-p6-3-unified-memory-governance-design.md) / [Plan](../plans/2026-12-06-p6-3-unified-memory-governance.md) | Disjoint `alignas(64)` `MemoryManager` buckets (`olap_spillable` / `oltp_shielded` / `non_spillable`), race-free `SpillableStageGroup` collapsing parallel workers to 1 slot + `stage_budget / active_members`, pre-operator `IsHeavyOlapPlan` + monotonic `inside_olap_query`/`OLTP_SHIELDED` floor (`<= 512 KiB`), `QueryResultSink` zero-buffer `EXPLAIN ANALYZE` discard & `TakeChunks(dst_tracker)` handoff, `53200 out_of_memory` non-spillable cap across `QueryResultSink`/`Portal`/`SubqueryExecCache`, spillable `DmlTargetPkSet` (`SortedSpillStore::Contains`) + `UpdatePlanBuffer` tracker, layer-neutral `TxnWriteMemoryCounter` + drift-proof `TxnWriteBuffer` accounting, `total_memory_budget_bytes` 35%/15%/50% derivation + `GetMemorySnapshot()` + `SHOW max_query_memory`/`total_memory_budget` (`55P02`) |
| **6.4a** | Sharded Locks/SSI/Registry, Multi-Granularity MDL & Short-Snapshot `ANALYZE` | H8, H9-a | `[x]` Complete | [Spec](2026-12-06-p6-4a-sharded-concurrency-mdl-analyze-design.md) / [Plan](../plans/2026-12-06-p6-4a-sharded-concurrency-mdl-analyze.md) | 64-shard `LockManager` (`wfg_mu -> TxnShard -> KeyShard` DAG, conflict-aware fairness, 6-mode PG conflict matrix & bitmask `holdMask`), online multi-granularity MDL (`SELECT`/`DML`/`ANALYZE`/`CREATE STATISTICS`/`CREATE INDEX`/FK cascades), 64-shard `ActiveTxnRegistry` with Dekker `seq_cst` no-overshoot + `publish_dirty` handshake, table-sharded `SsiManager` (`shared_mutex` + 256-key write-set escalation + `OnReadPoints` batch + O(1) lazy heap pruning), two-phase short-snapshot `ANALYZE` & `AUTO-ANALYZE` with per-table dynamic MDL |
| **6.4b** | Dedicated `cf_index` Column Family & Native RocksDB `DB::MultiGet` | H9-b | `[~]` Superseded | [Phase 7 Roadmap](2026-12-06-architecture-clean-slate-htap-roadmap.md) | Absorbed into **Phase 7 Wave 1 (1a–1c)**: expanded to full Scheme B (`cf_data` + `cf_index` + MVCC-native `cf_meta` on RocksDB UDT `BytewiseComparatorWithU64Ts` + `cf_sys`), native batched `DB::MultiGet`, `RowCodec v2`, and binary MVCC Catalog |
