# Phase 6.1 Design Spec: HTAP Isolation Bleed-Stop — Storage Cache, Smart GC, CPU Admission Lanes & Non-Blocking Catalog

- **Date**: 2026-12-06
- **Status**: Approved (2026-12-06 — Builder Check Passed, Implementing)
- **Roadmap Reference**: [Phase 6 HTAP Architecture Hardening Roadmap — Phase 6.1 (H1–H4)](2026-12-06-htap-architecture-hardening-roadmap.md)
- **Target**: Eliminate the four highest-impact single-node HTAP interference channels where concurrent OLAP scans, background GC/AUTO-ANALYZE, or DDL index builds stall or evict hot OLTP workloads.

---

## 1. Goals & Non-Goals

### Goals
1. **H1 — RocksDB Cache & Write-Buffer Isolation**:
   - Explicitly configure RocksDB's shared `LRUCache` (`block_cache_bytes`), `WriteBufferManager` (`rocksdb_write_buffer_bytes`), and background job budget (`rocksdb_max_background_jobs`) via `DbConfig` / `CliConfig`.
   - Plumb `ScanReadOptions{bool fill_cache, bool auto_readahead, size_t readahead_size}` through `Transaction::ScanRange*` / `TxnIterator` so cold full-table OLAP scans, `ANALYZE`, `AUTO-ANALYZE`, `MultiIndexScan` seq-fallback, and `Catalog::CreateIndex` backfills run with `fill_cache = false` + adaptive RocksDB `auto_readahead_size = true`, leaving OLTP point-lookup, `IndexScan`, and small-table/`LIMIT` blocks resident in Block Cache.
2. **H2 — Smart `GcLoop` Compaction & OLTP Conflict-Check Prefix Bloom Fix**:
   - Switch `TxnManager::ValidateTxnMvccWrites` (`ExecuteDmlGroupBatch` & `ExecuteBarrierDdlCommit`) from `NewDataIterator()` to `NewPointDataIterator()`, restoring `MvccLogicalKeyPrefixTransform` Bloom acceleration on every OLTP write-conflict check.
   - Stop background `GcLoop` from triggering wasted full-DB `CompactData()` passes while a long-running OLAP snapshot pins `safe_gc_ts` (including deferred `DROP TABLE` / `DROP INDEX` until `drop_ts <= safe_gc_ts`), and wire cooperative `std::atomic<bool> gc_cancel_requested_` shutdown cancellation while keeping `exclusive_manual_compaction = true` so `MvccCompactionFilter`'s `is_full_compaction` top-level tombstone purging stays 100% deterministic.
3. **H3 — HTAP CPU Admission Isolation & Complete `ScopedBlockingWait` Coverage**:
   - Wrap all 4 missing `cv.wait` sites (`ParallelExecutor::RunParallel`, `Pipeline` streaming Gather & idle drain, `PipelineExecutor::RunStages` DAG wait, `TxnManager::AcquireLeadershipOrWait` / leader delay wait) in `ScopedBlockingWait` (with fast `!pred()` pre-checks and strict non-nested lock ordering) so sleeping coordinators and commit waiters never pin `WorkerPool` compute slots.
   - Introduce `OlapAdmissionGate` (bounded concurrent analytical query slots + bounded waiter queue) integrated at top-level query / streaming burst boundaries (never held across `PortalSuspended` idle think-time and never re-acquired on nested subquery/CTE/join pipelines), coordinating `ParallelExecutor` helper DOP so at least half of `WorkerPool`'s core compute capacity stays immediately available to OLTP.
4. **H4 — Non-Blocking `Catalog` I/O & O(1) Reverse Foreign-Key Cache**:
   - Remove slow RocksDB WAL fsyncs and full-table backfill scans from `Catalog::cache_mu_` across `Catalog::UpdateTableStats`, `Catalog::CreateIndex`, `Catalog::AllocateRowId`, and `Catalog::NextVal`/`SetVal`, while strictly preserving lock-hierarchy safety (`cache_mu_ -> seq_mu_ -> slot->mu` and `cache_mu_ -> [Active Leader Role] -> meta_seq_persist_mu_`) and closing all `cf_meta` resurrection / stale-stats / duplicate-`index_id` races.
   - Maintain an O(1) committed reverse FK index (`referencing_fks_by_target_id_`) in `Catalog`, eliminating the O(all tables) `ListTables()` copy+sort executed on every OLTP `UPDATE`/`DELETE`.

### Non-Goals (Deferred to Phases 6.2 – 6.4b)
- OLTP point-lookup/DML fast paths, `IndexScan::SupportsParallel()` / `DataChunk` sizing, and `PlanCache`/`CostModel` calibration (**Phase 6.2**).
- Unified `MemoryManager` + RocksDB/Portal/WriteBuffer global memory cap & OLTP mini-breaker floor (**Phase 6.3**).
- Sharded `LockManager`/`ActiveTxnRegistry`/`SsiManager`, multi-granularity online MDL, `cf_index` column family, and native `DB::MultiGet` (**Phase 6.4a / 6.4b**).

---

## 2. Detailed Design

### Pillar 1 (H1): RocksDB Cache Isolation & `ScanReadOptions`

#### 2.1 Configuration (`src/common/config.hpp`, `src/server/cli_config.{hpp,cpp}`, `src/storage/rocks_engine.{hpp,cpp}`)
Add three fields to `DbConfig` matching existing `CliConfig` byte-unit conventions:
```cpp
// RocksDB shared LRU block cache budget in bytes (`0` = 128 MiB default;
// range [1 MiB, 64 GiB] when non-zero).
uint64_t block_cache_bytes = 128ULL * 1024ULL * 1024ULL;

// RocksDB shared WriteBufferManager budget across all column families in bytes
// (`0` = 64 MiB default; range [4 MiB, 16 GiB] when non-zero).
uint64_t rocksdb_write_buffer_bytes = 64ULL * 1024ULL * 1024ULL;

// RocksDB background flush + compaction job concurrency (`0` = auto
// `clamp(hardware_concurrency / 2, 2, 4)`).
uint32_t rocksdb_max_background_jobs = 0;
```
Wire CLI flags (`--block-cache-bytes`, `--rocksdb-write-buffer-bytes`, `--rocksdb-background-jobs`, `--max-concurrent-olap-queries`) and matching `ROCKSQL_*` environment variables in `src/server/cli_config.{hpp,cpp}`, registering **every** new `CLI::Option*` pointer in `ValidateUnconsumedEnvVars({...})` (`cli_config.cpp:289-296`).

Introduce `RocksEngineOptions` (`block_cache_bytes`, `write_buffer_bytes`, `max_background_jobs`) and update `RocksEngine::Open` to **one single declaration** (no overloaded 1-arg form, avoiding overload ambiguity):
```cpp
static Result<std::unique_ptr<RocksEngine>> Open(
    const std::string& data_dir,
    const RocksEngineOptions& opts = {});
```

Inside `RocksEngine::Open`:
1. Construct one shared `std::shared_ptr<rocksdb::Cache> block_cache = rocksdb::NewLRUCache(eff_block_cache_bytes)`.
2. Construct one `std::shared_ptr<rocksdb::WriteBufferManager> wbm = std::make_shared<rocksdb::WriteBufferManager>(eff_write_buffer_bytes, /*cache=*/nullptr)` so memtable accounting is bounded independently of `block_cache` and OLTP write bursts do not silently evict OLTP read blocks from the LRU cache.
3. Set `db_options.write_buffer_manager = wbm;` and `db_options.max_background_jobs = eff_bg_jobs;` while keeping `db_options.max_subcompactions = 1` strictly intact for `MvccCompactionFilter` version-chain ordering.
4. Configure `BlockBasedTableOptions` on **all three** column families:
   - `cf_data`: `filter_policy = Bloom(10)`, `whole_key_filtering = false`, `block_cache = block_cache`, `cache_index_and_filter_blocks = true`, `pin_l0_filter_and_index_blocks_in_cache = true`.
   - `cf_meta` and `cf_default`: `block_cache = block_cache`.
5. Retain `std::shared_ptr<rocksdb::Cache> block_cache_` and `std::shared_ptr<rocksdb::WriteBufferManager> write_buffer_manager_` on `RocksEngine` (declared **before** `db_` so `db_` is destroyed first) and expose `block_cache()` / `write_buffer_manager()` accessors for observability and unit tests.

#### 2.2 `ScanReadOptions` Plumbing (`src/txn/txn_iterator.{hpp,cpp}`, `src/txn/txn.{hpp,cpp}`)
Define a lightweight header struct in `src/txn/txn_iterator.hpp`:
```cpp
struct ScanReadOptions {
  bool fill_cache = true;
  bool auto_readahead = false;
  size_t readahead_size = 0;  // 0 = default (or adaptive when auto_readahead=true)
};

inline constexpr ScanReadOptions kOltpScanReadOptions{
    /*fill_cache=*/true, /*auto_readahead=*/false, /*readahead_size=*/0};
inline constexpr ScanReadOptions kOlapScanReadOptions{
    /*fill_cache=*/false, /*auto_readahead=*/true, /*readahead_size=*/0};
```
Using RocksDB's built-in `auto_readahead_size = true` (`readahead_size = 0`) scales sequential prefetch adaptively (`8 KiB -> 256 KiB`) only after 2 sequential block reads and automatically trims to `iterate_upper_bound`, avoiding 256 KiB read amplification on short ranges.

Add defaulted `ScanReadOptions read_opts = kOltpScanReadOptions` to:
- `TxnIterator::TxnIterator(...)` (setting `rocks_opts.fill_cache = read_opts.fill_cache;`, `rocks_opts.auto_readahead_size = read_opts.auto_readahead;`, and `if (read_opts.readahead_size > 0) { rocks_opts.readahead_size = read_opts.readahead_size; }` inside `TxnIterator::Init()`).
- `Transaction::ScanRange(...)`, `Transaction::ScanRangeNoSsi(...)`, `Transaction::ScanPrefix(...)`.

Call sites switching to `kOlapScanReadOptions`:
- `PhysicalSeqScan` (`src/execution/operators/seq_scan.cpp`): use `kOlapScanReadOptions` for full/large sequential scans (sequential `GetData`, parallel Mode A `ClaimNextRange`, and parallel Mode B `CreateGlobalState`), while keeping `kOltpScanReadOptions` (`fill_cache = true`) when the scan is a small bounded read (e.g., `estimated_rows < kColdScanCacheBypassRows` where `kColdScanCacheBypassRows = 1024` AND no forced bypass, OR an explicit small `LIMIT` is present). Expose a `bool bypass_block_cache = false` flag on `PhysicalSeqScan` (computed during planning/execution or defaulted from `estimated_rows >= 1024`) so small hot-table scans and `LIMIT 5` lookups keep hitting the Block Cache!
- `StatsAnalyzer` (`src/server/stats_analyzer.cpp`): unconditionally `kOlapScanReadOptions` for both foreground `ANALYZE` and background `AUTO-ANALYZE`.
- `Catalog::CreateIndex` & `Catalog::CreateIndexInTxn` (`src/catalog/catalog.cpp`, `src/catalog/catalog_txn_overlay.cpp`): unconditionally `kOlapScanReadOptions` for full-table index backfills.
- `PhysicalMultiIndexScan::EnterSeqScanFallback` (`src/execution/operators/multi_index_scan.cpp`): unconditionally `kOlapScanReadOptions`.

All OLTP point reads (`Transaction::Get`, `Transaction::MultiGet`, `PhysicalIndexScan`, `TxnManager::ValidateTxnMvccWrites`) remain strictly `fill_cache = true`.

---

### Pillar 2 (H2): Smart `GcLoop` Compaction & OLTP Conflict-Check Prefix Bloom Fix

#### 2.3 OLTP Conflict-Check Prefix Bloom Fix (`src/txn/txn_manager.cpp`)
- In `TxnManager::ExecuteDmlGroupBatch` (`src/txn/txn_manager.cpp:700`) and `TxnManager::ExecuteBarrierDdlCommit` (`src/txn/txn_manager.cpp:1008`):
  Replace `engine_->NewDataIterator()` with `engine_->NewPointDataIterator()`.
- Precondition verification: `ValidateTxnMvccWrites` (`txn_manager.cpp:574-576`) always seeks `KeyCodec::EncodeMvccKey(logical_key, UINT64_MAX)` (`size > kMvccTimestampBytes`) and checks `decoded_lk == logical_key`. Using `NewPointDataIterator()` activates `MvccLogicalKeyPrefixTransform` Bloom filtering (`total_order_seek = false`, `prefix_same_as_start = true`) on every OLTP write-conflict check with zero semantic change.

#### 2.4 Smart Background `GcLoop` & Cooperative Shutdown Cancellation (`src/storage/rocks_engine.{hpp,cpp}`, `src/txn/mvcc_gc.{hpp,cpp}`, `src/server/database.{hpp,cpp}`, `src/catalog/catalog.cpp`)
1. **Cooperative shutdown cancellation without sacrificing tombstone purge correctness**:
   - Add `std::atomic<bool> gc_cancel_requested_{false}` to `Database` (alongside the mutex-guarded `bool gc_stop_ = false`), set `gc_cancel_requested_.store(true, std::memory_order_release)` in `~Database()` right when `gc_stop_ = true` is set.
   - Extend `RocksEngine::CompactData(std::atomic<bool>* canceled = nullptr)` and `MvccGc::RunOnce(RocksEngine* engine, uint64_t safe_gc_ts, bool sync_wal, std::atomic<bool>* canceled = nullptr)`:
     - Keep `compact_opts.exclusive_manual_compaction = true` so RocksDB guarantees `is_full_compaction == true` and `MvccCompactionFilter` deterministically purges top-level tombstones (avoiding silent tombstone leaks when `exclusive = false` splits a compaction).
     - Set `compact_opts.canceled = canceled;` on both `CompactRange` passes AND check `if (canceled && canceled->load(std::memory_order_acquire))` between pass 1 and pass 2 so `~Database()` aborts any in-flight background compaction immediately.
     - In `Database::RunVacuumInternal`, if `gc_cancel_requested_.load(std::memory_order_acquire)` is true and `CompactData` returns an incomplete/canceled status, return cleanly without emitting a spurious `WARN mvcc_gc_failed`.
2. **Fix the idle/pinned skip condition in `Database::RunVacuumInternal("background")` (`src/server/database.cpp:222-224`)**:
   - **Old condition (flawed)**: woke whenever `current_global_ts > last_gc_global_ts_`, causing repeated wasted full-DB compactions every 30s whenever OLTP committed while an OLAP snapshot pinned `safe_gc_ts`. Also `DropTable`/`DropIndex`/`ApplyTxnOverlayCommit` called `NotifyDataRangeDeleted()` at deferred-drop creation time (before `safe_gc_ts >= drop_ts`), causing another wasted compaction while pinned.
   - **New HTAP condition**:
     - Do **NOT** call `NotifyDataRangeDeleted()` when merely registering a *deferred* drop (`drop_ts > safe_gc_ts`); only call `NotifyDataRangeDeleted()` when synchronous `DeleteRange` keys are actually written to `cf_data`. Deferred drops naturally trigger `has_reclaimable_drops` the moment `safe_gc_ts >= drop_ts`.
     - Gate background GC strictly on actual reclaimable work:
       ```cpp
       const bool safe_ts_advanced = (safe_gc_ts > last_gc_safe_ts_);
       const bool ddl_changed =
           (current_ddl_gen > last_gc_ddl_gen_) || has_reclaimable_drops;
       if (trigger == "background" && !safe_ts_advanced && !ddl_changed) {
         // Skip compaction: either the DB is idle OR an active snapshot pins
         // `safe_gc_ts` at/below the already-compacted watermark, so no newly
         // committed versions or deferred drops can be reclaimed yet.
         ...
       }
       ```
   - **Correctness check across all 5 cases**:
     1. *Idle DB*: `safe_gc_ts == last_gc_safe_ts_`, no reclaimable drops -> **0 I/O**.
     2. *OLTP commits with no blocking snapshot*: `OldestActiveReadTs() == current_global_ts > last_gc_safe_ts_` -> `safe_ts_advanced == true` -> **wakes promptly & reclaims**.
     3. *OLTP commits while long OLAP pins `safe_gc_ts`*: `safe_gc_ts == last_gc_safe_ts_` -> `safe_ts_advanced == false` -> **0 wasted compactions** while pinned.
     4. *Deferred `DROP TABLE` while OLAP pins `safe_gc_ts < drop_ts`*: `ddl_data_gen_` unchanged and `has_reclaimable_drops == false` -> **0 wasted compactions** until OLAP releases.
     5. *Pinned OLAP releases snapshot*: `safe_gc_ts` jumps above `last_gc_safe_ts_` (and `has_reclaimable_drops` becomes `true` for deferred drops) -> **wakes immediately & reclaims all accumulated obsolete versions + dropped ranges**.
   - Update `MvccGcTest.BackgroundGcLoopIsZeroIoWhenIdleAndWakesOnWriteSnapshotReleaseOrDropTable` (`tests/unit/mvcc_gc_test.cpp`) to assert this exact HTAP invariant.

---

### Pillar 3 (H3): HTAP CPU Admission Isolation & Complete `ScopedBlockingWait` Coverage

#### 2.5 Close All 4 Missing `ScopedBlockingWait` Sites (Strict Non-Nested Lock Order)
Wrap every remaining thread-blocking `cv.wait` on query/commit paths in `ScopedBlockingWait` (`src/common/blocking_wait_scope.hpp`), following two strict rules:
- **Fast pre-check**: always check `!pred()` BEFORE constructing `ScopedBlockingWait` so the uncontended fast path incurs zero `WorkerPool::mu_` traffic.
- **Zero lock nesting**: NEVER construct or destroy `ScopedBlockingWait` while holding an engine mutex (`group->done_mu`, `dag_mu`, `g->mu`, `req->mu`, `leader_mu_`), preventing any potential lock-order cycle with `WorkerPool::mu_`. Specifically, when already holding an engine mutex and `!pred()`, release the mutex (`lock.unlock()`), construct `ScopedBlockingWait`, re-lock (`lock.lock()`), re-check `!pred()`, call `cv.wait(...)`, release (`lock.unlock()`), exit `ScopedBlockingWait` scope, and re-lock (`lock.lock()`)!

The 4 sites:
1. `ParallelExecutor::RunParallel` (`src/execution/parallel_executor.cpp:340-341`): around `group->done_cv.wait(...)`.
2. `Pipeline::ExecuteParallel` streaming gather & idle drain (`src/execution/pipeline.cpp:2961, 3106-3110`): around `g->idle_cv.wait(...)` and `g->not_empty_cv.wait(...)` (using unlock -> `ScopedBlockingWait` -> relock -> wait around `g->mu`!).
3. `PipelineExecutor::RunStages` (`src/execution/pipeline.cpp:3628-3643`): around `dag_cv.wait(...)`.
4. `TxnManager::AcquireLeadershipOrWait` (`src/txn/txn_manager.cpp:420-422`) and `TxnManager::ExecuteDmlGroupBatch` `delay_us` sleep (`txn_manager.cpp:657-670`): around `req->cv.wait(...)` and `leader_wait_cv_.wait_until(...)`.

#### 2.6 `OlapAdmissionGate`, Nested-Pipeline Re-entrancy & Streaming Portal Burst Semantics
Add `OlapAdmissionGate` (`src/execution/olap_admission_gate.hpp`), owned by `Database` and wired via `ExecContext::olap_gate`:
- **Configuration (`DbConfig`)**:
  ```cpp
  // Maximum concurrent heavy analytical (OLAP) queries executing simultaneously
  // across all sessions (`0` = auto `max(1u, effective_worker_threads / 2u)`).
  uint32_t max_concurrent_olap_queries = 0;
  ```
- **Bounded Waiter Queue (Prevents `WorkerPool::max_threads_` Exhaustion)**:
  - `OlapAdmissionGate` also bounds queued waiters at `max_queued_waiters_ = std::max<uint32_t>(4u, max_worker_threads / 4u)` (configurable in tests).
  - If `active_ >= max_concurrent_` and `waiting_ >= max_queued_waiters_`, `Acquire()` immediately returns `Status::ResourceExhausted("53300: too many concurrent analytical queries queued")` instead of parking all `max_threads_` OS worker threads and starving `Priority::NORMAL` OLTP!
- **Deterministic OLAP Classification (`IsHeavyOlapPlan(const PhysicalPlanNode& root, uint64_t min_parallel_rows)`)**:
  - Propagates any enclosing constant `PhysicalLimit` (`limit + offset`) downward so a small-`LIMIT` query (`SELECT * FROM big_table LIMIT 5`) caps its effective row estimate and is **NOT** misclassified as Heavy OLAP.
  - Otherwise classifies as Heavy OLAP when **either**:
    1. Contains at least one `PhysicalSeqScan` / non-point `PhysicalIndexScan` / `PhysicalMultiIndexScan` whose effective `estimated_rows >= min_parallel_rows` (default `4096`), OR
    2. Contains a multi-table join/aggregate/window/sort/recursive-CTE with `root.estimated_cost >= 10000.0` AND effective `max_scan_estimated_rows >= 1024.0`.
  - Pure OLTP point lookups, single-row DML, small-table reads, `LIMIT N` top-rows probes, and metadata queries NEVER touch `OlapAdmissionGate` (zero lock/atomic overhead).
- **Zero Self-Deadlock on Nested Executions (`subquery_executor`, `dependent_join`, `cte`, `adaptive_join`, `bg_stages`)**:
  - Add `bool olap_slot_acquired = false;` to `ExecContext`, and fix `subquery_executor.cpp:414-441, 521-548` to copy `ExecContext uncorr_ctx = *ctx;` / `ExecContext row_ctx = *ctx;` instead of field-by-field construction so all `ExecContext` fields propagate cleanly.
  - Also maintain a `thread_local uint32_t tls_olap_slot_depth = 0;` (incremented while an `OlapAdmissionGuard` is held on the thread, and propagated via `exec_ctx->olap_slot_acquired = true` across `ParallelExecutor` helper workers and `bg_stages`).
  - When `exec_ctx->olap_slot_acquired || tls_olap_slot_depth > 0`, `OlapAdmissionGate::Acquire()` immediately returns an empty no-op guard — guaranteeing nested `PipelineExecutor::Execute()` / `Pipeline::Execute()` calls NEVER re-acquire a second slot or self-deadlock even when `max_concurrent_olap_queries == 1`!
- **Streaming Portal Burst Semantics (Never Held Across `PortalSuspended` Idle Think-Time)**:
  - `OlapAdmissionGuard` is **never** stored inside `StreamingQueryState` across suspended Asio returns!
  - For non-streaming execution (`PipelineExecutor::Execute` / `Pipeline::Execute`), the guard scopes the single execution call.
  - For streaming execution (`session_streaming.cpp`):
    - `OpenStreamingQuery` acquires `OlapAdmissionGuard` strictly around `ExecuteDependencies()` (materializing hash-build / sort / CTE dependency stages) and releases it before returning to Asio.
    - Each active chunk-pull burst (`FetchPortalWireBatch` / `FetchNextSimpleWireBatch`) acquires `OlapAdmissionGuard` for the burst if `stream_state.is_heavy_olap` is true, and releases it immediately before returning `suspended = true` (or EOF / error) to Asio.
- **Blocking & Cancellation-Safe Acquisition (`OlapAdmissionGate::Acquire`)**:
  - Fast path: under `mu_`, if `active_ < max_concurrent_`, `++active_` and return RAII `OlapAdmissionGuard`.
  - Contended path: verify `waiting_ < max_queued_waiters_` (else reject with `53300`), increment `waiting_`, unlock `mu_`, construct `ScopedBlockingWait`, re-lock `mu_`, wait in `10ms` slices checking `exec_ctx->CheckCancelled()` on every wake until `active_ < max_concurrent_` or cancelled, decrement `waiting_`, and on success increment `active_` and return `OlapAdmissionGuard`.
- **Coordinated `ParallelExecutor` DOP Scaling**:
  - `OlapAdmissionGate::RecommendedWorkerCap(uint32_t pool_threads)` computes `std::max<uint32_t>(1u, pool_threads / std::max<uint32_t>(1u, active_olap))` so concurrent OLAP queries share helper threads proportionally without oversubscribing CPU cores alongside OLTP.

---

### Pillar 4 (H4): Non-Blocking `Catalog` I/O & O(1) Reverse Foreign-Key Cache

#### 2.7 O(1) Reverse Foreign-Key Index Cache (`src/catalog/catalog.{hpp,cpp}`, `src/catalog/catalog_txn_overlay.cpp`)
- Add a committed reverse FK index map inside `Catalog` (guarded by `cache_mu_`):
  ```cpp
  struct ReverseFkEntry {
    uint32_t child_table_id = 0;
    ForeignKeyConstraintDef fk;
  };
  // Maps `parent_table_id -> deterministically sorted (child_table_id, fk_id)`
  // committed referencing foreign keys.
  std::unordered_map<uint32_t, std::vector<ReverseFkEntry>>
      referencing_fks_by_target_id_;
  ```
- Add private helpers `IndexTableForeignKeysLocked(const TableCatalogEntry&)` and `UnindexTableForeignKeysLocked(const TableCatalogEntry&)` plus `RebuildReverseFkIndexLocked()` called at the end of `Catalog::Load()`.
- Maintain `referencing_fks_by_target_id_` atomically at **every** committed table mutation site:
  - `Catalog::Load()` (`RebuildReverseFkIndexLocked()`).
  - `CreateTable` (index new table).
  - `DropTable` (unindex dropped table).
  - `AlterTable` add/drop FK (unindex old table, index updated table).
  - `ApplyTxnOverlayCommit` (`catalog_txn_overlay.cpp`): unindex old `tables_by_id_[tid]` FIRST for every entry in `upserted_tables`, stamp `fk.created_commit_ts = commit_ts` on `promoted`, then index the post-stamp `promoted` entry; also unindex every table in `deleted_table_ids`.
- Rewrite `Catalog::ListReferencingForeignKeys(uint32_t parent_table_id)`:
  - Acquire `shared_lock(cache_mu_)`.
  - **OLTP fast path (`viewer_ov == nullptr`)**: single hash lookup `referencing_fks_by_target_id_.find(parent_table_id)`. When absent, returns `{}` immediately in **O(1)** with zero `ListTables()` scan! When present, resolves only the referencing `child_table_id`s from `tables_by_id_` (already deterministically sorted by `(table_id, fk_id)`).
  - **Overlay path (`viewer_ov != nullptr`)**: starts from committed `referencing_fks_by_target_id_[parent_table_id]` (skipping table IDs present in `viewer_ov->state.deleted_table_ids` or `viewer_ov->state.upserted_tables`) and merges only `viewer_ov->state.upserted_tables`, preserving exact transactional-DDL visibility in O(referencing + staged tables).

#### 2.8 Lock-Free-I/O `Catalog::UpdateTableStats` (Stale-Stats / `TRUNCATE` Race Safe)
Add `mutable std::mutex stats_persist_mu_;` strictly **ABOVE** `cache_mu_` (`stats_persist_mu_ -> cache_mu_`; no method holding `cache_mu_` ever acquires `stats_persist_mu_`):
1. Acquire `std::lock_guard<std::mutex> persist_lock(stats_persist_mu_)`.
2. Under short `shared_lock(cache_mu_)`: look up table (viewer-aware), capture immutable `initial_tbl_ptr` AND `const uint64_t initial_stats_ver = stats_versions_[tid]` (default 0 if absent). Release `cache_mu_`.
3. **Outside `cache_mu_`**: run `ValidateAndNormalizeTableStats`, `SerializeTableStatsJson`, and `engine_->WriteBatch(&batch, sync_wal_)` — full WAL fsync runs with **ZERO lock on `cache_mu_`**!
4. Under short `unique_lock(cache_mu_)`: verify **both** `tables_by_id_[tid] == initial_tbl_ptr` AND `stats_versions_[tid] == initial_stats_ver` (detecting concurrent `DROP TABLE`, `TRUNCATE`, `ALTER TABLE`, or overlay `cleared_stats_table_ids`!).
   - If still matching: publish `stats_by_table_id_[tid]` and bump `stats_versions_[tid] = next_stats_version_++`.
   - If stale (table dropped, truncated, or altered concurrently while WAL write was in flight): do **NOT** overwrite `stats_by_table_id_`; release `cache_mu_` and delete the stale `cf_meta["stats:<tid>"]` key only if the table is no longer present or its persisted stats were cleared (for `TRUNCATE`/`ALTER`, re-syncing `cf_meta["stats:<tid>"]` with the current in-memory state under `stats_persist_mu_` prevents stale stats resurrection across restarts!).
   - Note: `TRUNCATE` / `DropTable` / `ApplyTxnOverlayCommit` stats-clear paths also increment `stats_versions_[tid]` under `unique_lock(cache_mu_)`, guaranteeing the version check catches every race cleanly.

#### 2.9 Lock-Free-Backfill `Catalog::CreateIndex` (Zero Duplicate `index_id`, Zero AB-BA Deadlock, Zero TOCTOU)
Keep the existing strict lock hierarchy `cache_mu_ -> [TxnManager Active Leader Role] -> meta_seq_persist_mu_` intact while removing the entire slow O(N) full-table backfill scan from `cache_mu_`:
1. **Phase 1 (microsecond `unique_lock(cache_mu_)`)**:
   - Validate table existence, index name uniqueness (`indexes_by_name_` & `RelationNameExistsLocked`), and key columns.
   - Capture immutable `old_table_ptr`.
   - Atomically allocate & advance `const uint32_t assigned_index_id = next_index_id_++;` (monotonic, never reused on abort — eliminates any duplicate `index_id` race with `CreateTable`, `CreateTableInTxn`, `CreateIndexInTxn`, or `AllocateIndexIdInTxn`).
   - Release `cache_mu_`.
2. **Phase 2 (ZERO `cache_mu_` held)**:
   - Run full-table MVCC backfill scan (`CollectIndexBackfillEntries`) using `TxnIterator(..., kOlapScanReadOptions)` (`fill_cache = false`, `auto_readahead = true`). All OLTP reads/writes and metadata lookups across all other tables run at full speed while OLTP Block Cache stays clean!
3. **Phase 3 (re-acquire `unique_lock(cache_mu_)` BEFORE `CommitExternalBatch`)**:
   - Re-verify `tables_by_id_[tid] == old_table_ptr` AND index/relation name uniqueness (`indexes_by_name_`, `RelationNameExistsLocked`). If concurrent DDL altered/dropped the table or claimed the index name, return an error cleanly BEFORE touching RocksDB (zero TOCTOU resurrection!).
   - Execute `txn_mgr->CommitExternalBatch(...)` (writing only the compact prepared batch) and publish `updated_ptr`, `indexes_by_name_`, and `ddl_epoch_` atomically under `unique_lock(cache_mu_)`.
   - Lock hierarchy remains strictly `cache_mu_ -> [TxnManager Active Leader Role] -> meta_seq_persist_mu_` (zero AB-BA deadlock with `DropTable`/`DropIndex`/`ApplyTxnOverlayCommit`).

#### 2.10 Per-Object Lock-Free-Catalog `AllocateRowId`, `NextVal` & `SetVal` (Zero Resurrection, Zero Out-of-Bounds `seq_val`)
Replace raw map values in `rowid_seqs_` and `seq_runtime_` with heap-stable per-object slots guarded strictly by `slot->mu`:
```cpp
struct RowIdSequenceSlot {
  std::mutex mu;
  bool dropped = false;
  int64_t next_id = 1;
  int64_t persisted_hwm = 0;
};

struct SequenceRuntimeSlot {
  std::mutex mu;
  bool dropped = false;
  SequenceCatalogEntry def;   // Authoritative bounds/increment/cycle; never read stale copy!
  SequenceRuntimeState rt;    // cur_val, is_called, persisted_hwm, persisted_is_called
};
```
**Strict Lock Hierarchy**: `cache_mu_ -> seq_mu_ -> slot->mu` (a strict DAG because `AllocateRowId` / `NextVal` / `SetVal` NEVER acquire `cache_mu_` or `seq_mu_` while holding `slot->mu`).

- **`AllocateRowId(table_id)`**:
  1. Under short `shared_lock(cache_mu_)`: if table is uncommitted in `viewer_ov`, advance overlay in-memory (no disk I/O) and return. Else verify `tables_by_id_.contains(table_id)` and fetch/create `std::shared_ptr<RowIdSequenceSlot>` under short `seq_mu_`.
  2. **Release `cache_mu_` and `seq_mu_`**!
  3. Lock strictly `slot->mu`: re-check `if (slot->dropped) return Status::NotFound(...)`; advance `slot->next_id` and persist 64-ID chunk rollover `engine_->WriteBatch(&batch, sync_wal_)` **without holding `cache_mu_` or blocking any other table's inserts**!
- **`NextVal(seq_id)` / `SetVal(seq_id)`**:
  1. Under short `shared_lock(cache_mu_)`: if sequence is staged in `viewer_ov`, update overlay runtime in-memory under `seq_mu_` and return. Else verify `sequences_by_id_.contains(seq_id)` and fetch/create `std::shared_ptr<SequenceRuntimeSlot>` (initialized with authoritative `def`) under short `seq_mu_`.
  2. **Release `cache_mu_` and `seq_mu_`**!
  3. Lock strictly `slot->mu`: re-check `if (slot->dropped) return Status::NotFound(...)`; validate/advance strictly against `slot->def` (`min_value`, `max_value`, `increment`, `cycle`) and `slot->rt`, and persist chunk rollover `engine_->WriteBatch(&batch, sync_wal_)` **without holding `cache_mu_` or blocking any other sequence**!
- **DDL Synchronization (`DropTable`, `DropSequence`, `AlterSequence`, `AlterSequenceInTxn`, `PrepareTxnOverlayCommit`, `ApplyTxnOverlayCommit`)**:
  - Because dynamic `nextval(col)` / `setval(expr, ...)` bypasses static sequence MDL, every DDL path that mutates or drops a table/sequence acquires `slot->mu` under `unique_lock(cache_mu_)` + `seq_mu_` atomically alongside its `cf_meta` write/delete:
    - `DropTable` / `DropSequence` / overlay `deleted_*`: sets `slot->dropped = true` under `slot->mu` **before** deleting `cf_meta["seq:rowid:<tid>"]` / `cf_meta["seq_val:<sid>"]`, and erases the map entry. Any concurrent `AllocateRowId`/`NextVal` waiting on `slot->mu` wakes up, sees `slot->dropped == true`, and aborts without writing to `cf_meta` (zero key resurrection!).
    - `AlterSequence` / `ApplyTxnOverlayCommit`: acquires `slot->mu`, updates `slot->def` and `slot->rt` atomically alongside the `cf_meta` update, guaranteeing `NextVal`/`SetVal` can never persist a `last_val` outside tightened `[min_value, max_value]` (zero `Catalog::Load()` bricking!).

---

## 3. Verification & Testing Strategy

1. **Unit Tests (`tests/unit/phase6_1_test.cpp`)**:
   - **H1**: Verify `RocksEngine::Open` wires explicit `block_cache_bytes` and `WriteBufferManager` across all CFs; verify `kOlapScanReadOptions` (`fill_cache = false`, `auto_readahead = true`) leaves `block_cache` usage unchanged during large `PhysicalSeqScan` / `ANALYZE` while OLTP `IndexScan` / `Get` / small `LIMIT` scans populate and hit the cache; verify `CliConfig` env-var registration passes `ValidateUnconsumedEnvVars`.
   - **H2**: Verify `ValidateTxnMvccWrites` uses `NewPointDataIterator()` (zero regression on duplicate-key `23505`, write-write `40001`, and barrier DDL commits); verify `MvccGcTest` & Phase 6.1 test confirm `0` wasted background compactions while a long snapshot pins `safe_gc_ts` during heavy OLTP updates AND deferred `DROP TABLE`, followed by immediate wakeup and deterministic tombstone reclamation on snapshot release; verify cooperative shutdown cancellation aborts cleanly.
   - **H3**: Verify `OlapAdmissionGate` caps concurrent heavy OLAP queries to `max_concurrent_olap_queries`, rejects excess burst past `max_queued_waiters` with `53300` without exhausting `WorkerPool::max_threads_`, releases `WorkerPool` compute slots via `ScopedBlockingWait` while waiting, honors `statement_timeout` / `CancelRequest`, does NOT self-deadlock on nested correlated/uncorrelated subqueries, CTEs, or `max_concurrent_olap_queries == 1`, does NOT hold slots across `PortalSuspended`, does NOT misclassify `SELECT * FROM big LIMIT 5`, and lets auto-commit OLTP complete with low latency during an OLAP storm.
   - **H4**: Verify `Catalog::ListReferencingForeignKeys` O(1) reverse-FK parity across `CREATE TABLE`, `ALTER TABLE ADD/DROP FK`, `DROP TABLE`, and transactional DDL overlays (including `created_commit_ts` stamping); verify concurrent OLTP metadata lookups / `AllocateRowId` / `NextVal` do NOT block during `Catalog::CreateIndex` backfill or `Catalog::UpdateTableStats` WAL writes; verify race safety between `UpdateTableStats` + `TRUNCATE`/`DROP`, `CreateIndex` + concurrent DDL, and `NextVal`/`AllocateRowId` + `DropSequence`/`AlterSequence`/`DropTable` (including reopen via `Catalog::Load()`).
2. **Integration Test (`tests/integration/phase6_1_integration_test.cpp`)**:
   - Mixed HTAP stress test: concurrent OLTP point-read + point-update + keyless-insert + sequence sessions running simultaneously alongside multi-table OLAP `SeqScan`/`HashJoin`/`Sort`, streaming `PortalSuspended` portals, `CREATE INDEX`, background `AUTO-ANALYZE`, and `GcLoop`, verifying exact results, zero deadlocks, zero memory leaks (`CurrentBytes() == 0`), and bounded OLTP latency.
3. **Live Wire E2E Test (`tests/e2e/test_phase6_1_htap_isolation.py`)**:
   - Start `rocksql-server` with explicit `--block-cache-bytes`, `--rocksdb-write-buffer-bytes`, and `--max-concurrent-olap-queries`, run concurrent `psycopg` OLAP storm + OLTP point-read/write connections + `CREATE INDEX` + `ANALYZE`, verifying OLTP remains responsive and all results are exact.
4. **Final Regression Gate**: `0` `dynamic_cast` in `pipeline.cpp`, `0` compiler warnings, `100%` non-E2E PASS, `100%` live wire E2E PASS.
