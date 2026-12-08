# Phase 8 Stage 8.1 Design Spec: Hierarchical `MemoryPool`, Unified `SpillEngine`, RocksDB I/O Isolation & Out-of-the-Box HTAP Governance

- **Date**: 2026-12-08
- **Status**: Completed
- **Parent Roadmap**: [2026-12-08-phase8-htap-dual-engine-roadmap.md](2026-12-08-phase8-htap-dual-engine-roadmap.md)
- **Targets**: `D1` (replace flat voluntary `MemoryManager` + duplicate `txn/spill_store` + unthrottled 30s exclusive full-DB GC + cache-polluting scans + disabled-by-default governance)
- **Predecessor**: Phase 7 Wave 5c (`8862a69`)
- **Successor**: Stage 8.2 (Unified Cooperative MLFQ Scheduler & Runtime Workload Demotion)

---

## 1. Intent, Goals, Non-Goals & Anti-Goals

### Intent
Phase 6–7 left RockSQL with four structural HTAP isolation failures that undermine OLTP tail-latency stability and memory safety under real mixed workloads:
1. **Flat, Voluntary Memory Governance (Disabled by Default)**: `MemoryManager` tracks three uncoordinated atomic buckets (`olap_spillable`, `oltp_shielded`, `non_spillable`) plus an external `TxnWriteMemoryCounter`. `TryReserveNonSpillable()` ignores other buckets (allowing `>2×` overshoot of `max_query_memory_bytes`), gives `OLTP_SHIELDED` only `64 KiB` shared grace while OLAP non-spillable buffers can consume 100% of the cap, leaves 9 operator/subsystem buffers completely untracked, locks RocksDB `BlockCache` in a rigid static 35% silo, and boots completely disabled (`max_query_memory_bytes = 0`, `total_memory_budget_bytes = 0`) in standalone `rocksql-server`.
2. **Duplicate Spill Engines & Unbounded Spill Disk**: `TempBlockManager` (`src/common/io/`) suffers from a global-mutex O(N) eviction scan, in-lock `raw_data` deep copy, zero live disk-usage accounting, zero `temp_file_limit`, and zero write I/O throttling — while `SortedSpillStore` / `UndoSpillLog` remain a separate raw-POSIX spill engine in `src/txn/spill_store.*` requiring 2 `check_layer_deps.py` allowlist hacks for `UpdatePlanBuffer` and `DmlTargetPkSet`.
3. **Destructive 30s Periodic Full-DB Compaction & Untuned RocksDB I/O**: `Database::RunVacuumBody("background")` calls `MvccGc::RunOnce` -> `RocksEngine::CompactData()`, issuing `exclusive_manual_compaction = true` full-keyspace `CompactRange(nullptr, nullptr)` sequentially across `cf_data`, `cf_index`, and `cf_meta` every 30 seconds under any active OLTP write load, with zero `rocksdb::RateLimiter`, `bytes_per_sync = 0`, `allow_stall = false` on `WriteBufferManager`, unscaled 64 MiB per-CF memtables on `cf_sys`/`cf_meta`, disabled high-priority index/filter caching, and no `prefix_extractor` on `cf_data`/`cf_index`.
4. **BlockCache Pollution Leaks & Invisible HTAP Telemetry**: `Transaction::Get`/`MultiGet`/`ForEachPrefixIncludingLatest` do not accept `ScanReadOptions`, leaving wide/parallel `IndexScan`, `MultiIndexScan`, non-covering OLAP `MultiGet`/BKA, all 9 DDL full scans, `FkEnforcer` scans, and AQE-2 fallback inner scans polluting RocksDB's shared BlockCache (`fill_cache = true`). Meanwhile all live HTAP snapshots are C++-only (zero SQL visibility), and 5 CLI11 range-checked env vars silently fall back to defaults on invalid input.

### Goals
1. **Clean-Slate Replacement (Zero Dual Logic)**: Delete `src/common/memory_manager.{hpp,cpp}`, `src/common/memory_accounting.hpp`, `src/common/io/temp_block_manager.{hpp,cpp}`, and `src/txn/spill_store.{hpp,cpp}` outright. Migrate 100% of callers onto **one** hierarchical `MemoryPool` system (`src/common/memory_pool.{hpp,cpp}`) and **one** unified `SpillEngine` (`src/common/io/spill_engine.{hpp,cpp}` + `src/common/io/sorted_spill_file.{hpp,cpp}`).
2. **Future-Ready Hierarchy for Stages 8.2 / 8.4 / 8.6**: Design `MemoryPool` with `QueryMemoryPool::ReparentToOlap()` (ready for Stage 8.2 runtime MLFQ demotion), `txn_write_pool` (ready for Stage 8.4 lock/commit buffers), and `columnar_cache_pool` (ready for Stage 8.6 `rocksql_columnar` PAX block cache).
3. **Close All 9 Untracked Memory Blind Spots & Elastic BlockCache Sharing**: Enforce memory reservations across every buffering operator/subsystem and coordinate `RocksEngine::SetBlockCacheCapacity()` elastically within `[min_oltp_cache, max_cache]` when `total_memory_budget_bytes > 0`.
4. **Two-Mode Smart GC & Rate-Limited RocksDB**: Eliminate periodic full-DB exclusive compaction, add `rocksdb::RateLimiter`, `bytes_per_sync`, high-priority index/filter caching, `WriteBufferManager(allow_stall = true)`, per-CF memtable sizing, and `FixedPrefixTransform` on `cf_data`/`cf_index`.
5. **Universal `ScanReadOptions` Closure**: Plumb `ScanReadOptions` through all `Transaction` read APIs and enforce `kOlapScanReadOptions` on every cold/wide analytical, DDL, FK, and AQE-2 fallback read.
6. **Out-of-the-Box CLI Governance & SQL Observability**: Enable safe default `total_memory_budget`, `idle_in_transaction_session_timeout`, `rocksdb_rate_limit_bytes_per_sec`, and `temp_file_limit` in `rocksql-server` CLI (while preserving `0` defaults on embedded `DbConfig{}` for deterministic unit tests); fix all CLI env-var validation gaps; expose 3 live SQL system views via `EngineTelemetryProvider`.

### Non-Goals
- **No scheduler/thread-pool redesign**: `WorkerPool`, `ParallelExecutor`, `OlapAdmissionGate`, and `OlapPlanClassifier` stay untouched until Stage 8.2.
- **No `PointExecutor` or wire-protocol buffering**: Deferred to Stage 8.3.
- **No `TxnManager` commit-pipeline rewrite or `LockManager` row-lock escalation**: Deferred to Stage 8.4 (`txn_write_pool` is created now and wired to `TxnWriteBuffer`, ready for Stage 8.4 lock/commit buffers).
- **No `TableStats` `shared_ptr` / SST random sampling rewrite**: Deferred to Stage 8.5 (Stage 8.1 only bounds and tracks `StatsAnalyzer`'s `distinct_keys` & reservoir memory).
- **No columnar PAX segment storage**: Deferred to Stage 8.6 (`columnar_cache_pool` is created as a zero-overhead tier pool on `RootMemoryPool` ready for Stage 8.6).

### Anti-Goals (Failure Conditions)
- Leaving legacy `MemoryManager`, `TempBlockManager`, or `txn/spill_store.hpp` aliases/wrappers behind alongside the new APIs.
- Introducing ambient `thread_local` allocator hooks or overriding global `operator new` (violates `A-G4`, breaks ASan/TSan & cross-thread `Portal` handoff).
- Breaking embedded unit test determinism by forcing non-zero memory/timeout defaults inside `DbConfig{}` default constructor instead of `CliConfig` / `rocksql-server` CLI.
- Introducing any CMake library cycle (must remain strictly 14 libraries, 0 SCCs, enforced by `scripts/check_layer_deps.py`).

---

## 2. Approaches Considered & Selected Approach

Two approaches were evaluated before writing this spec:

| Approach | Summary | Tradeoffs | Decision |
| :--- | :--- | :--- | :---: |
| **Approach X — Clean-Slate Replacement: Hierarchical `MemoryPool` + Unified `SpillEngine` + Two-Mode Smart GC** | Delete legacy `MemoryManager`/`MemoryTracker`/`TxnWriteMemoryCounter`, `TempBlockManager`, and `txn/spill_store.*`; build one tree-structured `MemoryPool` (with atomic root ceiling, `QueryMemoryPool::ReparentToOlap()`, `TrackedBuffer`, elastic `BlockCache` hook) and one `SpillEngine` (shared disk quota + write rate limiter + O(1) per-pool LRU + zero-copy eviction + migrated `SortedSpillFile`/`UndoSpillLog`). Migrate all callers in one sweep. | Touches ~45 existing caller files mechanically, but eliminates 100% of dual paths, solves cross-bucket `>2×` overshoot structurally, and provides native extension points for Stages 8.2, 8.4, and 8.6 without future rework. | **Selected** |
| **Approach Y — Conservative In-Place Patching of Flat `MemoryManager` + Relocating `SortedSpillStore`** | Keep 3-bucket `MemoryManager`/`MemoryTracker` signatures unchanged; patch `TryReserveNonSpillable`, add `TrackedAllocator`, and move `SortedSpillStore` to `common/io/`. | Fewer mechanical signature edits today, but flat 3-bucket counters cannot cleanly support dynamic query reparenting (8.2), lock/commit sub-pools (8.4), or columnar cache pool (8.6) without bolting on ad-hoc side counters. | Rejected |

**User-Approved CLI Defaults**:
- `rocksql-server` CLI defaults (overridable via CLI flags / env vars / `--config`, including `0` to disable; embedded `DbConfig{}` defaults stay `0`):
  - `total_memory_budget_bytes`: auto = `50%` of host physical RAM, clamped to `[512 MiB, 144 GiB]` (fallback `512 MiB` if host RAM query fails).
  - `idle_in_transaction_session_timeout_ms`: `300000` (5 minutes).
  - `rocksdb_rate_limit_bytes_per_sec`: `100 MiB/s` (`104857600`).
  - `temp_file_limit_bytes`: `4 GiB` (`4294967296`).

---

## 3. Detailed Architecture & Component Design

### 3.1 Hierarchical `MemoryPool` (`src/common/memory_pool.{hpp,cpp}`)

Replaces and deletes `src/common/memory_manager.{hpp,cpp}` and `src/common/memory_accounting.hpp`.

#### Pool Tree Topology
```text
RootMemoryPool (owned by Database; atomic global ceiling + elastic BlockCache hook)
 ├── oltp_pool            (MemoryPoolKind::OLTP_SHIELDED  — protected floor `oltp_shield_bytes`)
 │     └── QueryMemoryPool (per light/OLTP query; reparentable to olap_pool in Stage 8.2)
 │           └── OperatorMemoryPool (per operator / portal / subquery cache)
 ├── olap_pool            (MemoryPoolKind::OLAP_SPILLABLE — capped at `global_cap - oltp_shield_bytes`)
 │     └── QueryMemoryPool (per heavy OLAP query)
 │           ├── SpillableStageGroup (binds parallel coordinator + workers to 1 arbitration slot)
 │           └── OperatorMemoryPool (per operator / worker)
 ├── non_spillable_pool   (MemoryPoolKind::NON_SPILLABLE  — breakdown accounting for non-spillable buffers)
 ├── txn_write_pool       (MemoryPoolKind::TXN_WRITE      — live TxnWriteBuffer bytes; 8.4 lock/commit pools)
 └── columnar_cache_pool  (MemoryPoolKind::COLUMNAR_CACHE — reserved for Stage 8.6 PAX block cache)
```

#### Unified Reservation & Concurrency Invariants
- **Single Atomic Global Counter (Zero Cross-Bucket Overshoot Race)**:
  - `RootMemoryPool` holds:
    - `alignas(64) std::atomic<uint64_t> total_tracked_bytes_{0};` — exact sum across all 5 tier pools (`oltp + olap + non_spillable + txn_write + columnar_cache`).
    - Five `alignas(64) std::atomic<uint64_t>` per-tier breakdown counters (`oltp_bytes_`, `olap_bytes_`, `non_spillable_bytes_`, `txn_write_bytes_`, `columnar_cache_bytes_`).
    - `alignas(64) std::atomic<uint64_t> query_peak_bytes_{0};` — high-water mark of `QueryCurrentBytes() = oltp + olap + non_spillable`.
    - `alignas(64) std::atomic<uint32_t> active_spillable_groups_{0};` — active spillable operator stages.
  - **Reservation Rules** (when `global_limit_ > 0`; when `global_limit_ == 0`, `TryReserve*` always succeeds and updates counters):
    - Let `oltp_shield = oltp_shield_bytes_` (`min(global_limit_ / 4, 16 MiB)`), `olap_cap = global_limit_ - oltp_shield`.
    - **OLAP spillable / OLAP non-spillable (`MemoryClass::STANDARD`)**:
      - **Hard ceiling**: CAS loop on `total_tracked_bytes_` succeeds iff `cur_total + bytes <= olap_cap`. On success, `fetch_add` on the tier breakdown counter (`olap_bytes_` or `non_spillable_bytes_`). **Guarantee**: OLAP can NEVER exceed `olap_cap` and can NEVER encroach on `oltp_shield_bytes_`, even when mixing spillable and non-spillable allocations!
      - **Cooperative Spill Cushion *(Architect's Call — prevents spillable OLAP from starving small OLAP non-spillable buffers)***: `ComputeArbitratedBudget` / `ShouldSpill` for `STANDARD` spillable operators targets a **soft spillable ceiling of `85%` of `olap_cap`** (`olap_spill_soft_cap = olap_cap * 85 / 100`), reserving a `15%` cushion inside `olap_cap` for small non-spillable OLAP buffers (`QueryResultSink`, `RawRowArena`, `IndexScan` key batches) and spill I/O scratch buffers.
      - **Spill-Path Forward Progress *(Architect's Call — prevents self-OOM at spill trigger)***: `SpillStream` writer/reader `64 KiB` scratch buffers use unconditional `ForceReserve` (identical to `PinBlock`'s `<= 2` pinned-block forward-progress contract) so spilling can always make progress to free RAM while still accurately accounting for its bytes in `total_tracked_bytes_`. `ParallelGatherState` uses `TryReserveNonSpillable` for its pre-allocated ring chunks and **gracefully falls back to serial 1-chunk execution** if reservation fails under tight budgets instead of failing the query with `53200`.
    - **OLTP shielded (both spillable and non-spillable `MemoryClass::OLTP_SHIELDED`)**:
      - **Unified OLTP Shield Accounting *(Architect's Call)***: All `OLTP_SHIELDED` allocations (both spillable AND non-spillable `QueryResultSink` / `Portal` / `SubqueryExecCache` / `FkEnforcer`) charge `oltp_bytes_` (so `non_spillable_bytes_` strictly tracks OLAP non-spillable buffers, while `oltp_bytes_` tracks total OLTP shielded RAM).
      1. Fast path: CAS loop on `total_tracked_bytes_` succeeds if `cur_total + bytes <= global_limit_`, then `oltp_bytes_.fetch_add(bytes)`.
      2. Shield bypass path (when `cur_total + bytes > global_limit_`, e.g. because `txn_write_pool` or an active `ForceReserve` briefly pushed total up): CAS loop on `oltp_bytes_` succeeds iff `cur_oltp + bytes <= oltp_shield` (then `total_tracked_bytes_.fetch_add(bytes)`).
      - **Guarantee**: Concurrent `OLTP_SHIELDED` queries are guaranteed the **full `oltp_shield_bytes_` (up to 16 MiB)** with zero loophole past `oltp_shield_bytes_`!
    - **`txn_write_pool` (`TxnWriteBuffer`)**: `ForceReserve` / `Release` update both `txn_write_bytes_` and `total_tracked_bytes_`. `TxnWriteBuffer::EffectiveSpillThresholdBytes()` checks `root->TotalTrackedBytes() >= global_limit_ / 2` (tightening cooperatively under combined query + txn pressure, not `txn_write_bytes_` alone!).
    - **`QueryCurrentBytes()`**: returns `oltp_bytes_ + olap_bytes_ + non_spillable_bytes_` (strictly excludes `txn_write_bytes_` and `columnar_cache_bytes_` so existing `QueryCurrentBytes() == 0` idle-leak checks remain exact).
- **`QueryMemoryPool` Lifetime & Thread-Safe `ReparentToOlap()` *(Architect's Call — Stage 8.2 Hook)***:
  - Owned via `std::shared_ptr<QueryMemoryPool>` on `ExecContext::state` and retained across suspended `Portal` handoffs; non-query owners (`StatsAnalyzer`, DDL, unit tests) may construct `OperatorMemoryPool` directly against `RootMemoryPool*`.
  - Tracks per-query `spillable_used_` and `non_spillable_used_` separately and guards the one-time reparent transition with a `std::shared_mutex reparent_mu_` (child `OperatorMemoryPool::TryReserve`/`Release` acquire `std::shared_lock` — zero contention across parallel workers; `ReparentToOlap()` acquires `std::unique_lock`, atomically subtracts `spillable_used_ + non_spillable_used_` from `oltp_bytes_`, adds `spillable_used_` to `olap_bytes_` and `non_spillable_used_` to `non_spillable_bytes_` with `total_tracked_bytes_` unchanged, and flips `mem_class_` to `STANDARD` — 100% TSan-clean with zero counter drift/underflow).
- **`OperatorMemoryPool` (Replaces `MemoryTracker`)**:
  - Non-copyable, non-movable RAII pool bound to `RootMemoryPool*` (or `QueryMemoryPool*`), `work_mem_bytes`, `MemoryClass`, `is_spillable`, and optional `std::shared_ptr<SpillableStageGroup>`.
  - Methods: `TryReserve(bytes)`, `TryReserveNonSpillable(bytes)`, `Reserve(bytes)` (unconditional `ForceReserve` for forward-progress guarantees like `<= 2` pinned blocks), `Release(bytes)`, `TransferTo(OperatorMemoryPool& dst, uint64_t bytes)` (preserving `Portal::TakeChunks` zero-gap ownership transfer), `ShouldSpill(additional_bytes)`, `EffectiveWorkMemBytes()`, `RecordSpill(raw, disk, runs)`.
  - Automatically releases residual `used_bytes_` and unregisters from `SpillableStageGroup` on destruction.
- **RAII Enforced Allocation Primitives (`TrackedBuffer`)**:
  - Because RockSQL uses `Status`/`Result<T>` error propagation (never relying on `std::bad_alloc` exceptions in execution hot paths), `common/memory_pool.hpp` provides:
    - `TrackedByteBuffer`: RAII owned `uint8_t[]` buffer backed by `OperatorMemoryPool*` with `[[nodiscard]] Status Resize(size_t n)` / `[[nodiscard]] Status Reserve(size_t n)` / `Reset()` — automatically reserves via `TryReserveNonSpillable` (or `TryReserve` for spillable owners) before allocating and releases exact capacity on shrink/destroy.
    - `TrackedReservation`: lightweight RAII byte reservation guard (`ScopeGuard`-style) for containers holding variable structures (`std::vector<DataChunk>`, `FkEnforcer` rows, `StatsAnalyzer` sets) ensuring zero leak on early return/error.

#### Unified Budget Partitioning & Elastic `BlockCache` Sharing
When `total_memory_budget_bytes > 0` (let `B = total_memory_budget_bytes`, clamped to `[32 MiB, 144 GiB]` so `kMaxTotalMemoryBudgetBytes = 144 GiB` matches sub-ceilings cleanly with zero silent truncation):
- **Static Headroom (10% of `B`)**: Reserved for RocksDB table readers, pinned L0 index/filter blocks, OS/thread stacks, and small metadata structures (fixing the prior 100% over-allocation bug).
- **RocksDB `WriteBufferManager` (15% of `B`)**: `eff_wbm = clamp(15% of B, 4 MiB, 16 GiB)` (unless explicitly overridden by `--rocksdb-write-buffer-bytes`).
- **Elastic Shared Pool (75% of `B`)** split dynamically between RocksDB `BlockCache` and `RootMemoryPool`:
  - `min_oltp_block_cache = clamp(25% of B, 1 MiB, 64 GiB)` — hard floor protecting hot OLTP working set.
  - `max_block_cache = clamp(50% of B, min_oltp_block_cache, 64 GiB)` — expanded cache when query execution is idle.
  - `max_query_memory = clamp(50% of B, 4 MiB, 64 GiB)` — available to queries (`oltp_shield = min(25% of max_query_memory, 16 MiB)`).
  - Note: `min_oltp_block_cache (25%) + max_query_memory (50%) + WBM (15%) + headroom (10%) = 100%`!
  - **Initial Capacity & Override Precedence *(Architect's Call)***:
    - When `total_memory_budget_bytes > 0` and `--block-cache-bytes` is NOT explicitly set, `RocksEngine::Open` starts `BlockCache` at `max_block_cache` (`50%` of `B`, since queries are idle at boot) and elastically shrinks toward `min_oltp_block_cache` (`25%` of `B`) as queries consume RAM.
    - Explicit sub-budgets passed alongside an explicit `--total-memory-budget` must stay within `90%` of `B` (preserving the 10% static headroom). When `--block-cache-bytes` is explicit alongside `--total-memory-budget`, elasticity is disabled (`min_cache = max_cache = explicit_block_cache`) and unconfigured `max_query_memory` defaults to `clamp(90% of B - explicit_block_cache - eff_wbm, 4 MiB, 64 GiB)`.
    - In `rocksql-server` CLI, if a user explicitly passes any manual sub-budget flag (`--block-cache-bytes`, `--rocksdb-write-buffer-bytes`, or `--max-query-memory`) **without** passing `--total-memory-budget`, the auto `RAM/2` default is suppressed so standalone sub-budget flags are never rejected against an implicit host-RAM default. Bare `rocksql-server` (zero memory flags) activates the auto `50% RAM` unified budget.
    - `SHOW block_cache_bytes` (`POSTMASTER_RO`) reports the configured initial `block_cache_bytes`; live elastic capacity and bounds are reported by `pg_catalog.rocksql_storage_stats`.
- **Throttled Elastic Adjustment on `RootMemoryPool`**:
  - `RootMemoryPool::SetElasticCacheHook(min_cache, max_cache, total_shared_budget, resize_fn)` (wired by `Database::Open()` to `RocksEngine::SetBlockCacheCapacity`).
  - Triggered lazily inside `MaybeAdjustElasticCache()` on `Reserve`/`Release` **only when** `(now_ns - last_adjust_ns_.load(relaxed)) >= 100ms` AND `adjust_lock_.test_and_set(acquire)` succeeds (zero contention, zero background thread):
    - `query_used = total_tracked_bytes_.load(relaxed)`
    - `target_cache = clamp(total_shared_budget - query_used, min_cache, max_cache)`
    - Only invokes `resize_fn(target_cache)` if `|target_cache - current_cache| >= max(4 MiB, max_cache / 32)` (hysteresis prevents thrashing).

#### Closure of All 9 Untracked Memory Blind Spots
| # | Subsystem / File | Previous Blind Spot | Stage 8.1 Closure |
| :---: | :--- | :--- | :--- |
| 1 | `NestedLoopJoin` (`nested_loop_join.cpp:139,819`) | Build called unconditional `Reserve()`; `RIGHT`/`FULL` output buffered untracked `std::vector<DataChunk>` | Build uses `TryReserveNonSpillable()` (returning `53200` on OOM); `RIGHT`/`FULL` output stores rows in `TupleDataCollection` backed by `SpillEngine::SpillStream` (bounded & spillable) |
| 2 | `FkEnforcer` (`fk_enforcer.hpp:179`) | `child_checks_`, `parent_events_`, `deferred_no_action_`, `deleted_row_tokens_`, `matches` untracked | Own `OperatorMemoryPool` (`NON_SPILLABLE`) inside `FkEnforcer`; bill every appended staging/match entry via `TryReserveNonSpillable()`, failing cleanly with `53200` on unbounded cascade |
| 3 | `ParallelGatherState` (`parallel_gather.cpp:462`) | Up to 25 pre-allocated 1024-row `DataChunk`s untracked | Own `OperatorMemoryPool` (`NON_SPILLABLE`) on `ParallelGatherState`; reserve exact `EstimateChunkMemoryBytes` for slot chunks via `TryReserveNonSpillable()` (gracefully falling back to serial 1-chunk execution on reservation failure) and release on `Close()`/`~ParallelGatherState()` |
| 4 | `SpillStream` (`spill_engine.hpp`) | 64 KiB write/compress/read/frame scratch buffers untracked | Pass `OperatorMemoryPool*` into `SpillStream` writer & reader; back scratch buffers with `TrackedByteBuffer` using `ForceReserve` (guaranteeing spill forward progress while keeping total RAM accounted; released on `Close()`/`Reset()`) |
| 5 | `PhysicalSeqScan::RawRowArena` (`seq_scan.cpp:924`) | Up to 16 MiB/worker raw row arena untracked | Bind `RawRowArena` backing buffer to scan's `OperatorMemoryPool` via `TrackedByteBuffer`; shrink back to `<= 256 KiB` after oversized rows |
| 6 | `StatsAnalyzer` (`stats_analyzer.cpp:848`) | `acc.distinct_keys` stores 65,536 uncapped varlen strings & never clears when capped; 30K reservoirs untracked | Skip/hash oversized varlen (`> 1024 B`) for `distinct_keys` (using `XXH3_64bits` 8-byte hash instead of full string!), `distinct_keys.clear()` + shrink immediately when `distinct_capped = true`, and bill reservoir allocations against an `OperatorMemoryPool` |
| 7 | `MultiIndexScan` (`multi_index_scan.cpp:295`) | Silent fallthrough to unconditional `Reserve()` when `fallback_predicate_ == nullptr` | Remove silent bypass: spill excess PK bitmap keys into `SortedSpillFile` (via `SpillEngine`) when `fallback_predicate_ == nullptr`, or return `53200` if spill is unavailable |
| 8 | `HashJoin` skew (`hash_join_spill.cpp:235`) | Single-key skew partition unconditionally calls `Reserve()` past `max_query_memory_bytes` | Enforce `TryReserveNonSpillable()` on heavy-hitter skew build load (or slice skew build partition into bounded `work_mem` BNL sub-batches streaming probe per slice — zero OOM even on 100% single-key skew!) |
| 9 | `PhysicalIndexScan` key buffers (`index_scan.cpp:1464,2276`) | Large `point_keys_` / `batch_pk_keys_` vectors untracked | Bill `point_keys_` / `batch_pk_keys_` above `64 KiB` against `OperatorMemoryPool` via `TrackedReservation` |

---

### 3.2 Unified `SpillEngine` (`src/common/io/spill_engine.{hpp,cpp}` & `src/common/io/sorted_spill_file.{hpp,cpp}`)

Replaces and deletes `src/common/io/temp_block_manager.{hpp,cpp}` AND `src/txn/spill_store.{hpp,cpp}` (eliminating both the duplicate spill engine and the 2 `check_layer_deps.py` allowlist exemptions for `update_plan_buffer.hpp` and `dml_target_pk_set.cpp`).

#### Shared Disk Quota & I/O Write Rate Limiter
- `SpillEngine` owns `<data_dir>/tmp` and exposes two atomic primitives shared by **all three** spill views (Pin/Unpin blocks, `SpillStream`, `SortedSpillFile` / `UndoSpillLog`):
  1. **Live Disk Quota (`temp_file_limit`)**:
     - `alignas(64) std::atomic<uint64_t> live_disk_bytes_{0};`
     - `[[nodiscard]] Status TryReserveDiskBytes(uint64_t bytes) noexcept`: atomic CAS loop checking `cur + bytes <= max_disk_bytes_` (no-op when `max_disk_bytes_ == 0`). On violation, returns `Status::Error(SqlState::DISK_FULL, "temporary spill file limit exceeded")` (`53100`), guaranteeing runaway OLAP spills can NEVER exhaust the disk volume shared with RocksDB WAL.
     - `void ReleaseDiskBytes(uint64_t bytes) noexcept`: saturating subtraction called deterministically when any block file is unlinked, `SpillStream::Reset()` / `~SpillStream()` unlinks its file, `SortedSpillFile::CompactRuns()` swaps out old files or resets, or `UndoSpillLog::PopChunk()` truncates via `ftruncate()`.
     - Cumulative counters `total_spilled_bytes_disk_` and `total_spilled_bytes_raw_` remain separately tracked for historical throughput telemetry.
  2. **Token-Bucket Write Rate Limiter (`spill_io_limit_bytes_per_sec`)**:
     - `void ThrottleWrite(uint64_t bytes, const std::atomic<bool>* cancel_flag = nullptr) noexcept`: when `max_write_bytes_per_sec_ > 0`, refills tokens based on `steady_clock::now()` under a dedicated lightweight `rate_mu_` (never nested with `block_mu_`), and sleeps outside `rate_mu_` in `<= 10ms` cancellation-checked slices if tokens are negative. Prevents concurrent parallel Grace Hash Join / Sort spill streams from saturating NVMe write queues and degrading OLTP WAL `fsync` latency.

#### Pin/Unpin Block Store — O(1) Per-Pool Intrusive LRU & Zero-Copy Eviction
- **Data Structure**:
  - `ankerl::unordered_dense::map<SpillBlockId, std::unique_ptr<BlockEntry>> blocks_` (protected by `block_mu_`).
  - `ankerl::unordered_dense::map<OperatorMemoryPool*, IntrusiveLruList> unpinned_lru_by_pool_`: every unpinned resident `BlockEntry` carries `prev`/`next` raw pointers in its owner pool's doubly-linked LRU list.
  - `PinBlock`: unlinks `entry` from `unpinned_lru_by_pool_[pool]` in O(1); `UnpinBlock`: appends to LRU tail in O(1); `EvictOldestUnpinnedForPool(pool)`: pops LRU head in **O(1)** (eliminating the O(N) global map scan!).
- **Zero-Copy Out-of-Lock Eviction State Machine**:
  - Each `BlockEntry` has `enum class BlockState { RESIDENT, EVICTING, EVICTED, LOADING }`.
  - To evict `entry`:
    1. Under `block_mu_`: assert `pin_count == 0 && state == RESIDENT`, unlink from LRU, set `state = EVICTING`, **`std::vector<uint8_t> payload = std::move(entry->raw_data)`** (zero heap copy!), release `block_mu_`.
    2. Outside `block_mu_`: compress `payload` (`LZ4`/`ZSTD`), call `TryReserveDiskBytes(stored_len)`, call `ThrottleWrite(stored_len)`, write `.spill` file via `pwrite()`.
    3. Re-acquire `block_mu_`:
       - On success: set `state = EVICTED`, record `spill_path`/`disk_bytes`, release `raw_len` from `entry->pool`, notify any concurrent `PinBlock` waiter on `state_cv_`.
       - On error (e.g., `53100 disk_full`): restore `entry->raw_data = std::move(payload)`, set `state = RESIDENT`, re-link into LRU, notify `state_cv_`, return error.
  - If `PinBlock(id)` encounters `state == EVICTING` or `LOADING`, it waits briefly on `state_cv_` outside I/O until the transition finishes.

#### Unified Migration of `SpillStream` & `SortedSpillFile` / `UndoSpillLog`
- **`SpillStream`** (replaces `TempBlockStream` inside `src/common/io/spill_engine.{hpp,cpp}`): preserves the 9-byte framed header (`NONE`/`LZ4`/`ZSTD`), `NewReader()`, `NewRangeReader()`, now wired to `SpillEngine::TryReserveDiskBytes` / `ReleaseDiskBytes` / `ThrottleWrite` and `TrackedByteBuffer` scratch RAM.
- **`SortedSpillFile` & `UndoSpillLog`** (moved from `src/txn/spill_store.{hpp,cpp}` to `src/common/io/sorted_spill_file.{hpp,cpp}`): preserves the 64 KiB sparse anchor index, positional `pread()` `FindNewest()`/`Contains()`, and `SpillMergeCursor` K-Way merge, while accepting `SpillEngine*` so `TxnWriteBuffer`, `UpdatePlanBuffer`, `DmlTargetPkSet`, and `MultiIndexScan` all obey the exact same `temp_file_limit` and write throttle!
- `src/txn/spill_store.{hpp,cpp}` is **deleted**, and `TxnWriteBuffer` receives `SpillEngine*` from `Database`/`TxnManager`.

---

### 3.3 RocksDB Tuning, Rate Limiting & Two-Mode Smart GC (`src/storage/rocks_engine.*`, `src/txn/mvcc_gc.*`, `src/catalog/deferred_drop_queue.*`, `src/server/database.cpp`)

#### `RocksEngine::Open` HTAP Tuning
1. **I/O Rate Limiter & Smooth Page-Cache Sync**:
   - When `opts.rate_limit_bytes_per_sec > 0`, attach `db_options.rate_limiter.reset(rocksdb::NewGenericRateLimiter(opts.rate_limit_bytes_per_sec, /*refill_period_us=*/100'000, /*fairness=*/10, rocksdb::RateLimiter::Mode::kWritesOnly, /*auto_tuned=*/true))`. `auto_tuned = true` dynamically scales compaction write throughput down during quiet periods and caps bursts during heavy compaction so OLTP WAL `fsync` and point reads are protected.
   - Set `db_options.bytes_per_sync = 1ULL << 20` (1 MiB) and `db_options.wal_bytes_per_sync = 1ULL << 20` (1 MiB) to flush dirty pages incrementally rather than in multi-hundred-MB kernel stalls.
2. **High-Priority Index & Filter Block Cache Pool**:
   - Construct the shared cache via `rocksdb::LRUCacheOptions`:
     - `capacity = eff_block_cache_bytes`
     - `high_pri_pool_ratio = 0.25` (explicitly reserving 25% of LRU capacity for index & Bloom filter blocks; 75% for hot OLTP data blocks).
   - Set `cache_index_and_filter_blocks = true`, `cache_index_and_filter_blocks_with_high_priority = true`, and `pin_l0_filter_and_index_blocks_in_cache = true` on all 4 active CFs (`cf_data`, `cf_index`, `cf_meta`, `cf_sys`).
   - Expose `RocksEngine::SetBlockCacheCapacity(size_t new_capacity)` calling `impl_->block_cache->SetCapacity(new_capacity)` (thread-safe in RocksDB `ShardedCache`) for Stage 8.1's elastic cache coordination.
3. **Strict `WriteBufferManager` & Per-CF Memtable Sizing**:
   - Construct `WriteBufferManager(eff_write_buffer_bytes, /*cache=*/nullptr, /*allow_stall=*/true)` so write bursts cannot silently grow beyond the configured WBM budget.
   - Tune per-CF memtable budgets proportionally to `eff_write_buffer_bytes` (instead of inheriting 64 MiB on every CF):
     - `default` (unused sentinel): `write_buffer_size = 1 MiB`, `max_write_buffer_number = 2`.
     - `cf_sys` & `cf_meta`: `write_buffer_size = clamp(eff_write_buffer_bytes / 16, 1 MiB, 4 MiB)`, `max_write_buffer_number = 2`.
     - `cf_data` & `cf_index`: `write_buffer_size = clamp(eff_write_buffer_bytes / 4, 4 MiB, 64 MiB)`, `max_write_buffer_number = 4`.
   - Background job sizing: auto `eff_bg_jobs = clamp(hw, 4u, 8u)` (yielding `max_background_flushes = 2` on `>= 8`-core hosts while `rate_limiter` bounds disk I/O), and `db_options.max_subcompactions = clamp(eff_bg_jobs / 2u, 1u, 4u)`.
4. **Prefix Bloom Filters on `cf_data` & `cf_index` (Preserving Whole-Key Bloom)**:
   - `cf_data`: `prefix_extractor.reset(rocksdb::NewFixedPrefixTransform(6))` matching `[0x01][table_id: 4B BE][0x00]`; `whole_key_filtering = true`.
   - `cf_index`: `prefix_extractor.reset(rocksdb::NewFixedPrefixTransform(9))` matching `[0x02][table_id: 4B BE][index_id: 4B BE]`; `whole_key_filtering = true`.
   - **Iterator Correctness Contract (`RocksEngine::NewStorageIterator`) *(Architect's Call — handles `PrefixUpperBound` & `BACKWARD` scans cleanly)***:
     - Extend `RocksEngine::NewStorageIterator` with `ScanDirection direction = ScanDirection::FORWARD`.
     - Enable prefix-bloom mode (`read_opts.prefix_same_as_start = true`, `read_opts.total_order_seek = false`) **strictly when ALL three hold**:
       1. `direction == ScanDirection::FORWARD` (in RocksDB, `SeekToLast()` is incompatible with prefix mode, and `SeekForPrev(PrefixUpperBound)` hashes the incremented prefix — so `BACKWARD` scans always set `total_order_seek = true`), AND
       2. `lower_bound` has length `>= prefix_len` (`6` for `cf_data`, `9` for `cf_index`), AND
       3. `upper_bound` is non-empty AND either shares the exact same `prefix_len`-byte prefix as `lower_bound` **OR** equals `KeyCodec::PrefixUpperBound(lower_bound.substr(0, prefix_len))` (covering full-table `SeqScan`, full-index `IndexScan`, `ScanPrefix`, and FK table scans whose exclusive upper bound is `[0x01][tid][0x01]` / `[0x02][tid][iid+1]`).
     - Whenever an iterator is `ScanDirection::BACKWARD`, spans multiple prefixes, or has an unbounded end (e.g., `CatalogStore::LoadFromDisk`, `cf_meta` scans, cross-table recovery scans), explicitly set `read_opts.total_order_seek = true` and `read_opts.prefix_same_as_start = false`.
     - Note: RocksDB UDT strips the 8-byte timestamp before invoking `prefix_extractor->Transform()`, so prefix lengths `6` and `9` apply strictly to the logical key. Unit tests in `rocksql_storage_txn_tests` will verify forward + backward iteration, `Seek`, `SeekForPrev`, `Get`, and `MultiGet` across multiple tables/indexes with `prefix_extractor` enabled.
5. **Low-Overhead Live RocksDB Statistics**:
   - Attach `db_options.statistics = rocksdb::CreateDBStatistics()` with `set_stats_level(rocksdb::StatsLevel::kExceptDetailedTimers)` (avoids per-call clock syscalls while accurately counting `BLOCK_CACHE_HIT`, `BLOCK_CACHE_MISS`, `COMPACT_READ_BYTES`, `COMPACT_WRITE_BYTES`, `STALL_MICROS`).
   - Add `RocksEngine::GetStorageStats()` querying `statistics` + `DB::GetIntProperty` across active CFs (`rocksdb.num-files-at-level0`, `rocksdb.estimate-pending-compaction-bytes`, `rocksdb.actual-delayed-write-rate`, `rocksdb.is-write-stopped`, `rocksdb.total-sst-files-size`, `rocksdb.cur-size-all-mem-tables`).

#### Two-Mode Smart GC (Eliminating Periodic Full-DB Exclusive Compaction)
- **Upgrade `DeferredDropQueue::Reclaim(uint64_t safe_gc_ts)`**:
  - Change return type from `Result<size_t>` to `Result<ReclaimedDropResult>` containing `{size_t reclaimed_entries; std::vector<std::pair<std::string, std::string>> ranges;}` (the exact half-open `[start, end)` key ranges whose `DeleteRangeUdt` tombstones were committed).
- **Add Targeted Non-Exclusive Compaction on `RocksEngine`**:
  - `Status RocksEngine::CompactKeyRanges(std::span<const std::pair<std::string, std::string>> ranges, std::atomic<bool>* canceled)`:
    - Sets `compact_opts.exclusive_manual_compaction = false`, `compact_opts.bottommost_level_compaction = kForceOptimized`, `compact_opts.canceled = canceled`.
    - Routes each `[start, end)` strictly to its owning CF (`0x01 -> cf_data`, `0x02 -> cf_index`, `0x03 -> cf_meta`) and calls `CompactRange(compact_opts, cf, &start_slice, &end_slice)`.
  - Update `RocksEngine::CompactData(std::atomic<bool>* canceled)` (used **only** by explicit SQL `VACUUM`) to also use `exclusive_manual_compaction = false` so even manual `VACUUM` does not stall L0 flushes.
- **Upgrade `MvccGc` & `Database::RunVacuumBody(std::string_view trigger)`**:
  - **Background tick (`trigger == "background"`)**:
    1. Reclaim eligible deferred drops (`drop_ts <= safe_gc_ts`) -> capture `reclaimed_ranges`.
    2. Call `MvccGc::AdvanceWatermark(engine_.get(), gc_ts_low)` (`AdvanceFullHistoryTsLow` only — sub-millisecond, zero compaction I/O!).
    3. **ONLY if `!reclaimed_ranges.empty()`**: call `engine_->CompactKeyRanges(reclaimed_ranges, cancel_flag)`. **NEVER call `CompactData()` on periodic background ticks!** Live-table obsolete versions are pruned organically by RocksDB's normal rate-limited background compactions once `full_history_ts_low` advances.
  - **Explicit SQL `VACUUM` (`trigger == "vacuum"`)**:
    1. Reclaim eligible deferred drops.
    2. Advance `full_history_ts_low` AND run non-exclusive, rate-limited `CompactData(nullptr)` so explicit `VACUUM` retains deterministic space reclamation semantics expected by users and existing GC tests.

---

### 3.4 Universal `ScanReadOptions` Cache-Isolation Closure

- **Extend `RocksEngine` & `Transaction` Read Signatures**:
  - Add `ScanReadOptions read_opts = kOltpScanReadOptions` parameter to:
    - `RocksEngine::GetAtTimestamp(..., ScanReadOptions read_opts = kOltpScanReadOptions)`
    - `RocksEngine::MultiGetAtTimestamp(..., ScanReadOptions read_opts = kOltpScanReadOptions)`
    - `Transaction::Get(..., ScanReadOptions read_opts = kOltpScanReadOptions)`
    - `Transaction::MultiGet(..., ScanReadOptions read_opts = kOltpScanReadOptions)`
    - `Transaction::ForEachPrefixIncludingLatest(..., ScanReadOptions read_opts = kOltpScanReadOptions)`
  - In `RocksEngine::GetAtTimestamp` / `MultiGetAtTimestamp`: propagate `rocks_opts.fill_cache = read_opts.fill_cache;`.
- **Close Every Remaining Cache-Pollution Call Site**:
  1. `PhysicalIndexScan` (`index_scan.cpp:1825,2130,451,546,680`): compute `const ScanReadOptions scan_read_opts = (is_parallel || estimated_rows >= kColdScanCacheBypassRows) ? kOlapScanReadOptions : kOltpScanReadOptions;` and pass it to BOTH `ScanRange`/`ScanRangeNoSsi` AND non-covering `txn->MultiGet` base-row fetches!
  2. `PhysicalMultiIndexScan` (`multi_index_scan.cpp:257,553`): pass `kOlapScanReadOptions` to both index branch `ScanRange`s and `txn->MultiGet` when `estimated_rows >= kColdScanCacheBypassRows`.
  3. `AdaptiveInljProbeOp` (`adaptive_join.cpp:295`): add an explicit `std::optional<ScanReadOptions> read_opts_override` constructor parameter on `PhysicalSeqScan` and pass `kOlapScanReadOptions` unconditionally on AQE-2 fallback inner scans (so underestimated `inlj_plan_node_` never forces `fill_cache = true`).
  4. All 9 DDL full-table/full-index scans (`ddl_executor.cpp:1082,1109`; `alter_table_executor.cpp:660,830,854,1129,1251,1795,2637`): pass `kOlapScanReadOptions`.
  5. `FkEnforcer` (`fk_enforcer.cpp:457,598,664`): pass `kOlapScanReadOptions` on unindexed child full-table scans (`ForEachPrefixIncludingLatest` over table prefix), keeping `kOltpScanReadOptions` on indexed FK prefix probes.

---

### 3.5 Out-of-the-Box CLI Governance, Validator Fixes & SQL Telemetry

#### Config & CLI (`src/common/config.hpp`, `src/server/cli_config.cpp`, `src/server/database.cpp`, `src/server/guc_registry.cpp`)
- **New `DbConfig` Fields** (all default to `0` / disabled in `DbConfig{}` so embedded C++ unit tests stay deterministic):
  - `uint64_t rocksdb_rate_limit_bytes_per_sec = 0;` (`[0, 10 GiB/s]`)
  - `uint64_t temp_file_limit_bytes = 0;` (`[0, 1 TiB]`, `0` = unlimited)
  - `uint64_t spill_io_limit_bytes_per_sec = 0;` (`[0, 10 GiB/s]`, `0` = unlimited)
  - `SpillCompressionCodec default_spill_compression = SpillCompressionCodec::LZ4;`
  - Align `kMaxTotalMemoryBudgetBytes = 144 GiB` (matching `64 GiB max_block_cache + 16 GiB WBM + 64 GiB max_query_memory` with zero silent cap mismatch).
- **Standalone `rocksql-server` CLI Safe Defaults** (applied in `CliConfig` default initialization before parsing user args/env/config):
  - `total_memory_budget_bytes`: `DetectHostPhysicalMemoryBytes() / 2` clamped to `[512 MiB, 144 GiB]` (fallback `512 MiB`; user can still pass `--total-memory-budget=0` to explicitly disable).
  - `idle_in_transaction_session_timeout_ms`: `300000` (5 min; user can pass `0` to disable).
  - `rocksdb_rate_limit_bytes_per_sec`: `100 MiB/s` (`104857600`; `0` disables).
  - `temp_file_limit_bytes`: `4 GiB` (`4294967296`; `0` disables).
- **CLI Parsing Fixes**:
  - Register missing `DbConfig` fields in `cli_config.cpp`: `--parallel-query-threads`, `--max-parallel-workers-per-gather`, `--enable-runtime-filter`, `--spill-compression`, `--temp-file-limit`, `--spill-io-limit-bytes-per-sec`, `--rocksdb-rate-limit-bytes-per-sec`.
  - Add ALL range/member-checked CLI options into `ValidateUnconsumedEnvVars({...})`, including the 5 previously omitted ones (`opt_port`, `opt_log_level`, `opt_statement_timeout`, `opt_idle_in_txn_timeout`, `opt_lock_timeout`) plus all newly added options.
  - Fix `database_opened` startup log in `database.cpp:304-312` to log `normalized.*` HTAP parameters (resolved budget, elastic cache `[min, max]`, WBM, rate limit, `temp_file_limit`, background jobs, OLAP concurrency, auto-analyze interval).
- **`GucRegistry` `POSTMASTER_RO` `SHOW` Parameters**:
  - Add read-only `SHOW` entries for `block_cache_bytes`, `rocksdb_write_buffer_bytes`, `rocksdb_max_background_jobs`, `rocksdb_rate_limit_bytes_per_sec`, `temp_file_limit`, `spill_io_limit_bytes_per_sec`, `gc_interval_ms`, and `auto_analyze_interval_ms`.

#### Unified SQL Observability (`src/common/engine_telemetry.hpp`, `src/catalog/pg_catalog/live_tables.cpp`)
- **Zero-Cycle Layering**: Declare plain POD snapshot structs (`MemoryPoolSnapshotRow`, `StorageStatsSnapshot`, `SpillStatsSnapshot`) and abstract `EngineTelemetryProvider` interface in `src/common/engine_telemetry.hpp`. `Catalog` stores a non-owning `EngineTelemetryProvider*` (identical pattern to `SessionRegistry*`), implemented by `Database` and registered at `Database::Open()`.
- **Three Live `pg_catalog` Virtual Views** (registered in `RegisterLivePgCatalogTables`):
  1. `rocksql_memory_pools`: one row per tier pool (`root`, `oltp_shielded`, `olap_spillable`, `non_spillable`, `txn_write`, `columnar_cache`) with columns `(pool_name TEXT, used_bytes INT8, peak_bytes INT8, limit_bytes INT8, active_spillable_groups INT4, elastic_block_cache_bytes INT8)`.
  2. `rocksql_storage_stats`: single summary row with `(block_cache_capacity_bytes INT8, block_cache_min_bytes INT8, block_cache_max_bytes INT8, block_cache_usage_bytes INT8, block_cache_hits INT8, block_cache_misses INT8, write_buffer_capacity_bytes INT8, write_buffer_usage_bytes INT8, l0_file_count INT8, pending_compaction_bytes INT8, is_write_stopped BOOLEAN, delayed_write_rate_bps INT8, total_sst_bytes INT8, current_ts INT8, oldest_active_read_ts INT8, full_history_ts_low INT8, pending_deferred_drops INT8)`.
  3. `rocksql_spill_stats`: single summary row with `(active_blocks INT8, resident_blocks INT8, pinned_blocks INT8, resident_bytes INT8, live_disk_bytes INT8, max_disk_bytes INT8, total_spilled_bytes_disk INT8, total_spilled_bytes_raw INT8, eviction_count INT8, reload_count INT8, active_stream_files INT8, active_sorted_files INT8, write_rate_limit_bps INT8)`.
- Also add `OlapAdmissionGate::waiting_count()` getter and surface `olap_waiting_count` in `ResourceSchedulerSnapshot` (full scheduler SQL view arrives in Stage 8.2).

---

## 4. Layer Firewall, CMake & Module Impact

- **CMake Library DAG (`CMakeLists.txt`)**: Remains strictly 14 acyclic libraries (`0` SCCs):
  - `rocksql_common`: replaces `memory_manager.cpp` + `io/temp_block_manager.cpp` with `memory_pool.cpp` + `io/spill_engine.cpp` + `io/sorted_spill_file.cpp` (still keeping `lz4` and `zstd` `PRIVATE`).
  - `rocksql_txn`: deletes `spill_store.cpp`.
- **Compile Firewall (`scripts/check_layer_deps.py`) — New Rule `3a`**:
  - Ban any `#include` of retired headers (`common/memory_manager.hpp`, `common/memory_accounting.hpp`, `common/io/temp_block_manager.hpp`, `txn/spill_store.hpp`) across `src/` and `tests/`.
  - Delete the 2 legacy `txn/spill_store.hpp` allowlist entries (`update_plan_buffer.hpp`, `dml_target_pk_set.cpp`).
  - Extend `Rule 2w` unit-binary header isolation checks to include `rocksql_engine_unit_tests`.

---

## 5. What Is Left to the Builder

The builder has full freedom to choose:
- Exact internal helper names, private `.cpp` decompositions, and token-bucket math details (e.g., burst window sizing for `ThrottleWrite` within `<= 10ms` slices).
- Exact `IntrusiveLruList` implementation inside `spill_engine.cpp` and exact `NestedLoopJoin` `RIGHT`/`FULL` output streaming batch size.
- Exact `HashJoin` single-key skew fallback implementation choice between `TryReserveNonSpillable` fail-fast vs bounded BNL chunk slicing (either must strictly prevent unbounded `Reserve()` OOM past `global_limit_`).
- Ordering of mechanical caller migration commits (as long as no dual legacy path survives at stage completion).

---

## 6. Verification & Acceptance Criteria

1. **Build & Firewall**: `0` warnings under `-Wall -Wextra -Wpedantic` on `default`, `asan-ubsan`, and `tsan`; `python3 scripts/check_layer_deps.py` passes including Rule `3a` and `0` SCCs.
2. **Unit & Integration Tests (New + Migrated)**:
   - `MemoryPool` unit tests: unified atomic cap enforcement under concurrent threads (no `>1×` overshoot on `NON_SPILLABLE`), `OLTP_SHIELDED` reserving up to full `oltp_shield_bytes_` while OLAP hits `olap_cap`, `QueryMemoryPool::ReparentToOlap()`, `TrackedByteBuffer` RAII release, elastic `BlockCache::SetCapacity()` hysteresis under simulated pressure, and closure tests for all 9 previously untracked buffers (`NLJ` `RIGHT`/`FULL`, `FkEnforcer`, `ParallelGatherState`, `SpillStream`, `RawRowArena`, `StatsAnalyzer` wide varlen, `MultiIndexScan`, `HashJoin` skew, `IndexScan` keys).
   - `SpillEngine` unit tests: O(1) per-pool LRU eviction, concurrent `PinBlock` vs zero-copy `EvictBlock` race safety (under TSan), `temp_file_limit` returning `53100` across Pin/Unpin blocks + `SpillStream` + `SortedSpillFile` + `UndoSpillLog` with exact `live_disk_bytes_ == 0` on cleanup, and write rate-limiter pacing verification.
   - RocksDB & Smart GC tests: background `GcLoop` advances `full_history_ts_low` with **0 full-DB compactions** under active OLTP writes; `DeferredDropQueue` triggers targeted non-exclusive range compaction only for dropped ranges; `cf_data` (6B) and `cf_index` (9B) `FixedPrefixTransform` correctness for forward/backward scans, `Seek`, `SeekForPrev`, `MultiGet`, and cross-prefix `LoadFromDisk`; `RocksEngine::GetStorageStats()` non-zero block cache hit/miss counters.
   - Cache-bypass tests: wide/parallel `IndexScan`, `MultiIndexScan`, non-covering OLAP `MultiGet`, DDL rewrites, `FkEnforcer` unindexed scans, and AQE-2 fallback inner scan all run with `fill_cache = false` (verified via `RocksEngine::GetStorageStats()` block cache miss/fill behavior or perf stats).
   - CLI & SQL Observability tests: negative tests for all 5 previously omitted env vars + new flags; `rocksql-server` default memory budget & `idle_in_transaction_session_timeout` active out of the box (and overridable to `0`); SQL queries against `pg_catalog.rocksql_memory_pools`, `pg_catalog.rocksql_storage_stats`, `pg_catalog.rocksql_spill_stats`, and `SHOW` for all new `POSTMASTER_RO` GUCs.
3. **Full Regression & Sanitizer Gate**:
   - `100%` non-E2E unit, integration, and SLT suites PASS; `100%` live wire `e2e_pytest` PASS; `asan-ubsan` & `tsan` clean on `rocksql_storage_txn_tests`, `rocksql_execution_tests`, `rocksql_server_wire_tests`, and HTAP/memory/spill integration suites.

---

## 7. Verification Summary

- **Implementation Commits** (`main`):
  - `5baf4fb`: `feat(common): add hierarchical RootMemoryPool, QueryMemoryPool, and TrackedByteBuffer`
  - `7f80405`: `feat(common): add unified SpillEngine and migrate SortedSpillFile/UndoSpillLog`
  - `0697959`: `fix(common): finish OperatorMemoryPool updates before clearing EVICTING/LOADING state`
  - `ac7c26a`: `refactor: migrate engine to hierarchical MemoryPool and unified SpillEngine, deleting legacy managers`
  - `ba803b0`: `refactor(common): unwrap temporary inline coexistence namespaces`
  - `5a7f12b`: `fix(execution): bound NestedLoopJoin, ParallelGather, and skewed HashJoin memory`
  - `3c21f2a`: `fix(execution): enforce MemoryPool bounds in FkEnforcer, scans, and StatsAnalyzer`
  - `1b8341e`: `test(memory): add unit and integration coverage for memory blind spots`
  - `50f81be`: `fix(execution): reserve gather ring before handoff and refine skew slicing`
  - `1933cc0`: `fix(execution): tighten stats reservoir fallback, multi-index cursor, and index key tracking`
  - `2e22b98`: `test(memory): cover spilled gather fallback, BNL skew slicing, and stats/index bounds`
  - `fb9bcae`: `feat(storage): tune RocksDB rate limiter, high-pri cache, WBM stall, prefix bloom, and live stats`
  - `36c9e7f`: `feat(storage): decouple background GC watermark advancement from exclusive full-DB compaction`
  - `f57299a`: `feat(storage,execution): propagate ScanReadOptions across MultiGet, IndexScan, DDL, FK, and AQE-2`
  - `e785c88`: `feat(server): add unified elastic memory budget, CLI safe defaults, and read-only GUCs`
  - `eb830cf`: `feat(catalog,server): add EngineTelemetryProvider and three live pg_catalog views`
  - Completion commit (`HEAD`): `scripts/check_layer_deps.py` Rule `3a` (retired memory/spill firewall) + Rule `2w` (`rocksql_engine_unit_tests` zero `asio` isolation) + roadmap/spec ledger sync
- **Verification Gates**:
  - **Gate 1 (`python3 scripts/check_layer_deps.py`)**: PASS (`174` headers, `200` translation units under `src/`, Rules `2a`–`2z` & `3a` all OK, `0` module SCCs).
  - **Gate 2 (`default`)**: `cmake --build --preset default` (`0` warnings); `ctest --preset default -LE e2e --output-on-failure -j 4` **948/948 PASS** (`unit 651` = `storage_txn 149` + `execution 72` + `frontend_opt 76` + `server_wire 162` + `engine_unit 192`; `integration 277`; `slt 20`).
  - **Gate 3 (`e2e_pytest`)**: `.venv/bin/pytest tests/e2e/ -v` **102/102 PASS**.
  - **Gate 4 (`asan-ubsan`)**: `cmake --build --preset asan-ubsan` (`0` warnings); `ctest --preset asan-ubsan --output-on-failure -L "storage_txn|execution|server_wire" -j 4` **383/383 PASS** + `ctest --preset asan-ubsan --output-on-failure -L integration -R "Memory|Htap|Spill|Gc|ConcurrencyMdl|PgCatalog" -j 4` **72/72 PASS** (**455/455 PASS**, `0` ASan/UBSan errors, `0` leaks).
  - **Gate 5 (`tsan`)**: `cmake --build --preset tsan` (`0` warnings); `ctest --preset tsan --output-on-failure -L "storage_txn|execution|server_wire" -j 4` **383/383 PASS** + `ctest --preset tsan --output-on-failure -L integration -R "Memory|Htap|Spill|Gc|ConcurrencyMdl|PgCatalog" -j 4` **72/72 PASS** (**455/455 PASS**, `0` data races).
