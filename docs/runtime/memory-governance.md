# Hierarchical Memory Governance

RockSQL isolates latency-sensitive OLTP queries from memory-intensive analytical bursts and resident sidecar indexes through three coordinated mechanisms: a **12-enum / 10-row hierarchical `RootMemoryPool`** with elastic RocksDB `BlockCache` resizing, a unified disk-quota- and rate-limited **`SpillEngine`**, and RocksDB I/O isolation.

Related documentation:
- [Cooperative MLFQ Scheduler](./scheduler.md)
- [RocksDB Row Store](../storage/row-store.md)
- [Vectorized Execution Engine](../query/execution-engine.md)
- [Server Configuration](../operations/configuration.md)
- [Operational Runbooks](../operations/runbooks.md)

---

## 1. `RootMemoryPool` Tree (`src/runtime/memory_pool.{hpp,cpp}`)

Memory accounting is organized as a strict 3-level hierarchy backed by independently cache-line-aligned (`alignas(64)`) atomics to eliminate cross-core false sharing:

```text
  RootMemoryPool  (single atomic ceiling: total_tracked_bytes_ <= global_limit_)
   ├── OLTP_SHIELDED   (oltp_bytes_           — protected slice: oltp_shield_bytes_)
   │     └── QueryMemoryPool (reparentable -> STANDARD via ReparentToOlap())
   │           └── OperatorMemoryPool (per operator / portal / FK tracker)
   ├── OLAP_SPILLABLE  (olap_bytes_           — capped at olap_cap = global - shield)
   │     └── QueryMemoryPool
   │           ├── SpillableStageGroup (binds parallel stage workers to 1 slot)
   │           └── OperatorMemoryPool
   ├── NON_SPILLABLE   (non_spillable_bytes_  — OLAP non-spillable buffers)
   ├── TXN_WRITE       (txn_write_bytes_      — live TxnWriteBuffer resident RAM)
   ├── COLUMNAR_CACHE  (columnar_cache_bytes_ — PAX columnar segments & DeltaStore)
   ├── VECTOR_INDEX    (vector_index_bytes_   — HNSW graphs & VectorDeltaStore; sub-capped)
   ├── TEXT_INDEX      (text_index_bytes_     — BM25/Trigram segments & TextDeltaStore; sub-capped)
   ├── GRAPH_INDEX     (graph_index_bytes_    — CSR/CSC Format v2 segments & GraphDeltaStore; sub-capped)
   └── SPATIAL_INDEX   (spatial_index_bytes_  — Flat STR-Tree segments & SpatialDeltaStore; sub-capped)
```

### 1.1 Unified Atomic Ceiling, OLTP Shield & Sidecar Sub-Caps

- **Single Atomic Ceiling (`total_tracked_bytes_`)**: Every reservation across all 10 top-level pools (12 `MemoryPoolKind` enums including `QUERY` and `OPERATOR` child scopes) increments `total_tracked_bytes_` via CAS (or `ForceReserve` for forward-progress spill scratch / `TXN_WRITE`), preventing cross-tier overshoot races. On reservation, `total_tracked_bytes_` updates before the tier counter; on release, the tier counter decrements before `total_tracked_bytes_` using the exact saturating delta removed.
- **OLTP Shield (`oltp_shield_bytes_`)**: Computed in `Database::Open()` (`src/server/database.cpp`) as:
  $$\text{oltp\_shield} = \min\!\left(\left\lfloor\frac{\text{max\_query\_memory\_bytes}}{4}\right\rfloor,\ 16\ \text{MiB}\right)$$
  (`RootMemoryPool::kMaxOltpShieldReserveBytes = 16 MiB`, clamped `<= global_limit_ / 2`).
- **`MemoryClass::STANDARD` vs. `MemoryClass::OLTP_SHIELDED`**:
  - `STANDARD` (OLAP) allocations enforce `total_tracked_bytes_ + bytes <= olap_cap` where `olap_cap = global_limit_ - oltp_shield_bytes_`.
  - `OLTP_SHIELDED` allocations serialize fast-path vs. shield-bypass checks under `oltp_reserve_mu_`: they succeed whenever `total_tracked_bytes_ + bytes <= global_limit_`, **or** via shield bypass whenever `oltp_bytes_ + bytes <= oltp_shield_bytes_`—guaranteeing short OLTP queries never OOM even if OLAP or `TXN_WRITE` bursts saturate `olap_cap`.
  - Per-operator OLTP protected floor: `kMaxOltpProtectedFloorBytes = 512 KiB`, bounded by `min(work_mem_bytes, max(64 KiB, oltp_shield_bytes_))`.
- **Sidecar Index Sub-Caps (`VECTOR_INDEX`, `TEXT_INDEX`, `GRAPH_INDEX` & `SPATIAL_INDEX`)**: When `max_query_memory_bytes > 0` and no explicit per-index budget is set, `VectorIndexLimitBytes()`, `TextIndexLimitBytes()`, `GraphIndexLimitBytes()` (overridable via `--graph-index-memory-limit` / `ROCKSQL_GRAPH_INDEX_MEMORY_LIMIT`), and `SpatialIndexLimitBytes()` (overridable via `--spatial-index-memory-limit` / `ROCKSQL_SPATIAL_INDEX_MEMORY_LIMIT`) each default to `25%` of `OlapCapBytes()` so resident HNSW, BM25/Trigram, CSR/CSC graph, and STR-Tree spatial indexes never starve OLAP spillable operators or `OLTP_SHIELDED`. All four tiers are excluded from `QueryCurrentBytes()` and included in `ComputeArbitratedBudget()`'s `non_spill_pressure`. Under pressure, `src/runtime/sidecar_residency.{hpp,cpp}` drives LRU eviction (`READY -> EVICTED`) with anti-thrash protection and single-flight cold disk reload (`EVICTED -> RELOADING -> READY`) uniformly across all four secondary managers inheriting `SidecarIndexManagerBase`.

### 1.2 Runtime Demotion (`ReparentToOlap()`) & `SpillableStageGroup`

- **`QueryMemoryPool::ReparentToOlap()` Concurrency Protocol**: Every query starts in `L0_OLTP` with `MemoryClass::OLTP_SHIELDED`. When `QueryExecutionBudget` demotes the query out of `L0_OLTP`, `ReparentToOlap()` takes `unique_lock(reparent_mu_)`, transfers `spillable_used_` and `non_spillable_used_` atomically out of `oltp_bytes_` into `olap_bytes_` and `non_spillable_bytes_` (subtracting before adding so `TotalTrackedBytes()` never spikes), and stores `mem_class_ = STANDARD` (`release`). Child `OperatorMemoryPool` operations take `shared_lock(reparent_mu_)` so sibling parallel workers never split-charge across tiers.
- **`SpillableStageGroup` (Lock-Free CAS + `0 <-> 1` Edge Mutex)**: Parallel operators share one `SpillableStageGroup` so a parallel hash-join or sort stage occupies **one** arbitration slot in `active_spillable_groups_` rather than multiplying its fair share by worker count. Steady-state activations/deactivations run lock-free via CAS; only `0 <-> 1` boundary transitions acquire `edge_mu`.

### 1.3 Cooperative Spill Arbitration (85% Cushion, `64 KiB` Floor & Fast-Path Polling)

`RootMemoryPool::ComputeArbitratedBudget(work_mem_bytes, self_used_bytes, cls)` dynamically tightens spillable operator budgets under concurrency:
- **85% Soft Cushion & Precomputed `olap_soft_cap_`**: For `STANDARD`, `eff_cap = floor(olap_cap * 85 / 100)` (precomputed once in the constructor with exact overflow-safe integer arithmetic), reserving 15% headroom inside `olap_cap` for small non-spillable buffers and spill I/O scratch.
- **Pressure Accounting**: `pool = max(0, eff_cap - pool_pressure)`, where `pool_pressure = non_spillable + txn_write + columnar_cache + vector_index + text_index + graph_index + spatial_index` (+ `oltp_used` for `STANDARD`).
- **Elastic Fair Share**: For `N = max(1, active_spillable_groups_)`: when `N == 1`, `clamp(pool, eff_floor, work_mem_bytes)`; when `N >= 2`, `fair_share = clamp(pool / N, eff_floor, work_mem_bytes)` with elastic burst up to `pool / 2` while `total_used < eff_cap / 2`.
- **Minimum Arbitrated Floor**: `kMinArbitratedWorkMemBytes = 64 KiB` (`STANDARD`) or `OltpProtectedFloor(work_mem_bytes)` up to `512 KiB` (`OLTP_SHIELDED`), preventing 1-row spill thrash.
- **Growth-Gated & Strided Polling (`kSpillCheckStride = 256`)**: `TupleDataCollection::NextDataBlockGrowthBytes()` feeds `NextNewGroupGrowthBytes` (`HashAgg`) and `NextJoinBuildGrowthBytes` (`HashJoin`). Inner loops gate pre-insert `ShouldSpill(growth)` calls on `(growth > 0 || (counter & 255) == 0)` and post-insert checks on `UsedBytes() != used_before`.
- **RAII Containers**: `TrackedByteBuffer` and `TrackedReservation` return SQLSTATE `53200` (`OUT_OF_MEMORY`) with zero exceptions. `OperatorMemoryPool` is non-copyable/non-movable and MUST always be declared **before** its child containers.

### 1.4 Unified `--total-memory-budget` Partitioning & Elastic `BlockCache`

When `--total-memory-budget` (`T`, range `[32 MiB, 144 GiB]`) is set, `Database::Open()` partitions RAM automatically:

```text
  --total-memory-budget (T)
  ├── 10%  Static OS / Engine Overhead Headroom
  ├── 15%  RocksDB WriteBufferManager (clamped [4 MiB, 16 GiB], unless explicit)
  └── 75%  Elastic Shared Pool (usable_budget - write_buffer, capped at 75% of T)
            ├── RocksDB BlockCache:  [min = 25% of T,  max = 50% of T]  (starts at max)
            └── RootMemoryPool:      max_query_memory = min(clamp(50% of T, 4 MiB, 64 GiB),
                                                            remaining - block_cache_min)
                                     with oltp_shield = min(max_query_memory / 4, 16 MiB)
                                     and auto work_mem = floor_1MiB(clamp(max_query_memory / 16, 4 MiB, 64 MiB))
```

When `block_cache_bytes` is not fixed explicitly, `RootMemoryPool::MaybeAdjustElasticCache()` adjusts `RocksEngine::SetBlockCacheCapacity()` dynamically:
- Lock-free skip if `< 100 ms` elapsed since `last_adjust_ns_` or if `adjust_lock_` (`std::atomic_flag`) is contended.
- Computes `target = clamp(shared_budget - total_tracked_bytes_, min_cache, max_cache)` and resizes only when $|\text{target} - \text{cur\_cache}| \ge \max(4\ \text{MiB}, \lfloor\text{max\_cache} / 32\rfloor)$, preventing resize thrashing.

---

## 2. Unified `SpillEngine`, Single-FD Partitioned Spill & `SortedSpillFile`

All temporary spill I/O across all six Grace-Hash partitioned spill operators (`HashAgg`, `HashJoin`, `Distinct`, `SetOp`, `RecursiveUnion`, `StreamAgg`), single-stream / block-store operators (`Sort`, `Window`, `CTE`), `TxnWriteBuffer`, and `ALTER TABLE` PK rewrites flows through `SpillEngine` (`src/runtime/spill_engine.{hpp,cpp}`) and `SortedSpillFile` (`src/runtime/sorted_spill_file.{hpp,cpp}`).

### 2.1 Zero-Copy Block State Machine & Per-Pool O(1) Intrusive LRU

`SpillEngine` manages pin/unpin spill blocks (`SpillBlockId`) with strict lock separation (`block_mu_` and `rate_mu_` are never nested; `OperatorMemoryPool` is always called outside `block_mu_`):
- **Per-Pool O(1) Intrusive LRU**: `unpinned_lru_by_pool_[OperatorMemoryPool*]` evicts strictly from the requesting pool in `O(1)` without scanning other queries' budgets.
- **Zero-Copy `BlockState` Machine**: `RESIDENT -> EVICTING -> EVICTED -> LOADING -> RESIDENT`. Raw payload vectors are moved out under `block_mu_`, compressed/throttled/written via `::pwrite` strictly outside `block_mu_`, and moved cleanly back into `RESIDENT` on `53100 DISK_FULL` or I/O failure with zero copies or data loss.

### 2.2 Framed `SpillStream`, `SortedSpillFile` & `UndoSpillLog`

- **Zero-`stat` `OpenUniqueSpillFile`**: Issues `::open(O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600)` directly, calling `fs::create_directories()` only on `ENOENT`.
- **9-Byte Preframed `SpillStream` (`EncodePreframedBlock`)**: `[codec_flag: 1B (0x00=raw, 0x01=LZ4, 0x02=ZSTD)][raw_len: 4B LE][stored_len: 4B LE][payload]` (`kMaxFrameRawBytes = 256 MiB`) emitted in **one** `::pwrite()` syscall using a persistent `TrackedByteBuffer comp_buf_` (shrunk back after oversized frames so multi-MiB frames never stay pinned).
- **`SortedSpillFile` & `SpillMergeCursor`**: Appends immutable ascending-key runs with one `SparseIndexEntry` per `64 KiB`, concurrent positional `pread()` `RunCursor`s, K-Way `SpillMergeCursor`, and automatic K-Way `CompactRuns()` at 16 runs.
- **`UndoSpillLog`**: Chunked LIFO savepoint undo log using `pwrite()`/`pread()` + `ftruncate()` on `PopChunk()` so `ROLLBACK TO SAVEPOINT` reclaims disk space immediately.

### 2.3 Unified Single-FD Partitioned Spill (`SpillBackingFile`, `SpillPartitionHandle`, `PartitionedSpillWriter`)

All six Grace-Hash partitioned spill operators multiplex all `P` logical partitions onto **1 lazy OS file** per worker/level (`src/runtime/spill_engine.{hpp,cpp}`, `src/execution/spill_partition_set.hpp`):

```text
  Worker / Stage PartitionedSpillWriter(s)          Ref-Counted Backing File
  ┌─────────────────────────────────────────┐       ┌─────────────────────────────────┐
  │ Slot 0: [16 KiB write_buf | comp_buf] ──┼──┐    │ SpillBackingFile (shared_ptr)   │
  │ Slot 1: [16 KiB write_buf | comp_buf] ──┼──┼───▶│  • 1 lazy OS fd (0 if unused)   │
  │  ...    (disjoint slots; parallel       │  │    │  • encode + quota + throttle    │
  │          EncodePreframedBlock outside   │  │    │    OUTSIDE write_mu_            │
  │          write_mu_)                     │  │    │  • 1 pwrite() -> Extent{off,    │
  │ Slot P-1: [16 KiB write_buf | comp_buf]─┼──┘    │    disk_bytes, raw_bytes}       │
  └──────────────────┬──────────────────────┘       └────────────────▲────────────────┘
                     │ TakePartition(p) (O(1) move)                  │ shared_ptr ref
                     ▼                                               │ (pread lock-free)
  SpillPartitionHandle (per logical partition p)    SpillPartitionHandle::Reader
  ┌─────────────────────────────────────────┐       ┌─────────────────────────────────┐
  │ segments_: [ {file_w0, extents[]},      │──────▶│ Retains snapshot of segments_   │
  │              {file_w1, extents[]}, ... ]│       │ 1 positional pread() per extent │
  │ O(1) Append(other&&) coalesces same file│       │ Zero-copy raw via using_raw_buf_│
  └─────────────────────────────────────────┘       └─────────────────────────────────┘
```

- `SpillPartitionHandle::Append(other&&)` combines parallel worker partitions in $O(1)$ with zero decompression/re-compression.
- `SpillPartitionHandle::Reader` issues 1 positional `::pread()` per `SpillBlockExtent`, validating every frame bound and reading uncompressed frames zero-copy.
- `~SpillBackingFile()` closes/unlinks `fd_` and releases `total_disk_bytes_` atomically once the last writer, handle, and reader drop.

### 2.4 Disk Quota (`53100`), Throttling & Crash Cleanup

- **Spill Codec Control (`spill_compression`)**: Controlled via `SET spill_compression = 'lz4' | 'zstd' | 'none'` (CLI `--spill-compression`); see `CHANGELOG.md` for the removed `0.1.0` boolean toggle.
- **Global Disk Quota (`temp_file_limit_bytes`)**: Enforced atomically against `live_disk_bytes_` (CLI default `4 GiB`, range `[0, 1 TiB]`, `53100 DISK_FULL` on breach).
- **Token-Bucket Throttling (`spill_io_limit_bytes_per_sec`)**: Caps burst accumulation at `max(64 KiB, rate * 0.1)` and sleeps strictly outside `rate_mu_` in `<= 10 ms` cancel-checked slices.
- **Crash Cleanup (`CleanupStaleSpillFiles`)**: `Database::Open()` sweeps orphaned `*.spill` files in `<data_dir>/tmp` strictly after RocksDB acquires its exclusive directory `LOCK`.

---

## 3. Storage & RocksDB I/O Isolation

- **Scan Cache Bypass (`ScanReadOptions`)**: `kOltpScanReadOptions` (`fill_cache = true`) keeps hot point lookups resident, while `kOlapScanReadOptions` (`fill_cache = false, auto_readahead = true`) isolates cold sequential OLAP scans, MLFQ-demoted queries, `ANALYZE`, bulk DML validation (`>= 1000` keys), and sidecar backfills.
- **High-Priority Index/Filter Pool & Independent `WriteBufferManager`**: 25% of LRU BlockCache is reserved for index/Bloom blocks; `WriteBufferManager` (`cache = nullptr, allow_stall = true`, default `64 MiB`) prevents write bursts from evicting hot read blocks.
- **Auto-Tuned Compaction Rate Limiting**: `rocksdb_rate_limit_bytes_per_sec` (CLI default `100 MiB/s`) throttles background flush/compaction writes without slowing foreground WAL writes.

---

## 4. Telemetry Views

Live memory, spill, and storage governance metrics are exposed lock-free via:
- `pg_catalog.rocksql_memory_pools` (10 rows: `root`, `oltp_shielded`, `olap_spillable`, `non_spillable`, `txn_write`, `columnar_cache`, `vector_index`, `text_index`, `graph_index`, `spatial_index`; 12 `MemoryPoolKind` enums including `QUERY` and `OPERATOR`)
- `pg_catalog.rocksql_spill_stats` (1 row: live blocks, disk usage, quota, evictions, reloads, write rate)
- `pg_catalog.rocksql_storage_stats` (1 row: elastic BlockCache bounds/hits/misses, WBM, L0 files, compaction backlog, write stalls, MVCC GC lag)

See [Observability](../operations/observability.md) for full column schemas and [Operational Runbooks](../operations/runbooks.md) for memory and spill tuning playbooks.
