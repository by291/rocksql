# HTAP Resource Governance & Cooperative Scheduling

RockSQL runs latency-sensitive OLTP transactions and memory-/CPU-intensive OLAP analytical queries concurrently inside one process without letting analytical bursts starve OLTP latency or trigger OOM kills. Isolation is enforced across four coordinated layers: a 5-tier hierarchical memory pool with elastic RocksDB BlockCache resizing, a unified disk-quota- and rate-limited spill engine, storage I/O isolation, and a single core-aligned 4-tier cooperative MLFQ scheduler with elastic blocking wait compensation.

> **Related Documents:** [Architecture](architecture.md) · [Storage Engine](storage-engine.md) · [Columnar Engine](columnar-engine.md) · [Transactions & Concurrency](transactions-and-concurrency.md) · [Execution Engine](execution-engine.md) · [Operations & Observability](operations-and-observability.md)

---

## 1. Hierarchical Memory Governance (`RootMemoryPool` / `QueryMemoryPool` / `OperatorMemoryPool`)

Memory accounting is organized as a strict 3-level tree (`src/runtime/memory_pool.hpp`, `src/runtime/memory_pool.cpp`) backed by independently cache-line-aligned (`alignas(64)`) atomics to eliminate false sharing:

```
  RootMemoryPool  (single atomic ceiling: total_tracked_bytes_ <= global_limit_)
   ├── OLTP_SHIELDED   (oltp_bytes_          — protected slice: oltp_shield_bytes_)
   │     └── QueryMemoryPool (reparentable -> STANDARD via ReparentToOlap())
   │           └── OperatorMemoryPool (per operator / portal / FK tracker)
   ├── OLAP_SPILLABLE  (olap_bytes_          — capped at olap_cap = global - shield)
   │     └── QueryMemoryPool
   │           ├── SpillableStageGroup (binds parallel stage workers to 1 slot)
   │           └── OperatorMemoryPool
   ├── NON_SPILLABLE   (non_spillable_bytes_ — OLAP non-spillable buffers)
   ├── TXN_WRITE       (txn_write_bytes_     — live TxnWriteBuffer resident RAM)
   └── COLUMNAR_CACHE  (columnar_cache_bytes_— columnar PAX block cache tier)
```

### 1.1 Unified Atomic Ceiling & OLTP Memory Shield

- **Single Atomic Ceiling (`total_tracked_bytes_`)**: Every reservation across all 7 tiers (`oltp_shielded`, `olap_spillable`, `non_spillable`, `txn_write`, `columnar_cache`, `vector_index`, `text_index`) increments `total_tracked_bytes_` via CAS (or `ForceReserve` for forward-progress scratch / `TXN_WRITE`), preventing cross-tier non-spillable overshoot races. On reservation, `total_tracked_bytes_` is updated before the tier counter; on release, the tier counter is decremented before `total_tracked_bytes_` using the exact saturating delta removed.
- **OLTP Shield (`oltp_shield_bytes_`)**: Computed in `Database::Open()` (`src/server/database.cpp`) as:
  $$\text{oltp\_shield} = \min\!\left(\left\lfloor\frac{\text{max\_query\_memory\_bytes}}{4}\right\rfloor,\ 16\ \text{MiB}\right)$$
  (`RootMemoryPool::kMaxOltpShieldReserveBytes = 16 MiB`, further clamped to `<= global_limit_ / 2`).
- **`MemoryClass::STANDARD` vs. `MemoryClass::OLTP_SHIELDED`**:
  - `STANDARD` (OLAP) allocations enforce `total_tracked_bytes_ + bytes <= olap_cap` where `olap_cap = global_limit_ - oltp_shield_bytes_`.
  - `OLTP_SHIELDED` allocations serialize fast-path vs. shield-bypass checks under `oltp_reserve_mu_`: they succeed whenever `total_tracked_bytes_ + bytes <= global_limit_`, **or** via shield bypass whenever `oltp_bytes_ + bytes <= oltp_shield_bytes_`—guaranteeing short OLTP queries never OOM even if OLAP or `TXN_WRITE` bursts saturate `olap_cap`.
  - Per-operator OLTP protected floor: `kMaxOltpProtectedFloorBytes = 512 KiB`, bounded by `min(work_mem_bytes, max(64 KiB, oltp_shield_bytes_))`.

### 1.2 Runtime Demotion (`ReparentToOlap()`) & `SpillableStageGroup`

- **`QueryMemoryPool::ReparentToOlap()` Concurrency Protocol**: Every query starts in `L0_OLTP` with `MemoryClass::OLTP_SHIELDED`. When `QueryExecutionBudget` demotes the query out of `L0_OLTP`, it invokes `ReparentToOlap()`:
  - `ReparentToOlap()` takes `std::unique_lock<std::shared_mutex>` on `reparent_mu_`, reads exact accumulated `spillable_used_` and `non_spillable_used_`, transfers them atomically out of `oltp_bytes_` into `olap_bytes_` and `non_spillable_bytes_` (subtracting from `oltp_bytes_` before adding to destination tiers so `QueryCurrentBytes()` and `TotalTrackedBytes()` never spike or drift), and stores `mem_class_ = STANDARD` with `release` semantics.
  - Child `OperatorMemoryPool` reservations, releases, and destructors take `std::shared_lock` on `reparent_mu_` so concurrent sibling parallel workers never split-charge across tiers.
- **`SpillableStageGroup` (Lock-Free CAS + `0 <-> 1` Edge Mutex)**: Parallel operators share one `SpillableStageGroup` so a parallel hash-join or sort stage occupies **one** arbitration slot in `RootMemoryPool::active_spillable_groups_` rather than multiplying its fair share by worker count:
  - Steady-state `OnMemberActivate()` (`active_members >= 1`) and `OnMemberDeactivate()` (`active_members >= 2`) run completely lock-free via `compare_exchange_weak`.
  - Only boundary `0 <-> 1` transitions acquire `edge_mu` so `RegisterSpillableGroup()` and `UnregisterSpillableGroup()` remain strictly synchronized with `active_members` with zero lost decrements or transient 0-dips.

### 1.3 Cooperative Spill Arbitration (85% Cushion, `64 KiB` Floor & Fast-Path Polling)

`RootMemoryPool::ComputeArbitratedBudget(work_mem_bytes, self_used_bytes, cls)` dynamically tightens spillable operator budgets under concurrency:
- **85% Soft Cushion & Precomputed `olap_soft_cap_`**: For `MemoryClass::STANDARD`, the soft arbitration target is `eff_cap = floor(olap_cap * 85 / 100)` (`kOlapSpillSoftRatioNum = 85`, `kOlapSpillSoftRatioDen = 100`), reserving 15% headroom inside `olap_cap` for small non-spillable buffers and spill I/O scratch. Because `global_limit_` and `oltp_shield_bytes_` are immutable after construction, `RootMemoryPool` precomputes `olap_soft_cap_ = (olap_cap / 100) * 85 + ((olap_cap % 100) * 85) / 100` once in its constructor, eliminating per-call 64-bit division and modulo instructions on the arbitration hot path.
- **Pressure Accounting**: `pool = max(0, eff_cap - pool_pressure)`, where `pool_pressure = non_spillable + txn_write + columnar_cache` (+ `oltp_used` for `STANDARD` so OLAP spills proactively rather than pushing `total_tracked_bytes_` over `olap_cap`).
- **Elastic Fair Share**: Let `N = max(1, active_spillable_groups_)`.
  - `N == 1`: `clamp(pool, eff_floor, work_mem_bytes)`.
  - `N >= 2`: `fair_share = clamp(pool / N, eff_floor, work_mem_bytes)`. When `total_used < eff_cap / 2`, operators may elastically burst up to `clamp(max(fair_share, pool / 2), eff_floor, work_mem_bytes)`.
- **Minimum Arbitrated Floor**: `kMinArbitratedWorkMemBytes = 64 KiB` (`eff_floor = min(work_mem_bytes, 64 KiB)` for `STANDARD`, or `OltpProtectedFloor(work_mem_bytes)` up to `512 KiB` for `OLTP_SHIELDED`), ensuring tightening never returns `0` (`UNLIMITED`) or induces 1-row spill thrash.
- **Single-Load `OperatorMemoryPool::ShouldSpill(additional_bytes)` Fast Path**:
  - Returns `false` immediately when `work_mem_bytes_ == 0 && root_ == nullptr`.
  - Loads `cls = MemClass()` and `used = UsedBytes()` **once** at entry (avoiding duplicate reads across budget and floor checks).
  - Takes a zero-arbitration path (`eff_budget = work_mem_bytes_`, skipping `ComputeArbitratedBudget()`) whenever `root_ == nullptr || root_->MaxQueryMemoryBytes() == 0`.
  - Preserves bit-exact `member_floor_0` vs. `shortcut_floor` semantics on `OLTP_SHIELDED` with a single load of `root_->OltpShieldedBytes()` and `stage_group_->ActiveMemberCount()`: `member_floor_0` clamps `stage_budget / members` using `additional_bytes = 0` (`cur_oltp <= shield`), while `shortcut_floor` governs the protected-floor early exit using the caller's `additional_bytes` (`additional_bytes <= shield - cur_oltp`). On `STANDARD` queries both floors collapse to `base_floor = min(work_mem_bytes_, 64 KiB)` with zero extra atomic loads.
- **Operator-Side Growth-Gated & Strided Polling (`kSpillCheckStride = 256`)**: `TupleDataCollection::NextDataBlockGrowthBytes()` (`src/runtime/tuple_data_collection.hpp`) predicts exact impending `DataBlock` allocations at block boundaries and feeds `NextNewGroupGrowthBytes` (`HashAgg`) and `NextJoinBuildGrowthBytes` (`HashJoin`). Inner build/grouping loops gate pre-insert `ShouldSpill(growth)` calls on `(growth > 0 || (counter & 255) == 0)` and post-insert `ShouldSpill()` calls on `UsedBytes() != used_before`, eliminating per-row polling overhead while catching every allocation boundary before RAM overshoot.
- **RAII Containers**: `TrackedByteBuffer` (`Reserve`/`Resize`/`ShrinkToFit`/`RebindPool`, returning SQLSTATE `53200` `OUT_OF_MEMORY` on failure with zero exceptions) and `TrackedReservation` guarantee deterministic leak-free releases. `OperatorMemoryPool` is non-copyable and non-movable and must always be declared before its child containers.

### 1.4 Unified `--total-memory-budget` Partitioning & Elastic `BlockCache`

When `--total-memory-budget` (`total_memory_budget_bytes`, range `[32 MiB, 144 GiB]`, `0` = legacy independent knobs) is configured, `Database::Open()` (`src/server/database.cpp`) partitions total RAM automatically:

```
  --total-memory-budget (T)
  ├── 10%  Static OS / Engine Overhead Headroom
  ├── 15%  RocksDB WriteBufferManager (clamped [4 MiB, 16 GiB], unless explicit)
  └── 75%  Elastic Shared Pool (usable_budget - write_buffer, capped at 75% of T)
            ├── RocksDB BlockCache:  [min = 25% of T,  max = 50% of T]  (starts at max)
            └── RootMemoryPool:      max_query_memory = min(clamp(50% of T, 4 MiB, 64 GiB),
                                                            remaining - block_cache_min)
                                     with oltp_shield = min(max_query_memory / 4, 16 MiB)
                                     and auto work_mem = floor_1MiB(clamp(max_query_memory / 16, 4 MiB, 64 MiB)) (unless explicit)
```

When `block_cache_bytes` is not explicitly fixed by the user, `Database::Open()` installs an `ElasticCacheConfig` callback (`RocksEngine::SetBlockCacheCapacity()`) on `RootMemoryPool`:
- **Throttled Lock-Free Fast Skip**: `MaybeAdjustElasticCache()` skips immediately if `< 100 ms` (`elastic_throttle_ns_ = 100'000'000`) elapsed since `last_adjust_ns_` or if `adjust_lock_` (`std::atomic_flag`) is already held by another thread.
- **Target & Hysteresis**: Computes `target = clamp(shared_budget - total_tracked_bytes_, min_cache, max_cache)` and invokes `resize_fn(target)` only when:
  $$|\text{target} - \text{cur\_cache}| \ge \max\!\left(4\ \text{MiB},\ \left\lfloor\frac{\text{max\_cache}}{32}\right\rfloor\right)$$
  preventing resize thrashing under oscillating query load.

---

## 2. Unified `SpillEngine`, `SpillStream`, Single-FD Partitioned Spill & `SortedSpillFile`

All temporary spill I/O across all six Grace-Hash partitioned spill operators (`HashAgg`, `HashJoin`, `Distinct`, `SetOp`, `RecursiveUnion`, `StreamAgg`), single-stream / block-store operators (`Sort`, `Window`, `CTE`), `TxnWriteBuffer`, and `ALTER TABLE` PK rewrites flows through `SpillEngine` (`src/runtime/spill_engine.{hpp,cpp}`) and `SortedSpillFile` (`src/runtime/sorted_spill_file.{hpp,cpp}`).

### 2.1 Zero-Copy Block State Machine & Per-Pool O(1) Intrusive LRU

`SpillEngine` manages pin/unpin spill blocks (`SpillBlockId`) with strict lock separation (`block_mu_` and `rate_mu_` are never nested, and `OperatorMemoryPool` methods are always called outside `block_mu_`):

- **Per-Pool O(1) Intrusive LRU**: Maintains `unpinned_lru_by_pool_[OperatorMemoryPool*]` as an intrusive doubly-linked list of unpinned `RESIDENT` blocks. When `CreateBlock()` sees `pool->TryReserve(raw_len)` fail, `EvictOldestUnpinnedForPool(pool)` pops the oldest victim strictly belonging to `pool` in `O(1)` without scanning other pools or touching other queries' budgets.
- **Zero-Copy `BlockState` Machine**:

```
               CreateBlock() (fits in RAM)
                           │
                           ▼
     ┌──────────────── RESIDENT ◄───────────────┐
     │  (pin_count==0: in per-pool LRU)         │
     │                                          │
     │ EvictBlock() / LRU pop                   │ PinBlock() completes reload
     │ (move raw_data out under block_mu_;      │ (decompress + reserve RAM)
     │  compress + quota + throttle + pwrite    │
     │  OUTSIDE block_mu_)                      │
     ▼                                          │
  EVICTING ──(error / 53100: move back)──▶ RESIDENT
     │                                          │
     │ pwrite OK; pool->RecordSpill/Release()   │
     ▼                                          │
  EVICTED ───────── PinBlock() ────────────▶ LOADING
```

Waiters calling `PinBlock()` or `DestroyBlock()` while a block is in `EVICTING` or `LOADING` sleep on `state_cv_` until the transition settles. On `EvictBlock()` failure (including `53100`), the moved-out `payload` vector is moved directly back into `entry->raw_data` and re-linked into LRU with zero data loss or copies.

### 2.2 Framed `SpillStream`, I/O Fast-Paths, `SortedSpillFile` & `UndoSpillLog`

- **Zero-`stat` `OpenUniqueSpillFile`**: Normalizes trailing `/` characters on a local directory copy (handling `dir == "/"` safely without emitting POSIX `"//"` paths), builds the unique `<dir>/<prefix>_<seq>.spill` path directly, and issues `::open(O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600)` first. Calls `fs::create_directories()` **only** when `::open()` fails with `errno == ENOENT`, retrying `::open()` once and eliminating steady-state `stat()` metadata overhead on every file open.
- **9-Byte Preframed `SpillStream` & Single-`pwrite()` Encoding (`EncodePreframedBlock`)**: Buffers records in a 64 KiB (`kIoBufferBytes`) write buffer with a 9-byte inline header prefix reserved ahead of payload bytes:
  `[codec_flag: 1B (0x00=raw, 0x01=LZ4, 0x02=ZSTD)] [raw_len: 4B LE] [stored_len: 4B LE] [payload: stored_len bytes]`
  (`kMaxFrameRawBytes = 256 MiB`). The shared `EncodePreframedBlock` helper compresses into a persistent `TrackedByteBuffer comp_buf_` starting at offset `+9`, writes the 9-byte header inline onto either `comp_buf_` (when compressed output `< raw_len`) or the raw buffer's prefix (on raw fallback or `NONE`, leaving `[9 .. 9 + raw_len)` untouched so failed writes keep buffered payload intact), and emits **one** `::pwrite()` syscall per frame instead of separate header/payload writes. All write, compression, and positional-`pread()` read scratch buffers use `TrackedByteBuffer(..., force = true)` so spilling at exact memory saturation guarantees forward progress while staying 100% accounted in `OperatorMemoryPool`.
- **Bounded `comp_buf_` Reuse & `ReleaseWriteBuffer()`**: Persistent `comp_buf_` eliminates per-frame buffer allocations and pool lock round-trips. Immediately after writing any oversized frame (`comp_buf_.capacity() > comp_buf_normal_cap`), `comp_buf_.ShrinkToFit(comp_buf_normal_cap)` releases excess `NON_SPILLABLE` capacity so a single multi-MiB frame never stays pinned until `Finalize()`. `ReleaseWriteBuffer()` resets both `write_buf_` and `comp_buf_` strictly when `write_buf_len_ == 0`.
- **`SortedSpillFile` & `SpillMergeCursor`**: Appends immutable ascending-key runs (`[key_len: 4B LE][val_len: 4B LE][key][val]`), maintains min/max fence keys and one `SparseIndexEntry` per `64 KiB` (`kSparseIndexStrideBytes`), supports concurrent positional `pread()` `RunCursor` scans (`FORWARD` / `BACKWARD`), `SpillMergeCursor` K-Way min-heap merges (`OLDEST_FIRST` / `NEWEST_FIRST`), and K-Way `CompactRuns()` (triggered at `kMaxRunsBeforeCompaction = 16`) with atomic fd swap and old-file unlink.
- **`UndoSpillLog`**: Chunked LIFO savepoint undo spill log using `pwrite()`/`pread()` + `ftruncate()` on `PopChunk()` so nested `ROLLBACK TO SAVEPOINT` reclaims disk space and quota immediately.

### 2.3 Unified Single-FD Partitioned Spill (`SpillBackingFile`, `SpillPartitionHandle`, `PartitionedSpillWriter`)

All six Grace-Hash partitioned spill operators (`HashAgg`, `HashJoin`, `Distinct`, `SetOp`, `RecursiveUnion`, `StreamAgg`) share a single-fd partitioned spill layer (`src/runtime/spill_engine.{hpp,cpp}`, `src/execution/spill_partition_set.hpp`) that multiplexes all `P` logical partitions (and paired writers such as raw + partial or build + null-key) onto one lazy OS file per worker/level and merges worker partitions across threads in $O(1)$ with zero record copying or re-compression:

```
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

- **`SpillBlockExtent { offset, disk_bytes, raw_bytes }`**: Immutable on-disk byte range for one framed block (`disk_bytes = 9 + stored_len`; `raw_bytes` = exact uncompressed payload length).
- **`SpillBackingFile`**: Ref-counted via `std::shared_ptr`, opening at most **1 lazy OS fd** on the first `AppendPreframedBlock()` (0 fds if no partition flushes):
  - Compression and 9-byte framing run in callers strictly **outside** `write_mu_` (100% parallel across threads).
  - `SpillEngine::TryReserveDiskBytes()` (enforcing `53100 DISK_FULL`) and `ThrottleWrite()` execute strictly **outside** `write_mu_`.
  - Under `write_mu_`, lazily calls `OpenUniqueSpillFile` (releasing reserved disk bytes on open failure), executes one `::pwrite()`, and on `pwrite` error rolls back with `FtruncateAll(fd, start_offset)` + `ReleaseDiskBytes()` while keeping `opened_ = true`.
  - `~SpillBackingFile()` (triggered when the last writer, handle, and reader drop) atomically closes and unlinks `fd_`, invokes `OnStreamFileClosed()` guarded strictly by `opened_`, and calls `ReleaseDiskBytes(total_disk_bytes_)`.
- **`SpillPartitionHandle` & Lock-Free `Reader`**:
  - Move-only multi-segment handle storing `segments_` (`{std::shared_ptr<SpillBackingFile> file, std::vector<SpillBlockExtent> extents}`), `record_count_`, `total_disk_bytes_`, and `total_uncompressed_bytes_`.
  - **`Append(SpillPartitionHandle&& other)`**: $O(1)$ zero-copy partition combine with a self-append guard (`this != &other`) and adjacent-file segment coalescing (`segments_.back().file == seg.file`), eliminating worker-to-coordinator decompression/re-compression in `HashAgg`, `HashJoin`, and `Distinct`.
  - **`SpillPartitionHandle::Reader`**: Retains a snapshot of `segments_` (keeping backing files alive independently of the writer/handle) and issues **1 positional `::pread()`** per `SpillBlockExtent` (zero sequential read-ahead waste across interleaved sibling partitions). Validates every frame (`ext.disk_bytes >= 9`, `stored_len == ext.disk_bytes - 9`, `raw_len == ext.raw_bytes`, `0 < raw_len <= 256 MiB`, valid codec flag, and `0 < stored_len < raw_len` for compressed frames) and reads `kFrameFlagRaw` payloads zero-copy by computing the active buffer base dynamically from `using_raw_buf_` in `Advance()` (move-safe with no cached raw pointers).
- **`PartitionedSpillWriter`**:
  - Uses `kDefaultPartitionBufferBytes = 16 KiB` per slot (~`512 KiB` peak across 16 active partitions for `write_buf` + `comp_buf`), sharing either a caller-provided `SpillBackingFile` (e.g., `HashAgg` raw + partial, `HashJoin` build + null-key or recursive child build + probe, `SetOp` left + right) or its own lazy file (`RecursiveUnion` keeps `seen_partitions_` and `cand_partitions_` on separate backing files so per-iteration candidate files unlink immediately).
  - **Disjoint-Slot Thread Safety**: Concurrent `AppendRecord(p1, ...)` and `AppendRecord(p2, ...)` (`p1 != p2`, e.g., `HashJoinProbeOp` under 16-way striped `probe_part_mu`) operate on disjoint `PartitionSlot`s and flush through thread-safe `SpillBackingFile::AppendPreframedBlock()`.
  - **Idempotent Delta Recording & Buffer Lifecycle**: `FlushPartitionAndRecord(p, tracker)` and `FlushAllAndRecord(tracker)` record only newly flushed `delta_raw` / `delta_disk` against per-slot `recorded_*` high-water marks (safe across multi-phase lifecycles and partial `53100 DISK_FULL` failures). `ReleaseWriteBuffers()` resets `write_buf` and `comp_buf` strictly on slots with `write_buf_len == 0`.
  - **One-Shot vs. Iterative Consumption**: `TakePartition(p)` moves flushed extents into a `SpillPartitionHandle` and clears slot `p` (asserting `write_buf_len == 0`); `NewPartitionReader(p, mem_pool)` snapshots `{file_, parts_[p].extents}` without consuming slot `p` for iterative append-flush-read loops (`RecursiveUnionSource`).

### 2.4 Disk Quota (`53100`), Token-Bucket Throttling & Crash Cleanup

- **Global Disk Quota (`temp_file_limit_bytes`)**: Enforced atomically via `SpillEngine::TryReserveDiskBytes()` against `live_disk_bytes_`. Exceeding the quota fails cleanly with SQLSTATE `53100` (`DISK_FULL`), rolling back any partial file and quota reservation. Standalone `rocksql-server` CLI defaults `temp_file_limit` to `4 GiB` (configurable `[0, 1 TiB]`, `0` = unlimited).
- **Token-Bucket Write Rate Limiter (`spill_io_limit_bytes_per_sec`)**: `ThrottleWrite()` caps idle burst accumulation to `max(64 KiB, rate * 0.1)` (`100 ms` of rate), deducts bytes under `rate_mu_`, and sleeps strictly outside `rate_mu_` in `<= 10 ms` slices checking `cancel_flag` so canceled queries exit promptly.
- **Startup Crash Recovery (`CleanupStaleSpillFiles`)**: `Database::Open()` sweeps stale `*.spill` files in `<data_dir>/tmp` strictly **after** `RocksEngine::Open()` acquires RocksDB's exclusive directory `LOCK` (preventing interference with any live sibling process).

---

## 3. Storage & RocksDB I/O Isolation

RockSQL protects hot OLTP point lookups and writes from cold analytical scans and background compaction bursts (`src/storage/scan_options.hpp`, `src/storage/rocks_engine.cpp`, `src/server/database.cpp`):

- **Scan Cache Bypass & Adaptive Readahead (`ScanReadOptions`)**:
  - `kOltpScanReadOptions`: `{fill_cache = true, auto_readahead = false}` — keeps hot point lookups and index probes resident in the shared LRU Block Cache.
  - `kOlapScanReadOptions`: `{fill_cache = false, auto_readahead = true}` — used by sequential full-table OLAP scans, queries demoted to `L1_INTERACTIVE` / `L2_OLAP` (`QueryExecutionBudget::IsDemoted()`), bulk DML validation (`>= 1000` keys), `ANALYZE`, `AUTO-ANALYZE`, index backfills, and `ALTER TABLE` rewrites so cold scans bypass the LRU cache while exploiting RocksDB adaptive sequential readahead.
- **High-Priority Index/Filter Pool & Independent `WriteBufferManager`**:
  - The shared LRU Block Cache reserves `high_pri_pool_ratio = 0.25` for index and Bloom filter blocks and 75% for hot OLTP data blocks.
  - `RocksEngine::Open()` configures an independent stalling `WriteBufferManager(eff_write_buffer_bytes, /*cache=*/nullptr, /*allow_stall=*/true)` (default `64 MiB`, range `[4 MiB, 16 GiB]`). Decoupling memtables from the Block Cache prevents OLTP write bursts from silently evicting hot read blocks.
- **Auto-Tuned Background Write `RateLimiter` & Smooth Writeback**:
  - When `rocksdb_rate_limit_bytes_per_sec > 0` (CLI default `100 MiB/s`, range `[0, 10 GiB/s]`), `RocksEngine` installs `NewGenericRateLimiter(rate, /*refill_period_us=*/100'000, /*fairness=*/10, Mode::kWritesOnly, /*auto_tuned=*/true)` to throttle background flush and compaction writes without slowing foreground WAL writes.
  - `bytes_per_sync = 1 MiB`, `wal_bytes_per_sync = 1 MiB`, and `max_subcompactions = clamp(bg_jobs / 2, 1, 4)` smooth OS page-cache writeback and parallelize large LSM compactions.
- **Targeted Background GC**: Periodic background MVCC GC advances `full_history_ts_low` without invoking full-DB `CompactData()`, issuing non-exclusive `CompactKeyRanges()` strictly for reclaimed `DeferredDropQueue` ranges (see [Transactions & Concurrency](transactions-and-concurrency.md)).

---

## 4. `CooperativeScheduler`: 4-Tier MLFQ, DRR Fairness & Elastic Compensation

`CooperativeScheduler` (`src/runtime/cooperative_scheduler.{hpp,cpp}`) is a single core-aligned thread pool in `rocksql_common` shared across wire sessions (`PgServer`), intra-query parallel pipelines/gathers (`RunParallel` / `SubmitAsync`), background `AUTO-ANALYZE` (`ResourceScheduler`, `src/server/resource_scheduler.{hpp,cpp}`), and all three sidecar engines via `SidecarSyncDriver` (`src/runtime/sidecar_sync_driver.{hpp,cpp}` — Dekker lost-wakeup-free `L1_INTERACTIVE` sync & coalesced `L2_OLAP` compaction).

### 4.1 4-Tier Priority Architecture & Core Caps

| Tier (`WorkloadTier`) | Workload | Core Budget / Cap | Queueing Policy |
|---|---|---|---|
| `L0_TXN_CONTROL` | `COMMIT`, `ROLLBACK`, `SAVEPOINT`, session teardown/abort | Isolated reserved lane (`l0_control_reserved = max(2, compute_cores / 2)`), elastic compensation up to `4x` | Always bypasses `max_queued_tasks` (`4096`); never starved by saturated OLTP/OLAP |
| `L0_OLTP` | Default entry for all queries & DML | Up to `100%` of `compute_cores` (`max(4, hw_threads)`) | Lock-free direct core-worker handoff (`CoreWorkerSlot` + `spinning_mask`) with FIFO `l0_oltp_queue_` slow path; preempts demoted `L1`/`L2` cooperatively |
| `L1_INTERACTIVE` | Mid-flight demoted medium queries | `interactive_max_cores` (default `max(olap_max_cores, ceil(0.75 * compute_cores))`, shared with `L2`) | Per-`fair_key` round-robin `FairRing` (DRR); yields to waiting `L0` or over-cap |
| `L2_OLAP` | Heavy analytical queries & `AUTO-ANALYZE` | Hard cap `olap_max_cores` (default `max(1, compute_cores / 2)`, clamped `[1, compute_cores]`) | Per-`fair_key` round-robin `FairRing` (DRR); yields to waiting `L0` or over-cap |

Intra-query parallel fanout (`RecommendedParallelWorkers`) is clamped to `[1, min(requested_max, olap_max_cores)]` across all tiers so stage-1 parallel scans never saturate `L0_OLTP` headroom. `RunParallel()` uses caller-participates dispatch (`worker_id = 0` runs inline) and wraps helper waits in `ScopedBlockingWait`.

### 4.2 `QueryExecutionBudget`: Dynamic MLFQ Demotion & Cooperative Yielding

`QueryExecutionBudget` (`src/runtime/workload_budget.{hpp,cpp}`) tracks cumulative `scanned_rows_`, `cpu_ns_`, and `spilled_` across operators, streaming portals, and sibling parallel workers:

```
  L0_OLTP
     │  cpu >= 5 ms  OR  scanned_rows >= 4,096
     ▼
  L1_INTERACTIVE   ──▶  QueryMemoryPool::ReparentToOlap()
     │                  SessionActivity::SetWorkloadTier("L1_INTERACTIVE")
     │                  Subsequent cold scans switch to kOlapScanReadOptions
     │
     │  cpu >= 25 ms  OR  scanned_rows >= 65,536  OR  any operator spills
     ▼
  L2_OLAP          ──▶  SessionActivity::SetWorkloadTier("L2_OLAP")
                        Hard-capped at olap_max_cores; yields on L0 contention
```

| Constant (`WorkloadDemotionThresholds`) | Value | Role |
|---|---|---|
| `kL0ToL1CpuNs` | `5,000,000 ns` (`5 ms`) | Cumulative CPU threshold for `L0_OLTP -> L1_INTERACTIVE` |
| `kL0ToL1ScanRows` | `4,096` rows | Cumulative scanned-row threshold for `L0_OLTP -> L1_INTERACTIVE` |
| `kL1ToL2CpuNs` | `25,000,000 ns` (`25 ms`) | Cumulative CPU threshold for `L1_INTERACTIVE -> L2_OLAP` |
| `kL1ToL2ScanRows` | `65,536` rows | Cumulative scanned-row threshold for `L1_INTERACTIVE -> L2_OLAP` |
| `kYieldQuantumNs` | `2,000,000 ns` (`2 ms`) | Minimum CPU slice before yielding for `L0` preemption (bypassed immediately if `IsOverCoreCapFast()`) |
| `kPollChunkStride` | `16` chunks | Amortizes `steady_clock::now()` syscalls so short OLTP queries pay zero clock overhead (also polls on `rows_delta >= 512`, spill, or `ShouldYieldFast()`) |

#### Cache-Line-Isolated Atomic Layout & Per-Core Direct Handoff Slots

`CooperativeScheduler` separates read-mostly configuration limits, slow-path MLFQ coordination hints, hot `L0_OLTP` handoff state, and per-core worker slots onto isolated cache lines so steady-state `L0_OLTP` tasks pay **0 `mu_` locks and 0 `general_cv_.notify_one()` syscalls** without false sharing:

```
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ ColdConfigAtomics   (alignas(64) — Shared MESI; ctor/ReconfigureLimits) │
  │   compute_cores, interactive_max_cores, olap_max_cores,                 │
  │   max_queued_tasks, spin_before_park_us, reconfigure_epoch              │
  ├─────────────────────────────────────────────────────────────────────────┤
  │ SlowPathHintAtomics (alignas(64) — 100% Read-Only in steady L0_OLTP;    │
  │   written only under mu_ / Stop() via SyncSlowPathHintsLocked(seq_cst): │
  │   l0_waiting_count, total_queued, slow_tier_runnable_count,             │
  │   slow_eligible_count, active_l1, active_l2, yielded_total,             │
  │   exited_workers_pending, started, stopping)                            │
  ├─────────────────────────────────────────────────────────────────────────┤
  │ HandoffHotAtomics   (alignas(64) — ONLY shared mutated line on L0_OLTP) │
  │   spinning_mask (uint64_t), active_compute, general_running             │
  ├─────────────────────────────────────────────────────────────────────────┤
  │ handoff_slots_[0..63]  (64 × alignas(128) CoreWorkerSlot = 8 KiB)       │
  │   state: HandoffSlotState { IDLE, SPINNING, READY, CANCELLED }          │
  │   task:  std::function<void()>    |   direct_handoffs (per-slot atomic) │
  └─────────────────────────────────────────────────────────────────────────┘
```

Permanent core workers (`is_core && !is_control`) allocate the lowest zero bit in `allocated_handoff_slots_mask_` (`< 64`, protected by `mu_`, released on worker retirement or spawn rollback); elastic compensation threads and `L0_TXN_CONTROL` threads receive `kNoHandoffSlot` and never spin.

#### Authoritative Atomic Compute-Token Invariants

- **Lock-Free Token Acquisition (`TryAcquireComputeToken(limit)`)**: Performs an `acq_rel`/`acquire` CAS loop incrementing `handoff_hot_.active_compute` only while `cur < limit`. Used both by fast-path `TrySubmit(L0_OLTP)` (strictly **after** claiming a spinner bit, avoiding phantom spikes on failure) and by slow-path `TryPopGeneralTaskLocked()` (strictly **before** popping when `!stopping_`; `stopping_` draining bypasses `compute_cores_`).
- **Instruction-Level Thread-Count Invariant**: `general_running + blocked_general_threads_ + yielded_general_threads_ <= general_threads_` holds at every instruction because `general_running` is incremented only after decrementing `blocked`/`yielded` under `mu_`, owning an idle worker under `mu_`, or holding exclusive ownership of a claimed `SPINNING` slot.
- **Single-Snapshot Reads Under `mu_`**: `AvailableGeneralWithRunningLocked(running)` reads `handoff_hot_.general_running` once per evaluation across `YieldIfHigherPriorityWaiting()`, `IsStrandingPreventionTriggeredLocked()`, and `ShouldWakeYieldedLocked()` (eliminating split-read anomalies), and `PlanGeneralWakeOrSpawnLocked()` shares one `seq_cst` snapshot of `active_compute` with `EligibleGeneralDemandLocked(active_compute)`.

#### 5-Step `TryDirectHandoffL0Oltp` Protocol

When `TrySubmit(L0_OLTP)` sees `started && !stopping && l0_waiting_count == 0` and queue capacity permits, it attempts lock-free direct handoff (falling through to `mu_` with `task` intact on any `false` return):
1. **Zero-Write Hint Check**: Return `false` if `active_compute.load(relaxed) >= cold_config_.compute_cores.load(acquire)`.
2. **Core-Packing Claim**: Claim the lowest set bit (`std::countr_zero(mask)`) in `handoff_hot_.spinning_mask` via `seq_cst` CAS, packing active OLTP traffic onto cores `0..K-1` so idle higher-index cores stay parked.
3. **Priority-Inversion & Token Gate**: Re-check `slow_hints_.stopping` and `slow_hints_.l0_waiting_count > 0` (`seq_cst`, preventing `L0_OLTP` from overtaking queued `L0_TXN_CONTROL`) and call `TryAcquireComputeToken(compute_cores)`. If any check fails, publish `slot.state = CANCELLED` (`release`) and return `false`.
4. **Task Publication**: Increment `handoff_hot_.general_running` (`release`), move `*task` into `slot.task`, and store `slot.state = READY` (`release`).
5. **Total-Order Dekker Wake Check**: If `slow_hints_.slow_eligible_count.load(seq_cst) > 0`, call `general_cv_.notify_one()` (cold branch preventing lost slow-path wakeups if a concurrent slow producer suppressed a wake counting on this spinner).

#### Fast-Finish Dekker Handshake & Cross-Platform `SpinForHandoff`

- **Fast-Finish `seq_cst` Dekker Check**: After a permanent core worker completes an un-demoted `L0_OLTP` task with `spin_before_park_us > 0`, `!stopping`, matching `reconfigure_epoch`, `slow_tier_runnable_count == 0` (which stays `0` even when `L1`/`L2` backlogs are capped at `olap_max_cores`), `yielded_total == 0`, and `exited_workers_pending == 0`, it releases `general_running` (`release`) and `active_compute` (`seq_cst`), then performs `seq_cst` Dekker re-checks on `yielded_total`, `slow_tier_runnable_count`, `stopping`, and `exited_workers_pending`. If all remain clear, it enters `SpinForHandoff` with zero `mu_` locks; otherwise it falls into `mu_` to wake yielded workers, reap exited threads, or drain slow queues.
- **Bounded Concurrent Spinners**: `MaxConcurrentSpinners(compute_cores) = min(compute_cores, min(max(4, compute_cores * 2 / 3), 8))` caps simultaneous spinners on high-core-count hosts (e.g., `1..4 -> compute_cores`, `8 -> 5`, `12..128 -> 8`). `HasSpinnerSlotAvailable()` is checked both in Stage 1 **before** `lk.unlock()` (avoiding wasted unlock/relock round-trips) and at `SpinForHandoff` entry before setting `spinning_mask`.
- **OLTP-Only Spin Gate**: `spun_this_idle_cycle` starts `true` (so idle startup cores with `lazy_start = false` and `ReconfigureLimits()` wakeups park at 0% CPU) and is set to `(finish_tier != WorkloadTier::L0_OLTP)` after every task, guaranteeing `L1_INTERACTIVE`, `L2_OLAP`, `L0_TXN_CONTROL`, and demoted tasks park immediately at 0% CPU.
- **Two-Stage `SpinTimer`, Strided Hints & Unified `CpuPause()`**:
  - After `spinning_mask.fetch_or(bit, seq_cst)` and an immediate post-publish `seq_cst` Dekker check, `SpinForHandoff` executes a 16-iteration clock-free fast-poll burst (`kInitialFastPollIters = 16`) before lazily arming an idempotent stack-local `SpinTimer`.
  - On GCC/Clang ARM64 (both Linux and macOS), `SpinTimer` reads `CNTVCT_EL0` against cached `CNTFRQ_EL0` with zero and multiplication-overflow guards (falling back transparently to `steady_clock` if unavailable); on `x86_64` and other targets, it samples `steady_clock` every `kPauseItersPerClockCheck = 64` pauses.
  - Polls `slot.state` (`acquire`) on every iteration and checks `slow_hints_` / `reconfigure_epoch` every `kSlowHintCheckStride = 8` iterations (`(iter & 7) == 7`).
  - `CpuPause()` executes `__asm__ __volatile__("isb" ::: "memory")` on GCC/Clang ARM64, `__isb(_ARM64_BARRIER_SY)` on MSVC ARM64, `_mm_pause()` on x86/x86_64, and `std::this_thread::yield()` elsewhere — with zero `#ifdef __APPLE__` branches.
- **`CANCELLED` Return vs. `Withdraw` Protocol**:
  - On `slot.state == CANCELLED` (producer already cleared `bit`): resets `slot.state = IDLE`, starts `SpinTimer` idempotently if still in the fast-poll burst, and re-checks `stopping`, slow work, `l0_waiting_count`, `reconfigure_epoch`, and expiry; if giving up, returns `FALLBACK_TO_SLOW_PATH` directly without entering `Withdraw` (entering `Withdraw` only if re-publishing `bit` immediately triggers the Dekker check).
  - On `Withdraw`: executes `prev_mask = spinning_mask.fetch_and(~bit, seq_cst)`. If `(prev_mask & bit) != 0`, ownership is reclaimed (`slot.state = IDLE`, returns `FALLBACK_TO_SLOW_PATH`). If `(prev_mask & bit) == 0`, a producer claimed the slot mid-handoff: the worker tightly polls `slot.state` until `READY` (draining the already-accepted task even during `Stop()`) or `CANCELLED`.
- **Spinner-Aware Wake Suppression & Lock-Free Yield Probe**: `PlanGeneralWakeOrSpawnLocked()` and `RunParallel()` suppress redundant `general_cv_.notify_one()` / `notify_all()` syscalls whenever `std::popcount(spinning_mask) >= EligibleGeneralDemandLocked()`. `ShouldYieldFast()` pays only relaxed atomic loads; when true and the `2 ms` quantum has elapsed (or the tier breaches its core cap), `YieldIfHigherPriorityWaiting()` releases the worker's compute token, records `("CPU", "OlapThrottle")` on `SessionActivity`, parks on `resume_cv_` (using a side-effect-free `can_wake()` predicate and post-wait single token acquisition, waking immediately on `Stop()` or cancellation), and refreshes the worker's local clock on resume so parked wait time is never billed to query CPU time.

#### Dekker, Liveness & TSan Correctness Invariants

1. **No Lost Wakeups (Slow Path vs. Spinners & Fast-Finish)**: Total-order `seq_cst` Dekker fences pair (a) slow-path enqueue (`SyncSlowPathHintsLocked` → read `spinning_mask`) with spinner entry (`fetch_or` → read `slow_eligible_count`/`slow_tier_runnable_count`), (b) slow-path enqueue with fast-path spinner claim (`spinning_mask` CAS → read `slow_eligible_count`), (c) timing-out spinners re-evaluating `pred()` under `mu_`, and (d) slow-path enqueue (`slow_tier_runnable_count` → read `active_compute`) with fast-finish token release (`active_compute` `fetch_sub` → read `slow_tier_runnable_count`).
2. **No Stranded Yielded `L1`/`L2` Workers**: Yielding threads publish `yielded_total` (`seq_cst`) under `mu_` then read `active_compute` (`seq_cst`) in `can_wake()`; fast-finish decrements `active_compute` (`seq_cst`) then reads `yielded_total` (`seq_cst`), falling into `mu_` to notify `resume_cv_` whenever yielded workers exist.
3. **Graceful `Stop()` Task Drain**: Every `L0_OLTP` task where `TrySubmit` returned `ACCEPTED` via direct handoff is guaranteed to run to completion before `Stop()` returns, because `Withdraw` must wait for and execute `READY` whenever `fetch_and(~bit)` sees the bit already cleared, and `Stop()` joins all workers.
4. **TSan Cleanliness**: `CoreWorkerSlot::task` enforces strict single-writer / single-reader ownership separated by `spinning_mask` `seq_cst` claim (worker → producer happens-before) and `slot.state = READY` `release`/`acquire` publication (producer → worker happens-before), with zero concurrent non-atomic accesses.

### 4.3 `ScopedBlockingWait` Elastic Compensation & `30 s` Idle Shrink

Blocking engine wait sites (`LockManager`, `SsiManager`, `TxnManager` Group Commit / WAL sync, `SessionActivity` `pg_sleep`, and `RunParallel` / `ResourceScheduler` join waits) wrap their sleeping `cv.wait` calls in `ScopedBlockingWait` (`src/common/obs/blocking_wait_scope.{hpp,cpp}`):
- **Zero-Overhead Off-Pool Fast Path & Re-Entrancy**: Uses a trivial POD `thread_local BlockingWaitHooks` table plus a `thread_local uint32_t` nesting depth counter. Only the outermost `0 -> 1` transition calls `OnEnterBlocking` and `1 -> 0` calls `OnExitBlocking`; non-pool threads pay a single null-pointer branch check.
- **Elastic Thread Spawning**: When a scheduler worker enters a blocking wait, `HandleEnterBlocking()` releases its compute token (`--active_compute_`, `++blocked_general_threads_`) and, if eligible work is queued and no idle worker is sleeping, reserves a `SpawnTicket` up to `max_threads` (default `max(compute_cores * 8, 64)`)—or `l0_control_reserved * 4` on the control lane—and spawns an elastic compensation OS thread strictly **outside** `mu_`.
- **30-Second Idle Shrink & Zero Detached Threads**: Elastic compensation and control threads that stay idle past `idle_shrink_timeout_ms` (default `30,000 ms`) push their `worker_id` onto `exited_worker_ids_` and exit cleanly. Retired threads are joined exclusively by workers between tasks (`ReapExitedThreads()`) and during `Stop()`—never on `TrySubmit()` callers (such as the Asio network I/O thread) and never detached.

### 4.4 Scheduler Leaf-Lock Deadlock-Freedom Invariants

1. **Strict Leaf Mutex (`mu_`)**: `CooperativeScheduler::mu_` sits strictly below all external engine locks (`LockManager`, `SsiManager`, `TxnManager`, `SessionActivity`). While holding `mu_`, the scheduler **never** executes user tasks, **never** destroys user captures, **never** constructs `std::thread`, **never** calls `std::thread::join()`, and **never** locks `threads_mu_`.
2. **Independent Thread-Table Mutex (`threads_mu_`)**: `threads_mu_` guards only `std::list<WorkerSlot> workers_` for registering newly spawned threads and extracting exited `WorkerSlot`s; `threads_mu_` is never nested with `mu_`, and `std::thread::join()` always runs outside both mutexes.
3. **Non-Blocking `OnExitBlocking`**: Because `ScopedBlockingWait` may unwind while a caller still holds an external wait mutex (`KeyShard::mu`, `SsiManager::graph_mu`, `SessionActivity::mu_`), `HandleExitBlocking()` strictly updates counters under `mu_` and returns immediately without ever parking on `resume_cv_`. Any brief post-wait compute overcommit is throttled cleanly at the next `ShouldYieldFast()` / `YieldIfHigherPriorityWaiting()` boundary.
4. **Graceful Maintenance Shutdown Ordering (`ResourceScheduler::Stop`)**: Signals `auto_analyze_stop_` and `gc_cancel_requested_` upfront, joins `auto_analyze_thread_` and `gc_thread_` strictly **before** calling `scheduler_->Stop()`, guaranteeing any in-flight `L2_OLAP` `AUTO-ANALYZE` task completes cleanly before scheduler workers tear down.

```
  Global HTAP Concurrency & Governance Lock Order (Strict Acyclic DAG)
  ┌─────────────────────────────────────────────────────────────────────────┐
  │  External Engine Locks (LockManager, SsiManager, TxnManager, Activity)  │
  │         │                                                               │
  │         ├──▶ CooperativeScheduler::mu_          (strict leaf; no join)  │
  │         └──▶ QueryMemoryPool::reparent_mu_      (shared/unique)         │
  │                    └──▶ RootMemoryPool::oltp_reserve_mu_  (leaf)        │
  │                                                                         │
  │  Independent Leaf Locks (NEVER nested with each other or above):        │
  │    • CooperativeScheduler::threads_mu_                                  │
  │    • SpillEngine::block_mu_     (OperatorMemoryPool called OUTSIDE)     │
  │    • SpillEngine::rate_mu_      (sleep_for runs strictly OUTSIDE)       │
  │    • SpillBackingFile::write_mu_ (encode/quota/throttle OUTSIDE)        │
  │    • SpillableStageGroup::edge_mu (0 <-> 1 transitions only)            │
  │    • RootMemoryPool::elastic_mu_ (guarded by adjust_lock_ atomic_flag)  │
  └─────────────────────────────────────────────────────────────────────────┘
```

---

## 5. `ConcurrencyPolicy` Resolution & Configuration Bounds

`ConcurrencyPolicy::Resolve()` (`src/server/concurrency_policy.hpp`) is the single source of truth shared by `Database`, `ResourceScheduler`, `PgServer`, and read-only `SHOW` GUCs (`worker_threads`, `olap_max_cores`). All multiplications use 64-bit arithmetic to saturate cleanly without `uint32_t` overflow.

| Parameter | Resolution Formula / Default | Valid Range (`src/common/base/config.hpp`) |
|---|---|---|
| `compute_cores` | explicit override > `worker_threads` > `max(4, hw_threads)` | `[0, 4096]` (`0` = auto) |
| `max_threads` | `max(requested, compute_cores)` or `min(max(compute_cores * 8, 64), UINT32_MAX)` | `[0, 4096]` (`0` = auto) |
| `olap_max_cores` | `clamp(min(requested, 64), 1, compute_cores)` or `max(1, compute_cores / 2)` | `[0, 64]` (`0` = 50% of cores) |
| `interactive_max_cores` | `clamp(max(olap_max_cores, ceil(compute_cores * 3 / 4)), olap_max_cores, compute_cores)` | Derived (`<= 75%` unless `olap_max_cores` is higher) |
| `l0_control_reserved_threads` | `max(2, compute_cores / 2)` (elastic ceiling `4x`) | Derived |
| `max_queued_tasks` | `4096` (bypassed by `L0_TXN_CONTROL` & `SubmitAsync`) | `>= 1` |
| `spin_before_park_us` | `40 µs` (`0` disables direct-handoff spinning; live-updated by `ReconfigureLimits()`) | `[0, 1000]` (`CooperativeSchedulerConfig`-only) |
| `worker_idle_shrink_ms` | `30,000 ms` (`30 s`) | Configurable |
| `total_memory_budget_bytes` | `0` (independent knobs) or 10% headroom / 15% WBM / 75% elastic shared pool | `0` or `[32 MiB, 144 GiB]` |
| `block_cache_bytes` | `128 MiB` (or elastic `[25%, 50%]` of `total_memory_budget`) | `[1 MiB, 64 GiB]` |
| `rocksdb_write_buffer_bytes` | `64 MiB` (or `15%` of `total_memory_budget`) | `[4 MiB, 16 GiB]` |
| `max_query_memory_bytes` | `0` (unlimited) or up to `50%` of `total_memory_budget` | `0` or `[4 MiB, 64 GiB]` |
| `work_mem_bytes` | `4 MiB` (`total_memory_budget == 0`), or `floor_1MiB(clamp(max_query_memory / 16, 4 MiB, 64 MiB))` when `total_memory_budget > 0` unless explicit (session GUC `SET work_mem`) | `[64 KiB, 1 GiB]` |
| `temp_file_limit_bytes` | `0` in embedded `DbConfig{}`; `4 GiB` in `rocksql-server` CLI | `[0, 1 TiB]` (`53100` on exceed) |
| `spill_io_limit_bytes_per_sec` | `0` (unlimited) | `[0, 10 GiB/s]` |
| `rocksdb_rate_limit_bytes_per_sec` | `0` in embedded `DbConfig{}`; `100 MiB/s` in `rocksql-server` CLI | `[0, 10 GiB/s]` |
| `default_spill_compression` | `SpillCompressionCodec::LZ4` (`none`, `lz4`, `zstd`) | Session GUC `spill_compression` |

---

## 6. Live HTAP Telemetry Views (`pg_catalog.rocksql_*`)

RockSQL exposes real-time, lock-safe snapshots of all four governance layers via virtual `pg_catalog` views (`src/catalog/pg_catalog/rocksql_telemetry_views.cpp`, backed by `EngineTelemetryProvider` in `src/common/obs/engine_telemetry.hpp`):

| Virtual Relation | Rows | Key Columns |
|---|---|---|
| `pg_catalog.rocksql_memory_pools` | 8 (`root` + 7 tiers) | `pool_name`, `used_bytes`, `peak_bytes`, `limit_bytes`, `active_spillable_groups`, `elastic_block_cache_bytes` |
| `pg_catalog.rocksql_storage_stats` | 1 | `block_cache_{capacity,min,max,usage}_bytes`, `block_cache_{hits,misses}`, `write_buffer_{capacity,usage}_bytes`, `l0_file_count`, `pending_compaction_bytes`, `is_write_stopped`, `delayed_write_rate_bps`, `total_sst_bytes`, `current_ts`, `oldest_active_read_ts`, `full_history_ts_low`, `pending_deferred_drops` |
| `pg_catalog.rocksql_spill_stats` | 1 | `active_blocks`, `resident_blocks`, `pinned_blocks`, `resident_bytes`, `live_disk_bytes`, `max_disk_bytes`, `total_spilled_bytes_{disk,raw}`, `eviction_count`, `reload_count`, `active_{stream,sorted}_files`, `write_rate_limit_bps` |
| `pg_catalog.rocksql_scheduler_stats` | 1 | `compute_cores`, `olap_max_cores`, `interactive_max_cores`, `max_threads`, `active_{compute,l1,l2}_threads`, `blocked_threads`, `{live,peak}_os_threads`, `{l0_control,l0_oltp,l1,l2}_queued`, `demotions_{l0_to_l1,l1_to_l2}`, `cooperative_yields`, `rejected_submissions`, `{gc,auto_analyze}_thread_running` |

C++-only `CooperativeSchedulerStats` additionally exposes `direct_handoffs` (summed from per-slot relaxed counters in `GetStats()`, avoiding hot-path cross-core counter contention) and `wakeup_suppressions` while keeping the 20-column `pg_catalog.rocksql_scheduler_stats` SQL schema unchanged.

Additionally, `pg_catalog.pg_stat_activity` projects live `workload_tier` (`L0_TXN_CONTROL`, `L0_OLTP`, `L1_INTERACTIVE`, `L2_OLAP`) and cooperative wait events (`("CPU", "OlapThrottle")`, `("WAL", "GroupCommit")`, `("WAL", "WalSync")`, `("WAL", "WalSyncWait")`, `("IPC", "SafeSnapshot")`, `("Lock", ...)`). See [Operations & Observability](operations-and-observability.md) for monitoring runbooks.
