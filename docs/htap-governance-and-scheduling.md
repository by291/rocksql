# HTAP Resource Governance, Memory, Spill & Scheduling

Running concurrent low-latency OLTP transactions alongside heavy analytical scans on a single node requires strict isolation across **CPU**, **memory**, **storage cache**, and **disk I/O**. RockSQL enforces HTAP isolation through one hierarchical memory governance tree, one unified spill engine, cache-bypassing OLAP scans, and one core-aligned cooperative MLFQ scheduler.

---

## 1. Hierarchical Memory Governance (`RootMemoryPool`)

Every significant allocation outside tiny fixed frames is tracked through a 3-level pool hierarchy in `src/common/memory_pool.hpp`:

```
RootMemoryPool (single database-wide atomic ceiling + elastic BlockCache hook)
 ├── OLTP_SHIELDED   (protected floor: min(25% of query limit, 16 MiB))
 │     └── QueryMemoryPool (dynamically reparentable via ReparentToOlap())
 │           └── OperatorMemoryPool (per operator / portal / scratch)
 ├── OLAP_SPILLABLE  (capped at global_limit - oltp_shield; 85% soft spill cushion)
 │     └── QueryMemoryPool
 │           ├── SpillableStageGroup (binds parallel stage workers to 1 fair slot)
 │           └── OperatorMemoryPool
 ├── NON_SPILLABLE   (non-spillable OLAP allocations)
 ├── TXN_WRITE       (live TxnWriteBuffer & savepoint undo heap memory)
 └── COLUMNAR_CACHE  (PAX columnar DeltaStore, segment metadata & decode caches)
```

### Core Isolation Guarantees
- **Single Atomic Ceiling**: `RootMemoryPool::total_tracked_bytes_` enforces the unified ceiling across all 5 tiers simultaneously, eliminating cross-tier overshoot races.
- **OLTP Shielded Headroom**: Light `OLTP_SHIELDED` queries are guaranteed access to the reserved `oltp_shield` slice (up to `512 KiB` per operator, `16 MiB` instance-wide) even when concurrent OLAP queries or large `TXN_WRITE` buffers saturate the rest of the pool.
- **Dynamic Reparenting (`ReparentToOlap()`)**: Every query starts in `OLTP_SHIELDED` to avoid upfront classification mistakes. If `QueryExecutionBudget` demotes the query to `L1_INTERACTIVE` or `L2_OLAP`, `QueryMemoryPool::ReparentToOlap()` atomically moves its tracked bytes out of `OLTP_SHIELDED` into `OLAP_SPILLABLE` / `NON_SPILLABLE` under a `shared_mutex` write lock without changing `total_tracked_bytes_`.
- **Fair Parallel Arbitration (`SpillableStageGroup`)**: A parallel operator stage (e.g., 8 workers building a HashAgg) registers as **one** active spillable group rather than 8 separate queries, computing a fair per-operator arbitrated `work_mem` (floored at `64 KiB` so operators never thrash on 1-row spills).
- **85% Soft Spill Cushion**: Spillable OLAP operators begin spilling once `OLAP_SPILLABLE` approaches 85% of `olap_cap`, preserving 15% headroom for non-spillable buffers and spill I/O scratch frames (`TrackedByteBuffer` with `force = true` avoids self-OOM during spill).

### Unified `--total-memory-budget` & Elastic RocksDB `BlockCache`
When `--total-memory-budget` is enabled (standalone `rocksql-server` defaults automatically to `clamp(host_RAM / 2, 512 MiB, 144 GiB)` unless individual sub-budgets are explicitly specified), RockSQL partitions total memory automatically:
- **10%**: Static engine headroom (OS, runtime metadata, catalog snapshots).
- **15%**: RocksDB `WriteBufferManager` (`clamped [4 MiB, 16 GiB]`), accounted **independently** of `BlockCache` so write bursts do not silently evict hot OLTP read blocks.
- **75%**: Elastic shared pool coordinating RocksDB `BlockCache` (bounds `[25%, 50%]`) and `max_query_memory_bytes` (`50%`, clamped `[4 MiB, 64 GiB]`).
- **Hysteresis-Guarded Elastic Resizing**: As OLAP query memory demand rises or falls, `RootMemoryPool` lazily shrinks or expands RocksDB's LRU `BlockCache` within `[min_cache_bytes, max_cache_bytes]` with hysteresis to prevent resize oscillation.

---

## 2. Unified Spill Engine (`SpillEngine`)

All temporary disk spilling across query operators (`Sort`, `Distinct`, `HashAgg`, `HashJoin`, `Window`, `Materialize`), transaction write buffers (`TxnWriteBuffer`, savepoint undo logs), and `UPDATE` slow-path staging routes exclusively through `SpillEngine` (`src/common/io/spill_engine.hpp`):

- **Pin/Unpin LRU Block Store**: Maintains per-`OperatorMemoryPool*` O(1) intrusive doubly-linked LRU lists of unpinned resident blocks. Eviction moves payload buffers outside `block_mu_`, performs compression, disk-quota accounting, rate limiting, and positional `pwrite()` lock-free, and cleanly restores state on failure.
- **Framed `SpillStream` & `SortedSpillFile`**: Uses a compact 9-byte frame header (`[codec: 1B][raw_len: 4B LE][stored_len: 4B LE][payload]`) supporting `LZ4` (default), `ZSTD`, and `NONE`, selectable per session via `SET spill_compression = 'lz4' | 'zstd' | 'none'`.
- **Disk Quota Enforcement (`--temp-file-limit`)**: Enforces a single atomic ceiling across all active blocks, streams, sorted runs, and txn undo files (default `4 GiB` in `rocksql-server`), failing gracefully with `SQLSTATE 53100` (`disk_full`).
- **Spill Write I/O Rate Limiter (`--spill-io-limit-bytes-per-sec`)**: Token-bucket throttler preventing heavy OLAP spills from saturating NVMe/SSD write bandwidth needed by OLTP WAL `fsync()`.
- **Crash-Safe Cleanup**: `CleanupStaleSpillFiles()` purges any orphaned `*.spill` files in `<data_dir>/tmp` on startup.

---

## 3. Storage Cache & Compaction I/O Isolation

RockSQL protects OLTP read/write tail latency inside RocksDB via four mechanisms:

1. **OLAP Cache Bypass (`ScanReadOptions`)**: `kOlapScanReadOptions` sets `fill_cache = false` and enables sequential readahead for large analytical scans, `ANALYZE` sampling, and online columnar replica backfill so full scans never pollute the hot OLTP `BlockCache`. Queries that start at `L0_OLTP` and get demoted dynamically switch subsequent cold scans to `fill_cache = false`.
2. **Independent `WriteBufferManager`**: MemTable memory (`--rocksdb-write-buffer-bytes`, default `64 MiB`) is budgeted separately from `BlockCache` (`--block-cache-bytes`, default `128 MiB`).
3. **Background Compaction Rate Limiter (`--rocksdb-rate-limit-bytes-per-sec`)**: Standalone `rocksql-server` defaults to `100 MiB/s`, smoothing RocksDB flush/compaction write spikes so OLTP WAL commits maintain steady P99 latency.
4. **Targeted Deferred-Drop Compaction**: Background MVCC GC reclaims dropped/truncated key ranges via `CompactKeyRanges` rather than full-DB compaction.

---

## 4. Core-Aligned Cooperative MLFQ Scheduler (`CooperativeScheduler`)

`CooperativeScheduler` (`src/common/cooperative_scheduler.hpp`) replaces ad-hoc thread pools with a single hardware-aligned Multi-Level Feedback Queue (MLFQ) shared by wire sessions, intra-query parallel operators, `ReplicaSyncWorker`, columnar compaction, and `AUTO-ANALYZE`.

### Four Workload Priority Tiers

| Tier | Priority | Core Cap | Scheduling Policy | Intended Workload |
| :--- | :--- | :--- | :--- | :--- |
| `L0_TXN_CONTROL` | Highest (isolated lane) | Reserved lane (`max(2, cores/2)`, elastic up to `4x`) | Bypasses `max_queued_tasks` backpressure | `COMMIT`, `ROLLBACK`, `SAVEPOINT`, session/txn abort cleanup |
| `L0_OLTP` | High | Up to 100% of `compute_cores` | FIFO, zero extra clock syscalls | Default entry for all SQL statements & point lookups |
| `L1_INTERACTIVE` | Medium | `interactive_max_cores` (`<= 75%` of `compute_cores`) | Cooperative yield when `L0` waits | Mid-flight demoted queries & `ReplicaSyncWorker` |
| `L2_OLAP` | Lowest | `olap_max_cores` (default `max(1, cores/2)`, configurable) | Per-query Deficit Round-Robin (DRR) + cooperative yield | Heavy OLAP queries, parallel fanout, `AUTO-ANALYZE`, columnar compaction |

### Dynamic Runtime Demotion (`QueryExecutionBudget`)
Rather than relying on error-prone static optimizer cost guesses, queries enter at `L0_OLTP` and monotonically demote based on actual work performed (`src/common/workload_budget.hpp`):

```
L0_OLTP
  │
  ├── [CPU >= 5 ms  OR  scanned_rows >= 4,096] ──► L1_INTERACTIVE
  │                                                 • QueryMemoryPool::ReparentToOlap()
  │                                                 • SessionActivity::SetWorkloadTier()
  │                                                 • Cold scans switch to fill_cache=false
  │
  └── [CPU >= 25 ms OR  scanned_rows >= 65,536 OR any spill] ──► L2_OLAP
                                                                   • Hard-capped at olap_max_cores
                                                                   • Scheduled via DRR fairness ring
```

- **Zero OLTP Hot-Path Overhead**: Short OLTP queries execute zero `steady_clock::now()` syscalls inside `OnBatchCheckpoint()` (clock sampling is amortized every `16` chunks or `>= 512` rows).
- **Cooperative Yielding**: Demoted `L1`/`L2` workers check an atomic `ShouldYieldFast()` flag every `2 ms` quantum (`kYieldQuantumNs`) and immediately yield their compute token whenever an `L0` task is waiting or tier caps are exceeded.

### Blocking Compensation (`ScopedBlockingWait`) & Deadlock Freedom
- Whenever a scheduler worker blocks on a lock (`LockManager`), SSI safe snapshot (`SsiManager`), group-commit WAL wait (`TxnManager`), columnar catch-up (`WaitForVisibleTs`), `pg_sleep()`, or parallel barrier (`RunParallel`), it enters `ScopedBlockingWait`.
- `ScopedBlockingWait` releases the worker's compute token so another runnable query can use the CPU core and, if all core threads are blocked, spawns a bounded elastic compensation OS thread (up to `--max-worker-threads`, default `max(cores * 8, 64)`, retiring cleanly after `30 s` idle).
- **Strict Leaf-Lock Hierarchy**: `CooperativeScheduler::mu_` is a strict leaf mutex — while held, it never runs user closures, never destroys captures, never spawns/joins OS threads, and `OnExitBlocking` is completely non-blocking, guaranteeing zero lock-inversion deadlocks with `LockManager` or `SsiManager`.
