# Transactions, Concurrency Control & Crash Recovery

RockSQL provides full ACID transactions with PostgreSQL-compatible isolation levels (`READ COMMITTED`, `REPEATABLE READ`, and true `SERIALIZABLE` Snapshot Isolation), savepoints, pessimistic row and metadata locking with deadlock detection, transactional DDL backed by an MVCC catalog, pipelined WAL group commit, and bounded-RAM streaming commits for arbitrarily large transactions.

---

## Isolation Levels & MVCC Snapshots

All committed data in `cf_data`, `cf_index`, and `cf_meta` is versioned by a monotonic 64-bit commit timestamp (`uint64_t`) via RocksDB's native User-Defined Timestamps (UDT).

### Timestamp Oracle & `CommitWatermarkTracker`
- `CommitWatermarkTracker` decouples **timestamp allocation** (`alloc_ts_`) from **contiguous reader visibility** (`visible_ts_`).
- When concurrent batches or barrier commits complete out of order, `visible_ts_` only advances contiguously once every lower allocated timestamp has completed.
- Readers (`CurrentTimestamp()`, `Begin()`, `GetLatestCommittedRow()`) read `watermark_->VisibleTs()` lock-free with `acquire` memory ordering, eliminating snapshot gaps.

### Supported Isolation Levels

| Isolation Level | Snapshot Semantics | Write-Conflict Detection | Phantom / Write-Skew Protection |
| :--- | :--- | :--- | :--- |
| `READ COMMITTED` | Statement-level fresh snapshot (`LatestSnapshotWithRyow`) | Re-checks latest committed row after acquiring row lock | Prevents dirty reads; re-verifies `ddl_epoch` on MDL acquisition |
| `REPEATABLE READ` (default) | Transaction-start snapshot (`read_ts`) | First-Committer-Wins (`40001`) + unique-index conflict checks | Snapshot prevents non-repeatable reads and phantom reads |
| `SERIALIZABLE` | Transaction-start snapshot + `SsiManager` tracking | First-Committer-Wins + SSI `rw`-antidependency dangerous structures (`40001`) | Full serializability; supports `READ ONLY DEFERRABLE` safe snapshots |

- **`ACCESS MODE`**: Supports `READ WRITE` and `READ ONLY` (`SET TRANSACTION ...`, `BEGIN ...`).
- **`SAVEPOINT` / `ROLLBACK TO SAVEPOINT` / `RELEASE SAVEPOINT`**: Supported across both DML (`TxnWriteBuffer` + undo log) and transactional DDL (`cf_meta` overlay + catalog undo), plus per-statement implicit sub-rollback on statement errors.

---

## Per-Transaction Write Buffer & Large-Transaction Chunked Pre-Write

Every active read-write transaction buffers its uncommitted mutations in `TxnWriteBuffer` (`src/txn/txn_write_buffer.cpp`):

- **Read-Your-Own-Writes (RYOW)**: Point lookups (`Transaction::Get`) and range iterators (`TxnIterator`) merge uncommitted local writes over the RocksDB UDT snapshot in MemComparable key order.
- **Automatic Spill-to-Disk**: When a transaction's resident write buffer exceeds `--txn-buffer-spill-bytes` (default `16 MiB`), `TxnWriteBuffer` spills older tiers and savepoint undo logs via `SpillEngine` (governed by `RootMemoryPool`'s `TXN_WRITE` tier and `temp_file_limit`).
- **Optional Hard Payload Cap**: `--txn-max-write-bytes` (default `0` = unbounded) optionally rejects oversized transactions with `SQLSTATE 53400` (`configuration_limit_exceeded`).
- **Bounded-RAM Chunked Pre-Write**: Transactions whose total write payload exceeds `--txn-commit-chunk-bytes` (default `16 MiB`) do not materialize a giant single `WriteBatch` in RAM. Instead:
  1. `TxnManager` persists a crash-recovery marker `cf_sys["pending_large_txn:<commit_ts>"]` containing the transaction's affected ranges/keys.
  2. Writes are streamed into RocksDB in `<= commit_chunk_bytes` UDT `WriteBatch` chunks at the reserved `commit_ts` (invisible to all readers because `visible_ts_` has not yet advanced past `commit_ts`).
  3. The final chunk atomically clears the `pending_large_txn` marker, merges any staged `cf_meta` / `cf_sys` writes, advances `cf_sys["meta:last_commit_ts"]`, and flushes WAL.
  4. If the server crashes mid-stream, `TxnManager`'s startup recovery detects any leftover `pending_large_txn:*` records and purges all uncommitted partial chunks before opening for traffic.

---

## 3-Stage Pipelined Group Commit & `ChangeStream`

Concurrent non-DDL DML transactions (`!has_overlay && !write_buffer_.Empty()`) commit through a zero-thread-hop **Leader-Follower 3-stage commit pipeline**:

1. **Stage 1 — Leader Batching, Validation & Non-Sync WAL Append**:
   - Callers enqueue stack-allocated `CommitRequest` nodes onto `commit_queue_`. The first caller immediately becomes the Leader; concurrent writers wait as Followers (releasing their scheduler compute token via `ScopedBlockingWait`).
   - The Leader drains up to `group_commit_max_batch_size` (default `64`) / `group_commit_max_batch_bytes` (default `4 MiB`), optionally waiting up to `group_commit_delay_us` (default `0`).
   - Validates First-Committer-Wins, unique index conflicts, and same-batch SSI conflicts in one pass using an in-batch key overlay and chunked native `DB::MultiGet`.
   - Stages all accepted transactions plus one monotonic `cf_sys["meta:last_commit_ts"]` into a single `StorageWriteBatch` and calls `RocksEngine::WriteBatch(&batch, /*sync_wal=*/false)`.
2. **Stage 2 — Coalesced WAL `SyncWAL()`**:
   - When `sync_wal = true`, overlapping batches coalesce onto a single `RocksEngine::SyncWAL()` call while the next Stage 1 leader prepares the subsequent batch in parallel, amortizing fsync latency under concurrent OLTP load.
3. **Stage 3 — Watermark Publication, SSI Finalization & `ChangeStream` Emission**:
   - Publishes `watermark_->Complete()` and `SsiManager::FinalizeCommitBatch()` in ascending `commit_ts` order.
   - Emits committed `cf_data` deltas into the lock-free `ChangeStream` ring buffer (unless suppressed for internal DDL rewrites via `suppress_change_capture_tids`), waking `ColumnarManager::WakeSync()` asynchronously.
   - Hands off leadership and wakes Followers for parallel post-commit cleanup (lock release, `TableCommitStatsDelta` application, post-commit callbacks).

Transactional DDL (`has_overlay`) and external catalog batches execute as **solo barrier commits** so schema changes never interleave with regular DML batches.

---

## Pessimistic Locking, MDL & Deadlock Detection (`LockManager`)

`LockManager` (`src/txn/lock_manager.hpp`) manages both row-level tuple locks (`SELECT ... FOR UPDATE`, `FOR SHARE`, `UPDATE`, `DELETE`) and table/object Metadata Locks (MDL) within a single deadlock-detected lock graph.

### 6-Mode PostgreSQL Compatibility Matrix

| Mode | Typical Usage | Conflicts With |
| :--- | :--- | :--- |
| `ACCESS_SHARE` (`SHARE` on tuple) | `SELECT`, `SELECT ... FOR SHARE` | `ACCESS_EXCLUSIVE` |
| `ROW_EXCLUSIVE` | `INSERT`, `UPDATE`, `DELETE`, cascading FK child | `SHARE_LOCK`, `SHARE_ROW_EXCLUSIVE`, `ACCESS_EXCLUSIVE` |
| `SHARE_UPDATE_EXCLUSIVE` | `ANALYZE`, `AUTO-ANALYZE`, `CREATE/DROP STATISTICS`, online `ALTER TABLE SET (columnar_replica = on)` | `SHARE_UPDATE_EXCLUSIVE`, `SHARE_LOCK`, `SHARE_ROW_EXCLUSIVE`, `ACCESS_EXCLUSIVE` |
| `SHARE_LOCK` | Read-only schema lock, read-only row-to-table escalation | `ROW_EXCLUSIVE`, `SHARE_UPDATE_EXCLUSIVE`, `SHARE_ROW_EXCLUSIVE`, `ACCESS_EXCLUSIVE` |
| `SHARE_ROW_EXCLUSIVE` | `CREATE INDEX`, FK parent DDL | `ROW_EXCLUSIVE`, `SHARE_UPDATE_EXCLUSIVE`, `SHARE_LOCK`, `SHARE_ROW_EXCLUSIVE`, `ACCESS_EXCLUSIVE` |
| `ACCESS_EXCLUSIVE` (`EXCLUSIVE` on tuple) | `DROP`, `TRUNCATE`, `ALTER TABLE`, `FOR UPDATE` / write DML on tuple | All modes |

### Scalability & Concurrency Design
- **64-Shard Striped Architecture**: Uses 64 cache-line-aligned `TxnShard`s (L1) and 64 cache-line-aligned `KeyShard`s (L2, each with its own mutex and CV), plus a cold-path `wfg_mu` (L0) touched only on blocking contention. Strict lock hierarchy: `wfg_mu (L0) -> TxnShard[0..63] (L1, asc) -> KeyShard[0..63] (L2, asc)`.
- **PostgreSQL-Style Fast-Path Weak Locks**: `1,024` atomic strong-lock buckets + `16` per-transaction fast-path slots allow `ACCESS_SHARE` and `ROW_EXCLUSIVE` relation locks to be acquired strictly under `TxnShard::mu` with **zero `KeyShard` contention** when no strong DDL lock is active. Strong lockers lazily transfer matching fast-path slots into `KeyShard`.
- **Non-Blocking Row-to-Table Escalation**: When a transaction holds `--lock-escalation-threshold` (default `5,000`) row locks on a table, `LockManager` attempts a **non-blocking** upgrade to a table data lock (`ACCESS_EXCLUSIVE` for writes, `SHARE_LOCK` for reads). If contended, it skips without waiting (zero deadlock risk) and retries at the next interval; if granted, individual tuple locks are released to bound memory while preserving exact savepoint undo marks.
- **Cross-Layer Deadlock Detection & Lock Modifiers**: Supports `NOWAIT` (`55P03`), `SKIP LOCKED`, `lock_timeout` (`55P03`), and immediate DFS cycle detection across combined `RowLock <-> MDL` wait-for graphs (`40P01`). Waiting threads release their scheduler compute token via `ScopedBlockingWait` and wake immediately on query cancellation (`57014`/`57P01`).

---

## Serializable Snapshot Isolation (`SsiManager`)

`SsiManager` (`src/txn/ssi_manager.hpp`) implements full Serializable Snapshot Isolation (Cahill / Ports & Grittner) with table-sharded concurrency:

- **Table-Sharded SIREAD Locks**: Concurrent `OnReadPoint`, batched `MultiGet` `OnReadPoints`, and `OnReadRange` calls take `shared_lock(graph_mu)` and lock only their target `TableSsiShard` (`table_id & 63`).
- **Bounded Memory Escalation**: Both predicate locks (`max_pred_locks_per_table = 256`) and committed write sets (`max_write_locks_per_table = 256`) escalate per table to a single `table_lock` / `table_write_lock` flag, bounding SSI RAM to O(1) per `(txn, table)` even when long analytical queries pin GC.
- **Dangerous Structure Detection**: Tracks `rw`-antidependencies (`T1 --rw--> T2 --rw--> T3`) across active and committed-but-retained transactions, aborting a pivot transaction with `SQLSTATE 40001` (`serialization_failure`) before a non-serializable cycle can commit.
- **`RO_SAFE` & `DEFERRABLE` Optimizations**: Read-only `SERIALIZABLE` transactions without dangerous incoming/outgoing conflicts commit safely with minimal tracking. `SERIALIZABLE READ ONLY DEFERRABLE` transactions wait zero-polling on a condition variable in `AcquireSafeSnapshot()` until concurrent overlapping read-write transactions resolve, guaranteeing a provably anomaly-free snapshot.
- **O(1) Lazy Pruning**: Tracks `min_active_read_ts` via an ordered map and pops obsolete committed transactions lazily from a min-heap.

---

## True MVCC Catalog (`CatalogStore`), Transactional DDL & Sequences

All catalog definitions (tables, indexes, constraints, extended statistics definitions, schemas, views, composite types, sequence definitions) are stored as Protobuf records in UDT `cf_meta` (`0x03` prefix).

- **Immutable Snapshot & History Ring**: `CatalogStore` maintains an immutable `committed_snapshot_` plus a bounded `committed_history_` ring pruned lazily against `OldestActiveReadTs()`. Non-DDL queries grab a `std::shared_ptr<const CatalogSnapshot>` in O(1) with zero RocksDB I/O, and historical `REPEATABLE READ`/`SERIALIZABLE` transactions see the exact catalog and statistics valid at their `read_ts`.
- **Incremental Maintenance (`ApplyObjectDelta`)**: DDL commits update derived lookup indexes (by name, by ID, by schema) incrementally rather than rebuilding the full catalog map.
- **Per-Table Epoch Tracking (`TableEpochPair`)**: Tracks `{schema_epoch, replica_epoch}` per table so unrelated DDL never invalidates cached plans, and columnar replica tuning invalidates plans via `replica_epoch` without triggering false schema-change write conflicts.
- **RYOW Overlay Cache**: Active transactions with uncommitted DDL build a cached RYOW `CatalogSnapshot` guarded by `ryow_cache_mu_` (evicted automatically on abort via `PostAbortCallback`).
- **DDL Referential & Write Guards**: `CheckTableWriteCompatible` prevents concurrent writes against incompatibly altered schemas; `RENAME` acquires dual MDL locks on both old and new names; `DROP` checks view/FK dependencies.
- **Deferred Physical Drop (`DeferredDropQueue`)**: `DROP TABLE`, `DROP INDEX`, `TRUNCATE`, and columnar replica retirement record old `storage_id` ranges and `columnar_replica_ids` into `cf_sys` and physically issue `DeleteRange` + targeted `CompactKeyRanges` + replica directory unlinking only once `oldest_active_read_ts >= drop_ts`.
- **Lock-Free Sequences (`SequenceManager`)**: Pre-allocates sequence batches in `cf_sys` and serves `nextval()` via atomic fetch-add with zero lock contention across concurrent OLTP writers.

---

## Background MVCC GC & Crash Recovery Guarantees

### MVCC Garbage Collection (`MvccGc` / `VACUUM`)
- Computes `safe_gc_ts = min(oldest_active_read_ts, columnar_manager->MinDurableAppliedTs())`.
- Advances RocksDB's native `full_history_ts_low` across all UDT Column Families (`cf_data`, `cf_index`, `cf_meta`) so background compactions naturally drop obsolete MVCC versions and tombstones strictly older than `safe_gc_ts`.
- Reclaims eligible `DeferredDropQueue` entries via targeted `CompactKeyRanges` (avoiding disruptive full-DB compactions during normal operation) and schedules cooperative `L2_OLAP` columnar compaction when segment/delete thresholds are crossed.
- Explicit `VACUUM` flushes active columnar replicas, reclaims deferred drops, compacts eligible replicas, and invokes `CompactData`.

### Crash Recovery (`SIGKILL` Verified)
RockSQL is tested against real `SIGKILL` process crashes across 7 recovery scenarios (`sigkill_crash_recovery_test.cpp`):
1. **Committed WAL durability**: RocksDB WAL replays atomically on `Open()`, restoring `CommitWatermarkTracker` from `max(cf_sys["meta:last_commit_ts"], engine->FullHistoryTsLow())`.
2. **Uncommitted large-txn cleanup**: Any partial `pending_large_txn:*` chunks are purged cleanly before accepting connections.
3. **Stale spill cleanup**: All orphaned `*.spill` files under `<data_dir>/tmp` are unlinked on startup.
4. **Deferred drop resumption**: Persisted `DeferredDropQueue` entries reload from `cf_sys` and resume reclamation seamlessly.
5. **Zero-WAL columnar recovery**: `ColumnarManager::RecoverOnOpen()` cleans up `.tmp*` / unowned `r_<id>` directories, validates `manifest.pb` and `.pax`/`.del` checksums, and replays `(applied_ts, recovered_ts]` from RocksDB UDT history (or rebuilds from the snapshot).
