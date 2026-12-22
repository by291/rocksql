# Concurrency Control

RockSQL enforces transactional isolation and schema-vs-DML safety through two orthogonal, strictly layered lock managers:

1. **`LockManager`** (`src/txn/lock_manager.{hpp,cpp}`): Striped 64-shard pessimistic lock manager unifying row locks (`TUPLE`), 6-mode PostgreSQL Metadata Locks (`RELATION` / `OBJECT`), non-blocking row-to-table lock escalation, and cross-layer Wait-For Graph deadlock detection.
2. **`SsiManager`** (`src/txn/ssi_manager.{hpp,cpp}`): Table-sharded Serializable Snapshot Isolation (SSI) manager tracking `SIRead` predicate locks and `rw`-antidependencies with dynamic `RO_SAFE` promotion, `O(1)` lazy min-heap pruning, and zero-polling `READ ONLY DEFERRABLE` safe snapshots.

Related documentation:
- [MVCC Transaction Engine](./transactions.md)
- [Transactional Catalog](./catalog.md)
- [Declarative Partitioning & Automated Lifecycle](./partitioning.md)
- [Low-Latency Non-MVCC KV Engine (`cf_kv`)](./kv-engine.md)
- [Engineering Conventions](../development/conventions.md) (Global Engine Lock Hierarchy DAG)
- [Operational Runbooks](../operations/runbooks.md)

> **Non-MVCC `cf_kv` Bypass**: Operations on `KvStore` (`cf_kv`) never acquire `LockManager` row/MDL locks or `SsiManager` `SIRead` predicates; per-key linearizability is enforced inside `KvStore` via 1,024 cache-line-aligned RMW stripe mutexes (see [Low-Latency Non-MVCC KV Engine](./kv-engine.md)).

---

## 1. Striped 64-Shard `LockManager` (Row Locks & 6-Mode MDL)

`LockManager` (`src/txn/lock_mode.hpp`, `src/txn/lock_manager.{hpp,cpp}`) unifies pessimistic row locks (`TUPLE`, keys `0x01`/`0x02`) and PostgreSQL-compatible Metadata Locks (`RELATION` / `OBJECT`, leading-NUL keys `"\x00mdl:tbl:..."`, `"\x00mdl:idx:..."`, `"\x00mdl:seq:..."`, `"\x00mdl:typ:..."`, `"\x00mdl:stx:..."`, `"\x00mdl:sch:..."`) plus internal table data-lock intents (`"\x00row:tbl:" + 4B BE table_id`).

### 1.1 PostgreSQL 6-Mode Conflict Matrix & Lattice Join

Each holder stores a 1-byte mode bitmask (`HolderInfo::mode_mask`, matching PostgreSQL `PROCLOCK.holdMask`), preserving multi-mode re-entrancy and savepoint downgrades without losing previously held modes. `TUPLE` row locks use aliases `SHARE = ACCESS_SHARE` and `EXCLUSIVE = ACCESS_EXCLUSIVE`.

| Mode (Bit) | Typical Callers | Conflicts With | Dominated By (`LockDominatedByMask`) |
|---|---|---|---|
| `ACCESS_SHARE` (1) | `SELECT`, `TUPLE SHARE` | `{6}` | `{1, 2, 3, 4, 5, 6}` |
| `ROW_EXCLUSIVE` (2) | `INSERT`/`UPDATE`/`DELETE`, FK child | `{4, 5, 6}` | `{2, 3, 5, 6}` |
| `SHARE_UPDATE_EXCLUSIVE` (3) | `ANALYZE`, `AUTO-ANALYZE`, `CREATE/DROP STATISTICS`, online sidecar backfills | `{3, 4, 5, 6}` | `{3, 5, 6}` |
| `SHARE_LOCK` (4) | Self-compatible read-only schema lock, escalated `SHARE` data lock | `{2, 3, 5, 6}` | `{4, 5, 6}` |
| `SHARE_ROW_EXCLUSIVE` (5) | `CREATE INDEX`, FK parent DDL | `{2, 3, 4, 5, 6}` | `{5, 6}` |
| `ACCESS_EXCLUSIVE` (6) | `ALTER`/`DROP`/`TRUNCATE TABLE`, `TUPLE EXCLUSIVE`, escalated write data lock | `{1, 2, 3, 4, 5, 6}` | `{6}` |

Because `(ROW_EXCLUSIVE, SHARE_LOCK)` and `(SHARE_UPDATE_EXCLUSIVE, SHARE_LOCK)` are incomparable in the PostgreSQL lock lattice, `MergeLockMode(a, b)` promotes both pairs to their exact least upper bound `SHARE_ROW_EXCLUSIVE` (all other pairs return `std::max(a, b)`).

### 1.2 Sharding, `FastPathStrongRelationLocks` & 3-Level Lock DAG

`LockManager::State` shards lock tracking across:
- `wfg_mu` (**L0**): Cold-path mutex protecting the Wait-For Graph `wait_for`, touched **only** during blocking contention, contended WFG refreshes, and `HasWaiterForHolder()`.
- `txn_shards[0..63]` (**L1**, `alignas(64)`): Per-transaction state (`held_locks`, `fp_slots_[16]`, `row_locks_by_table`, `undo_log`, `stmt_undo_mark`, `savepoint_undo_marks`) plus shard-local lock-acquisition telemetry counters (eliminating global atomic false sharing across cores), indexed by `(txn_id ^ (txn_id >> 6)) & 63`.
- `key_shards[0..63]` (**L2**, `alignas(64)`): Per-key `LockBucket` tables and shard-local `std::condition_variable`, indexed by `HashBytes64(key) & 63`.

**Strict 3-Level Lock DAG (Zero Cycles)**:
```text
wfg_mu (L0) -> txn_shards[0..63].mu (L1, ascending) -> key_shards[0..63].mu (L2, ascending)
```

**PostgreSQL-Style `FastPathStrongRelationLocks`**:
- `strong_lock_counts_` is an array of `kStrongLockBuckets = 1024` `std::atomic<uint32_t>` counters indexed by `HashBytes64(key) & 1023`.
- Each transaction owns `kFastPathSlots = 16` inline `FastPathSlot`s inside `TxnLockState`.
- Weak `RELATION` and `OBJECT` metadata locks (`ACCESS_SHARE`, `ROW_EXCLUSIVE`) plus internal `"\x00row:tbl:"` data-lock intents check `strong_lock_counts_[bucket] == 0` under `TxnShard::mu` (L1) only—recording the lock in `fp_slots_` with **zero `KeyShard::mu` (L2) contention**.
- Strong `RELATION` and `OBJECT` lockers (`SHARE_LOCK`, `SHARE_ROW_EXCLUSIVE`, `ACCESS_EXCLUSIVE`) arm a `ScopedStrongBucketGuard` (`fetch_add(1, seq_cst)` on `strong_lock_counts_[bucket]`) and execute `TransferFastPathLocksForKey()`—sweeping `txn_shards[0..63]` in ascending L1 order to move matching fast-path slots into `key_shards[ks]` (L2)—before entering normal conflict checking. Strong bucket decrements are deferred via `ApplyStrongBucketDecrements()` strictly after releasing L2 and L1.

### 1.3 Conflict-Aware Fairness, Deadlock DFS, `NOWAIT` & `SKIP LOCKED`

`CanGrantLocked()` enforces three rules in order:
1. **Re-Entrancy**: Immediate grant if `(holder.mode_mask & LockDominatedByMask(mode)) != 0`.
2. **Existing-Holder Upgrade Priority**: If `txn_id` already holds any mode on the bucket and no *other* holder conflicts with `mode`, grant immediately ahead of queued non-holder waiters to prevent false upgrade self-deadlocks.
3. **Conflict-Aware Fairness**: Fresh requesters queue behind an earlier waiter **only** if that waiter's `requested_mode` conflicts with `mode`. A queued `SHARE_ROW_EXCLUSIVE` (`CREATE INDEX`) or `SHARE_UPDATE_EXCLUSIVE` (`ANALYZE`) never stalls incoming `ACCESS_SHARE` (`SELECT`) readers, while a queued `ACCESS_EXCLUSIVE` (`ALTER/DROP TABLE`) prevents reader starvation.

Wait policies (`LockWaitPolicy`):
- **`NOWAIT`**: Fails immediately on contention with SQLSTATE `55P03` (`LOCK_NOT_AVAILABLE`).
- **`SKIP_LOCKED`**: Returns `LockAcquireOutcome::SKIPPED` immediately on contention without modifying locks or waiting.
- **`BLOCK`**: Computes `direct_blockers` (all conflicting holders plus, for non-upgrades, earlier conflicting waiters) and runs iterative DFS `HasCycleLocked()` over `state.wait_for` under `wfg_mu`. Any cross-layer `RowLock <-> MDL` cycle immediately rejects the arriving waiter with SQLSTATE `40P01` (`DEADLOCK_DETECTED`). Otherwise the waiter sleeps on its target `KeyShard::cv` with `ScopedWaitCancelCallback` registered strictly outside all `LockManager` mutexes, honoring `lock_timeout_ms` (`55P03`), `statement_timeout` (`57014`), and admin termination (`57P01`).
- **Delegated WFG Cycle Detection (`delegating_owner_id`)**: When an autonomous short DDL transaction (`auto_txn`, e.g., `PartitionLifecycleManager::EnsureAutoPartitionForRow()`) acquires MDL on behalf of `caller_txn`, it passes `delegating_owner_id = caller_txn->txn_id()`. `HasCycleLocked()` treats the synchronous delegation edge `delegating_owner_id -> txn_id` as active during DFS, detecting both direct self-conflicts (`55000`) and cross-owner FIFO cycles (`40P01`).
- **Atomic `DowngradeAndCoGrant()` Handoff**: Before committing an autonomously created child partition, `LockManager::DowngradeAndCoGrant()` atomically downgrades `AE(child_new)`, releases `SUE(parent)`, and grants `RE(child_new)` to `caller_txn` with zero lock gap and zero AB-BA deadlock risk.

### 1.4 Partition & CAGG Canonical MDL Closures (`online_storage_ops`)

Multi-table partition DDL, autonomous partition creation, `TIERED`/`APPEND_ONLY` online transitions, and Continuous Aggregate refreshes all acquire MDL locks in strict canonical order (`SCHEMA < TABLE < INDEX < SEQUENCE`, sorted by `(domain, schema, name)` and coalesced via `MergeLockMode`) via `online_storage_ops::AcquireCanonicalMdlTargets()` (`src/server/online_storage_ops.{hpp,cpp}`):
- **Phase-1 out-of-lock `.pax` build** (`BuildPhase1MdlTargets`): `SCHEMA(AS)` + `TABLE(table, SUE)`.
- **Phase-2 atomic catalog flip** (`BuildPhase2MdlTargets`): `TABLE(table, AE)` + optional `TABLE(parent, SUE)` + covering `SCHEMA(AS)`.
- **Autonomous partition creation** (`BuildAutoCreateMdlTargets`): `SCHEMA(AS)` + `TABLE(parent, SUE)` + `TABLE(child_new, AE)` + `TABLE(fk_ref, SRE)` + parent index locks (with `delegating_owner_id`).
- **Continuous Aggregate refresh**: Acquires `ACCESS_SHARE` on the source relation and `SHARE_UPDATE_EXCLUSIVE` / `ROW_EXCLUSIVE` on the hidden `pg_rocksql_internal.__cagg_<id>` backing table inside `ResourceScheduler`'s `L2_OLAP` task without nesting `CatalogStore` or `PaxSegmentLedger` locks.

### 1.5 Non-Blocking Row-to-Table Lock Escalation & Non-Destructive Undo

To bound lock-table memory during bulk `UPDATE`/`DELETE`/`SELECT ... FOR UPDATE` scans:
- Every `TUPLE` lock on `table_id != 0` pairs with an internal table data-lock intent (`ACCESS_SHARE` or `ROW_EXCLUSIVE`) on `EncodeTableDataLockKey(table_id)` (`"\x00row:tbl:" + 4B BE table_id`), recorded via the fast path once per `(txn, table)`.
- When `TableRowLockInfo::count` reaches `row_lock_escalation_threshold` (default `5000`, range `[0, 10'000'000]`, `0` disables), `TryEscalateTableDataLock()` runs outside all locks:
  1. Arms `ScopedStrongBucketGuard` and runs `TransferFastPathLocksForKey()` (`L1 asc -> L2`).
  2. Locks `TxnShard` (L1) -> `KeyShard[tbl_ks]` (L2) and checks `CanGrantLocked()` for `ACCESS_EXCLUSIVE` (if `ROW_EXCLUSIVE` intent is present) or `SHARE_LOCK` (read-only intent).
  3. **If contended**: Skips with **zero waiting and zero deadlock risk**, increments `row_lock_escalation_skips`, and backs off `next_retry_at = count + threshold`.
  4. **If uncontended**: Grants the table data lock, marks all superseded `TUPLE` entries in `txn.undo_log` as `skipped = true` **in-place** (non-destructive undo—preserving all `stmt_undo_mark`, `savepoint_undo_marks`, and `CaptureUndoMark()` offsets), tracks `stmt_escalation_base_mark` so partial `RollbackToUndoMark()` preserves the lock while full statement rollback releases it cleanly (unless `retain_escalated_for_txn` is set by prior committed statements or active savepoints), and releases all individual `TUPLE` locks in ascending `KeyShard` order.

---

## 2. Table-Sharded `SsiManager` (Serializable Snapshot Isolation)

`SsiManager` (`src/txn/ssi_manager.{hpp,cpp}`) implements PostgreSQL-style Serializable Snapshot Isolation (Cahill et al. / Ports & Grittner) detecting dangerous `rw`-antidependency structures (`T1 --rw--> T2 --rw--> T3`) and raising SQLSTATE `40001` (`SERIALIZATION_FAILURE`).

### 2.1 Sharded Concurrency, Escalation & Lock Hierarchy

- **`graph_mu` (`std::shared_mutex`, SSI-L0)**: Concurrent `SERIALIZABLE` readers (`OnReadPoint`, batched `MultiGet` `OnReadPoints`, `OnReadRange`) run under `shared_lock(graph_mu)`, promoting to `unique_lock(graph_mu)` only when a concurrent committed write matches and requires recording an `rw`-edge.
- **64 `TableSsiShard`s (`table_shards[table_id & 63]`, SSI-L1)**: Each shard holds:
  - `readers_by_table[table_id][txn_id]` (`TablePredLocks`: `table_lock`, `point_keys`, `ranges`).
  - `writers_by_table[table_id]` (`std::deque<CommittedTableWrite>` ordered by `commit_ts` for range/table probes).
  - `writers_by_key_by_table[table_id][key]` (`O(1)` point-read secondary index for non-escalated writers).
  - `table_lock_writers_by_table[table_id]` (compact index for escalated bulk writers).
  - `dropped_by_table[table_id]` (dropped/truncated tables treated as whole-table writes).
- **256-Lock Escalation Caps**:
  - **Predicate lock escalation**: Per-table `SIRead` locks escalate to `table_lock = true` at `kDefaultMaxPredLocksPerTable = 256` (full-table prefix scans register `table_lock = true` directly in `O(1)`).
  - **Write-set escalation**: Committed RW write sets escalate per table to `table_write_lock = true` at `kDefaultMaxWriteLocksPerTable = 256` (both early in `TxnManager` Stage 1 and in `SsiManager::BuildWriteSets()`), bounding retained SSI RAM to `O(1)` per `(txn, table)` even when a long OLAP scan pins pruning.
- **SSI Lock Hierarchy**:
  ```text
  LockManager MDL -> CatalogStore::snapshot_stripes_ -> [TxnManager Active Leader Role]
    -> SsiManager::graph_mu (SSI-L0)
      -> TableSsiShard[0..63].mu (SSI-L1, sorted dedup asc)
        -> SsiTxn::touched_tables_mu (SSI-L2 leaf) / ActiveTxnRegistry::Shard::mu (leaf)
  ```

### 2.2 Dangerous-Structure Detection & Same-Batch Validation

`ValidateCommit()` is strictly pure on `40001` failure and accounts for earlier accepted siblings in `committing_txn_ids`:
- **Step 0 (Pending Doom)**: Rejects if `txn.doomed` or targeted by any `committing` peer's `pending_txns_to_doom`.
- **Step 1 (Incoming `rw` Discovery)**: Probes only `TableSsiShard::readers_by_table[tid]` for modified/dropped/truncated tables (`r.read_ts < candidate_commit_ts`), skipping `safe_snapshot_exempt` and `ro_safe` readers.
- **Step 2 (Pattern A: `T1 --rw--> T --rw--> T3`)**: Rejects if `T` has a committed/committing `out_conflict` (`effective_min_out_ts`) and any incoming RW conflict (or read-only `T1` with `T1.read_ts >= effective_min_out_ts`).
- **Step 3 (Pattern B: `T --rw--> T2 --rw--> T3`)**: Rejects if any committed/committing `out_conflict` `T2` already has an outgoing committed/committing conflict (checked immediately on read matches, on `OnReadOnlyCommit` including the `committing_txn_ids` Fekete window, and on RW `ValidateCommit`).
- **Step 4 (Pattern C: `T1 --rw--> T2 --rw--> T`)**: For newly discovered incoming conflicts from already committed/committing `T2`, rejects if `T1` is committed/committing RW, or records active RW `T1` in `prepared->txns_to_doom` (applied atomically in `FinalizeCommitBatch()`).

### 2.3 `RO_SAFE` Optimization, Lazy Min-Heap Pruning & Zero-Polling `DEFERRABLE`

- **`RO_SAFE` Dynamic Promotion (`InitializeReadOnlySafetyLocked` / `PromoteReadOnlySafeLocked`)**:
  - A `SERIALIZABLE READ ONLY` transaction `R` can suffer a Fekete read-only anomaly only from an overlapping RW transaction `W` that acquires an `out_conflict` to a transaction committed `<= R.read_ts`. Any RW transaction starting *after* `R` has `read_ts >= R.read_ts` and can never create such an edge.
  - At registration, if no already-committed RW transaction `C` has `C.commit_ts > R.read_ts && C.min_committed_out_ts <= R.read_ts`, `R` registers on every currently active RW transaction's `ro_dependents` set.
  - Immediately if no RW transactions are active—or dynamically once all tracked RW peers finish harmlessly (abort, commit read-only, switch to `READ ONLY`, or commit with `min_committed_out_ts > R.read_ts`)—`R` is promoted to `RO_SAFE`: all its `SIRead` predicate locks and `out_conflicts` are shed, `R.read_ts` is unpinned from `active_read_ts_counts`, and future reads incur zero SSI overhead.
- **O(1) Lazy Min-Heap Pruning (`CleanupCommittedLocked`)**:
  - Tracks `active_read_ts_counts` (`std::map<uint64_t, uint32_t>`) and `deferrable_waiter_read_ts_counts` to compute `prune_floor = min(min_active_read_ts, min_deferrable_wait_ts)` in `O(1)`.
  - Pops obsolete committed transactions from `cleanup_min_heap` (`(finished_at_global_ts, txn_id)`) whenever `top.finished_ts <= prune_floor` (deferring any `txn_id` pinned in `deferrable_wait_pinned_txns`), exiting in `O(1)` when nothing is reclaimable.
- **Zero-Polling `SERIALIZABLE READ ONLY DEFERRABLE` (`AcquireSafeSnapshot`)**:
  - Invoked strictly **before** acquiring statement MDL (`TxnStatementScope`) so waiting never holds MDL locks or deadlocks against concurrent RW DDL.
  - Samples and pins `candidate_s`, collects currently active RW transactions into `wait_set`, pins `candidate_s` and `wait_set` via RAII `DeferrableIterationPinGuard`, and sleeps on `std::condition_variable_any` (`ScopedWaitEvent("IPC", "SafeSnapshot")` + `ScopedBlockingWait`) with `ScopedWaitCancelCallback` registered outside `graph_mu` (honoring `statement_timeout` `57014` and `ADMIN_SHUTDOWN` `57P01`).
  - Once all `wait_set` transactions complete, retries if any committed RW `W` in `wait_set` has `W.min_committed_out_ts <= candidate_s`; otherwise erases `txn_id` from `SsiManager` and marks `txn->safe_snapshot_exempt_ = true` for lock-free, anomaly-free execution.

---

## 3. Live Lock Introspection (`pg_catalog.pg_locks`)

`pg_catalog.pg_locks` (`src/catalog/pg_catalog/rocksql_telemetry_views.cpp`) snapshots `LockManager` (held and waiting `TUPLE`, `RELATION`, and `OBJECT` locks) and `SsiManager` (`SIReadLock` predicate locks) **independently**, ensuring their mutexes are never nested with each other or with `CatalogStore::snapshot_stripes_`. Like `pg_stat_activity`, `pg_locks` bypasses table MDL acquisition (`IsLockFreeTableRef`) so operators can always diagnose deadlocks and blocked DDL queues without blocking on the locks they are inspecting.
