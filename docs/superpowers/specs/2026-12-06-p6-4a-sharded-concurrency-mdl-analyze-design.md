# Phase 6.4a Design Spec — Sharded Locks/SSI/Registry, Multi-Granularity Online MDL & Short-Snapshot `ANALYZE` (H8, H9-a)

- **Date**: 2026-12-06
- **Milestone**: Phase 6.4a (HTAP Architecture Hardening Roadmap — Targets **H8**, **H9-a**)
- **Status**: Builder-Checked (`pro` audit complete — all 8 CRITICAL, 4 HIGH, and 3 MEDIUM findings resolved below)
- **Baseline**: Phases 1–6.3 complete (`691faac`, `842/842` non-E2E + `97/97` live wire E2E passing, `0` warnings, `0` `dynamic_cast` in `pipeline.cpp`).
- **Scope**:
  - **H8.1**: Striped 64-shard `LockManager` (per-shard mutex + per-shard CV + cold-path WFG deadlock detection, zero global lock on uncontended hot paths).
  - **H8.2**: PostgreSQL-authentic 6-mode multi-granularity table/object MDL matrix with conflict-aware fairness (online `CREATE INDEX` alongside `SELECT`; online `ANALYZE` / `AUTO-ANALYZE` / `CREATE|DROP STATISTICS` alongside BOTH `SELECT` and DML; online FK parent lock alongside `SELECT`).
  - **H8.3**: 64-shard `ActiveTxnRegistry` with $O(1)$ GC watermark maintenance, `seq_cst` Dekker no-overshoot proof, and dirty-handshake publication.
  - **H8.4**: Table-sharded `SsiManager` (`shared_mutex` graph + 64 `TableSsiShard`s), $O(1)$ committed-writer key lookup, bounded write-set escalation (`256` keys -> `table_write_lock`), batch `MultiGet` SIRead recording, and $O(1)$ lazy min-heap pruning.
  - **H9-a**: Per-table short-snapshot bare `ANALYZE;` and two-phase `ScanAndSampleTable` -> immediate snapshot release -> `BuildTableStatsFromSample` + `UpdateTableStats` for both `ANALYZE` and `AUTO-ANALYZE`.
- **Non-Goals**:
  - Dedicated `cf_index` column family and native RocksDB `DB::MultiGet` batching (deferred to **Phase 6.4b**, H9-b).
  - `CREATE INDEX CONCURRENTLY` (concurrent DML during index backfill — `CREATE INDEX` uses `ShareRowExclusiveLock`, allowing concurrent `SELECT`s while still blocking concurrent writes during backfill).

---

## 1. Architectural Invariants & Global Engine Lock Hierarchy

All Phase 6.4a components MUST strictly preserve the global lock ordering DAG (zero lock inversions, zero nested leaf locks):

```text
SessionActivity::mu_                                (strict leaf — never nested with any LockManager/SsiManager/Catalog lock)

LockManager::wfg_mu_                     (LM-L0, cold contention / WFG refresh / HasWaiterForHolder ONLY)
  -> LockManager::TxnShard[0..63].mu     (LM-L1, ascending shard index if multiple)
    -> LockManager::KeyShard[0..63].mu   (LM-L2, ascending shard index if multiple)

Logical Engine Acquisition Order:
  LockManager MDL
    -> Catalog::cache_mu_
      -> [TxnManager Active Leader Role]
        -> SsiManager::graph_mu_                    (SSI-L0, std::shared_mutex)
          -> SsiManager::TableSsiShard[0..63].mu    (SSI-L1, sorted & deduplicated ascending shard index)
            -> SsiTxn::touched_tables_mu            (SSI-L2, leaf)
          -> ActiveTxnRegistry::Shard[0..63].mu     (ATR-L1, leaf)
```

Additional hard invariants:
1. **Zero layering violations**: `src/txn/` and `src/storage/` MUST remain completely free of `#include "execution/..."` or `#include "server/..."`.
2. **Zero `dynamic_cast`** in `src/execution/pipeline.cpp`.
3. **Zero polling**: Every blocking wait (`LockManager::Acquire`, `SsiManager::AcquireSafeSnapshot`) registers `ScopedWaitCancelCallback` strictly outside internal mutexes, wraps ONLY the CV sleep in `ScopedBlockingWait`, and honors `57P01` > `57014` > `55P03` / `40P01`.
4. **Backward compatibility of `TUPLE` row locks**: `RowLockMode::SHARE` (`ShareLock`) and `RowLockMode::EXCLUSIVE` (`ExclusiveLock`) preserve 100% of existing row-lock, `NOWAIT`, `SKIP LOCKED`, EPQ, savepoint downgrade, and `pg_locks` semantics.

---

## 2. H8.1 & H8.2 — Striped `LockManager` & PostgreSQL 6-Mode Multi-Granularity MDL

### 2.1 Lock Modes & Symmetric Conflict Matrix (`src/txn/lock_manager.hpp`)

Extend `enum class RowLockMode : uint8_t` with PostgreSQL's 6 table/object lock strengths while preserving `SHARE` and `EXCLUSIVE` as exact aliases for `TUPLE` row locks and legacy callers:

```cpp
enum class RowLockMode : uint8_t {
  ACCESS_SHARE = 1,            // PG AccessShareLock       (TUPLE: ShareLock)
  ROW_EXCLUSIVE = 2,           // PG RowExclusiveLock      (DML target/FK-child MDL)
  SHARE_UPDATE_EXCLUSIVE = 3,  // PG ShareUpdateExclusiveLock (ANALYZE, CREATE/DROP STATISTICS)
  SHARE_LOCK = 4,              // PG ShareLock             (self-compatible read-only schema lock)
  SHARE_ROW_EXCLUSIVE = 5,     // PG ShareRowExclusiveLock (CREATE INDEX, FK parent DDL lock)
  ACCESS_EXCLUSIVE = 6,        // PG AccessExclusiveLock   (DROP/TRUNCATE/ALTER/CREATE TABLE; TUPLE: ExclusiveLock)

  // Exact backward-compatible aliases for TUPLE row locks and 2-mode callers:
  SHARE = ACCESS_SHARE,
  EXCLUSIVE = ACCESS_EXCLUSIVE,
};
```

Define two 7-entry `constexpr` bitmask tables (`kLockModeBit(m) = uint8_t{1u << static_cast<uint8_t>(m)}`, bits 1..6 fit inside `uint8_t`):

| Mode (`m`) | Bit | `kLockConflictMask[m]` (Conflicts With) | `kLockDominatedByMask[m]` (Re-Entrancy) | `pg_locks.mode` (`RELATION`/`OBJECT`) | `pg_locks.mode` (`TUPLE`) |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `ACCESS_SHARE` (1) | `1<<1` | `{6}` | `{1, 2, 3, 4, 5, 6}` | `AccessShareLock` | `ShareLock` |
| `ROW_EXCLUSIVE` (2) | `1<<2` | `{4, 5, 6}` | `{2, 5, 6}` | `RowExclusiveLock` | — |
| `SHARE_UPDATE_EXCLUSIVE` (3) | `1<<3` | `{3, 4, 5, 6}` | `{3, 5, 6}` | `ShareUpdateExclusiveLock` | — |
| `SHARE_LOCK` (4) | `1<<4` | `{2, 3, 5, 6}` | `{4, 5, 6}` | `ShareLock` | — |
| `SHARE_ROW_EXCLUSIVE` (5) | `1<<5` | `{2, 3, 4, 5, 6}` | `{5, 6}` | `ShareRowExclusiveLock` | — |
| `ACCESS_EXCLUSIVE` (6) | `1<<6` | `{1, 2, 3, 4, 5, 6}` | `{6}` | `AccessExclusiveLock` | `ExclusiveLock` |

Properties verified:
- **Exact symmetry**: `Conflicts(a, b) == Conflicts(b, a)` for all `a, b in 1..6`.
- **Exact `TUPLE` parity**: Restricting to `{ACCESS_SHARE (1), ACCESS_EXCLUSIVE (6)}` reproduces the exact 2-mode matrix (`1 vs 1 = OK`, `1 vs 6 = CONFLICT`, `6 vs 6 = CONFLICT`).
- **Bitmask holder representation**: Each holder in `LockBucket::holders` stores `struct HolderInfo { uint8_t mode_mask = 0; uint32_t session_pid = 0; }` (`TxnLockState::held_locks` maps `key -> uint8_t mode_mask`; `LockUndoEntry` stores `uint8_t prev_mask`).
- **Re-entrant metadata refresh**: Even on re-entrant hits (`(holder.mode_mask & kLockDominatedByMask[req]) != 0`), `GrantLockLocked` refreshes `bucket.table_id` (`0 -> non-zero`) and `holder.session_pid` (`0 -> non-zero`), emitting no undo entry.
- **Lattice join `MergeMdlMode(RowLockMode a, RowLockMode b)`** (used in `CanonicalizeMdlTargets` at `mdl_extractor.cpp:1255, 1268` instead of raw `>`):
  - `(ROW_EXCLUSIVE, SHARE_LOCK)` or `(SHARE_UPDATE_EXCLUSIVE, SHARE_LOCK)` (in either order) promote to `SHARE_ROW_EXCLUSIVE`.
  - All other pairs return `std::max(a, b)`.
- **Deterministic `Snapshot()` emission**: For each holder's `mode_mask`, emit every **un-dominated** set bit (i.e., bit `m` such that no strictly stronger dominating bit in `kLockDominatedByMask[m] & ~kLockModeBit(m)` is also set in `mode_mask`). Any chain within `{1, 2, 3, 5, 6}` emits exactly 1 entry (the strongest held mode); an incomparable pair `{ROW_EXCLUSIVE, SHARE_LOCK}` emits 2 entries. Sort deterministically by `(txn_id, kind, table_id, !granted, mode, key)`.

### 2.2 Conflict-Aware Queueing, Upgrade Priority & 6-Mode WFG (`CanGrantLocked` / `BlockersMatchLocked`)

Inside `KeyShard::mu`, for a request `(txn_id, req_mode)` on `bucket`:
1. **Re-entrancy**: If `txn_id` is in `bucket.holders` and `(holder.mode_mask & kLockDominatedByMask[req_mode]) != 0`, return `true`.
2. **Holder conflict**: If ANY `other != txn_id` in `bucket.holders` has `(other.mode_mask & kLockConflictMask[req_mode]) != 0`, return `false`.
3. **Upgrade priority**: If `txn_id` is ALREADY in `bucket.holders` (`is_holder == true`), return `true`! (Upgrades take priority ahead of non-holder queued waiters, preventing false self-deadlocks.)
4. **Conflict-aware fairness (fresh non-holder requester)**: Iterate `bucket.waiters` up to `txn_id`'s own entry (if present). If ANY earlier waiter `w` has `(kLockModeBit(w.requested_mode) & kLockConflictMask[req_mode]) != 0`, return `false`. Otherwise return `true`.

`ComputeDirectBlockersLocked(bucket, txn_id, req_mode)`:
- Adds every `other != txn_id` in `bucket.holders` with `(other.mode_mask & kLockConflictMask[req_mode]) != 0`.
- If `!is_holder`, ALSO adds every earlier waiter `w` in `bucket.waiters` (stopping at `w.txn_id == txn_id`) with `(kLockModeBit(w.requested_mode) & kLockConflictMask[req_mode]) != 0`.

`BlockersMatchLocked(bucket, txn_id, req_mode, recorded_blockers)`:
- Uses the exact same 6-mode conflict bitmask rule against a **stack-local `recorded_blockers` set** owned by `Acquire()` (NEVER reads `state->wait_for` under `key_lock` alone, eliminating any C++ data race!).

### 2.3 64-Shard Striped Architecture & Cold-Path WFG (`src/txn/lock_manager.{hpp,cpp}`)

```cpp
static constexpr size_t kNumKeyShards = 64;
static constexpr size_t kNumTxnShards = 64;

struct alignas(64) KeyShard {
  mutable std::mutex mu;
  std::condition_variable cv;
  std::unordered_map<std::string, LockBucket, TransparentStringHash,
                     std::equal_to<>>
      table;
};

struct alignas(64) TxnShard {
  mutable std::mutex mu;
  std::unordered_map<uint64_t, TxnLockState> txns;
};

struct State {
  mutable std::mutex wfg_mu;  // Level 0 (cold contention / WFG refresh / HasWaiterForHolder ONLY)
  std::unordered_map<uint64_t, std::unordered_set<uint64_t>> wait_for;

  std::array<TxnShard, kNumTxnShards> txn_shards;  // Level 1
  std::array<KeyShard, kNumKeyShards> key_shards;  // Level 2
};
```

**Strict Lock Hierarchy**: `wfg_mu` (L0) -> `TxnShard[0..63].mu` (L1, asc) -> `KeyShard[0..63].mu` (L2, asc).

- **Hot Path (`Acquire` uncontended / `NOWAIT` / `SKIP_LOCKED`)**:
  - Locks ONLY `txn_shards[TxnShardIdx(txn_id)].mu` (L1) -> `key_shards[KeyShardIdx(logical_key)].mu` (L2).
  - Never touches `wfg_mu` on uncontended acquires!
  - If `CanGrantLocked` is `true`, updates `bucket.holders`, `txn.held_locks`, and `txn.undo_log`.
  - **Dynamic 6-Mode Upgrade WFG Refresh**: If `prev_mask != 0 && new_mask != prev_mask` (holder actually expanded its held modes) **AND** `!bucket.waiters.empty()`: after unlocking L2 & L1, acquire `wfg_mu` (L0) -> `KeyShard[k].mu` (L2), refresh `state->wait_for[w.txn_id]` via `ComputeDirectBlockersLocked` for every waiter `w` on `logical_key`, unlock L2 & L0, and call `KeyShard[k].cv.notify_all()`. Zero cost when `bucket.waiters.empty()` or on non-upgrade re-entry, and 100% eliminates missed dynamic 6-mode upgrade cycles!
- **Cold Blocking Path (`Acquire` when `BLOCK` must wait)**:
  1. Unlocks L2 & L1.
  2. Registers `ScopedWaitCancelCallback` strictly outside ALL `LockManager` mutexes, capturing `std::weak_ptr<State>` and `size_t key_shard_idx`; on cancel, locks ONLY `key_shards[key_shard_idx].mu`, unlocks, and calls `key_shards[key_shard_idx].cv.notify_all()`.
  3. Acquires **`wfg_mu` (L0) -> `TxnShard[t]` (L1) -> `KeyShard[k]` (L2)**:
     - Checks `activity->CheckCancelled()`, then `CanGrantLocked`. If now grantable, grants (refreshing WFG for any remaining waiters under already-held `wfg_mu` + `KeyShard[k]` if upgraded!) & returns `ACQUIRED`.
     - Computes stack-local `recorded_blockers = ComputeDirectBlockersLocked(...)`, checks `HasCycleLocked(state->wait_for, txn_id, recorded_blockers)`. If cycle -> returns `40P01`.
     - Appends `WaitEntry` to `bucket.waiters`, records `txn.waiting_key` / `txn.waiting_mode`, stores `state->wait_for[txn_id] = recorded_blockers`.
     - Unlocks `TxnShard[t]` (L1) and `wfg_mu` (L0), **retaining `std::unique_lock<std::mutex> key_lock(KeyShard[k].mu)`**.
  4. Wait loop (holding ONLY `key_lock` on `KeyShard[k]`):
     - Checks wake condition under `key_lock`: `cancelled`, `CanGrantLocked`, `lock_deadline_exceeded`, or `!BlockersMatchLocked(bucket, txn_id, mode, recorded_blockers)` (reading ONLY stack-local `recorded_blockers`, zero access to `state->wait_for`!).
     - If none triggered: sleeps on `KeyShard[k].cv.wait` / `cv.wait_until` inside `ScopedBlockingWait`.
     - Once triggered: unlocks `key_lock`, re-acquires **`wfg_mu` (L0) -> `TxnShard[t]` (L1) -> `KeyShard[k]` (L2)**, and evaluates in strict precedence:
       1. `activity->CheckCancelled()` (`57P01` > `57014`) -> remove `WaitEntry`, clear `waiting_key`, erase `wait_for[txn_id]`, refresh `wait_for` for remaining waiters on `logical_key`, unlock, notify `KeyShard[k].cv` if waiters remain, return cancel status.
       2. `CanGrantLocked` -> remove `WaitEntry`, clear `waiting_key`, erase `wait_for[txn_id]`, grant lock, refresh `wait_for` for remaining waiters on `logical_key`, unlock, notify `KeyShard[k].cv` if waiters remain, return `ACQUIRED`.
       3. `lock_deadline_ns` exceeded -> cleanup + refresh remaining waiters + unlock + notify `KeyShard[k].cv`, return `55P03`.
       4. Recompute `recorded_blockers` & `HasCycleLocked` -> if cycle, cleanup + refresh remaining waiters + unlock + notify `KeyShard[k].cv`, return `40P01`; else update `state->wait_for[txn_id] = recorded_blockers`, unlock L1 & L0 retaining `key_lock`, and loop.
- **`CommitStatement` / `Savepoint` / `ReleaseSavepoint` / `CaptureUndoMark`**:
  - Locks ONLY `TxnShard[t].mu` (L1). Zero `KeyShard` locks, zero `wfg_mu`.
- **`RollbackStatement` / `RollbackToSavepoint` / `RollbackToUndoMark` / `RollbackUncommittedLock` / `ReleaseAll`**:
  - Locks `TxnShard[t].mu` (L1). For each affected key, locks `KeyShard[k].mu` (L2), updates/erases holder (on downgrade `prev_mask != 0`, marks contended only when `(old_mask & ~entry.prev_mask) != 0 && !bucket.waiters.empty()`), collects `(key, shard_idx)` into a small `contended_keys` vector ONLY when `!bucket.waiters.empty()`, prunes empty bucket, unlocks `KeyShard[k].mu` (L2).
  - Unlocks `TxnShard[t].mu` (L1).
  - **Contended WFG Refresh + Per-Shard Wakeup (0 cost when uncontended)**: If `!contended_keys.empty()`:
    - Sort `contended_keys` by `shard_idx`, acquire `wfg_mu` (L0) and for each distinct `shard_idx` lock `KeyShard[shard_idx].mu` (L2) in ascending order, refreshing `state->wait_for[w.txn_id]` for remaining waiters on those keys so subsequent `Acquire()` calls on other shards never see stale `wait_for` edges and falsely trigger `40P01`.
    - Unlock all locks, then call `KeyShard[shard_idx].cv.notify_all()` ONLY for the distinct contended `shard_idx`s!
- **`Snapshot()`**: Locks `KeyShard[0..63].mu` in ascending order (`0..63`, L2 only), copies all holders & waiters, unlocks, and sorts deterministically.
- **`HasWaiterOnKey(key)`**: Locks ONLY `KeyShard[KeyShardIdx(key)].mu`.
- **`HasWaiterForHolder(holder_txn_id)`**: Locks `wfg_mu` (L0) -> `TxnShard[0..63]` (L1 asc) -> `KeyShard[0..63]` (L2 asc) and runs exact live transitive DFS across `waiting_key` buckets.

### 2.4 Statement-to-MDL Mode Mapping (`mdl_extractor.cpp`, `session_mdl.cpp`, `database.cpp`)

| SQL Statement / Background Operation | Table (`RELATION`) MDL Mode | Schema / Object MDL Modes & Exact Sites | Concurrent Compatibility Achieved |
| :--- | :--- | :--- | :--- |
| `SELECT` (incl. `FOR UPDATE`/`FOR SHARE`), `EXPLAIN` (non-DML), Extended `Parse` (`force_share`) | `ACCESS_SHARE` (`AccessShareLock`) | `SCHEMA: ACCESS_SHARE`, `TYPE/SEQ: ACCESS_SHARE` | Concurrent with everything except `ACCESS_EXCLUSIVE` |
| `INSERT` / `UPDATE` / `DELETE` — **target table** & **FK child tables** (`session_mdl.cpp:1367`) | `ROW_EXCLUSIVE` (`RowExclusiveLock`) | `SCHEMA: ACCESS_SHARE`, `SEQ: ACCESS_SHARE` | Concurrent with `SELECT`, other DML, `ANALYZE`, `AUTO-ANALYZE`, `CREATE/DROP STATISTICS`; blocks `CREATE INDEX` on target & cascading FK children |
| `INSERT` / `UPDATE` / `DELETE` — read-only **`FROM` / `USING` / subquery** tables & **FK parent tables** (`session_mdl.cpp:1352`) | `ACCESS_SHARE` (`AccessShareLock`) | `SCHEMA: ACCESS_SHARE` | Matches PostgreSQL: `INSERT INTO child` and `INSERT INTO dst SELECT * FROM src` allow concurrent `CREATE INDEX` on `parent`/`src` |
| Named `ANALYZE tbl;` & `AUTO-ANALYZE` (`NOWAIT`, `database.cpp:589, 602`) | `SHARE_UPDATE_EXCLUSIVE` (`ShareUpdateExclusiveLock`) | `SCHEMA: ACCESS_SHARE` | Concurrent with `SELECT` AND DML; serializes peer `ANALYZE` & DDL |
| Bare `ANALYZE;` | Per-table `SHARE_UPDATE_EXCLUSIVE` acquired dynamically inside `ExecuteAnalyze` (empty upfront `ExtractMdlTargets`) | Per-table `SCHEMA: ACCESS_SHARE` | Never locks full DB upfront; concurrent with `SELECT` AND DML |
| `CREATE STATISTICS` / `DROP STATISTICS` (`mdl_extractor.cpp`, `session_mdl.cpp:1022, 1084`) | `SHARE_UPDATE_EXCLUSIVE` (`ShareUpdateExclusiveLock`) | `SCHEMA: ACCESS_SHARE`, `STATISTIC: ACCESS_EXCLUSIVE` (`1051, 1100`) | Concurrent with `SELECT` AND DML; serializes peer stats DDL, `ANALYZE`, `CREATE INDEX`, `ALTER/DROP TABLE` |
| `CREATE INDEX` (`mdl_extractor.cpp:494-502`) | `SHARE_ROW_EXCLUSIVE` (`ShareRowExclusiveLock`) | `SCHEMA(tbl_schema): ACCESS_SHARE`, `INDEX(tbl_schema): ACCESS_EXCLUSIVE` | **Concurrent with OLTP/OLAP `SELECT`!** Blocks DML writes during backfill and serializes peer `CREATE INDEX` (preventing `TxnCatalogOverlay::upserted_tables` clobbering) |
| `CREATE TABLE` FK parent & `ALTER TABLE ADD FK` parent (`mdl_extractor.cpp:323, 337, 397, 436`) | `SHARE_ROW_EXCLUSIVE` (`ShareRowExclusiveLock`) | `SCHEMA(ResolveLookupSchema(ref_schema, ref_table)): ACCESS_SHARE` | **Concurrent with `SELECT` on parent table!** Still blocks concurrent parent `UPDATE`/`DELETE` during FK validation |
| `DROP TABLE` / `TRUNCATE` / `ALTER TABLE` (target) / `DROP INDEX` (target table) / `CREATE TABLE` (new table) | `ACCESS_EXCLUSIVE` (`AccessExclusiveLock`) | `SCHEMA: ACCESS_SHARE`, target objects: `ACCESS_EXCLUSIVE` | Full schema exclusion on target table |

**Additional `mdl_extractor.cpp` schema-resolution fixes**:
- `CREATE_INDEX` (`mdl_extractor.cpp:494-502`): resolve `tbl_schema = ResolveLookupSchema(s.schema_name, s.table_name)` ONCE and pass `tbl_schema` to `AddSchemaTarget(tbl_schema, ACCESS_SHARE)`, `TABLE`, and `INDEX` (fixing unqualified `CREATE INDEX` under multi-schema `search_path`).
- `ALTER_TABLE` `ADD_COLUMN` inline FK (`397`) and `ADD_FOREIGN_KEY` (`436`): resolve parent schema via `ResolveLookupSchema(fk.ref_schema, fk.ref_table)` (matching `CREATE_TABLE` at `323, 337`).

**`pg_catalog.pg_locks` mode rendering (`src/catalog/pg_catalog/live_tables.cpp:885-895`)**:
- `TUPLE`: `EXCLUSIVE -> "ExclusiveLock"`, `SHARE -> "ShareLock"`.
- `RELATION` / `OBJECT`: switch on all 6 `RowLockMode` enum values to `"AccessShareLock"`, `"RowExclusiveLock"`, `"ShareUpdateExclusiveLock"`, `"ShareLock"`, `"ShareRowExclusiveLock"`, `"AccessExclusiveLock"`.

**Intentional Alignment of Legacy 2-Mode DDL Tests**:
Update all tests that previously asserted `CREATE INDEX` held `AccessExclusiveLock` / blocked `SELECT`:
- `tests/unit/mdl_extractor_test.cpp` (assert new 6-mode outputs + empty upfront bare `ANALYZE;`)
- `tests/integration/transactional_ddl_test.cpp`
- `tests/integration/table_mdl_deferred_drop_test.cpp`
- `tests/integration/session_timeouts_activity_test.cpp` (`398-415, 649-668`)
- `tests/e2e/test_transactional_ddl.py`
- `tests/e2e/test_session_control.py` (`254-292`)
- `tests/e2e/test_worker_starvation.py` (`580-645`)
Keep `AccessExclusiveLock` blocking / cancel / upgrade-deadlock coverage via `ALTER TABLE` / `DROP TABLE` / `TRUNCATE` (and `DML (RowExclusiveLock) <-> CREATE INDEX (ShareRowExclusiveLock)` for `CREATE INDEX` blocking), while adding explicit positive tests proving `CREATE INDEX` runs concurrently with `SELECT` and `CREATE STATISTICS` / `ANALYZE` run concurrently with BOTH `SELECT` and DML!

---

## 3. H8.3 — 64-Shard `ActiveTxnRegistry`, `seq_cst` Dekker Proof & Dirty Handshake

### 3.1 `CommitWatermarkTracker` `seq_cst` Upgrade (`src/txn/commit_watermark_tracker.{hpp,cpp}`)

Upgrade `CommitWatermarkTracker::VisibleTs()` (`commit_watermark_tracker.hpp:64`) and `CompleteLocked()` (`commit_watermark_tracker.cpp:126`) from `acquire`/`release` to **`std::memory_order_seq_cst`** so `VisibleTs()` and `CompleteLocked()` participate in the exact `seq_cst` total modification order `S` required by the Dekker no-overshoot proof on ARM64 (Apple Silicon) and x86-64.

### 3.2 Sharded `ActiveTxnRegistry` (`src/txn/active_txn_registry.hpp`)

```cpp
struct ActiveTxnRegistry {
  static constexpr size_t kNumShards = 64;

  struct alignas(64) Shard {
    mutable std::mutex mu;
    std::unordered_map<uint64_t, uint64_t> active_read_ts;
    std::map<uint64_t, uint32_t> read_ts_counts;  // sorted; begin()->first is O(1) min
    alignas(64) std::atomic<uint64_t> min_read_ts{
        std::numeric_limits<uint64_t>::max()};
  };

  std::array<Shard, kNumShards> shards;
  alignas(64) std::atomic<uint64_t> latest_global_ts{0};
  alignas(64) std::atomic<size_t> active_count{0};
  alignas(64) std::atomic<uint32_t> publish_in_flight{0};
  alignas(64) std::atomic<bool> publish_dirty{false};
  std::mutex publish_mu;  // Cold watermark publication ONLY
  std::shared_ptr<GcState> gc_state;
};
```

Let `MaxU64 = UINT64_MAX`, `ShardIdx(txn_id) = (txn_id ^ (txn_id >> 6)) & 63`.

1. **`RegisterWithSampler(uint64_t txn_id, const Fn& sample_visible_ts)`**:
   - Lock `Shard& s = shards[ShardIdx(txn_id)]`.
   - `uint64_t prev_min = s.min_read_ts.load(std::memory_order_relaxed);`
   - **Dekker Step A2**: `uint64_t pre_ts = sample_visible_ts();` (`seq_cst`) -> `s.min_read_ts.store(std::min(prev_min, pre_ts), std::memory_order_seq_cst);`
   - **Dekker Step A3**: `uint64_t read_ts = sample_visible_ts();` (`seq_cst`).
   - Insert `(txn_id, read_ts)` into `s.active_read_ts`, increment `s.read_ts_counts[read_ts]`, `active_count.fetch_add(1, std::memory_order_seq_cst)`, store exact `s.min_read_ts.store(s.read_ts_counts.begin()->first, std::memory_order_seq_cst)`.
   - Advance `latest_global_ts` via `seq_cst` atomic-max CAS loop to `max(latest_global_ts, read_ts)`.
   - Unlock `s.mu`. Never acquires `publish_mu`!
2. **`MaybePublishWatermark(bool local_needs_publish)`** (zero-contention skip with race-free dirty handshake):
   - If `!gc_state`, return.
   - If `local_needs_publish`: call `PublishWatermark()` directly.
   - Else (skip path):
     - If `publish_in_flight.load(std::memory_order_seq_cst) == 0`: **return immediately** (under steady OLAP pin, OLTP performs ONE `seq_cst` load and NEVER touches `publish_mu`!).
     - Else (a publisher IS mid-flight and might have scanned before our store): set `publish_dirty.store(true, std::memory_order_seq_cst)`. Re-check `if (publish_in_flight.load(std::memory_order_seq_cst) == 0 && publish_dirty.exchange(false, std::memory_order_seq_cst))` -> call `PublishWatermark()`!
3. **`PublishWatermark()`**:
   - Lock `publish_mu`.
   - `publish_in_flight.fetch_add(1, std::memory_order_seq_cst);`
   - Loop:
     - `publish_dirty.store(false, std::memory_order_seq_cst);`
     - **Dekker Step B2**: `uint64_t oldest = latest_global_ts.load(std::memory_order_seq_cst);`
     - **Dekker Step B3**: For `i = 0..63`: `oldest = std::min(oldest, shards[i].min_read_ts.load(std::memory_order_seq_cst));`
     - **Dekker Step B4**: `gc_state->live_safe_gc_ts.store(oldest, std::memory_order_release);`
     - If `publish_dirty.load(std::memory_order_seq_cst)` -> continue;
     - `publish_in_flight.fetch_sub(1, std::memory_order_seq_cst);`
     - If `publish_dirty.exchange(false, std::memory_order_seq_cst)`: `publish_in_flight.fetch_add(1, std::memory_order_seq_cst); continue;`
     - Break!
4. **`UpdateReadTs` / `OnCommit` / `Unregister` / `OnExternalCommit`**:
   - Update only `Shard[ShardIdx(txn_id)]` (with `seq_cst` stores to `min_read_ts` and `active_count` / `latest_global_ts`), unlock `s.mu`, and call `MaybePublishWatermark(local_needs_publish)` where `local_needs_publish` is `true` iff `(new_min != old_min && (old_min <= cur_gc_ts || new_min < old_min))` or (`latest_global_ts` advanced while `cur_gc_ts == old_latest`).
5. **`OldestActiveReadTs(uint64_t current_visible_ts)`**:
   - Scans the 64 `shards[i].min_read_ts.load(std::memory_order_seq_cst)` against `current_visible_ts` in $O(1)$ (`64` loads, zero mutexes). `ActiveTxnCount()` reads `active_count.load(std::memory_order_seq_cst)` in $O(1)$.

**No-Overshoot & Zero-Stuck Proof**:
- **No overshoot**: By `seq_cst` total order between `B1 (CompleteLocked) -> B2 (latest_global_ts) -> B3 (shards[i].min_read_ts)` and `A2 (pre_ts store) -> A3 (VisibleTs())`, either `A2 < B3` (`oldest <= pre_ts <= read_ts`) or `B3 < A2` (`read_ts >= cap_ts >= oldest`).
- **Zero permanently stuck watermark**: Any concurrent skip during `B2..B4` observes `publish_in_flight > 0` and sets `publish_dirty = true` (`seq_cst`), forcing either the active publisher to re-scan or the skipper to publish once `publish_in_flight` hits 0.

---

## 4. H8.4 — Table-Sharded `SsiManager` + Bounded Write-Set Escalation + $O(1)$ Pruning

### 4.1 Internal Partitioned Data Structures (`src/txn/ssi_manager.{hpp,cpp}`)

1. **Separated Lifecycle Maps (under `std::shared_mutex graph_mu_`)**:
   - `active_txns_`: `unordered_map<uint64_t, std::unique_ptr<SsiTxn>>` (pointer-stable under `shared_lock`).
   - `committed_txns_`: `unordered_map<uint64_t, std::unique_ptr<SsiTxn>>`.
   - `committing_txn_ids_`: `unordered_set<uint64_t>` (ONLY txns in `ValidateCommit -> WriteBatch -> FinalizeCommit`).
   - `active_read_ts_counts_`: `std::map<uint64_t, uint32_t>` over all `ACTIVE && !safe_snapshot_exempt` txns -> **$O(1)$ `min_active_read_ts`**.
     - Maintained across ALL 8 lifecycle transitions: `RegisterTxn`, `RegisterTxnWithSnapshot`, `UpdateTxnModes` (on `refresh_read_ts_fn`, plus `CleanupCommittedLocked()`), `AcquireSafeSnapshot` (on every `candidate_s` retry and before exempt erase), `OnReadOnlyCommit`, `FinalizeCommitLocked`, `OnAbort`, `CancelPendingCommits`.
   - `cleanup_min_heap_`: min-heap of `(finished_at_global_ts, txn_id)` -> **$O(1)$ lazy pruning check**.
   - `std::condition_variable_any cv_` (paired with `std::unique_lock<std::shared_mutex>(graph_mu_)` in `AcquireSafeSnapshot`; `ScopedWaitCancelCallback` locks `std::unique_lock<std::shared_mutex>(graph_mu_)`, unlocks, and calls `cv_.notify_all()`).

2. **64 Table-Sharded Inverted Indexes (`alignas(64) TableSsiShard`, indexed by `table_id & 63`)**:
   - `std::mutex mu;`
   - `readers_by_table`: `unordered_map<uint32_t /*table_id*/, unordered_map<uint64_t /*txn_id*/, TablePredLocks>>`
   - `writers_by_table`: `unordered_map<uint32_t /*table_id*/, std::vector<CommittedTableWrite>>`:
     ```cpp
     struct CommittedTableWrite {
       uint64_t txn_id = 0;
       uint64_t commit_ts = 0;
       bool table_write_lock = false;          // Escalated once keys >= max_write_locks_per_table_ (256)
       std::unordered_set<std::string> keys;   // O(1) point lookup when !table_write_lock
     };
     ```
   - `dropped_by_table`: `unordered_map<uint32_t /*table_id*/, std::vector<std::pair<uint64_t /*txn_id*/, uint64_t /*commit_ts*/>>>` (only for `table_id != 0`).
   - Each `SsiTxn` tracks `touched_read_tables` (`unordered_set<uint32_t>`, guarded by leaf `touched_tables_mu`) and `touched_write_tables` / `dropped_table_ids`.

### 4.2 Bounded Write-Set Escalation (`kDefaultMaxWriteLocksPerTable = 256`)

- Applied consistently in **BOTH** `ValidateCommit` Step 1 (table-wide matching when `keys.size() >= max_write_locks_per_table_`, otherwise single deduplicated `unordered_set` build) **AND** `FinalizeCommitLocked` (`CommittedTableWrite::table_write_lock = true` + discarding key strings when `keys.size() >= max_write_locks_per_table_`).
- Strictly conservative (never misses a real anomaly) and bounds retained committed-writer RAM to $O(1)$ per `(txn, table)` during long OLAP scans.

### 4.3 Concurrent Cross-Table Read Path & Batch `OnReadPoints`

- Add `Status OnReadPoints(uint64_t txn_id, std::span<const std::string_view> logical_keys)` on `SsiManager` and invoke it from `Transaction::MultiGet` (`src/txn/txn.cpp:379`) in one shared-lock round-trip.
- **Read Execution (`OnReadPoint` / `OnReadPoints` / `OnReadRange`)**:
  1. Acquire `std::shared_lock<std::shared_mutex> g_read(state_->graph_mu)`.
  2. Find `txn_id` in `active_txns_`. If missing or `safe_snapshot_exempt`, return `Ok()`. If `doomed`, return `40001`.
  3. Group incoming keys by `table_id`, collect distinct shard indices `shard_idx = table_id & 63`, **sort and deduplicate (`std::sort` + `std::unique`)**, and lock those `TableSsiShard`s in strictly ascending order (preventing self-deadlock when two tables hash to the same shard!).
  4. Insert predicates into `ts.readers_by_table[table_id][txn_id]` (with 256-lock escalation to `tl.table_lock = true`). Record newly touched `table_id` in `txn->touched_read_tables` under `txn->touched_tables_mu`.
  5. Check ONLY `ts.writers_by_table[table_id]` (`tw.commit_ts > reader_read_ts`) and (when `table_id != 0`) `ts.dropped_by_table[table_id]`:
     - **Point match**: `tl.table_lock || tw.table_write_lock || tw.keys.contains(key)`! (Honoring `tl.table_lock` ensures an already-escalated reader catches prior committed writes to other keys on the same table!)
     - **Range match**: `tl.table_lock || tw.table_write_lock` or any `k` in `tw.keys` inside `[start, end)`.
  6. Unlock all `TableSsiShard`s and `g_read`.
  7. If `matched_writers.empty()`: **return `Ok()` immediately** (zero exclusive `graph_mu`).
  8. If `!matched_writers.empty()`: acquire `std::unique_lock<std::shared_mutex> g_write(state_->graph_mu)`, re-find `txn_id` in `active_txns_`, re-check `if (!txn || txn->safe_snapshot_exempt) return Ok(); if (txn->doomed) return 40001;`, record `reader --rw--> tw` edges, update `min_committed_out_ts`, and check Pattern B (`40001`).

### 4.4 Indexed `OnReadOnlyCommit`, `ValidateCommit`, `FinalizeCommitLocked`, `CleanupCommittedLocked` & `Snapshot()`

- **`OnReadOnlyCommit`**: acquires `unique_lock<std::shared_mutex>(graph_mu_)` -> locks sorted deduplicated ascending `table_shards` covering `(p.pending_written ∪ p.pending_dropped) ∩ txn.touched_read_tables` across `p in committing_txn_ids_` -> checks `doomed` & Pattern B / Fekete window -> transitions to `COMMITTED`, decrements `active_read_ts_counts_`, pushes to `cleanup_min_heap_`, runs `CleanupCommittedLocked()` -> unlocks -> `cv_.notify_all()`.
- **`ValidateCommit`**: acquires `unique_lock<std::shared_mutex>(graph_mu_)` -> locks sorted deduplicated ascending `table_shards` covering the **union** of caller's `written_keys_by_table ∪ dropped_table_ids` **AND** all `p in committing_txn_ids_`'s `pending_written ∪ pending_dropped`.
  - Step 0 & `EffectiveMinOutTsLocked` scan ONLY `committing_txn_ids_` (checking `ts.readers_by_table` for pending overlap).
  - Step 1 & Step 4 probe ONLY `ts.readers_by_table[tid]` for the modified/dropped tables (zero full `txns` scans!).
  - Strictly pure on `40001`.
- **`FinalizeCommitLocked`**:
  - Reconciles late `ACTIVE` readers by iterating `ts.readers_by_table[tid]` for each written/dropped `tid` (filtering `state == ACTIVE && !safe_snapshot_exempt && !in_conflicts.contains(r_id)`).
  - Inserts `CommittedTableWrite` (with 256-key escalation) into `ts.writers_by_table[tid]` and `dropped_by_table[tid]`.
  - Moves `txn` from `active_txns_` -> `committed_txns_`, removes from `active_read_ts_counts_` & `committing_txn_ids_`, pushes `{finished_at_global_ts, txn_id}` onto `cleanup_min_heap_`.
- **`CleanupCommittedLocked`**:
  - $O(1)$ fast exit when `active_deferrable_waiters > 0` or `cleanup_min_heap_.empty()` or `cleanup_min_heap_.top().finished_ts > min_active_read_ts`.
  - Pops and prunes ONLY obsolete committed txns, removing entries solely from their `touched_read_tables` / `touched_write_tables` / `dropped_table_ids` shards.
- **`Snapshot()` (`pg_locks`)**:
  - Acquires `shared_lock<std::shared_mutex>(graph_mu_)` (never blocks readers), iterates `table_shards[0..63]` in ascending order skipping `table_id == 0`, emits `SsiLockSnapshotEntry`, sorts deterministically by `(txn_id, table_id, is_tuple_granularity)`.

---

## 5. H9-a — Per-Table Short-Snapshot `ANALYZE` & Two-Phase Snapshot Release

### 5.1 Two-Phase `StatsAnalyzer` API (`src/server/stats_analyzer.{hpp,cpp}`)

Move the existing per-column `ColumnStatsAccumulator` and `RowReservoirEntry` into `struct TableAnalyzeSample` (in `stats_analyzer.hpp`) so Phase 1 and Phase 2 execute the **exact** existing sampling/histogram/extended-stats math with zero behavioral drift:

```cpp
struct TableAnalyzeSample {
  uint32_t table_id = 0;
  uint64_t row_count = 0;
  size_t user_col_count = 0;
  std::vector<ColumnStatsAccumulator> accs;  // Exact null/width/distinct/min/max + per-col Vitter reservoir
  std::vector<size_t> ext_col_indices;
  std::vector<RowReservoirEntry> row_sample; // Multi-column extended-stats reservoir
};

// Phase 1: MVCC prefix scan + reservoir accumulation ONLY (`TxnIterator` closed on return).
[[nodiscard]] Result<TableAnalyzeSample> ScanAndSampleTable(
    Transaction& txn, const TableCatalogEntry& table,
    const ExecContext* exec_ctx = nullptr,
    const std::atomic<bool>* stop_flag = nullptr);

// Phase 2: Pure-CPU MCV, equi-depth histogram, and extended-stats construction (zero `Transaction`).
[[nodiscard]] Result<TableStats> BuildTableStatsFromSample(
    const TableCatalogEntry& table, TableAnalyzeSample sample,
    const ExecContext* exec_ctx = nullptr,
    const std::atomic<bool>* stop_flag = nullptr);

// Convenience wrapper preserving existing unit-test call sites.
[[nodiscard]] Result<TableStats> AnalyzeSingleTable(
    Transaction& txn, const TableCatalogEntry& table,
    const ExecContext* exec_ctx = nullptr,
    const std::atomic<bool>* stop_flag = nullptr);
```

### 5.2 `Session::ExecuteAnalyze` (`src/server/session.cpp`, `src/server/session_ddl.cpp`, `src/server/mdl_extractor.cpp`)

1. **Explicit Transaction Rejection**: `BEGIN; ANALYZE;` and `BEGIN; ANALYZE t;` continue rejecting immediately with `0A000` (`FAILED_TXN`).
2. **Named `ANALYZE [schema.]tbl;`**:
   - Upfront MDL via `AcquireStatementMdl`: `SCHEMA(ACCESS_SHARE)` + `TABLE(SHARE_UPDATE_EXCLUSIVE)` (held until `UpdateTableStats` completes).
   - Snapshot `observed_mods = catalog->SnapshotTableModificationCount(tid)` STRICTLY BEFORE `Begin()`.
   - Open short `READ_ONLY` `REPEATABLE_READ` `txn` (without adopting `owner_id`), run `ScanAndSampleTable(*txn, *table, &analyze_ctx)`, and **IMMEDIATELY call `txn_mgr->Commit(txn.get())` + `txn.reset()`**!
   - Run `BuildTableStatsFromSample(...)` + `catalog->UpdateTableStats(stats, observed_mods)` with **ZERO active MVCC snapshot**.
3. **Bare `ANALYZE;`**:
   - In `mdl_extractor.cpp:746-755`: return empty upfront targets for bare `ANALYZE;` (so neither `Session::Parse` nor `Session::ExecuteInIdleState` acquires whole-DB MDL upfront).
   - In `session.cpp:1493-1505`: skip upfront `AcquireStatementMdl` for bare `ANALYZE;` (still honoring `activity_->CheckCancelled()`), calling `ExecuteAnalyze` directly.
   - Inside `ExecuteAnalyze` (`session_ddl.cpp:1387`): snapshot persistent tables via `catalog->ListTables()`. If empty, check `activity_->CheckCancelled()` and return `"ANALYZE"`. Otherwise loop **per table**:
     1. Check `activity_->CheckCancelled()`.
     2. Allocate per-table `owner_id` (`ScopedLockOwnerGuard`), acquire `SCHEMA(ACCESS_SHARE)` + `TABLE(SHARE_UPDATE_EXCLUSIVE)` via `AcquireMdlTargets` honoring `gucs_.effective.lock_timeout_ms`.
     3. Re-verify `GetTableById(tid)` **AND** `table->schema_name == peek_schema && table->table_name == peek_name` (mirroring `database.cpp:624` to handle concurrent `DROP` / `RENAME` / `SET SCHEMA` cleanly — skipping cleanly on drop or retrying once on renamed identity!).
     4. Snapshot `observed_mods` -> `Begin()` short `READ_ONLY` `REPEATABLE_READ` `txn` -> `ScanAndSampleTable(...)` -> **IMMEDIATELY `Commit` + `txn.reset()`** (unpinning `OldestActiveReadTs()`!).
     5. Run `BuildTableStatsFromSample(...)` + `catalog->UpdateTableStats(stats, observed_mods)`.
     6. Release this table's MDL at end of iteration before advancing to the next table.

### 5.3 `Database::RunAutoAnalyzeInternal` (`src/server/database.cpp:571-670`)

- Acquire `SCHEMA(ACCESS_SHARE)` (`database.cpp:589`) + `TABLE(SHARE_UPDATE_EXCLUSIVE)` (`database.cpp:602`) with `LockWaitPolicy::NOWAIT`.
- **CRITICAL (`owner_id` decoupling)**: Do **NOT** pass `owner_id` to `txn_manager_->Begin()` (`database.cpp:637-639`)! Keep MDL owned solely by `ScopedOwnerRelease` (`572-580`) across Phase 2 + `UpdateTableStats`, while committing and destroying `txn` **immediately after `ScanAndSampleTable()`** so MVCC GC is never pinned during CPU stats computation or synchronous WAL fsync!

---

## 6. Verification & Test Plan

1. **Unit Tests (`tests/unit/phase6_4a_test.cpp` + updated `mdl_extractor_test.cpp`)**:
   - **H8.1/H8.2**: Full 6x6 symmetric conflict matrix, re-entrancy + metadata refresh (`table_id`/`session_pid`), savepoint multi-mode downgrade notify, conflict-aware fairness (queued `SHARE_ROW_EXCLUSIVE` / `SHARE_UPDATE_EXCLUSIVE` never blocks incoming `ACCESS_SHARE`; queued `ACCESS_EXCLUSIVE` still blocks `ACCESS_SHARE`), dynamic 6-mode upgrade WFG deadlock detection (`T0(3)+T2(1->2)` vs `T1(4)`), `RollbackToSavepoint` WFG refresh (no false `40P01`), 16-thread cross-shard stress, and cross-layer `RowLock <-> MDL` AB-BA deadlock.
   - **H8.3**: 16-thread concurrent `Begin`/`BeginStatement`/`Commit`/`Unregister`/`OnExternalCommit` stress against `ActiveTxnRegistry` asserting strict no-overshoot (`live_safe_gc_ts <= active_read_ts`), zero permanently stuck watermark (`live_safe_gc_ts == latest_global_ts` when idle), and OLAP-pinned skip fast path.
   - **H8.4**: Cross-table concurrent `SERIALIZABLE` reads (`shared_lock`), `OnReadPoints` batch parity (including two tables hashing to the same shard `t1 & 63 == t2 & 63`!), `tl.table_lock` + `OnReadPoint` catch, 256-key write-set escalation in both `ValidateCommit` & `FinalizeCommitLocked` catching write skew & Fekete anomaly, and $O(1)$ lazy pruning back to `TrackedTxnCount() == 0`.
   - **H9-a**: Two-phase `ScanAndSampleTable` / `BuildTableStatsFromSample` exact parity, and proof that `ActiveTxnCount() == 0` / `OldestActiveReadTs()` advances before `BuildTableStatsFromSample` & `UpdateTableStats` and between tables in bare `ANALYZE;`.
2. **Integration Tests (`tests/integration/phase6_4a_integration_test.cpp` + aligned legacy DDL/timeout tests)**:
   - Concurrent HTAP storm: long OLAP `SELECT` + `CREATE INDEX` + concurrent OLTP `SELECT` (zero blocking!) + `CREATE STATISTICS` / `ANALYZE` concurrent with BOTH `SELECT` and DML (`INSERT`/`UPDATE`/`DELETE`) + FK child cascade blocking `CREATE INDEX ON child`.
   - Long `SERIALIZABLE` OLAP scan alongside 500 concurrent `SERIALIZABLE` OLTP commits verifying bounded SSI write-set escalation, zero false failures on disjoint tables, and exact `TrackedTxnCount() == 0` cleanup after OLAP ends.
   - Bare `ANALYZE;` & `AUTO-ANALYZE` per-table short snapshot + concurrent `DROP`/`RENAME` + immediate unpinning verification with concurrent `VACUUM`.
3. **Live TCP E2E Tests (`tests/e2e/test_phase6_4a_concurrency_mdl_analyze.py` + aligned `test_transactional_ddl.py` / `test_session_control.py` / `test_worker_starvation.py`)**:
   - Multi-connection live wire verification of `pg_locks` all 6 PG mode names, online `CREATE INDEX` + `SELECT`, online `CREATE STATISTICS`/`ANALYZE` + DML, and `SERIALIZABLE` OLAP + OLTP storm.
4. **Mandatory Final 4-Step Verification Gate** (strictly after final local commit):
   - Gate 1: `rg -n 'dynamic_cast' src/execution/pipeline.cpp` -> 0 matches (plus `rg -n '#include.*execution/' src/txn/ src/storage/` -> 0 matches).
   - Gate 2: `cmake --build build -j` -> 0 errors, 0 warnings.
   - Gate 3: `ctest --test-dir build --output-on-failure -LE e2e -j 4` -> 100% PASS.
   - Gate 4: `ctest --test-dir build --output-on-failure -L e2e -V` -> 100% PASS.
