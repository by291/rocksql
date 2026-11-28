# Phase 2.2 Design: `SERIALIZABLE` Isolation Level (SSI — Predicate Locks, `rw-antidependency` Detection & `READ ONLY DEFERRABLE`)

**Date:** 2026-11-28
**Status:** Approved
**Branch:** `main` (direct execution)

---

## 1. Intent & Why

RockSQL currently supports `READ COMMITTED` and `REPEATABLE READ` (Snapshot Isolation), plus Phase 2.1 pessimistic row locks (`FOR UPDATE` / `FOR SHARE`), Wait-For-Graph deadlock detection, `lock_timeout`, and `pg_catalog.pg_locks`. However, Snapshot Isolation still permits **Write Skew** (2-transaction cycles on disjoint rows), **Phantom Reads** (predicate-level write skew), and **Read-Only Serialization Anomalies** (3-transaction Fekete batch anomaly), and `ISOLATION LEVEL SERIALIZABLE` / `DEFERRABLE` are rejected with `0A000`.

Phase 2.2 adds full PostgreSQL-compatible **Serializable Snapshot Isolation (SSI)** based on Cahill et al. / Ports & Grittner (PostgreSQL 9.1 SSI, VLDB 2012), adapted cleanly to RockSQL's single-node MVCC + MemComparable LSM keyspace:
- Non-blocking **SIRead** point and half-open byte-range predicate locks recorded at RockSQL's universal MVCC read funnel (`Transaction::Get` / `Transaction::ScanRange`).
- `rw-antidependency` tracking across active and recently committed `SERIALIZABLE` transactions with dangerous-structure (`T1 --rw--> T2 --rw--> T3`) detection raising SQLSTATE `40001` (`SERIALIZATION_FAILURE`).
- `READ ONLY DEFERRABLE` safe-snapshot acquisition using zero-polling condition-variable waiting integrated with `SessionActivity` cancellation and `statement_timeout`.
- Live observability of `SIReadLock` entries in `pg_catalog.pg_locks`.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **Full SQL Syntax & Transaction Control for `SERIALIZABLE` and `DEFERRABLE`:**
   - Support `ISOLATION LEVEL SERIALIZABLE` and `[NOT] DEFERRABLE` across `BEGIN`, `START TRANSACTION`, `SET TRANSACTION`, `SET SESSION CHARACTERISTICS AS TRANSACTION`, and `COMMIT/ROLLBACK AND CHAIN`.
   - Support `SHOW transaction_isolation`, `SHOW default_transaction_isolation` (`"serializable"`), `SHOW transaction_deferrable`, `SHOW default_transaction_deferrable` (`"on"` / `"off"`), and `RESET ALL` (resets default isolation to `repeatable read`, access mode to `read write`, deferrable to `off`).
2. **True Serializability Across All `SERIALIZABLE` Transactions:**
   - Prevent 2-transaction **Write Skew** (disjoint PK updates, doctor-on-call pattern).
   - Prevent **Phantom Write Skew** across empty point lookups, PK range scans, full table scans (`SeqScan`), and secondary/unique index scans (`IndexScan`).
   - Prevent **3-Transaction Cycles** and **Read-Only Serialization Anomalies** (Fekete batch anomaly), regardless of commit ordering among the three transactions.
   - Maintain Snapshot Isolation semantics on direct write-write conflicts (both pessimistic row locks via `CheckPostLockRow` and `Commit()` First-Committer-Wins return `40001`).
3. **Bounded Memory & Zero Overhead for Non-`SERIALIZABLE` Workloads:**
   - Zero calls to `SsiManager` for `READ COMMITTED` and `REPEATABLE READ` transactions.
   - Automatic per-table SIRead lock escalation (`kMaxPredLocksPerTable = 256`) to a single table-level SIRead lock to bound memory strictly per transaction.
   - Automatic pruning of committed `SERIALIZABLE` SSI records once no active `SERIALIZABLE` transaction can overlap them.
4. **Zero-Polling `READ ONLY DEFERRABLE` Safe Snapshot:**
   - `SERIALIZABLE READ ONLY DEFERRABLE` waits cleanly on `SsiManager`'s condition variable (with `ScopedWaitCancelCallback` for `CancelRequest`, `pg_cancel_backend`, `pg_terminate_backend`, and `statement_timeout`) on its first snapshot-consuming query until a proven safe snapshot is obtained, then runs completely exempt from SSI conflicts and SIRead locks.
5. **Live `pg_catalog.pg_locks` Integration:**
   - Surface active and retained post-commit SIRead locks in `pg_catalog.pg_locks` with `mode = 'SIReadLock'` and `granted = true`, without holding `Catalog::schema_lock_`.

### Non-Goals
- **Cross-isolation-level serializability**: Matching PostgreSQL documentation, SSI guarantees serializability only among `SERIALIZABLE` transactions; mixing `READ COMMITTED`/`REPEATABLE READ` with `SERIALIZABLE` does not enroll non-`SERIALIZABLE` transactions into SSI tracking (they still interact via row locks, MVCC snapshots, and First-Committer-Wins).
- **`READ UNCOMMITTED` isolation level**: Remains rejected with `0A000` (not requested in Phase 2.2).
- **2PC / `PREPARE TRANSACTION` / `SET TRANSACTION SNAPSHOT`**: Out of scope.
- **Changing default database isolation level**: Default remains `REPEATABLE READ`, `READ WRITE`, `NOT DEFERRABLE` so all existing tests and clients remain backward-compatible.

### Anti-Goals
- **Never introduce polling loops** (`sleep_for` loops) in `AcquireSafeSnapshot`; must use event-driven condition variable + `ScopedWaitCancelCallback`.
- **Never nest `SsiManager::State::mu` with `LockManager::State::mu` or `SessionActivity::mu_`** (strict deadlock-free lock hierarchy).
- **Never leak committed `SsiTxn` records or SIRead locks** after all concurrent `SERIALIZABLE` transactions finish.
- **Never release SIRead locks on `ROLLBACK TO SAVEPOINT` or `RollbackStatement()`** (violates serializability because the outer transaction already observed the read values).

---

## 3. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **A. PostgreSQL-style Full SSI (Byte-Range SIRead Locks + `rw-antidependency` Dangerous Structure)** | Record non-blocking point/range SIRead predicate locks in `Transaction::Get`/`ScanRange` over RockSQL's MemComparable KV space (auto-escalating per table at 256 entries), track `rw-antidependency` edges across active & recently committed `SERIALIZABLE` txns, abort on dangerous structure (`T1 --rw--> T2 --rw--> T3`) with `40001`. | Moderate implementation complexity, exact PG semantics: non-blocking reads, fine-grained key/index range accuracy (minimal false positives), zero overhead on RC/RR. | **Selected (User Approved)** |
| **B. Table-Level-Only SSI** | Track only `table_id` read/write sets and detect `rw-antidependency` cycles at table granularity. | Simpler code, but causes excessive false `40001` aborts on concurrent `SERIALIZABLE` transactions touching disjoint PKs in the same table. | Rejected |
| **C. Pessimistic 2PL (Next-Key Locks on Reads)** | Acquire blocking shared row/gap locks on every `SELECT`. | Eliminates write skew, but blocks readers against writers, causes frequent deadlocks, and contradicts PostgreSQL's non-blocking MVCC design. | Rejected |

---

## 4. Detailed Architecture & Design

### 4.1 Transaction Characteristics, Parser & Session GUCs

1. **Types (`src/txn/txn_write_buffer.hpp`):**
   - Extend `IsolationLevel`:
     ```cpp
     enum class IsolationLevel {
       REPEATABLE_READ,
       READ_COMMITTED,
       SERIALIZABLE,
     };
     ```
   - Extend `TxnCharacteristics`:
     ```cpp
     struct TxnCharacteristics {
       IsolationLevel isolation_level = IsolationLevel::REPEATABLE_READ;
       AccessMode access_mode = AccessMode::READ_WRITE;
       bool deferrable = false;

       bool operator==(const TxnCharacteristics&) const = default;
     };
     ```
   - Extend AST (`src/parser/ast.hpp`) & Bound statements (`src/binder/bound_stmt.hpp`): add `std::optional<bool> deferrable` to `BeginStmt`, `SetTransactionStmt`, `SetSessionCharacteristicsStmt`, and their `Bound*` counterparts.

2. **Parser (`src/parser/parse_stmt.cpp`):**
   - In `ParseTxnModeOptions`:
     - Map `"serializable"` -> `IsolationLevel::SERIALIZABLE`.
     - Map `transaction_deferrable` (`DEFERRABLE` -> `true`, `NOT DEFERRABLE` -> `false`) into `std::optional<bool>* deferrable` (last option wins per PG `transaction_mode_list`).
     - Keep `"read uncommitted"` and unknown options rejected with `0A000`.
   - Update `src/binder/binder.cpp` to forward `deferrable` on `BEGIN`, `SET TRANSACTION`, and `SET SESSION CHARACTERISTICS`.

3. **Session & GUCs (`src/server/session.cpp`):**
   - `IsolationLevelName(SERIALIZABLE)` -> `"serializable"`; `PgIsolationDisplay(SERIALIZABLE)` -> `"serializable"`.
   - Add `PgDeferrableDisplay(bool)` -> `"on"` / `"off"`.
   - Add `"transaction_deferrable"` and `"default_transaction_deferrable"` to `IsReadOnlyGuc()` and `ExecuteShowGuc()`.
   - `RESET ALL` resets `session_default_txn_chars_` to `{REPEATABLE_READ, READ_WRITE, /*deferrable=*/false}`.
   - `BEGIN`, `SET TRANSACTION`, `SET SESSION CHARACTERISTICS`, `COMMIT AND CHAIN`, `ROLLBACK AND CHAIN` all propagate `deferrable` and save/restore it across savepoints (`savepoint_session_chars_`).
   - `Session::ExecuteInIdleState` (autocommit), `Session::ExecuteInActiveTxnState` (`BEGIN` + `SET TRANSACTION`), `BeginChainedTxn`: pass `conn_id_` as `session_pid` to `TxnManager::Begin(iso, mode, deferrable, conn_id_)`.
   - Note: `DEFERRABLE` only takes runtime effect when `isolation_level == SERIALIZABLE && access_mode == READ_ONLY`; in all other combinations it is stored and displayed by `SHOW transaction_deferrable` / preserved by `AND CHAIN` without blocking, matching PostgreSQL.

4. **Check All Existing `IsolationLevel` Branches Across Codebase:**
   - `src/execution/operators/lock_rows.cpp:141` (`CheckPostLockRow`): change `txn->isolation_level() == IsolationLevel::REPEATABLE_READ` -> `txn->isolation_level() != IsolationLevel::READ_COMMITTED` so `SERIALIZABLE` also immediately raises `40001` on concurrent update to a locked row (no EPQ).
   - `src/execution/operators/update.cpp:397`: already checks `txn_->isolation_level() != IsolationLevel::READ_COMMITTED` (handles `SERIALIZABLE` properly).
   - `src/txn/txn_manager.cpp:543` (`BeginStatement`): already returns early for `!= READ_COMMITTED` (keeps `SERIALIZABLE` snapshot pinned for the whole transaction).
   - `src/txn/txn_manager.cpp:657` (`Commit` conflict check): already uses `txn->read_ts_` for `!= READ_COMMITTED`.
   - `src/txn/txn_write_buffer.cpp:172,203`: already handles `!= READ_COMMITTED` cleanly.

---

### 4.2 `SsiManager` (`src/txn/ssi_manager.hpp`, `src/txn/ssi_manager.cpp`)

A dedicated, self-contained concurrency manager owned via `std::shared_ptr<SsiManager>` by `TxnManager` (and shared with `Transaction` and `Catalog`, mirroring `LockManager`).

#### 4.2.1 Lock Ordering & Zero-Polling State
All internal state lives inside `struct SsiManager::State` held via `std::shared_ptr<State>` (matching `LockManager` and `SharedGate` so `ScopedWaitCancelCallback` safely captures `std::weak_ptr<State>`):
```cpp
struct SsiManager::State {
  std::mutex mu;
  std::condition_variable cv;  // Wakes `READ ONLY DEFERRABLE` waiters on RW txn end/abort
  std::unordered_map<uint64_t, SsiTxn> txns;  // Active + retained committed SERIALIZABLE txns
};
```

**Global Engine Lock Hierarchy (Strict DAG — Zero Nesting Cycles):**
1. `Catalog::schema_lock_` (`SharedGate::State::mu`)
2. `TxnManager::commit_mutex_`
3. `SsiManager::State::mu`
4. `ActiveTxnRegistry::mu` (strict leaf lock)
5. `LockManager::State::mu` (never held together with `SsiManager::State::mu` or `SessionActivity::mu_`)
6. `SessionActivity::mu_` (strict leaf lock; callbacks invoked strictly after releasing `SessionActivity::mu_`)

Note: Inside `AcquireSafeSnapshot()`, `ScopedWaitCancelCallback` is registered on `SessionActivity` strictly *before* locking `state_->mu`, and `state_->cv.notify_all()` is always called *after* releasing `state_->mu`.

#### 4.2.2 Extracting `table_id` & Matching Key Ranges
Every logical key in RocksDB `cf_data` encoded by `KeyCodec` has layout:
- Table row key: `[0x01][table_id: uint32 BE][0x00][pk...]` (len >= 6)
- Index key: `[0x02][table_id: uint32 BE][index_id: uint32 BE][...]` (len >= 9)

Helper `DecodeKeyTableId(std::string_view key) -> uint32_t`:
- If `key.size() >= 5 && (key[0] == KeyCodec::kTablePrefix || key[0] == KeyCodec::kIndexPrefix)`, decode big-endian `uint32_t` at bytes `[1..4]`.
- Otherwise return `0` (synthetic bucket so unit tests calling `TxnManager` directly with arbitrary string keys also work cleanly!).

Helper `IsFullTablePrefixRange(uint32_t table_id, std::string_view start_key, std::string_view end_key) -> bool`:
- True when `table_id != 0` and `start_key == KeyCodec::EncodeTablePrefix(table_id)` and `end_key == KeyCodec::PrefixUpperBound(start_key)`. (Covers `PhysicalSeqScan` in O(1) directly as a table-level SIRead lock!)

#### 4.2.3 Per-Transaction SSI Record (`SsiTxn`)
```cpp
struct KeyRange {
  std::string start;
  std::string end;  // Empty means unbounded upper end.

  [[nodiscard]] bool Contains(std::string_view key) const noexcept {
    return key >= start && (end.empty() || key < end);
  }
};

struct TablePredLocks {
  bool table_lock = false;  // Escalated or SeqScan: covers ALL table & index keys of table_id
  std::unordered_set<std::string> point_keys;
  std::vector<KeyRange> ranges;
};

struct SsiTxn {
  enum class State { ACTIVE, COMMITTED, ABORTED };

  uint64_t txn_id = 0;
  uint32_t session_pid = 0;
  uint64_t read_ts = 0;
  uint64_t commit_ts = 0;              // Non-zero for committed RW txns
  uint64_t finished_at_global_ts = 0;  // Retention watermark on COMMITTED
  bool declared_read_only = false;     // AccessMode::READ_ONLY
  bool committed_read_only = false;    // True if committed with empty write_buffer_
  bool deferrable = false;
  bool safe_snapshot_exempt = false;   // True after AcquireSafeSnapshot succeeds
  bool doomed = false;                 // Marked for 40001 abort on next read or Commit
  State state = State::ACTIVE;

  // SIRead predicate locks keyed by `table_id`.
  std::unordered_map<uint32_t, TablePredLocks> pred_locks;

  // Committed write logical keys (table PK + all secondary/unique index keys),
  // keyed by `table_id`. Populated ONLY on RW commit; pruned with `SsiTxn`.
  std::unordered_map<uint32_t, std::vector<std::string>> written_keys_by_table;

  // `rw-antidependency` edges (txn_ids):
  //   - `in_conflicts`:  T_in  --rw--> this  (T_in read something this wrote)
  //   - `out_conflicts`: this  --rw--> T_out (this read something T_out wrote)
  std::unordered_set<uint64_t> in_conflicts;
  std::unordered_set<uint64_t> out_conflicts;

  // Persistent flags preserved even if a far-older conflicted txn is pruned:
  // `min_committed_out_ts` tracks the earliest `commit_ts` of any COMMITTED
  // RW transaction `T_out` such that `this --rw--> T_out` (`UINT64_MAX` if none).
  uint64_t min_committed_out_ts = std::numeric_limits<uint64_t>::max();
  // True iff some COMMITTED transaction `T_in` has `T_in --rw--> this`
  // (excluding read-only `T_in` that cannot participate).
  bool has_committed_rw_in_conflict = false;
};
```

**Lock Escalation Rule (`kMaxPredLocksPerTable = 256`, configurable via `SsiManager` constructor for unit testing):**
- On `RecordPointLock(table_id, key)`:
  - If `tl.table_lock` is already true -> no-op.
  - Insert `key` into `tl.point_keys`.
  - If `tl.point_keys.size() + tl.ranges.size() >= max_pred_locks_per_table_`: set `tl.table_lock = true`, clear `tl.point_keys` and `tl.ranges`.
- On `RecordRangeLock(table_id, start, end)`:
  - If `tl.table_lock` is already true -> no-op.
  - If `IsFullTablePrefixRange(table_id, start, end)` -> set `tl.table_lock = true`, clear `tl.point_keys` and `tl.ranges`.
  - Otherwise deduplicate exact `[start, end)` match; push `KeyRange{start, end}`; if `tl.point_keys.size() + tl.ranges.size() >= max_pred_locks_per_table_`: escalate to `tl.table_lock = true` and clear `point_keys`/`ranges`.
- **Savepoints & Statement Rollback:** SIRead locks are **NEVER** removed by `RollbackStatement()` or `RollbackToSavepoint()`.

#### 4.2.4 Exact `rw-antidependency` & Dangerous Structure Detection

Let `IsReadOnly(T)` mean `T.declared_read_only || (T.state == COMMITTED && T.committed_read_only)`.

**Helper: Can `T1` participate as the source of `T1 --rw--> T2 --rw--> T3`?**
- A read-only `T1` can ONLY close a serialization cycle `T3 --wr--> ... --> T1 --rw--> T2 --rw--> T3` if `T1` could observe `T3`'s writes, i.e., `T3.commit_ts <= T1.read_ts`.
- Therefore, when checking `T1 --rw--> T2 --rw--> T3` (with `T3` committed at `t3_commit_ts`), if `IsReadOnly(T1)` and `T1.read_ts < t3_commit_ts`, that pair `(T1, T3)` **cannot** form a read-only cycle and is skipped (avoiding false positives on read-only transactions that started before `T3` committed!).
- For read-write `T1`, NO read_ts skip applies (because `T1` can form `T3 --rw--> T1` or `T1 --ww--> ...` cycles even when `T1.read_ts < T3.commit_ts`, e.g., classic 2-txn write skew where `T1 == T3`!).

**1. On Read (`SsiManager::OnReadPoint(txn_id, key)` / `OnReadRange(txn_id, start, end)`):**
Runs under `state_->mu` ONLY for `ACTIVE` `SERIALIZABLE` txns with `!safe_snapshot_exempt`:
1. If `Tr.doomed` -> return `Status::Error(SqlState::SERIALIZATION_FAILURE, "could not serialize access due to read/write dependencies among transactions")`.
2. Record the point/range SIRead lock on `table_id` (with escalation).
3. Scan all `COMMITTED` RW transactions `Tw` in `state_->txns` with `Tw.txn_id != Tr.txn_id` and `Tw.commit_ts > Tr.read_ts`:
   - Look up `Tw.written_keys_by_table.find(table_id)`.
   - If any written key `wk` matches (`tl.table_lock` or `wk == key` for point / `range.Contains(wk)` for range):
     - Record edge `Tr --rw--> Tw`:
       - `Tr.out_conflicts.insert(Tw.txn_id)`
       - `Tr.min_committed_out_ts = std::min(Tr.min_committed_out_ts, Tw.commit_ts)`
       - `Tw.in_conflicts.insert(Tr.txn_id)`
     - **Immediate Pattern B Check (`Tr --rw--> Tw --rw--> T3`, with `Tw` and `T3` already COMMITTED):**
       - Check `Tw.min_committed_out_ts`: if `Tw.min_committed_out_ts != UINT64_MAX`:
         - Unless `IsReadOnly(Tr) && Tr.read_ts < Tw.min_committed_out_ts`:
           - Both `Tw` and `T3` are already committed, so **`Tr` MUST abort immediately** -> mark `Tr.doomed = true`, return `40001`!

**2. On Read-Only `SERIALIZABLE` Commit (`SsiManager::OnReadOnlyCommit(txn_id, current_global_ts)`):**
Runs under `state_->mu` when `write_buffer_.Empty()` (and `!safe_snapshot_exempt`):
1. If `T.doomed` -> abort & remove `T` (returning `40001`).
2. **Pattern B Check (`T --rw--> T2 --rw--> T3`):**
   - For each `t2_id` in `T.out_conflicts`: look up `T2`. If `T2` is `COMMITTED` and `T2.min_committed_out_ts <= T.read_ts`:
     - Dangerous read-only anomaly detected -> abort & remove `T`, return `40001`!
3. Transition `T`:
   - `T.state = COMMITTED`
   - `T.committed_read_only = true`
   - `T.finished_at_global_ts = std::max(current_global_ts, T.read_ts)`
   - Retain `T` (and its SIRead locks!) in `state_->txns` until `CleanupCommittedLocked()` proves no active `SERIALIZABLE` txn can overlap it.
   - Run `CleanupCommittedLocked()`.
   - Return `Status::Ok()`.

**3. On Read-Write `SERIALIZABLE` Commit (Two-Phase inside `TxnManager::commit_mutex_`):**
- **Phase 3a — `SsiManager::ValidateCommit(txn_id, candidate_commit_ts, written_keys_by_table, &prepared)`** (called under `commit_mutex_` -> `state_->mu`, AFTER MVCC First-Committer-Wins / `23505` checks pass and BEFORE RocksDB `WriteBatch`):
  - **Pure validation + edge discovery (does NOT mutate `state_->txns` if returning `40001`, so a failed commit leaves all other transactions' state clean!):**
  1. If `T.doomed` -> return `40001`!
  2. Discover all new incoming `rw-conflicts` (`R --rw--> T`):
     - For every non-`ABORTED` txn `R` in `state_->txns` (`R.txn_id != T.txn_id`) with `!R.safe_snapshot_exempt` and `R.read_ts < candidate_commit_ts`:
       - If any `(table_id, keys)` in `written_keys_by_table` overlaps `R.pred_locks[table_id]` (`table_lock`, `point_keys`, or `ranges`):
         - Record `R.txn_id` in `prepared.new_in_conflicts`.
  3. Build combined view of `T`'s incoming conflicts = `T.in_conflicts ∪ prepared.new_in_conflicts`.
  4. **Check Pattern A (`T1 --rw--> T --rw--> T3`, where `T` is pivot and `T3` is already COMMITTED):**
     - If `T.min_committed_out_ts != UINT64_MAX`:
       - For every `t1_id` in combined incoming conflicts (plus `T.has_committed_rw_in_conflict`):
         - If `t1_id` is in `state_->txns` and `T1.state != ABORTED`:
           - If `!(IsReadOnly(T1) && T1.read_ts < T.min_committed_out_ts)`:
             - **Dangerous structure detected -> return `40001`!**
  5. **Check Pattern B (`T --rw--> T2 --rw--> T3`, where `T2` and `T3` are already COMMITTED):**
     - For every `t2_id` in `T.out_conflicts`:
       - If `T2` is `COMMITTED` and `T2.min_committed_out_ts != UINT64_MAX`:
         - (Note: `T` is RW here, so `IsReadOnly(T)` is false.)
         - **Dangerous structure detected -> return `40001`!**
  6. **Check Pattern C (`T1 --rw--> T2 --rw--> T`, where `T2` is ALREADY COMMITTED and `T2` is in `prepared.new_in_conflicts`):**
     - Wait: `T2` committed earlier with `T1 --rw--> T2`, and now `T` writes something `T2` SIRead (`T2 --rw--> T`)!
     - For every `t2_id` in `prepared.new_in_conflicts` where `T2.state == COMMITTED`:
       - If `T2.has_committed_rw_in_conflict`: **both `T1` and `T2` are already committed -> return `40001`!**
       - For every `t1_id` in `T2.in_conflicts` (where `T1` is non-aborted):
         - Note: if `T1` is read-only and `T1.read_ts < candidate_commit_ts`, `T1` cannot see `T`'s writes (so skip `IsReadOnly(T1)`!).
         - If `!IsReadOnly(T1)`:
           - If `T1.state == COMMITTED`: **both `T1` and `T2` are already committed -> return `40001`!**
           - If `T1.state == ACTIVE`: add `t1_id` to `prepared.txns_to_doom` (if `T` finishes writing RocksDB, `T1` is marked `doomed = true`, breaking the cycle cleanly if `T1` tries to commit while letting `T` succeed!).
  7. If all three patterns pass -> return `Status::Ok()` with `prepared`.

- **Phase 3b — Commit Publication & `SsiManager::FinalizeCommit(txn_id, commit_ts, written_keys_by_table, prepared)`** (strictly inside `commit_mutex_` AFTER RocksDB `WriteBatch` succeeds):
  1. **Publish `global_ts_.store(commit_ts, std::memory_order_release)` FIRST** (after RocksDB `WriteBatch` succeeds, while still holding `commit_mutex_`).
  2. Call `SsiManager::FinalizeCommit(txn_id, commit_ts, written_keys_by_table, prepared)` under `state_->mu`:
     - Apply `prepared.new_in_conflicts`: for each `r_id`, add `T.in_conflicts.insert(r_id)`, add `R.out_conflicts.insert(T.txn_id)`, update `R.min_committed_out_ts = std::min(R.min_committed_out_ts, commit_ts)`, and if `R.state == COMMITTED && !IsReadOnly(R)` set `T.has_committed_rw_in_conflict = true`.
     - Apply `prepared.txns_to_doom`: for each `d_id`, if still `ACTIVE`, set `D.doomed = true`.
     - Set `T.state = COMMITTED`, `T.commit_ts = commit_ts`, `T.finished_at_global_ts = commit_ts`, `T.written_keys_by_table = std::move(written_keys_by_table)`.
     - Run `CleanupCommittedLocked()`.
     - Release `state_->mu` and call `state_->cv.notify_all()` to wake any `READ ONLY DEFERRABLE` waiters!
  3. Call `LockManager::ReleaseAll(txn_id)` (guarantees woken row-lock waiters observe `commit_ts` in RocksDB, `global_ts_`, AND `SsiManager`).
  4. Call `registry_->OnCommit(txn_id, commit_ts)`.

  **Atomic Snapshot Registration Invariant (Engineering Call — Eliminates Commit/Begin Race):**
  - Because `global_ts_.store(commit_ts, release)` happens strictly *before* `FinalizeCommit` acquires `state_->mu`, every `TxnManager::Begin(SERIALIZABLE)` and `TxnManager::SetTransactionCharacteristics` (when entering `SERIALIZABLE` or switching `READ_ONLY -> READ_WRITE` inside `SERIALIZABLE`) MUST sample `global_ts_` and update `registry_->active_read_ts` **atomically while holding `SsiManager::State::mu -> ActiveTxnRegistry::mu`** (matching our strict DAG lock hierarchy!).
  - Proof:
    - Any `Begin(SERIALIZABLE)` or `AcquireSafeSnapshot()` entering `state_->mu` *before* `FinalizeCommit` is already registered in `state_->txns` (so `CleanupCommittedLocked()` retains `T` and `AcquireSafeSnapshot()` includes `T` in `wait_set`).
    - Any `Begin(SERIALIZABLE)` or `AcquireSafeSnapshot()` entering `state_->mu` *after* `FinalizeCommit` observes `global_ts_ >= commit_ts` via the release/acquire + mutex happens-before edge, so its snapshot already sees `T`'s writes and cannot be concurrent with `T`.
    - Any `DEFERRABLE` waiter woken by `cv.notify_all()` observes both `T.state == COMMITTED` and `global_ts_ >= commit_ts`.

**4. On Abort / Destructor (`SsiManager::OnAbort(txn_id)`):**
Runs under `state_->mu`:
1. Remove `txn_id` from every peer's `in_conflicts` / `out_conflicts` sets (clean graph hygiene).
2. Erase `txn_id` from `state_->txns`.
3. Run `CleanupCommittedLocked()`.
4. Release `state_->mu` and call `state_->cv.notify_all()` (waking any `READ ONLY DEFERRABLE` waiters if this was an active RW txn!).

#### 4.2.5 Committed Transaction Retention & Pruning (`CleanupCommittedLocked`)
When is it 100% safe to prune a `COMMITTED` transaction `C` from `state_->txns`?
Let `min_active_read_ts` be the minimum `read_ts` across all currently `ACTIVE` non-exempt `SERIALIZABLE` transactions (or `UINT64_MAX` if there are **zero** active non-exempt `SERIALIZABLE` transactions!).
- **Case 1: Zero active non-exempt `SERIALIZABLE` transactions (`min_active_read_ts == UINT64_MAX`)** AND **zero `READ ONLY DEFERRABLE` waiters currently inspecting a `wait_set`**:
  - Prune **ALL** committed `SsiTxn` records immediately! (`state_->txns` becomes completely empty — zero retained memory when idle!)
- **Case 2: Some active `SERIALIZABLE` transactions exist (`min_active_read_ts < UINT64_MAX`):**
  - A committed `SsiTxn` `C` can ONLY overlap (be concurrent with) an active `SERIALIZABLE` txn `A` if `A.read_ts < C.finished_at_global_ts`.
  - Therefore, if `C.finished_at_global_ts <= min_active_read_ts` **AND** `C.txn_id` is not currently pinned by any in-flight `AcquireSafeSnapshot` `wait_set` (tracked via a simple `uint32_t safe_snapshot_pin_count` or `safe_snapshot_waiters_` counter in `State`):
    - Before erasing `C`, every still-present peer `P` already has `P.min_committed_out_ts` and `P.has_committed_rw_in_conflict` updated when `C` committed, so erasing `C` from `state_->txns` and from peers' `in_conflicts`/`out_conflicts` preserves all necessary dangerous-structure flags while freeing all of `C`'s SIRead locks and `written_keys_by_table`!
- **Result:** Committed SIRead locks and write sets are pruned automatically and deterministically, with zero background threads and zero memory growth!

---

### 4.3 Zero-Polling `READ ONLY DEFERRABLE` Safe Snapshot (`AcquireSafeSnapshot`)

Invoked right before the first snapshot-consuming statement executes in a `SERIALIZABLE READ ONLY DEFERRABLE` transaction (`!txn->query_executed() && !txn->safe_snapshot_exempt()`), skipping lock-free admin queries (`IsLockFreeAdminSelect`).

**Algorithm (`TxnManager::AcquireSafeSnapshot(Transaction* txn, SessionActivity* activity)`):**
1. Register `ScopedWaitCancelCallback` on `activity` (if non-null) capturing `std::weak_ptr<SsiManager::State>` -> `cv.notify_all()` (strictly outside `state_->mu`).
2. Loop:
   - Check `activity->CheckCancelled()` (honors `57P01` > `57014` cancel / `statement_timeout`).
   - Lock `state_->mu`:
     - Increment `state_->active_deferrable_waiters` (RAII guard decrements on exit and calls `CleanupCommittedLocked()` so committed txns in `wait_set` aren't pruned before we inspect their `min_committed_out_ts`!).
     - Under `registry_->mu` (strict lock order: `state_->mu` -> `registry_->mu`):
       - Sample candidate snapshot `S = global_ts_.load(std::memory_order_acquire)`.
       - Pin `txn->read_ts_ = S` and update `registry_->active_read_ts[txn->txn_id_] = S` (so MVCC GC preserves `S` while we wait!).
     - Collect `wait_set` = `txn_id`s of all currently `ACTIVE` non-exempt `SERIALIZABLE` transactions with `!declared_read_only` (`other.txn_id != txn->txn_id_`).
     - Wait on `state_->cv` (using `wait_until(statement_deadline)` if `statement_timeout` is armed, else `wait`) until EITHER:
       - `activity` is cancelled/terminated/timed out -> return error (`57P01` / `57014`), OR
       - Every `wid` in `wait_set` is no longer `ACTIVE` (either `COMMITTED` or erased/aborted).
     - Inspect each `wid` in `wait_set`:
       - If `wid` is `COMMITTED`, `!committed_read_only`, AND `min_committed_out_ts <= S`:
         - `S` is NOT provably safe (an active RW txn committed with an outgoing rw-conflict to a txn `<= S`). Continue loop to sample a fresh `S`!
     - **Safe snapshot proven!**
       - Mark `txn->safe_snapshot_exempt_ = true`.
       - Remove `txn->txn_id_` from `SsiManager::State::txns` (exempt from SSI tracking, zero SIRead locks, zero `40001`!).
       - Run `CleanupCommittedLocked()`.
       - Return `Status::Ok()`!

---

### 4.4 `Transaction` & `TxnIterator` Integration

1. **`Transaction::Get(logical_key)` (`src/txn/txn_manager.cpp`):**
   - If `isolation_level_ == IsolationLevel::SERIALIZABLE && !safe_snapshot_exempt_ && ssi_manager_`:
     - Call `ssi_manager_->OnReadPoint(txn_id_, logical_key)` BEFORE reading RocksDB/write buffer (or right after validating `engine_ != nullptr`).
     -Wait: calling `OnReadPoint` BEFORE returning even on a local write? If the key is already in `write_buffer_.committed_`, the transaction itself already wrote/locked it (no harm recording a point lock, AND if `doomed == true`, aborting early is desirable!). Recording `OnReadPoint` unconditionally for `SERIALIZABLE` (even when `Get` returns `std::nullopt`!) guarantees empty-lookup phantom detection!
     - If `OnReadPoint` returns `40001`, immediately propagate that `Status`!

2. **`Transaction::ScanRange(start_key, end_key)` (`src/txn/txn_manager.cpp`):**
   - If `isolation_level_ == IsolationLevel::SERIALIZABLE && !safe_snapshot_exempt_ && ssi_manager_`:
     - Call `ssi_manager_->OnReadRange(txn_id_, start_key, end_key)`.
     - If it returns an error (`40001`), return `TxnIterator::FromError(std::move(st))` so `PhysicalSeqScan` / `PhysicalIndexScan` immediately observe `!iter_->status().ok()` and abort with `40001`!
   - `Transaction::ScanPrefix(prefix)` already delegates to `ScanRange(prefix, KeyCodec::PrefixUpperBound(prefix))`, so full-table `SeqScan` automatically acquires a table-level SIRead lock (`IsFullTablePrefixRange == true`)!

3. **`TxnManager::SetTransactionCharacteristics(...)`:**
   - Extend signature with `std::optional<bool> deferrable = std::nullopt` (default keeps existing callers compiling cleanly while `Session` passes `set_txn.deferrable`).
   - When `iso` switches INTO `SERIALIZABLE` (before first query): acquire `SsiManager::State::mu -> ActiveTxnRegistry::mu`, sample fresh `read_ts = global_ts_`, update `txn->read_ts_` & `registry_->active_read_ts`, and register `SsiTxn` atomically.
   - When `iso` switches OUT OF `SERIALIZABLE` (before first query): unregister from `SsiManager` (`OnAbort`), then refresh `read_ts_` under `registry_->mu` as before.
   - **Pre-query `READ_ONLY -> READ_WRITE` upgrade inside `SERIALIZABLE` (Engineering Call):** When the transaction is ALREADY `SERIALIZABLE` (`!query_executed_`) and `mode` transitions `READ_ONLY -> READ_WRITE` (even without re-specifying `iso`), acquire `SsiManager::State::mu -> ActiveTxnRegistry::mu` to atomically refresh `txn->read_ts_ = global_ts_`, update `registry_->active_read_ts` & `SsiTxn::read_ts`, and clear `declared_read_only = false`. This guarantees a `READ_ONLY` transaction that was skipped by a concurrent `DEFERRABLE` reader's `wait_set` at snapshot `S` can never upgrade to `READ_WRITE` while keeping a stale `read_ts < S`, while keeping `REPEATABLE_READ` behavior and `txn_m1_test.cpp` 100% unchanged!
   - When `deferrable` or `READ_WRITE -> READ_ONLY` updates while already `SERIALIZABLE`: update `SsiTxn` under `SsiManager::State::mu` (and notify `cv` if transitioning `READ_WRITE -> READ_ONLY` so any waiting `DEFERRABLE` reader can proceed without waiting for a now-read-only txn!).

4. **`pg_catalog.pg_locks` (`src/catalog/pg_catalog/live_tables.cpp`, `src/catalog/catalog.hpp`, `src/server/database.cpp`):**
   - Wire `catalog->SetSsiManager(txn_manager->ssi_manager())` alongside `SetLockManager(...)` in `Database::Open()`.
   - Add `SsiManager::Snapshot() -> std::vector<SsiLockSnapshotEntry>`:
     ```cpp
     struct SsiLockSnapshotEntry {
       uint64_t txn_id = 0;
       uint32_t session_pid = 0;  // 0 (rendered NULL) once txn has committed and is retained post-commit
       uint32_t table_id = 0;
       bool is_tuple_granularity = false;  // true for point lock -> "tuple"; false for range/table -> "relation"
     };
     ```
     **Multiplicity Rule (Engineering Call):** Emit one `SsiLockSnapshotEntry` per distinct held SIRead entry on `table_id != 0` — i.e., if `table_lock == true`, emit 1 `"relation"` entry; otherwise emit 1 `"tuple"` entry per key in `point_keys` and 1 `"relation"` entry per range in `ranges`. This mirrors `LockManager::Snapshot()` (1 row per locked key) and makes per-table lock escalation (`256` `"tuple"` rows collapsing to `1` `"relation"` row) directly observable via `pg_catalog.pg_locks`. Entries are deterministically sorted by `(txn_id, table_id, is_tuple_granularity)`.
   - In `MaterializePgLocks`: emit `LockManager::Snapshot()` rows first, then `SsiManager::Snapshot()` rows with:
     - `locktype`: `"tuple"` if `is_tuple_granularity`, else `"relation"`
     - `database`: `16384`
     - `relation`: `PgTableOid(entry.table_id)`
     - `transactionid`: `entry.txn_id`
     - `pid`: `entry.session_pid` if non-zero, else `NULL`
     - `mode`: `"SIReadLock"`
     - `granted`: `true`
     - `waitstart`: `NULL`

---

### 4.5 Explicit Boundary & Edge-Case Matrix

1. **Multi-statement `SERIALIZABLE` transaction + `SAVEPOINT` / `ROLLBACK TO SAVEPOINT`:**
   - SIRead locks acquired before or after a savepoint are **retained** on `ROLLBACK TO SAVEPOINT` (matching PostgreSQL).
   - Write-locks in `LockManager` and buffered writes in `TxnWriteBuffer` ARE rolled back as before.
   - If a statement fails with `40001` (from SSI `OnRead` or `CheckPostLockRow`), `Session` transitions to `FAILED_TXN` (`'E'`); `ROLLBACK` calls `TxnManager::Abort` -> `SsiManager::OnAbort` cleaning up the transaction immediately.
2. **Failed `COMMIT` (`40001` from SSI `ValidateCommit`):**
   - Look at `Session::ExecuteInActiveTxnState` for `COMMIT`: when `txn_mgr->Commit()` fails, `Session` calls `AbortAndResetExplicitTxn(...)` -> `TxnManager::Abort()` -> `SsiManager::OnAbort()`, returning `40001` and resetting session to `IDLE` (`'I'`). Existing `Session` commit-failure handling works seamlessly!
3. **`EXPLAIN ANALYZE` inside `SERIALIZABLE READ ONLY DEFERRABLE`:**
   - `Session::ExecuteExplain` runs the plan when `analyze == true` -> must also call `EnsureSafeSnapshot()` before executing an `EXPLAIN ANALYZE` query in a `SERIALIZABLE READ ONLY DEFERRABLE` transaction!
4. **Extended Query Protocol (`Parse` / `Bind` / `Execute`):**
   - `Session::BindPortal` / `ExecutePortal`: if the transaction is `SERIALIZABLE READ ONLY DEFERRABLE` and `!safe_snapshot_exempt`, call `EnsureSafeSnapshot()` before creating/running the first query portal.
5. **Existing Unit/SLT Tests Asserting `0A000` for `SERIALIZABLE`/`DEFERRABLE`:**
   - Update `tests/unit/m2_parser_binder_test.cpp` (lines 220, 389, and any `DEFERRABLE` rejection assertions) and any SLT assertions expecting `0A000` on `SERIALIZABLE` or `DEFERRABLE` to test the new supported behavior instead, while keeping `READ UNCOMMITTED` rejected with `0A000`.
6. **Code Style:**
   - Maintain clear logical blank lines separating logical phases/blocks and detailed educational comments explaining *why* (especially around the SSI dangerous-structure proofs, retention watermarks, lock ordering, and safe-snapshot proof).
   - Zero compiler warnings under `-Wall -Wextra -Wpedantic`; Python E2E files checked with `ruff check` and `ruff format --check`.

---

## 5. Testing Strategy

1. **Unit Tests (`tests/unit/ssi_manager_test.cpp` + updates to `m2_parser_binder_test.cpp`, `txn_m1_test.cpp`):**
   - Direct `SsiManager` unit tests: point & range overlap, empty point lookup phantom detection, per-table escalation (`max_pred_locks_per_table = 4` test config), 2-txn Write Skew (both commit orders), 3-txn cycle (all commit orderings including pivot-first and Pattern C), 3-txn Read-Only Anomaly (both `T_ro` commits first and `T2` commits first), read-only `read_ts < T3.commit_ts` non-conflict optimization, committed txn retention & automatic pruning to 0 entries when idle, zero-polling `AcquireSafeSnapshot` wakeup + retry on unsafe commit + cancel/timeout (`57014`/`57P01`), and `SsiManager::Snapshot()` deterministic output.
   - Parser/binder unit tests for `SERIALIZABLE` and `[NOT] DEFERRABLE` across `BEGIN`, `START TRANSACTION`, `SET TRANSACTION`, `SET SESSION CHARACTERISTICS`, and `SHOW`.
2. **Integration Tests (`tests/integration/serializable_ssi_test.cpp`):**
   - Classic Doctor-on-Call 2-txn **Write Skew** -> first commits, second fails with `40001`!
   - **Disjoint-row non-conflict**: two concurrent `SERIALIZABLE` transactions reading and updating disjoint PKs or disjoint index ranges on the SAME table -> BOTH commit cleanly (proves fine-grained SIRead locks have zero false table-level aborts!).
   - **Phantom Write Skew**:
     - Empty PK point lookup (`WHERE id = 99`) + concurrent `INSERT (99, ...)`
     - PK range scan (`WHERE id BETWEEN 10 AND 20`) + concurrent `INSERT (15, ...)`
     - Secondary index range scan (`WHERE dept = 'eng'`) + concurrent `INSERT (..., 'eng')` (and disjoint `dept = 'sales'` succeeds!)
     - Full `SeqScan` (`SELECT COUNT(*) FROM ...`) + concurrent `INSERT`
   - **3-Transaction Read-Only Anomaly (Fekete Batch Anomaly)**:
     - Case 1: `T_ro` commits before `T2` commits -> `T2` aborts with `40001`.
     - Case 2: `T2` commits before `T_ro` finishes reading -> `T_ro` aborts with `40001`.
   - **`SERIALIZABLE READ ONLY DEFERRABLE`**:
     - Blocks behind an active RW `SERIALIZABLE` txn until it finishes, then obtains a safe snapshot and succeeds without `40001` even under concurrent anomalies; retries cleanly if the waited-on RW txn committed with an unsafe outgoing conflict; honors `statement_timeout` (`57014`) and `pg_cancel_backend` (`57014`).
   - **Savepoint SIRead retention**: `ROLLBACK TO SAVEPOINT` keeps SIRead locks acquired inside the rolled-back savepoint so write skew is still caught.
   - **Interaction with Phase 2.1 Row Locks**: `SELECT ... FOR UPDATE` in `SERIALIZABLE` immediately raises `40001` on concurrent committed update (no EPQ).
   - **Live `pg_catalog.pg_locks`**: verifies `mode = 'SIReadLock'`, `locktype = 'tuple'` (point lookup) & `'relation'` (SeqScan/range/escalated), `granted = true`, `pid` populated while active and `NULL` while retained post-commit, and 0 rows once all overlapping `SERIALIZABLE` txns finish.
3. **SQLLogicTest (`tests/sqllogictest/suites/serializable_ssi.test`):**
   - Multi-connection deterministic Write Skew, Phantom Write Skew (index & PK range), disjoint non-conflict, 3-txn Read-Only Anomaly, `SET TRANSACTION` / `SET SESSION CHARACTERISTICS` / `COMMIT AND CHAIN` with `SERIALIZABLE` + `DEFERRABLE`, `SHOW transaction_isolation` / `SHOW transaction_deferrable`, `SAVEPOINT` SIRead retention, and `pg_catalog.pg_locks` `SIReadLock` visibility.
4. **Live TCP E2E (`tests/e2e/test_serializable_ssi.py`, `ruff` clean):**
   - Real multi-connection `psycopg3` tests: Write Skew (`SerializationFailure` / `40001`), disjoint index-range concurrent commits, 3-txn Read-Only Anomaly, `READ ONLY DEFERRABLE` blocking + unblocking + live wire `CancelRequest` (`57014`), and `pg_catalog.pg_locks` `SIReadLock` join with `pg_class` & `pg_stat_activity`.

---

## 6. Left to the Builder

- Exact file placement and CMake registration (`src/txn/ssi_manager.{hpp,cpp}`, test files).
- Helper decomposition inside `ssi_manager.cpp` (e.g., range overlap helper, pattern check helpers, RAII deferrable-waiter pin guard).
- Exact wording of `40001` error messages (following PostgreSQL convention: `"could not serialize access due to read/write dependencies among transactions"`).
