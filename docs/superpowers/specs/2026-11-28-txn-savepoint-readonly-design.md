# Phase 1.1 Design: `TxnWriteBuffer`, Savepoints, `READ ONLY`, `SET TRANSACTION`, and `AND CHAIN`

**Date:** 2026-11-28  
**Status:** Draft (Pending User Approval)  
**Scope:** Refactor `Transaction`'s write buffer into a clean `TxnWriteBuffer` abstraction with undo-log Savepoints, add `READ ONLY` / `READ WRITE` transaction modes, `SET TRANSACTION` / `SET SESSION CHARACTERISTICS AS TRANSACTION`, and `COMMIT/ROLLBACK AND CHAIN` across Parser, Transaction Manager, and Session (Simple & Extended Query).

---

## 1. Intent & Why

RockSQL currently supports explicit `BEGIN`/`COMMIT`/`ROLLBACK` with `REPEATABLE READ` (Snapshot Isolation) and `READ COMMITTED`, backed by two raw `std::map<std::string, WriteEntry>` members directly inside `Transaction` and consumed directly by `TxnIterator`.

As the first step of evolving the transaction module toward modern professional database standards (Phase 1.1), this project achieves two goals simultaneously:
1. **PostgreSQL Transaction Semantics Completeness**: Support Savepoints (`SAVEPOINT` / `ROLLBACK TO` / `RELEASE` including recovery from `FAILED_TXN`), `READ ONLY` enforcement (`25006`), `SET TRANSACTION` & `SET SESSION CHARACTERISTICS AS TRANSACTION`, and `COMMIT/ROLLBACK AND CHAIN`.
2. **Storage-Decoupled Write Buffer Abstraction**: Extract `TxnWriteBuffer` (with an explicit iterator interface) so `TxnIterator` and execution operators are no longer coupled to `std::map`, establishing the clean seam needed in Phase 2 for write-buffer memory caps and disk spilling.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Clean `TxnWriteBuffer` Abstraction**: Encapsulate statement-level buffering (`stmt_write_set_`), transaction-level buffering (`txn_write_set_`), `READ COMMITTED` per-key conflict timestamps (`write_conflict_ts_`, `min_write_conflict_ts_`), and Savepoint undo logging behind `TxnWriteBuffer` and `TxnWriteBuffer::Iterator`.
- **PostgreSQL-Faithful Savepoints**:
  - `SAVEPOINT <name>`, `ROLLBACK [WORK | TRANSACTION] TO [SAVEPOINT] <name>`, `RELEASE [SAVEPOINT] <name>`.
  - Duplicate savepoint name shadowing (most recent matching name wins; releasing inner re-exposes outer).
  - `ROLLBACK TO <name>` keeps `<name>` alive on the stack (repeatable rollback), destroys strictly newer savepoints, recovers `FAILED_TXN` (`'E'`) back to `IN_TXN` (`'T'`), restores `WriteIntent`, `write_conflict_ts_`, and `min_write_conflict_ts_`, and closes portals created after `<name>`.
  - Exact PG SQLSTATEs: `25P01` (`no_active_sql_transaction`), `25P02` (`in_failed_sql_transaction`), `3B001` (`invalid_savepoint_specification`).
- **`READ ONLY` / `READ WRITE` Access Mode**:
  - Supported on `BEGIN` / `START TRANSACTION`, `SET TRANSACTION`, and `SET SESSION CHARACTERISTICS AS TRANSACTION`.
  - Session default starts as `REPEATABLE_READ` + `READ_WRITE` (100% backward compatible with existing tests).
  - Rejects DML (`INSERT`, `UPDATE`, `DELETE`, `EXPLAIN ANALYZE <DML>`) and DDL (`CREATE/DROP TABLE|INDEX`) in `READ ONLY` transactions (explicit or auto-commit under a `READ ONLY` session default) with SQLSTATE `25006` (`read_only_sql_transaction`).
  - `SELECT`, `EXPLAIN <DML>` (without `ANALYZE`), `VACUUM`, and `ANALYZE` remain allowed under `READ ONLY` session default (matching PostgreSQL).
- **`SET TRANSACTION` & `SET SESSION CHARACTERISTICS AS TRANSACTION`**:
  - `SET TRANSACTION` updates the active transaction's isolation level and/or access mode ONLY before the first snapshot-using query/DML and outside any active savepoint (otherwise `25001`). Outside an explicit transaction (`IDLE`), logs a warning and returns `"SET"` as a no-op (matching PostgreSQL).
  - `SET SESSION CHARACTERISTICS AS TRANSACTION` updates session defaults for future transactions (does not alter the active transaction); changes made inside an explicit transaction roll back if the transaction or enclosing savepoint rolls back (matching PG's transactional GUC behavior).
- **`COMMIT AND CHAIN` / `ROLLBACK AND CHAIN`**:
  - Ends the current transaction and immediately begins a new transaction inheriting the just-ended transaction's exact `TxnCharacteristics` (`isolation_level`, `access_mode`), even if those differed from the session default.
  - Rejects `AND CHAIN` in `IDLE` with `25P01`; on commit failure (`40001`/`23505`), aborts to `IDLE` without chaining; on `FAILED_TXN`, aborts and chains into a fresh `IN_TXN` returning `"ROLLBACK"`.
- **Full Simple & Extended Query Parity**: Savepoint recovery (`ROLLBACK TO`) and `AND CHAIN` work identically across Simple Query (`Session::Execute`) and Extended Query (`Parse`/`Bind`/`ExecutePortal`).

### Non-Goals
- `SERIALIZABLE` isolation level and `DEFERRABLE` transactions (continue returning `0A000`; deferred to Phase 3).
- Savepoints containing DDL (DDL remains disallowed inside explicit transactions with `0A000` until Catalog MVCC in Phase 3).
- `PREPARE TRANSACTION` / 2PC, `SET TRANSACTION SNAPSHOT`, or generic `SET <guc> = ...` (continue returning `0A000`).
- Write-buffer memory limit or spill-to-disk implementation (this design creates the `TxnWriteBuffer` seam; spill implementation is Phase 2).
- `BEGIN AND CHAIN` (not valid PG syntax; remains rejected).

### Anti-Goals
- Do **not** degrade read/scan hot paths (`Get`, `TxnIterator`) when savepoints are used or unused.
- Do **not** couple `TxnIterator` to any concrete STL container type.

---

## 3. Constraints

- C++20, zero compiler warnings under `-Wall -Wextra -Wpedantic`.
- Preserve existing `SharedGate` lock hierarchy (`schema_lock_` -> `cache_mu_` -> `{commit_mutex_, seq_mu_}`) and cross-thread unlock safety for Asio worker pool execution.
- Preserve Halloween Problem immunity (`stmt_write_set_` invisible to reads until `CommitStatement()`).
- Zero regressions across all existing unit, integration, SQL Logic Test, and `psql` E2E suites.

---

## 4. Approaches Considered

For implementing `TxnWriteBuffer` and Savepoints on top of RockSQL's existing MVCC layer, three approaches were evaluated:

| Approach | Mechanism | Trade-offs |
| :--- | :--- | :--- |
| **A. Single Active Map + Undo Log Stack (Selected)** | Keep one active ordered map (`committed_writes_`) plus `stmt_write_set_` inside `TxnWriteBuffer`. When `savepoints_` is non-empty, `CommitStatement()` appends `UndoRecord`s (prior `WriteEntry` + prior `write_conflict_ts_`) to `undo_log_`. `ROLLBACK TO` replays `undo_log_` backwards; `RELEASE` truncates the stack (clearing `undo_log_` when empty). `TxnIterator` merges via `TxnWriteBuffer::Iterator`. | **Pros:** O(log N) `Get()` and 2-way merge in `TxnIterator` regardless of savepoint nesting depth; zero undo overhead when no savepoints are active; exact preservation of `WriteIntent` merge semantics (`DELETE -> INSERT`) and `min_write_conflict_ts_`; O(1) `RELEASE`. **Cons:** `ROLLBACK TO` is O(K) in-memory replay for K keys modified since the savepoint. |
| **B. Multi-Layer Overlay Map Stack** | Push a new `std::map` per `SAVEPOINT`. `ROLLBACK TO` pops maps in O(1); `RELEASE` merges upper maps down. | **Cons:** `Get()` degrades to O(depth * log N); `TxnIterator` must become a K-way heap merge; `RELEASE` is O(M log N) and error-prone for cross-layer `WriteIntent` and `write_conflict_ts_` merging. |
| **C. RocksDB `WriteBatchWithIndex` (WBWI)** | Delegate buffering and savepoints to RocksDB's WBWI. | **Cons:** WBWI stores opaque bytes without `WriteIntent` or `write_conflict_ts_`, lacks named savepoint lookup/shadowing and PG's "keep savepoint alive after `ROLLBACK TO`" semantics, and is still purely in-memory (does not eliminate Phase 2 spill work). |

**Decision**: **Approach A** (User selected). It maintains zero read/scan overhead, cleanly decouples `TxnIterator` via `TxnWriteBuffer::Iterator`, and handles all PG savepoint edge cases with minimal complexity.

---

## 5. Detailed Design

### 5.1 New SQLSTATEs (`src/common/status.hpp`)

Add three standard PostgreSQL error codes to `SqlState` and `SqlStateCode()`:
- `READ_ONLY_SQL_TRANSACTION` -> `"25006"`
- `NO_ACTIVE_SQL_TRANSACTION` -> `"25P01"`
- `INVALID_SAVEPOINT_SPECIFICATION` -> `"3B001"`

(`ACTIVE_SQL_TRANSACTION` `"25001"` and `IN_FAILED_SQL_TRANSACTION` `"25P02"` already exist.)

---

### 5.2 Transaction Characteristics & AST (`src/txn/txn.hpp`, `src/parser/ast.hpp`, `src/parser/parse_stmt.cpp`)

#### Shared Types (`src/txn/txn.hpp`)
```cpp
enum class AccessMode {
  READ_WRITE,
  READ_ONLY,
};

struct TxnCharacteristics {
  IsolationLevel isolation_level = IsolationLevel::REPEATABLE_READ;
  AccessMode access_mode = AccessMode::READ_WRITE;
};
```

#### AST Statements (`src/parser/ast.hpp`)
Extend `ast::StmtKind` with:
- `SAVEPOINT`, `ROLLBACK_TO_SAVEPOINT`, `RELEASE_SAVEPOINT`
- `SET_TRANSACTION`, `SET_SESSION_CHARACTERISTICS`

Update/add AST structs:
- `BeginStmt`: `std::optional<IsolationLevel> isolation_level; std::optional<AccessMode> access_mode;` (optional so omitted fields inherit `Session`'s `session_default_txn_chars_`).
- `CommitStmt`: `bool chain = false;`
- `RollbackStmt`: `bool chain = false;`
- `SavepointStmt`: `std::string name;`
- `RollbackToSavepointStmt`: `std::string name;`
- `ReleaseSavepointStmt`: `std::string name;`
- `SetTransactionStmt`: `std::optional<IsolationLevel> isolation_level; std::optional<AccessMode> access_mode;`
- `SetSessionCharacteristicsStmt`: `std::optional<IsolationLevel> isolation_level; std::optional<AccessMode> access_mode;`

#### Parser Changes (`src/parser/parse_stmt.cpp`)
1. Extract shared helper `ParseTxnModeOptions(nodes, &iso, &mode)` parsing `DefElem` nodes:
   - `transaction_isolation`: `"repeatable read"` -> `REPEATABLE_READ`, `"read committed"` -> `READ_COMMITTED`, anything else -> `0A000`.
   - `transaction_read_only`: `ival != 0` -> `READ_ONLY`, `ival == 0` -> `READ_WRITE`.
   - `transaction_deferrable`: `ival != 0` -> `0A000`, `ival == 0` -> accepted (no-op, matching PG `NOT DEFERRABLE`).
   - Duplicate/multiple options in one statement: last option wins (matching PG, e.g., `BEGIN READ ONLY, READ WRITE` -> `READ_WRITE`).
2. `ParseTransactionStmt`:
   - `TRANS_STMT_BEGIN` / `TRANS_STMT_START`: allow `options` via `ParseTxnModeOptions`; reject `chain`.
   - `TRANS_STMT_COMMIT` / `TRANS_STMT_ROLLBACK`: pass `stmt.chain` into `CommitStmt` / `RollbackStmt`; reject non-empty `options`.
   - `TRANS_STMT_SAVEPOINT`: extract non-empty `savepoint_name` -> `SavepointStmt`.
   - `TRANS_STMT_ROLLBACK_TO`: extract non-empty `savepoint_name` -> `RollbackToSavepointStmt`; reject `chain`.
   - `TRANS_STMT_RELEASE`: extract non-empty `savepoint_name` -> `ReleaseSavepointStmt`.
   - `TRANS_STMT_PREPARE` / `COMMIT_PREPARED` / `ROLLBACK_PREPARED`: continue rejecting with `0A000`.
3. `PG_QUERY__NODE__NODE_VARIABLE_SET_STMT` (`ParseVariableSetStmt`):
   - Only handle `kind == VAR_SET_MULTI` with `name == "TRANSACTION"` (and `!is_local`) -> `SetTransactionStmt`, or `name == "SESSION CHARACTERISTICS"` -> `SetSessionCharacteristicsStmt`, parsing `stmt.args` with `ParseTxnModeOptions`.
   - All other `VariableSetStmt` forms (`SET search_path`, `SET LOCAL ...`, `RESET ...`) continue returning `0A000`.

---

### 5.3 `TxnWriteBuffer` Abstraction (`src/txn/txn_write_buffer.{hpp,cpp}`)

```cpp
class TxnWriteBuffer {
 public:
  class Iterator {
   public:
    Iterator() = default;
    [[nodiscard]] bool Valid() const noexcept;
    void Next();
    [[nodiscard]] std::string_view Key() const;
    [[nodiscard]] const WriteEntry& Entry() const;
    // Backed internally by map iterators + end_key bound (pimpl/private members
    // so callers never depend on std::map).
  };

  void BufferPut(std::string logical_key, std::string encoded_value, WriteIntent intent);
  void BufferDelete(std::string logical_key);
  [[nodiscard]] bool HasPendingStatementWrite(std::string_view logical_key) const;
  [[nodiscard]] bool HasUncommittedStatementWrites() const noexcept;

  // Promotes stmt_write_set_ into committed_writes_. Records UndoRecords iff
  // !savepoints_.empty(). Updates write_conflict_ts_ and min_write_conflict_ts_
  // when isolation_level == READ_COMMITTED.
  void CommitStatement(uint64_t stmt_read_ts, IsolationLevel iso);
  void RollbackStatement();

  // Savepoint lifecycle (nested, duplicate-name shadowing).
  void Savepoint(std::string name);
  [[nodiscard]] Status RollbackToSavepoint(std::string_view name);
  [[nodiscard]] Status ReleaseSavepoint(std::string_view name);
  [[nodiscard]] size_t SavepointDepth() const noexcept;

  // Point lookup & range iteration over committed_writes_ ONLY (excludes stmt_write_set_).
  [[nodiscard]] const WriteEntry* FindCommitted(std::string_view logical_key) const;
  [[nodiscard]] Iterator NewCommittedIterator(std::string_view start_key,
                                              std::string_view end_key) const;

  // Commit / conflict-check / GC metadata accessors.
  [[nodiscard]] bool Empty() const noexcept;
  [[nodiscard]] size_t CommittedCount() const noexcept;
  [[nodiscard]] uint64_t MinWriteConflictTs() const noexcept;
  [[nodiscard]] std::optional<uint64_t> LookupWriteConflictTs(
      std::string_view logical_key) const;
  void ForEachCommittedWrite(
      const std::function<bool(std::string_view key, const WriteEntry& entry)>& fn) const;

  void Clear();
};
```

#### Key Correctness Invariants
1. **Undo Record Granularity**:
   ```cpp
   struct UndoRecord {
     std::string key;
     std::optional<WriteEntry> prev_entry;
     std::optional<uint64_t> prev_conflict_ts;
   };
   ```
   During `CommitStatement(stmt_read_ts, iso)`, for each `(key, incoming)` in `stmt_write_set_`:
   - If `!savepoints_.empty()`, capture existing `committed_writes_[key]` (if present) and existing `write_conflict_ts_[key]` (if present) into `undo_log_` BEFORE mutating either map.
   - Apply `MergeStatementEntry()` to `committed_writes_[key]` and `write_conflict_ts_.try_emplace(key, stmt_read_ts)` (for `READ_COMMITTED`), and update `min_write_conflict_ts_ = std::min(min_write_conflict_ts_, stmt_read_ts)`.
2. **`RollbackToSavepoint(name)`**:
   - Reverse-search `savepoints_` for the topmost entry with `entry.name == name`. If absent, return `3B001`.
   - Discard any stray `stmt_write_set_`.
   - Pop `undo_log_` from back down to `target.undo_pos`, restoring each key in `committed_writes_` (assigning `*prev_entry` or erasing if `nullopt`) and `write_conflict_ts_` (assigning `*prev_conflict_ts` or erasing if `nullopt`).
   - Restore `min_write_conflict_ts_ = target.saved_min_write_conflict_ts`.
   - Resize `savepoints_` to `target_idx + 1` (keeping `target` alive on top of the stack while discarding all strictly newer savepoints).
3. **`ReleaseSavepoint(name)`**:
   - Reverse-search `savepoints_` for topmost `entry.name == name`. If absent, return `3B001`.
   - Resize `savepoints_` to `target_idx` (destroying `target` and all strictly newer savepoints; their writes remain in `committed_writes_` and their undo records remain covered by any outer savepoint still on the stack).
   - If `savepoints_.empty()`, call `undo_log_.clear()` immediately to free memory.
4. **Zero-Cost Fast Path**: When no savepoints exist, `undo_log_` stays completely empty—no extra allocations or copies.
5. **`TxnIterator` Decoupling**: `TxnIterator` accepts `TxnWriteBuffer::Iterator` (produced by `write_buffer_.NewCommittedIterator(start_key, end_key)`) instead of `const std::map<std::string, WriteEntry>&`. All existing two-way merge and prefix-free upper-bound invariants remain unchanged.

---

### 5.4 `Transaction` & `TxnManager` Updates (`src/txn/txn.hpp`, `src/txn/txn_manager.{hpp,cpp}`)

- **`Transaction`**:
  - Replace `txn_write_set_`, `stmt_write_set_`, `write_conflict_ts_`, `min_write_conflict_ts_` with `TxnWriteBuffer write_buffer_;`.
  - Store `AccessMode access_mode_ = AccessMode::READ_WRITE;` and `bool query_executed_ = false;`.
  - Expose:
    - `access_mode()`, `is_read_only()`, `characteristics()`, `query_executed()`, `MarkQueryExecuted()`
    - `Savepoint(std::string name)`, `RollbackToSavepoint(std::string_view name)`, `ReleaseSavepoint(std::string_view name)`, `savepoint_depth()`
    - `write_count()` (replaces direct callers inspecting `txn_write_set().size()`; keep `txn_write_set()` only if unit tests need it or update `txn_m1_test` to use the cleaner API).
  - Defense-in-depth on `BufferPut` / `BufferDelete`: assert `!is_read_only()` in debug; and in `TxnManager::Commit()`, if `txn->is_read_only() && !txn->write_buffer_.Empty()`, return `25006` (`READ_ONLY_SQL_TRANSACTION`).
- **`TxnManager`**:
  - `Begin(IsolationLevel iso = IsolationLevel::REPEATABLE_READ, AccessMode mode = AccessMode::READ_WRITE)` (backward compatible default parameter).
  - `SetTransactionCharacteristics(Transaction* txn, std::optional<IsolationLevel> iso, std::optional<AccessMode> mode)`:
    - Rejects with `25001` if `txn->query_executed()` or `txn->savepoint_depth() > 0`.
    - Updates `txn->isolation_level_` and/or `txn->access_mode_`. If `iso` changes before any query, refreshes `txn->read_ts_` and `registry_->active_read_ts[txn_id]` atomically under `registry_->mu` so the transaction starts from the latest committed snapshot.
  - `Commit(Transaction* txn)`:
    - Read-only fast path triggers when `txn->is_read_only()` or `txn->write_buffer_.Empty()`.
    - Uses `write_buffer_.ForEachCommittedWrite(...)` and `write_buffer_.LookupWriteConflictTs(...)` for conflict validation and `WriteBatch` construction.
  - `BeginStatement(Transaction* txn)`:
    - Uses `txn->write_buffer_.MinWriteConflictTs()` when updating `registry_->active_read_ts[txn_id]` so rolling back a savepoint under `READ COMMITTED` naturally lets the GC watermark advance on the next statement.

---

### 5.5 `Session` State Machine, `READ ONLY`, Savepoints & Extended Query (`src/server/session.{hpp,cpp}`, `src/server/session_extended.cpp`)

#### Session State Additions (`src/server/session.hpp`)
- `TxnCharacteristics session_default_txn_chars_;` (defaults to `{REPEATABLE_READ, READ_WRITE}`).
- Transactional GUC rollback support for `SET SESSION CHARACTERISTICS` inside explicit transactions:
  - `std::optional<TxnCharacteristics> txn_saved_session_chars_;` (captured at `BEGIN`, restored on full `ROLLBACK` / commit failure).
  - `std::vector<TxnCharacteristics> savepoint_session_chars_;` (parallel stack indexed identically to `active_txn_`'s savepoint stack: pushed on `SAVEPOINT`, restored & truncated on `ROLLBACK TO`, truncated on `RELEASE`).
- `Portal`: add `size_t created_at_savepoint_depth = 0;`, plus replace `bool is_txn_end` with `enum class PortalTxnControl { NONE, TXN_END, ROLLBACK_TO_SAVEPOINT };` (or add `bool is_rollback_to_savepoint = false;`).

#### State Transition Matrix

| Statement | `IDLE` (`'I'`) | `IN_TXN` (`'T'`) | `FAILED_TXN` (`'E'`) |
| :--- | :--- | :--- | :--- |
| `BEGIN [opts]` | Merge `opts` over `session_default_txn_chars_`, acquire shared `schema_lock_`, begin txn -> `IN_TXN`, `"BEGIN"` | Error `25001` -> `FAILED_TXN` | Error `25P02` |
| `COMMIT` (no chain) | No-op, clear portals, `"COMMIT"` | Commit txn; on success or failure release lock, clear portals -> `IDLE` | Abort txn, restore `txn_saved_session_chars_`, clear portals -> `IDLE`, `"ROLLBACK"` |
| `COMMIT AND CHAIN` | Error `25P01` | Save `prev_chars`; commit txn. If commit fails -> abort to `IDLE` and return error. If commit succeeds -> clear portals, release & re-acquire `schema_lock_`, begin new txn with `prev_chars` -> `IN_TXN`, `"COMMIT"` | Save `prev_chars`; abort txn, restore `txn_saved_session_chars_`, clear portals, release & re-acquire `schema_lock_`, begin new txn with `prev_chars` -> `IN_TXN`, `"ROLLBACK"` |
| `ROLLBACK` (no chain) | No-op, clear portals, `"ROLLBACK"` | Abort txn, restore `txn_saved_session_chars_`, clear portals -> `IDLE`, `"ROLLBACK"` | Same as `IN_TXN` |
| `ROLLBACK AND CHAIN` | Error `25P01` | Save `prev_chars`; abort txn, restore `txn_saved_session_chars_`, clear portals, release & re-acquire `schema_lock_`, begin new txn with `prev_chars` -> `IN_TXN`, `"ROLLBACK"` | Same as `IN_TXN` |
| `SAVEPOINT sp` | Error `25P01` | `active_txn_->Savepoint(sp)`, push `session_default_txn_chars_` -> `IN_TXN`, `"SAVEPOINT"` | Error `25P02` |
| `ROLLBACK TO sp` | Error `25P01` | Unwind `active_txn_` to `sp`; if missing -> `3B001` & `FAILED_TXN`. Else restore `session_default_txn_chars_`, drop portals with `created_at_savepoint_depth > target_idx` -> `IN_TXN`, `"ROLLBACK"` | Unwind `active_txn_` to `sp`; if missing -> `3B001` & stay `FAILED_TXN`. Else restore `session_default_txn_chars_`, drop portals with `created_at_savepoint_depth > target_idx` -> **`IN_TXN`**, `"ROLLBACK"` |
| `RELEASE sp` | Error `25P01` | Release `sp` in `active_txn_`; if missing -> `3B001` & `FAILED_TXN`. Else truncate `savepoint_session_chars_` and clamp surviving portal depths -> `IN_TXN`, `"RELEASE"` | Error `25P02` |
| `SET TRANSACTION ...` | Log warning, no-op, `"SET"` | Call `TxnManager::SetTransactionCharacteristics`; if `25001` -> `FAILED_TXN`. Else `"SET"` | Error `25P02` |
| `SET SESSION CHARACTERISTICS ...` | Update `session_default_txn_chars_`, `"SET"` | Update `session_default_txn_chars_` (does not alter `active_txn_`), `"SET"` | Error `25P02` |
| DML (`INSERT`/`UPDATE`/`DELETE`) | If `session_default_txn_chars_.access_mode == READ_ONLY` -> `25006`. Else auto-commit using `session_default_txn_chars_.isolation_level` | If `active_txn_->is_read_only()` -> `25006` & `FAILED_TXN`. Else mark `query_executed_` and execute | Error `25P02` |
| DDL (`CREATE/DROP ...`) | If `session_default_txn_chars_.access_mode == READ_ONLY` -> `25006`. Else execute DDL | Error `0A000` -> `FAILED_TXN` | Error `25P02` |
| `EXPLAIN ANALYZE <DML>` | If session default `READ_ONLY` -> `25006` | If `active_txn_->is_read_only()` -> `25006` & `FAILED_TXN`. Else mark `query_executed_` and execute | Error `25P02` |
| `EXPLAIN <DML>` (no `ANALYZE`) | Allowed even if `READ_ONLY` | Allowed even if `READ_ONLY`; does NOT set `query_executed_` | Error `25P02` |
| `SELECT` | Auto-commit using `session_default_txn_chars_` | Mark `query_executed_` and execute | Error `25P02` |

#### Subtle Details & Edge Cases
1. **Lock Fairness on `AND CHAIN`**: Unlocking `txn_schema_lock_` and immediately re-acquiring it before calling `txn_mgr->Begin(prev_chars)` guarantees that a client running `COMMIT AND CHAIN` in a tight loop cannot starve a waiting DDL writer on `SharedGate`.
2. **Parse Errors vs `ROLLBACK TO` in `FAILED_TXN`**:
   - In `Session::Parse` / `Bind` / `ExecutePortal`, allow `ROLLBACK_TO_SAVEPOINT` alongside `COMMIT` and `ROLLBACK` when `txn_state_ == FAILED_TXN`.
   - In `ExecutePortal`, copy `portal` metadata locally before running `ExecuteStatement` when `portal.is_txn_end || portal.is_rollback_to_savepoint`, because `ROLLBACK TO` may erase the portal itself if the portal was bound after the target savepoint!
3. **Command Tags (PostgreSQL Exact Match)**:
   - `SAVEPOINT` -> `"SAVEPOINT"`
   - `ROLLBACK TO SAVEPOINT` -> `"ROLLBACK"`
   - `RELEASE SAVEPOINT` -> `"RELEASE"`
   - `SET TRANSACTION` / `SET SESSION CHARACTERISTICS` -> `"SET"`
   - `COMMIT AND CHAIN` -> `"COMMIT"` (or `"ROLLBACK"` if executed in `FAILED_TXN`)
   - `ROLLBACK AND CHAIN` -> `"ROLLBACK"`

---

## 6. What Is Left to the Builder

- Exact file split / internal helper naming inside `src/txn/txn_write_buffer.{hpp,cpp}` and `CMakeLists.txt` target registration.
- Exact `spdlog` debug log fields for savepoint and `AND CHAIN` transitions (consistent with existing `txn_begin` / `txn_commit` / `txn_rollback` logs).
- Test organization across unit tests (`txn_write_buffer_test.cpp`, parser tests) and integration/`psql` E2E tests.

---

## 7. Verification Plan

1. **Unit Tests**:
   - `TxnWriteBuffer`: statement rollback isolation, Halloween-safe visibility, nested savepoints, duplicate savepoint name shadowing, repeatable `ROLLBACK TO`, `RELEASE` + undo log memory reclamation, `WriteIntent` (`DELETE -> INSERT` vs `INSERT -> UPDATE`) across savepoint rollback, `READ COMMITTED` `write_conflict_ts_` & `min_write_conflict_ts_` restoration.
   - Parser: `SAVEPOINT`, `ROLLBACK [WORK|TRANSACTION] TO [SAVEPOINT]`, `RELEASE [SAVEPOINT]`, `BEGIN ... READ ONLY | READ WRITE`, `SET TRANSACTION ...`, `SET SESSION CHARACTERISTICS AS TRANSACTION ...`, `COMMIT/ROLLBACK AND CHAIN`, and `0A000` rejections (`SERIALIZABLE`, `DEFERRABLE`, `BEGIN AND CHAIN`, `PREPARE TRANSACTION`, generic `SET`).
2. **Integration & Concurrency Tests**:
   - `FAILED_TXN` recovery via `ROLLBACK TO SAVEPOINT` (after `23505`, `23502`, syntax error, division by zero, `25006` read-only violation), followed by successful `COMMIT`.
   - `READ COMMITTED` + Savepoint rollback releasing GC watermark (`OldestActiveReadTs()` advances on next statement).
   - `READ ONLY` enforcement across `BEGIN READ ONLY`, `SET TRANSACTION READ ONLY`, and `SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY` (including auto-commit DML/DDL rejection and `EXPLAIN` vs `EXPLAIN ANALYZE`).
   - `SET TRANSACTION` after first query or inside a savepoint failing with `25001`; `SET SESSION CHARACTERISTICS` rollback on `ROLLBACK` / `ROLLBACK TO`.
   - `COMMIT AND CHAIN` / `ROLLBACK AND CHAIN` inheriting transaction characteristics across multiple chained transactions, `FAILED_TXN` chaining, `40001` failure aborting without chaining, and DDL fairness between chained transactions.
   - Extended Query Protocol (`Parse`/`Bind`/`ExecutePortal`) with `ROLLBACK TO SAVEPOINT` recovering `FAILED_TXN` and pruning only post-savepoint portals.
3. **Live `psql` E2E & Full Regression**:
   - End-to-end verification via `psql` and full `ctest` pass with zero compiler warnings.
