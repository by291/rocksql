# Phase 1.1 (`TxnWriteBuffer`, Savepoints, `READ ONLY`, `SET TRANSACTION`, `AND CHAIN`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Refactor RockSQL's transaction write buffer behind `TxnWriteBuffer` with undo-log Savepoints, and implement PostgreSQL-compatible `SAVEPOINT`/`ROLLBACK TO`/`RELEASE`, `READ ONLY`/`READ WRITE`, `SET TRANSACTION`, `SET SESSION CHARACTERISTICS AS TRANSACTION`, and `COMMIT/ROLLBACK AND CHAIN` across Simple and Extended Query protocols.

**Architecture:** Extract `Transaction`'s raw `std::map` write sets and `READ COMMITTED` conflict-timestamp maps into `TxnWriteBuffer`, which records append-only `UndoRecord`s only while savepoints are active and exposes `TxnWriteBuffer::Iterator` so `TxnIterator` remains a two-way merge decoupled from `std::map`. Extend the parser/binder/AST for the new transaction control statements, wire `AccessMode` and `SetTransactionCharacteristics` into `TxnManager`, and extend `Session` (both Simple and Extended Query) with savepoint recovery from `FAILED_TXN`, transactional session defaults, `READ ONLY` enforcement (`25006`), and `AND CHAIN` lock-fair transaction chaining.

**Tech Stack:** C++20, RocksDB, `libpg-query` (protobuf AST), `fmt`, `spdlog`, GoogleTest, CMake + Ninja (`cmake --preset default` / `build/`).

**Spec:** `docs/superpowers/specs/2026-11-28-txn-savepoint-readonly-design.md`

## Global Constraints

- C++20 with `-Wall -Wextra -Wpedantic`; zero compiler warnings across all targets.
- Preserve strict lock hierarchy: `Catalog::schema_lock_` (`SharedGate`) -> `Catalog::cache_mu_` -> `{TxnManager::commit_mutex_, Catalog::seq_mu_}`.
- Preserve Halloween Problem immunity: `stmt_write_set_` is never visible to `Get()` / `ScanRange()` / `ScanPrefix()` until `CommitStatement()`.
- Preserve default session transaction characteristics (`REPEATABLE_READ` + `READ_WRITE`) so all existing unit, integration, SLT, and `psql` E2E tests pass without regression.
- Zero extra read/scan overhead or undo-log allocations when no savepoints are active.

## Review Focus

1. **`READ COMMITTED` savepoint rollback + concurrent update + GC watermark:** Rolling back a savepoint that modified `K1` at `read_ts=10` must restore `min_write_conflict_ts_` so `OldestActiveReadTs()` advances on the next statement and must not trigger `40001` on `K1`, while any pre-savepoint write `K0` keeps its original `write_conflict_ts_` and still detects `40001` on concurrent overwrite. *(Pinned in Task 1, Task 2, and Task 4 tests.)*
2. **Duplicate savepoint shadowing + repeatable `ROLLBACK TO` + `WriteIntent` preservation:** `DELETE k` -> `SAVEPOINT a` -> `INSERT k` (merged intent `UPDATE_OR_DELETE`) -> `SAVEPOINT a` (shadows outer `a`) -> `UPDATE k` -> `ROLLBACK TO a` (keeps inner `a`, restores post-INSERT state) -> `RELEASE a` (re-exposes outer `a`) -> `ROLLBACK TO a` (restores `DELETE` tombstone). *(Pinned in Task 1 and Task 4 tests.)*
3. **Extended Query `ROLLBACK TO SAVEPOINT` recovery + self-erasing portal:** Binding and executing `ROLLBACK TO SAVEPOINT sp` in `FAILED_TXN` creates a portal at `depth > target_idx` that erases itself during execution; `ExecutePortal` must avoid dereferencing the erased portal, recover `IN_TXN`, preserve portals bound *before* `sp`, and discard portals bound *after* `sp`. *(Pinned in Task 4 tests.)*
4. **`SET TRANSACTION` timing guards & multi-path `READ ONLY` enforcement:** `SET TRANSACTION` after any query/DML or inside a savepoint must fail with `25001` (and in `IDLE` must warn and return `"SET"`); DML, `EXPLAIN ANALYZE <DML>`, and auto-commit DDL under `BEGIN READ ONLY`, `SET TRANSACTION READ ONLY`, or `SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY` must all fail with `25006` while `SELECT`, `EXPLAIN <DML>` (no `ANALYZE`), `VACUUM`, and `ANALYZE` remain allowed. *(Pinned in Task 4 tests.)*
5. **`COMMIT/ROLLBACK AND CHAIN` failure semantics & DDL lock fairness:** `COMMIT AND CHAIN` failing with `40001`/`23505` must abort to `IDLE` (`'I'`) without chaining; `COMMIT/ROLLBACK AND CHAIN` in `FAILED_TXN` (`'E'`) must abort, chain into `IN_TXN` (`'T'`) with the failed txn's characteristics, and return `"ROLLBACK"`; chaining must unlock and re-acquire `txn_schema_lock_` so a concurrent waiting DDL is not starved. *(Pinned in Task 4 tests.)*

---

## File Structure

| File | Responsibility |
| :--- | :--- |
| `src/common/status.hpp` | Add `READ_ONLY_SQL_TRANSACTION` (`25006`), `NO_ACTIVE_SQL_TRANSACTION` (`25P01`), `INVALID_SAVEPOINT_SPECIFICATION` (`3B001`). |
| `src/txn/txn_write_buffer.hpp`, `src/txn/txn_write_buffer.cpp` *(new)* | Own `WriteIntent`, `WriteEntry`, two-tier write buffering (`stmt_write_set_` + `committed_writes_`), `READ COMMITTED` conflict-timestamp tracking, undo-log Savepoint stack, and `TxnWriteBuffer::Iterator`. |
| `src/txn/txn.hpp` | Add `AccessMode`, `TxnCharacteristics`; delegate `Transaction` write buffering & savepoint API to `TxnWriteBuffer`; add `query_executed_` tracking. |
| `src/txn/txn_iterator.hpp`, `src/txn/txn_iterator.cpp` | Merge RocksDB `cf_data` against `TxnWriteBuffer::Iterator` instead of raw `std::map`. |
| `src/txn/txn_manager.hpp`, `src/txn/txn_manager.cpp` | Add `AccessMode` to `Begin()`, `SetTransactionCharacteristics()`, `READ ONLY` defense-in-depth, and `TxnWriteBuffer` commit/GC-watermark integration. |
| `src/catalog/catalog.cpp` | Pass empty `TxnWriteBuffer` iterator into `TxnIterator` during `CreateIndex` backfill. |
| `src/parser/ast.hpp`, `src/parser/parse_stmt.cpp` | Parse `SAVEPOINT`, `ROLLBACK TO`, `RELEASE`, `BEGIN ... READ ONLY/WRITE`, `SET TRANSACTION`, `SET SESSION CHARACTERISTICS`, and `COMMIT/ROLLBACK AND CHAIN`. |
| `src/binder/bound_stmt.hpp`, `src/binder/binder.cpp`, `src/planner/logical_planner.cpp` | Add bound statement kinds/structs for new transaction control AST nodes so `Session::Parse` and `Binder::Bind` handle them uniformly. |
| `src/server/session.hpp`, `src/server/session.cpp`, `src/server/session_extended.cpp` | Implement session defaults + transactional rollback stack, `READ ONLY` guards, savepoint transitions (`FAILED_TXN` -> `IN_TXN`), `AND CHAIN`, and portal savepoint-depth pruning. |
| `CMakeLists.txt` | Register `src/txn/txn_write_buffer.cpp`, `txn_write_buffer_test`, and `txn_savepoint_readonly_test`. |

---

### Task 1: SQLSTATEs and `TxnWriteBuffer` with Undo-Log Savepoints

**Files:**
- Modify: `src/common/status.hpp:28-124`
- Create: `src/txn/txn_write_buffer.hpp`
- Create: `src/txn/txn_write_buffer.cpp`
- Modify: `src/txn/txn.hpp:52-76` (re-export `IsolationLevel`, `AccessMode`, `TxnCharacteristics`, `WriteIntent`, `WriteEntry` via `txn_write_buffer.hpp` or define enums cleanly with no circular includes)
- Modify: `CMakeLists.txt:26-28,150-159`
- Test: `tests/unit/txn_write_buffer_test.cpp`

**Interfaces:**
- Consumes: `Status`, `SqlState` (`src/common/status.hpp`), `RowCodec::EncodeTombstone()` (`src/storage/row_codec.hpp`).
- Produces:
  - `SqlState::READ_ONLY_SQL_TRANSACTION` (`"25006"`), `SqlState::NO_ACTIVE_SQL_TRANSACTION` (`"25P01"`), `SqlState::INVALID_SAVEPOINT_SPECIFICATION` (`"3B001"`).
  - `enum class IsolationLevel { REPEATABLE_READ, READ_COMMITTED };`
  - `enum class AccessMode { READ_WRITE, READ_ONLY };`
  - `struct TxnCharacteristics { IsolationLevel isolation_level = IsolationLevel::REPEATABLE_READ; AccessMode access_mode = AccessMode::READ_WRITE; };`
  - `enum class WriteIntent { INSERT, UPDATE_OR_DELETE };`
  - `struct WriteEntry { bool is_delete = false; WriteIntent intent = WriteIntent::UPDATE_OR_DELETE; std::string value; };`
  - `class TxnWriteBuffer`:
    - `class Iterator` with `Valid() const noexcept`, `Next()`, `Key() const`, `Entry() const`
    - `BufferPut(std::string logical_key, std::string encoded_value, WriteIntent intent)`
    - `BufferDelete(std::string logical_key)`
    - `HasPendingStatementWrite(std::string_view logical_key) const`
    - `HasUncommittedStatementWrites() const noexcept`
    - `CommitStatement(uint64_t stmt_read_ts, IsolationLevel iso)`
    - `RollbackStatement()`
    - `Savepoint(std::string name)`
    - `RollbackToSavepoint(std::string_view name) -> Status`
    - `ReleaseSavepoint(std::string_view name) -> Status`
    - `SavepointDepth() const noexcept -> size_t`
    - `FindSavepointIndex(std::string_view name) const -> std::optional<size_t>` (topmost match index, useful for Session portal/GUC alignment)
    - `FindCommitted(std::string_view logical_key) const -> const WriteEntry*`
    - `NewCommittedIterator(std::string_view start_key, std::string_view end_key) const -> Iterator`
    - `Empty() const noexcept -> bool`, `CommittedCount() const noexcept -> size_t`
    - `MinWriteConflictTs() const noexcept -> uint64_t`
    - `LookupWriteConflictTs(std::string_view logical_key) const -> std::optional<uint64_t>`
    - `ForEachCommittedWrite(const std::function<bool(std::string_view, const WriteEntry&)>& fn) const`
    - `UndoLogSize() const noexcept -> size_t` (for testing zero-overhead & memory reclamation)
    - `Clear()`

- [ ] **Step 1: Add the three SQLSTATE values to `src/common/status.hpp`**

Add `READ_ONLY_SQL_TRANSACTION` (`"25006"`), `NO_ACTIVE_SQL_TRANSACTION` (`"25P01"`), and `INVALID_SAVEPOINT_SPECIFICATION` (`"3B001"`) to `SqlState` and `SqlStateCode()`.

- [ ] **Step 2: Write failing unit test `tests/unit/txn_write_buffer_test.cpp` and register target in `CMakeLists.txt`**

Add `src/txn/txn_write_buffer.cpp` to `rocksql_core` and add `txn_write_buffer_test` executable/test in `CMakeLists.txt`. Write tests covering:
- `SqlStateCodes`: asserts `SqlStateCode(READ_ONLY_SQL_TRANSACTION) == "25006"`, `NO_ACTIVE_SQL_TRANSACTION == "25P01"`, `INVALID_SAVEPOINT_SPECIFICATION == "3B001"`.
- `StatementBufferingAndIteratorRange`: `BufferPut`/`BufferDelete` stay invisible to `FindCommitted` and `NewCommittedIterator` until `CommitStatement`; `RollbackStatement` discards pending writes; `NewCommittedIterator(start, end)` respects `[start, end)` half-open bounds and empty unbounded `end`.
- `ZeroUndoOverheadWithoutSavepoints`: commits multiple statements without savepoints, verifies `UndoLogSize() == 0`.
- `NestedSavepointsShadowingAndWriteIntent` *(pins Review Focus #2)*:
  - `BufferDelete("k")` + `CommitStatement(1, RR)` -> `Savepoint("a")` -> `BufferPut("k", "v1", INSERT)` + `CommitStatement(1, RR)` (assert `FindCommitted("k")->intent == UPDATE_OR_DELETE`) -> `Savepoint("a")` (shadow) -> `BufferPut("k", "v2", UPDATE_OR_DELETE)` + `CommitStatement(1, RR)` -> `RollbackToSavepoint("a")` (assert value is `"v1"`, intent `UPDATE_OR_DELETE`, `SavepointDepth() == 2`, inner `"a"` still alive for a second rollback) -> `ReleaseSavepoint("a")` (assert `SavepointDepth() == 1`, outer `"a"` exposed) -> `RollbackToSavepoint("a")` (assert `FindCommitted("k")->is_delete == true`) -> `ReleaseSavepoint("a")` (assert `SavepointDepth() == 0` and `UndoLogSize() == 0`).
- `MissingSavepointReturns3B001`: both `RollbackToSavepoint("missing")` and `ReleaseSavepoint("missing")` return `SqlState::INVALID_SAVEPOINT_SPECIFICATION`.
- `ReadCommittedConflictTsAndWatermarkRestoration` *(pins Review Focus #1)*:
  - `BufferPut("k0", "v0", UPDATE_OR_DELETE)` + `CommitStatement(10, RC)` -> `Savepoint("s1")` -> `BufferPut("k1", "v1", UPDATE_OR_DELETE)` + `CommitStatement(20, RC)` -> `BufferPut("k0", "v0_b", UPDATE_OR_DELETE)` + `CommitStatement(25, RC)` (assert `LookupWriteConflictTs("k0") == 10`, `LookupWriteConflictTs("k1") == 20`, `MinWriteConflictTs() == 10`) -> `RollbackToSavepoint("s1")` (assert `FindCommitted("k1") == nullptr`, `LookupWriteConflictTs("k1") == nullopt`, `FindCommitted("k0")->value == "v0"`, `LookupWriteConflictTs("k0") == 10`, `MinWriteConflictTs() == 10`).
  - Separate buffer: `Savepoint("s0")` (when `MinWriteConflictTs() == UINT64_MAX`) -> `BufferPut("k1", "v1", UPDATE_OR_DELETE)` + `CommitStatement(10, RC)` (assert `MinWriteConflictTs() == 10`) -> `RollbackToSavepoint("s0")` (assert `MinWriteConflictTs() == UINT64_MAX` and `Empty()`).

- [ ] **Step 3: Build `txn_write_buffer_test` to verify it fails before implementation**

Run: `cmake --build build --target txn_write_buffer_test`
Expected: FAIL (missing `txn_write_buffer.hpp` / `txn_write_buffer.cpp`).

- [ ] **Step 4: Implement `src/txn/txn_write_buffer.hpp` and `src/txn/txn_write_buffer.cpp`**

Place `IsolationLevel`, `AccessMode`, `TxnCharacteristics`, `WriteIntent`, `WriteEntry`, and `TxnWriteBuffer` in `src/txn/txn_write_buffer.hpp` (and `#include "txn/txn_write_buffer.hpp"` from `src/txn/txn.hpp` so existing includes keep working with zero churn). Implement `MergeStatementEntry`, `UndoRecord` append/unwind, `Savepoint`/`RollbackToSavepoint`/`ReleaseSavepoint` (reverse search on `savepoints_`), and `TxnWriteBuffer::Iterator` (holding `map::const_iterator cur_`, `end_`, and `std::string end_key_` bound).

- [ ] **Step 5: Build and run `txn_write_buffer_test` and `common_test`**

Run: `cmake --build build --target txn_write_buffer_test common_test && ctest --test-dir build -R "^(txn_write_buffer_test|common_test)$" --output-on-failure`
Expected: PASS, 0 warnings.

- [ ] **Step 6: Commit Task 1**

```bash
git add CMakeLists.txt src/common/status.hpp src/txn/txn_write_buffer.hpp src/txn/txn_write_buffer.cpp src/txn/txn.hpp tests/unit/txn_write_buffer_test.cpp
git commit -m "feat(txn): add TxnWriteBuffer abstraction with undo-log savepoints and SQLSTATEs"
```

---

### Task 2: Integrate `TxnWriteBuffer`, `AccessMode`, and Savepoints into `Transaction`, `TxnIterator`, `TxnManager`, and `Catalog`

**Files:**
- Modify: `src/txn/txn.hpp`
- Modify: `src/txn/txn_iterator.hpp`
- Modify: `src/txn/txn_iterator.cpp`
- Modify: `src/txn/txn_manager.hpp`
- Modify: `src/txn/txn_manager.cpp`
- Modify: `src/catalog/catalog.cpp:760-775`
- Test: `tests/unit/txn_m1_test.cpp`

**Interfaces:**
- Consumes: `TxnWriteBuffer`, `TxnWriteBuffer::Iterator`, `AccessMode`, `TxnCharacteristics` from Task 1.
- Produces:
  - `TxnIterator(const RocksEngine* engine, TxnWriteBuffer::Iterator mem_iter, uint64_t read_ts, std::string_view start_key, std::string_view end_key)`
  - `Transaction`:
    - `access_mode() const noexcept -> AccessMode`
    - `is_read_only() const noexcept -> bool`
    - `characteristics() const noexcept -> TxnCharacteristics`
    - `query_executed() const noexcept -> bool`, `MarkQueryExecuted() noexcept`
    - `Savepoint(std::string name)`, `RollbackToSavepoint(std::string_view name) -> Status`, `ReleaseSavepoint(std::string_view name) -> Status`
    - `savepoint_depth() const noexcept -> size_t`, `FindSavepointIndex(std::string_view name) const -> std::optional<size_t>`
    - `write_count() const noexcept -> size_t`
  - `TxnManager`:
    - `Begin(IsolationLevel iso = IsolationLevel::REPEATABLE_READ, AccessMode mode = AccessMode::READ_WRITE) -> std::unique_ptr<Transaction>`
    - `SetTransactionCharacteristics(Transaction* txn, std::optional<IsolationLevel> iso, std::optional<AccessMode> mode) -> Status`

- [ ] **Step 1: Add failing tests to `tests/unit/txn_m1_test.cpp`**

Add tests exercising:
- `ReadOnlyTxnFastPathAndWriteGuard`: `mgr.Begin(REPEATABLE_READ, AccessMode::READ_ONLY)` succeeds on `Get`/`ScanPrefix`/`Commit`, and `SetTransactionCharacteristics` toggles `READ_ONLY`/`READ_COMMITTED` before `MarkQueryExecuted()`, refreshes `read_ts_` when `iso` changes, and rejects changes with `25001` after `MarkQueryExecuted()` or when `savepoint_depth() > 0`.
- `SavepointCommitAndReadCommittedGcWatermark` *(pins Review Focus #1 at TxnManager level)*:
  - In `READ_COMMITTED`: `t1 = mgr.Begin(READ_COMMITTED)`, `t1->Savepoint("s1")`, `t1->BufferPut(k1, v1, UPDATE_OR_DELETE)`, `t1->CommitStatement()`, `mgr.BeginStatement(t1.get())` (assert `mgr.OldestActiveReadTs() == initial_ts`), concurrent `t2` commits `k1` advancing `global_ts_`, `t1->RollbackToSavepoint("s1")`, `mgr.BeginStatement(t1.get())` (assert `mgr.OldestActiveReadTs() == mgr.CurrentTimestamp()`), `mgr.Commit(t1.get())` succeeds without `40001`.
  - Pre-savepoint write `k0` followed by savepoint write `k1` + `RollbackToSavepoint`: concurrent `t2` updates `k0` -> `mgr.Commit(t1.get())` returns `40001`.

- [ ] **Step 2: Build `txn_m1_test` to verify it fails**

Run: `cmake --build build --target txn_m1_test`
Expected: FAIL (missing `AccessMode` overload / `Savepoint` / `SetTransactionCharacteristics`).

- [ ] **Step 3: Refactor `TxnIterator`, `Transaction`, `TxnManager`, and `Catalog::CreateIndex`**

1. Update `TxnIterator` (`src/txn/txn_iterator.{hpp,cpp}`) to store `TxnWriteBuffer::Iterator mem_iter_` and an active copied/cached key+value (or `active_key_`/`active_val_` or direct reference before `mem_iter_.Next()`). Be careful: advance `mem_iter_` on `Next()` rather than eagerly in `PositionToNextLiveEntry()` so `LogicalKey()` and `Value()` remain zero-copy views into `mem_iter_.Key()` / `mem_iter_.Entry().value` while valid!
2. Update `Transaction` (`src/txn/txn.hpp`, `src/txn/txn_manager.cpp`) to replace `txn_write_set_`, `stmt_write_set_`, `write_conflict_ts_`, `min_write_conflict_ts_` with `TxnWriteBuffer write_buffer_`, add `access_mode_` & `query_executed_`, assert `!is_read_only()` in `BufferPut`/`BufferDelete`, and implement `Savepoint`/`RollbackToSavepoint`/`ReleaseSavepoint`/`FindSavepointIndex`.
3. Update `TxnManager` (`src/txn/txn_manager.{hpp,cpp}`):
   - Add `AccessMode` parameter to `Begin()`.
   - Implement `SetTransactionCharacteristics()` (validates `txn->state_ == ACTIVE`, `!txn->query_executed_`, `txn->savepoint_depth() == 0` -> else `25001`; updates `isolation_level_`/`access_mode_`, and if `iso.has_value()`, refreshes `read_ts_` & `registry_->active_read_ts[txn_id]` under `registry_->mu`).
   - Update `Commit()`: guard `if (txn->is_read_only() && !txn->write_buffer_.Empty()) return 25006`; read-only fast path if `write_buffer_.Empty()`; iterate via `write_buffer_.ForEachCommittedWrite(...)` and `write_buffer_.LookupWriteConflictTs(...)`.
   - Update `BeginStatement()` to use `txn->write_buffer_.MinWriteConflictTs()`.
4. Update `src/catalog/catalog.cpp:765-768` (`CreateIndex`) to pass `TxnWriteBuffer{}.NewCommittedIterator(table_prefix, table_upper)` (or a `const TxnWriteBuffer empty_buf;` whose lifetime outlives `TxnIterator`).
5. Update `src/server/session.cpp:687` to call `active_txn_->write_count()` instead of `active_txn_->txn_write_set().size()`.

- [ ] **Step 4: Build and run affected unit tests**

Run: `cmake --build build --target txn_m1_test txn_write_buffer_test mvcc_gc_test catalog_index_test && ctest --test-dir build -R "^(txn_m1_test|txn_write_buffer_test|mvcc_gc_test|catalog_index_test)$" --output-on-failure`
Expected: PASS, 0 warnings.

- [ ] **Step 5: Commit Task 2**

```bash
git add src/txn/ src/catalog/catalog.cpp src/server/session.cpp tests/unit/txn_m1_test.cpp
git commit -m "refactor(txn): wire TxnWriteBuffer, savepoints, and AccessMode into TxnManager and TxnIterator"
```

---

### Task 3: Parser, AST, Binder & LogicalPlanner Support for Savepoints, `READ ONLY`, `SET TRANSACTION`, `SET SESSION CHARACTERISTICS`, and `AND CHAIN`

**Files:**
- Modify: `src/parser/ast.hpp:584-605` (and `StmtKind` enum)
- Modify: `src/parser/parse_stmt.cpp:1075-1185,1370-1410`
- Modify: `src/binder/bound_stmt.hpp:26-43,270-310`
- Modify: `src/binder/binder.cpp:670-705`
- Modify: `src/planner/logical_planner.cpp:790-810`
- Test: `tests/unit/m2_parser_binder_test.cpp`

**Interfaces:**
- Consumes: `IsolationLevel`, `AccessMode` from Task 1.
- Produces:
  - `ast::StmtKind`: `SAVEPOINT`, `ROLLBACK_TO_SAVEPOINT`, `RELEASE_SAVEPOINT`, `SET_TRANSACTION`, `SET_SESSION_CHARACTERISTICS`.
  - `ast::BeginStmt { std::optional<IsolationLevel> isolation_level; std::optional<AccessMode> access_mode; }`
  - `ast::CommitStmt { bool chain = false; }`, `ast::RollbackStmt { bool chain = false; }`
  - `ast::SavepointStmt { std::string name; }`, `ast::RollbackToSavepointStmt { std::string name; }`, `ast::ReleaseSavepointStmt { std::string name; }`
  - `ast::SetTransactionStmt { std::optional<IsolationLevel> isolation_level; std::optional<AccessMode> access_mode; }`
  - `ast::SetSessionCharacteristicsStmt { std::optional<IsolationLevel> isolation_level; std::optional<AccessMode> access_mode; }`
  - Matching `BoundStmtKind` values and bound structs so `Binder::Bind` / `Binder::BindWithParams` (used by `Session::Parse`) succeed cleanly.

- [ ] **Step 1: Update & extend `tests/unit/m2_parser_binder_test.cpp` with failing parser/binder tests**

1. Update `TransactionAndUtilityVariantsAndRejections`: remove the 6 newly supported SQLs (`BEGIN READ ONLY`, `COMMIT AND CHAIN`, `ROLLBACK AND CHAIN`, `SAVEPOINT sp1`, `RELEASE SAVEPOINT sp1`, `ROLLBACK TO SAVEPOINT sp1`) from `unsupported_sqls`, and verify `BEGIN;` yields `isolation_level == std::nullopt` while `START TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ WRITE;` yields `REPEATABLE_READ` + `READ_WRITE`.
2. Add test `Phase1TransactionControlParsingAndRejections`:
   - Parses and binds:
     - `BEGIN READ ONLY`, `BEGIN READ WRITE`, `START TRANSACTION ISOLATION LEVEL READ COMMITTED, READ ONLY, NOT DEFERRABLE`, `BEGIN READ ONLY, READ WRITE` (last wins -> `READ_WRITE`)
     - `COMMIT AND CHAIN`, `COMMIT AND NO CHAIN`, `ROLLBACK AND CHAIN`, `ROLLBACK WORK AND CHAIN`
     - `SAVEPOINT sp1`, `SAVEPOINT "MixedCase"`, `ROLLBACK TO sp1`, `ROLLBACK WORK TO SAVEPOINT sp1`, `ROLLBACK TRANSACTION TO SAVEPOINT sp1`, `RELEASE sp1`, `RELEASE SAVEPOINT sp1`
     - `SET TRANSACTION READ ONLY`, `SET TRANSACTION ISOLATION LEVEL READ COMMITTED, READ WRITE`
     - `SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY, ISOLATION LEVEL READ COMMITTED`
   - Asserts `0A000` (`FEATURE_NOT_SUPPORTED`) on:
     - `SET TRANSACTION ISOLATION LEVEL SERIALIZABLE`, `SET TRANSACTION DEFERRABLE`
     - `SET LOCAL TRANSACTION READ ONLY`, `SET search_path TO public`, `RESET ALL`
     - `PREPARE TRANSACTION 'tx1'`, `COMMIT PREPARED 'tx1'`, `ROLLBACK PREPARED 'tx1'`

- [ ] **Step 2: Build `m2_parser_binder_test` to verify it fails**

Run: `cmake --build build --target m2_parser_binder_test`
Expected: FAIL (missing AST / BoundStmt kinds and parser support).

- [ ] **Step 3: Implement AST, Parser, Binder, and LogicalPlanner updates**

1. `src/parser/ast.hpp`: add new `StmtKind`s and AST structs (`BeginStmt` optional fields, `CommitStmt`/`RollbackStmt` `chain`, `SavepointStmt`, `RollbackToSavepointStmt`, `ReleaseSavepointStmt`, `SetTransactionStmt`, `SetSessionCharacteristicsStmt`).
2. `src/parser/parse_stmt.cpp`:
   - Add `ParseTxnModeOptions(nodes, &iso, &mode)` handling `transaction_isolation`, `transaction_read_only`, `transaction_deferrable` (`0` = `NOT DEFERRABLE` ok, non-zero = `0A000`), last-option-wins.
   - Update `ParseTransactionStmt`: handle `BEGIN`/`START`, `COMMIT` (`chain`), `ROLLBACK` (`chain`), `SAVEPOINT`, `ROLLBACK_TO` (reject `chain`), `RELEASE`. Note: inspect `stmt.savepoint_name` (and fallback to `DefElem` `"savepoint_name"` in `stmt.options` if `libpg-query` populates `options` for any variant).
   - Add `ParseVariableSetStmt` dispatched from `PG_QUERY__NODE__NODE_VARIABLE_SET_STMT`: accept `VAR_SET_MULTI` with `!is_local` and `name == "TRANSACTION"` or `"SESSION CHARACTERISTICS"`, parsing `stmt.args` via `ParseTxnModeOptions`; reject all other `VariableSetStmt` with `0A000`.
3. `src/binder/bound_stmt.hpp`, `src/binder/binder.cpp`, `src/planner/logical_planner.cpp`: add matching `BoundStmtKind`s and pass-through bindings, and add them to the non-query control switch in `Planner::CreateLogicalPlan`.
4. Update `src/server/session.cpp` line 561 temporarily to use `begin_stmt.isolation_level.value_or(IsolationLevel::REPEATABLE_READ)` so the workspace compiles cleanly at the end of Task 3.

- [ ] **Step 4: Build and run parser/binder tests**

Run: `cmake --build build --target parser_test m2_parser_binder_test binder_planner_test && ctest --test-dir build -R "^(parser_test|m2_parser_binder_test|binder_planner_test)$" --output-on-failure`
Expected: PASS, 0 warnings.

- [ ] **Step 5: Commit Task 3**

```bash
git add src/parser/ast.hpp src/parser/parse_stmt.cpp src/binder/bound_stmt.hpp src/binder/binder.cpp src/planner/logical_planner.cpp src/server/session.cpp tests/unit/m2_parser_binder_test.cpp
git commit -m "feat(parser): parse savepoints, READ ONLY, SET TRANSACTION, and AND CHAIN"
```

---

### Task 4: `Session` State Machine, Savepoints, `READ ONLY`, `SET TRANSACTION`, `AND CHAIN`, and Extended Query Integration

**Files:**
- Modify: `src/server/session.hpp`
- Modify: `src/server/session.cpp`
- Modify: `src/server/session_extended.cpp`
- Modify: `CMakeLists.txt`
- Test: `tests/integration/txn_savepoint_readonly_test.cpp` *(new)*

**Interfaces:**
- Consumes: Task 1–3 AST, `TxnCharacteristics`, `Transaction` savepoint/query-executed API, `TxnManager::SetTransactionCharacteristics`.
- Produces: Complete Simple Query (`Session::Execute`) and Extended Query (`Parse`/`Bind`/`ExecutePortal`) behavior matching the State Transition Matrix in Spec Section 5.5.

- [ ] **Step 1: Write failing integration test `tests/integration/txn_savepoint_readonly_test.cpp` and register in `CMakeLists.txt`**

Cover all spec scenarios and Review Focus items #1–#5:
1. `SavepointRecoveryAndShadowing` *(Review Focus #2)*:
   - `BEGIN` -> `INSERT (1)` -> `SAVEPOINT sp1` -> failing `INSERT (1)` (`23505` -> `'E'`) -> `SELECT` rejected with `25P02` -> `ROLLBACK TO SAVEPOINT sp1` (command tag `"ROLLBACK"`, state back to `'T'`) -> `INSERT (2)` -> `COMMIT` -> verifies rows `{1, 2}`.
   - Recovery from syntax error (`42601`), `NOT NULL` (`23502`), division by zero (`22012`), and `READ ONLY` violation (`25006`) via `ROLLBACK TO`.
   - Duplicate savepoint shadowing (`SAVEPOINT a; INSERT 10; SAVEPOINT a; INSERT 20; ROLLBACK TO a; ...; RELEASE a; ROLLBACK TO a;`) and repeatable `ROLLBACK TO a`.
   - `DELETE` -> `SAVEPOINT a` -> `INSERT` same key -> `SAVEPOINT a` -> `UPDATE` -> `ROLLBACK TO a` -> `RELEASE a` -> `ROLLBACK TO a` -> `COMMIT` verifies key deleted.
   - `SAVEPOINT`/`ROLLBACK TO`/`RELEASE` in `IDLE` -> `25P01`; missing savepoint -> `3B001` (in `IN_TXN` transitions to `'E'`, in `FAILED_TXN` stays `'E'`); `SAVEPOINT`/`RELEASE` in `FAILED_TXN` -> `25P02`.
2. `ReadCommittedSavepointGcWatermarkAndConflict` *(Review Focus #1)*:
   - `BEGIN ISOLATION LEVEL READ COMMITTED` -> `UPDATE k0` -> `SAVEPOINT s1` -> `UPDATE k1` -> concurrent session updates `k1` and commits -> `ROLLBACK TO s1` -> `SELECT` refreshes snapshot and advances `OldestActiveReadTs()` when no pre-savepoint write pins it; and concurrent overwrite of `k0` still triggers `40001` at `COMMIT`.
3. `ReadOnlyAndSetTransactionSemantics` *(Review Focus #4)*:
   - `BEGIN READ ONLY`: `SELECT` & `EXPLAIN INSERT ...` succeed; `INSERT`/`UPDATE`/`DELETE`/`EXPLAIN ANALYZE INSERT ...` fail with `25006` and transition to `'E'` (recoverable via `ROLLBACK TO`).
   - `SET TRANSACTION`: in `IDLE` returns `"SET"`; in `IN_TXN` before any query sets `READ ONLY` / `READ COMMITTED`; after `SELECT` or `EXPLAIN ANALYZE` or inside a `SAVEPOINT` fails with `25001` and enters `'E'`.
   - `SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY`: blocks auto-commit `INSERT`/`UPDATE`/`DELETE`/`CREATE TABLE`/`DROP TABLE`/`EXPLAIN ANALYZE INSERT` with `25006`, allows `SELECT`/`EXPLAIN INSERT`/`VACUUM`/`ANALYZE`, allows `BEGIN READ WRITE` override; when run inside `BEGIN ... ROLLBACK` or `SAVEPOINT ... ROLLBACK TO`, session default rolls back to prior value.
4. `CommitAndRollbackAndChain` *(Review Focus #5)*:
   - `COMMIT AND CHAIN` / `ROLLBACK AND CHAIN` in `IDLE` -> `25P01`.
   - `BEGIN ISOLATION LEVEL READ COMMITTED, READ ONLY` -> `SELECT` -> `COMMIT AND CHAIN` -> stays `'T'` and next txn is still `READ COMMITTED` + `READ ONLY` (proving `INSERT` fails with `25006`) -> `ROLLBACK AND CHAIN` (in `'E'`) recovers to `'T'` with `"ROLLBACK"` and still inherits `READ ONLY`.
   - `COMMIT AND CHAIN` in `'E'` returns `"ROLLBACK"` and chains into `'T'`.
   - `COMMIT AND CHAIN` hitting `40001` aborts cleanly to `'I'` (no chained txn started).
   - Concurrency test: Session A loops `COMMIT AND CHAIN` while Session B issues `CREATE TABLE t_fair ...` — verifies Session B acquires `schema_lock_` and completes promptly (no DDL starvation).
5. `ExtendedQuerySavepointRecoveryAndPortals` *(Review Focus #3)*:
   - Open portal `p_before` before `SAVEPOINT sp1`, open portal `p_after` after `sp1`, cause `FAILED_TXN`, then `Parse`/`Bind`/`ExecutePortal` `"ROLLBACK TO SAVEPOINT sp1"` -> succeeds with `"ROLLBACK"`, state `'T'`, `p_before` still describable/executable, `p_after` closed (`34000` on `DescribePortal`).
   - `COMMIT AND CHAIN` via Extended Query clears portals and stays in `'T'`.

- [ ] **Step 2: Build `txn_savepoint_readonly_test` to verify it fails**

Run: `cmake --build build --target txn_savepoint_readonly_test && ctest --test-dir build -R "^txn_savepoint_readonly_test$" --output-on-failure`
Expected: FAIL on missing session state transitions.

- [ ] **Step 3: Implement Session Simple & Extended Query updates**

1. `src/server/session.hpp`:
   - Add `TxnCharacteristics session_default_txn_chars_;`, `std::optional<TxnCharacteristics> txn_saved_session_chars_;`, `std::vector<TxnCharacteristics> savepoint_session_chars_;`.
   - Add `bool is_rollback_to_savepoint = false;` to `PreparedStatement` and `Portal`, and `size_t created_at_savepoint_depth = 0;` to `Portal`.
   - Add helpers `BeginChainedTxn(TxnCharacteristics chars)`, `CheckReadOnlyReject(const ast::Statement& stmt, AccessMode mode)`, `ExecuteRollbackToSavepoint(std::string_view name)`.
2. `src/server/session.cpp`:
   - Implement every cell of the Spec Section 5.5 State Transition Matrix cleanly across `ExecuteInIdleState`, `ExecuteInActiveTxnState`, `ExecuteInFailedTxnState`, `ExecuteExplain`, and `ExecutePlanInTxn`.
   - Mark `active_txn_->MarkQueryExecuted()` whenever a `SELECT`, DML, or `EXPLAIN ANALYZE` executes in `IN_TXN` (NOT on `EXPLAIN` without `ANALYZE`, `SAVEPOINT`, `SET TRANSACTION`, or `SET SESSION CHARACTERISTICS`).
   - Enforce `25006` (`READ_ONLY_SQL_TRANSACTION`) before executing DML, `EXPLAIN ANALYZE <DML>`, or auto-commit DDL when effective `AccessMode == READ_ONLY`.
   - On `COMMIT AND CHAIN` / `ROLLBACK AND CHAIN`: end old txn, clear portals, **unlock and re-acquire `txn_schema_lock_`**, then `txn_mgr->Begin(prev_chars.isolation_level, prev_chars.access_mode)` and reset `txn_saved_session_chars_` / `savepoint_session_chars_`.
   - On full `AbortAndResetExplicitTxn()`: restore `session_default_txn_chars_` from `txn_saved_session_chars_` if set, clear `txn_saved_session_chars_` and `savepoint_session_chars_`.
   - On `ROLLBACK TO sp`: look up `target_idx = active_txn_->FindSavepointIndex(sp)` BEFORE calling `RollbackToSavepoint(sp)` (so on success we know the exact index); restore `session_default_txn_chars_ = savepoint_session_chars_[target_idx]`, resize `savepoint_session_chars_` to `target_idx + 1`, erase any portal with `created_at_savepoint_depth > target_idx`, and set `txn_state_ = TxnState::IN_TXN`.
   - On `RELEASE sp`: look up `target_idx`, call `ReleaseSavepoint(sp)`, resize `savepoint_session_chars_` to `target_idx`, and clamp surviving portals' `created_at_savepoint_depth = std::min(..., target_idx)`.
3. `src/server/session_extended.cpp`:
   - Set `entry.is_rollback_to_savepoint = (stmts[0]->kind == ast::StmtKind::ROLLBACK_TO_SAVEPOINT);`.
   - Allow `stmt.is_txn_end || stmt.is_rollback_to_savepoint` in `FAILED_TXN` guards inside `Parse`, `Bind`, and `ExecutePortal`.
   - Record `portal.created_at_savepoint_depth = active_txn_ ? active_txn_->savepoint_depth() : 0;` in `Bind`.
   - In `ExecutePortal`, copy `is_rollback_to_savepoint` locally alongside `is_txn_end`; if `is_txn_end || is_rollback_to_savepoint`, return `PortalExecuteResult{.command_tag = std::move(exec_res.value().command_tag), .suspended = false}` without touching the potentially-erased `portal` reference!

- [ ] **Step 4: Build and run integration & wire tests**

Run: `cmake --build build --target txn_savepoint_readonly_test m2_txn_concurrency_test m4_extended_wire_test && ctest --test-dir build -R "^(txn_savepoint_readonly_test|m2_txn_concurrency_test|m4_extended_wire_test)$" --output-on-failure`
Expected: PASS, 0 warnings.

- [ ] **Step 5: Commit Task 4**

```bash
git add CMakeLists.txt src/server/session.hpp src/server/session.cpp src/server/session_extended.cpp tests/integration/txn_savepoint_readonly_test.cpp
git commit -m "feat(session): implement savepoints, READ ONLY, SET TRANSACTION, and AND CHAIN"
```

---

### Task 5: Live `psql` E2E Test & Full Regression Verification

**Files:**
- Modify: `tests/integration/psql_m2_e2e_test.cpp` (append E2E test case for Savepoints, `READ ONLY`, `SET TRANSACTION`, `SET SESSION CHARACTERISTICS`, and `COMMIT/ROLLBACK AND CHAIN`)

**Interfaces:**
- Consumes: Complete `PgServer` + `Session` stack from Tasks 1–4.
- Produces: Live PostgreSQL v3 wire verification via real `psql` binary.

- [ ] **Step 1: Add live `psql` E2E test case to `tests/integration/psql_m2_e2e_test.cpp`**

Add test `PsqlSavepointsReadOnlyAndChainE2E` verifying over TCP with real `psql`:
- `BEGIN; INSERT ...; SAVEPOINT s1; INSERT duplicate (23505); ROLLBACK TO SAVEPOINT s1; INSERT ...; RELEASE SAVEPOINT s1; COMMIT;` -> expected rows persisted.
- `BEGIN READ ONLY; INSERT ...` -> `ERROR` with read-only message; `ROLLBACK;`.
- `SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY; INSERT ...` -> fails; `SET SESSION CHARACTERISTICS AS TRANSACTION READ WRITE;`.
- `BEGIN ISOLATION LEVEL READ COMMITTED; SELECT ...; COMMIT AND CHAIN; SELECT ...; ROLLBACK;` -> clean exit and expected command tags (`SAVEPOINT`, `ROLLBACK`, `RELEASE`, `SET`, `COMMIT`).

- [ ] **Step 2: Build ALL targets and run the full CTest suite**

Run: `cmake --build build && ctest --test-dir build --output-on-failure`
Expected: ALL CTest suites PASS (100% pass rate), zero compiler warnings.

- [ ] **Step 3: Commit Task 5**

```bash
git add tests/integration/psql_m2_e2e_test.cpp
git commit -m "test(e2e): add psql E2E coverage for savepoints, READ ONLY, and AND CHAIN"
```
