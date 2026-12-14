# Multi-Layer `Session` & `PgConnection` Decomposition Plan (Phase 6)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decompose the monolithic `Session` god-class (`src/server/session.{hpp,cpp}`, `session_extended.cpp`, `session_streaming.cpp` — 6,150+ LOC across 4 TUs) into a thin facade backed by four single-responsibility collaborators (`SessionCopyCoordinator`, `SessionTxnController`, `ExtendedQueryRegistry`, `QueryStreamRunner`) with explicit reverse-order teardown safety, and split `src/server/wire/pg_connection.cpp` (2,125 LOC) into core wire handling plus `pg_connection_copy_notify.cpp`.

**Architecture:** Preserve 100% of `Session`'s and `PgConnection`'s public APIs while moving state ownership and implementation out of `Session` into four cohesive collaborators declared in strict reverse-destruction order (`activity_` → `notify_state_` → `txn_ctrl_` → `extended_reg_` → `stream_runner_` → `copy_coord_`). Extract `PgConnection`'s COPY IN/OUT framing loops and async `LISTEN / NOTIFY` delivery helpers into `pg_connection_copy_notify.cpp` sharing coroutine-to-scheduler bridge templates via private `pg_connection_internal.hpp`. Keep all refactored TUs ≤ 1,600 LOC, zero `txn/txn.hpp` leaks in headers or `session_copy_coordinator.{hpp,cpp}`, and enforce new compile-firewall rules in `scripts/check_layer_deps.py`.

**Tech Stack:** C++20, Asio coroutines, Ninja + CMake (`rocksql_server`, `rocksql_server_wire_tests`, `rocksql_integration_tests`), GoogleTest, `/opt/homebrew/bin/clang-format`, `scripts/check_layer_deps.py`.

**Spec:** `docs/superpowers/specs/2026-12-14-architecture-consolidation-design.md` (Section 5.5, Section 5.6, Section 6 Phase 6, Section 7)

---

## Global Constraints

- C++20 (`-Wall -Wextra -Wpedantic`), **0 compiler warnings across `src/`**, **0 `dynamic_cast<...>` across `src/`**, **0 module-level SCC cycles** (`python3 scripts/check_layer_deps.py`).
- Strict RockSQL formatting (`/opt/homebrew/bin/clang-format`, Google 80-col, logical blank lines, clear banners and comments; `cmake --build build --target format-check` PASS).
- `Session`'s public C++ API (`src/server/session.hpp`) remains 100% source-compatible for `Database`, `PgServer`, `PgConnection`, and all tests.
- None of `session.hpp`, `session_txn.hpp`, `session_extended_state.hpp`, `session_stream_runner.hpp`, `copy/session_copy_coordinator.hpp`, or `copy/session_copy_coordinator.cpp` may include `txn/txn.hpp` or `server/session_internal.hpp`; overall `txn/txn.hpp` fan-in stays strictly `<= 20.0%`.
- `src/server/wire/pg_connection_internal.hpp` is strictly private to `pg_connection.cpp` and `pg_connection_copy_notify.cpp` (never included by `pg_connection.hpp`, `pg_server.cpp`, or tests).
- Explicit teardown order invariant: `SessionCopyCoordinator` → `QueryStreamRunner` → `ExtendedQueryRegistry` → `SessionTxnController` → `notify_state_` → `activity_` (plus explicit `~Session()` abort sequence before `session_registry()->Unregister(conn_id_)`).
- Grouped, descriptive conventional commits per task (never `phase6`/`phasexxx` commit messages).

---

## Review Focus

1. **Deterministic reverse-order teardown & `ADMIN_SHUTDOWN` (`57P01`) re-entrancy safety**: `~Session()` and `AbortAndResetExplicitTxn()` MUST abort `copy_coord_` → `stream_runner_` → `extended_reg_` (all streaming portals) strictly BEFORE aborting `active_txn_`, and member declaration order in `Session` must mirror that exact reverse teardown so zero `TxnIterator`s ever outlive their `Transaction`. *(Pinned by `AsioServerTest.*`, `StreamingPortalTest.*`, `CopyIntegrationTest.*`, `ConcurrencyMdlAnalyzeIntegrationTest.*`.)*
2. **Savepoint stack parity (`Transaction` ↔ `SessionConfig` ↔ `SessionNotifyState` ↔ `ExtendedQueryRegistry::portals_`)**: `ROLLBACK TO SAVEPOINT` in `SessionTxnController` MUST materialize surviving `IN_TXN` pre-savepoint streaming portals, abort post-savepoint portals, unwind `active_txn_`, `config_`, and `notify_state_` to `*target_idx`, and prune post-savepoint portals identically to pre-Phase-6 behavior. *(Pinned by `ExtendedWireTest.*`, `StreamingPortalTest.*`, `ListenNotifyIntegrationTest.*`.)*
3. **Wire COPY IN/OUT & `LISTEN / NOTIFY` protocol framing parity**: Moving `SessionCopyCoordinator` and splitting `pg_connection_copy_notify.cpp` MUST preserve exact `'G'`/`'H'`/`'d'`/`'c'`/`'f'` framing, `CopyFail` / error deferral, `simple_stream_` activity arming/disarming, portal completion tags, and `'A'` notification delivery strictly when `IDLE` and strictly BEFORE `'Z'` (`ReadyForQuery`). *(Pinned by `CopyIntegrationTest.*`, `ListenNotifyIntegrationTest.*`, `AsioServerTest.*`.)*
4. **Plan-cache LRU & suspended Portal RAM accounting**: `ExtendedQueryRegistry` MUST keep `plan_cache_lru_` / `plan_cache_bytes_` eviction, `CachedPlanCount()` / `CachedPlanBytes()`, `Portal::ResetMaterializedState()` / `ReleaseMaterializedPayload()` immediate EOF RAM release, and `MaterializeSuspendedInTxnPortals()` / `MaterializeSuspendedIdlePortals()` exact. *(Pinned by `PerTablePlanCacheTest.*`, `PspPlanCacheTest.*`, `WindowPagedSpillIntegrationTest.SuspendedPortalChunkMaterializationWireAndEofCleanup`.)*
5. **Compile-firewall & TU size discipline**: Every refactored TU under `src/server/` and `src/server/wire/` stays `<= 1,600 LOC`, `txn/txn.hpp` fan-in stays `<= 20.0%`, `server/copy/` keeps `txn/txn.hpp` & `session_internal.hpp` confined solely to `copy_executor.cpp`, and `pg_connection_internal.hpp` stays private (enforced in `scripts/check_layer_deps.py`). *(Pinned by `python3 scripts/check_layer_deps.py`.)*

---

## File Structure

- **Create:**
  - `src/server/copy/session_copy_coordinator.hpp`, `src/server/copy/session_copy_coordinator.cpp` — `SessionCopyCoordinator` (wire & file COPY session lifecycle, portal tag completion, query logging)
  - `src/server/session_txn.hpp`, `src/server/session_txn.cpp` — `SessionTxnController` (`active_txn_`, `txn_state_`, `mdl_planner_`, savepoints, safe snapshot, idle timeout, termination)
  - `src/server/session_extended_state.hpp`, `src/server/session_extended_state.cpp` — `ExtendedQueryRegistry` (`PreparedStatement`, `Portal`, plan-cache LRU, Parse/Bind/Describe/Execute/Close/Sync, portal materialization)
  - `src/server/session_stream_runner.hpp`, `src/server/session_stream_runner.cpp` — `QueryStreamRunner` (`PointDirectSink`, `StreamingQueryState`, `SimpleQueryStream`, `OpenStreamingQuery`, `PullStreamingBatch`, Simple Query streaming)
  - `src/server/wire/pg_connection_internal.hpp`, `src/server/wire/pg_connection_copy_notify.cpp` — shared Asio-to-`CooperativeScheduler` bridge + COPY IN/OUT loops and async `LISTEN / NOTIFY` delivery
- **Remove (replaced by collaborator TUs):**
  - `src/server/session_extended.cpp` (replaced by `session_extended_state.cpp`)
  - `src/server/session_streaming.cpp` (replaced by `session_stream_runner.cpp`)
- **Modify:**
  - `CMakeLists.txt` (`rocksql_server`)
  - `src/server/session.hpp`, `src/server/session.cpp`, `src/server/session_internal.hpp`, `src/server/session_utility.cpp`, `src/server/txn_statement_scope.cpp`
  - `src/server/wire/pg_connection.hpp`, `src/server/wire/pg_connection.cpp`
  - `scripts/check_layer_deps.py` (Rule 2k `<asio/...>` allowlist, Rule 2ac `pg_connection_internal.hpp` privacy, Rule 3i `server/copy/` & `session.hpp` firewall)

---

### Task 1: Extract `SessionCopyCoordinator` (`src/server/copy/session_copy_coordinator.{hpp,cpp}`)

**Files:**
- Create: `src/server/copy/session_copy_coordinator.hpp`
- Create: `src/server/copy/session_copy_coordinator.cpp`
- Modify: `CMakeLists.txt` (`rocksql_server`)
- Modify: `src/server/session.hpp`, `src/server/session.cpp`, `src/server/session_extended.cpp`, `src/server/session_streaming.cpp`

**Interfaces:**
- Consumes: `server/copy/copy_executor.hpp`, `common/base/status.hpp`, forward-declared `Session` and `ast::CopyStmt` (ZERO `txn/txn.hpp` or `server/session_internal.hpp` includes!).
- Produces (`class SessionCopyCoordinator` in `namespace rocksql::copy` or `rocksql`):
  - Owns `active_copy_in_`, `active_copy_out_`, `active_copy_from_simple_stream_`, `active_copy_sql_`, `active_copy_portal_name_`, `active_copy_started_at_`.
  - `bool HasActiveCopy() const noexcept`
  - `Result<QueryResult> ExecuteFileCopy(Session* session, const ast::CopyStmt& stmt)` (deduplicates the identical file-COPY blocks in `ExecuteInIdleState` and `ExecuteInActiveTxnState`)
  - `Result<CopyStartInfo> StartSimpleCopy(Session* session, const ast::CopyStmt& stmt, std::string_view sql)`
  - `Result<CopyStartInfo> StartPortalCopy(Session* session, const std::string& portal_name)`
  - `Status FeedCopyInChunk(Session* session, std::string_view bytes)`
  - `Result<QueryResult> FinishCopyIn(Session* session)`
  - `void AbortCopyIn(Session* session, bool fail_in_txn, std::string_view reason = "copy_abort") noexcept`
  - `Result<bool> PullCopyOutChunk(Session* session, std::string* out_bytes, std::string* out_command_tag)`
  - `void AbortCopyOut(Session* session, bool fail_in_txn) noexcept`
  - `void AbortActiveCopy(Session* session, bool fail_in_txn) noexcept`

- [ ] **Step 1: Implement `SessionCopyCoordinator` and wire `Session` facade delegations**
  - Create `src/server/copy/session_copy_coordinator.{hpp,cpp}` with zero `txn/txn.hpp` or `server/session_internal.hpp` includes (coordinate `FinalizeActiveCopyLifecycle`, `OnPortalCopyCompleted`, `AbortForTermination`, and query logging via small private helper methods on `Session` friending `SessionCopyCoordinator`).
  - Remove the 6 `active_copy_*` fields from `Session` and replace with `SessionCopyCoordinator copy_coord_;` declared as the LAST member of `Session` (destroyed FIRST).
  - Deduplicate file `COPY` handling in `ExecuteInIdleState` and `ExecuteInActiveTxnState` via `copy_coord_.ExecuteFileCopy(this, copy_stmt)`.
  - Register `src/server/copy/session_copy_coordinator.cpp` in `CMakeLists.txt`.

- [ ] **Step 2: Format, build, and verify Task 1**
  - Run `/opt/homebrew/bin/clang-format -i` on touched files, `python3 scripts/check_layer_deps.py`, `cmake --build build --target rocksql_integration_tests rocksql_server_wire_tests -j`, and `./build/rocksql_integration_tests --gtest_filter="CopyIntegrationTest.*"`.
  - Expected: 0 warnings, `check_layer_deps.py` PASS, 6/6 `CopyIntegrationTest.*` PASS.

- [ ] **Step 3: Commit Task 1**
  ```bash
  git add CMakeLists.txt src/server/copy/session_copy_coordinator.hpp src/server/copy/session_copy_coordinator.cpp src/server/session.hpp src/server/session.cpp src/server/session_extended.cpp src/server/session_streaming.cpp
  git commit -m "refactor(server): extract SessionCopyCoordinator from Session"
  ```

---

### Task 2: Extract `SessionTxnController` (`src/server/session_txn.{hpp,cpp}`)

**Files:**
- Create: `src/server/session_txn.hpp`
- Create: `src/server/session_txn.cpp`
- Modify: `CMakeLists.txt` (`rocksql_server`)
- Modify: `src/server/session.hpp`, `src/server/session.cpp`, `src/server/session_extended.cpp`, `src/server/session_streaming.cpp`, `src/server/session_utility.cpp`, `src/server/txn_statement_scope.cpp`

**Interfaces:**
- Consumes: `server/metadata_lock_planner.hpp`, `common/base/sql_enums.hpp`, `common/base/status.hpp` in `.hpp` (forward-declares `Transaction`, `Session`, `Database`, `BoundStatement`, `ast::Statement` — ZERO `txn/txn.hpp` in `.hpp`!).
- Produces (`class SessionTxnController` in `namespace rocksql`):
  - Owns `active_txn_`, `txn_state_`, `mdl_planner_`, `idle_in_txn_since_ns_`, `activity_txn_id_`.
  - State accessors: `txn_state()`, `active_txn()`, `active_txn_id()`, `TransactionStatusChar()`, `IdleStateName()`, `mdl_planner()`.
  - Lifecycle & MDL methods: `FailInTxn`, `HandleParseError`, `NeedsSafeSnapshot`, `EnsureSafeSnapshot`, `BuildMdlExecContext`, `AcquireMdlTargets`, `AcquireStatementMdl` (both overloads), `AcquirePostBindDmlSequenceMdl`, `BeginExplicitTxn`, `BeginChainedTxn`, `ExecuteCommitExplicitTxn`, `ExecuteAbortOrRollback`, `ExecuteRollbackToSavepoint`, `AbortAndResetExplicitTxn`, `OnIdleInTransactionTimeout`, `AbortForTermination`, `CheckSessionAliveAndIdleTimeout`, `RefreshIdleInTxnTimer`, `SyncActivityTxnState`, `OnNonQueryProtocolStepEnd`, plus static classifiers `IsTxnEndStatement`, `IsRollbackToSavepointStatement`, `IsLockFreeAdminSelect`, `CheckReadOnlyReject`.

- [ ] **Step 1: Implement `SessionTxnController` and migrate `Session` + `TxnStatementScope`**
  - Create `src/server/session_txn.{hpp,cpp}` moving all transaction state, MDL planning, savepoint rollback, safe-snapshot waiting, idle-in-txn timeout, and termination logic out of `session.{hpp,cpp}`.
  - Update `Session` to own `SessionTxnController txn_ctrl_;` (declared after `notify_state_` and before `extended_reg_`) and forward public/internal txn accessors cleanly.
  - Update `TxnStatementScope` (`txn_statement_scope.cpp`), `session_utility.cpp`, `session_extended.cpp`, and `session_streaming.cpp` to coordinate through `session_->txn_ctrl_` / `Session` accessors.
  - Register `src/server/session_txn.cpp` in `CMakeLists.txt`.

- [ ] **Step 2: Format, build, and verify Task 2**
  - Run `/opt/homebrew/bin/clang-format -i` on touched files, `python3 scripts/check_layer_deps.py`, `cmake --build build --target rocksql_server_wire_tests rocksql_integration_tests -j`, and run `./build/rocksql_integration_tests --gtest_filter="ConcurrencyMdlAnalyzeIntegrationTest.*:ListenNotifyIntegrationTest.*:StreamingPortalTest.*"`.
  - Expected: 0 warnings, `check_layer_deps.py` PASS (`txn/txn.hpp` fan-in <= 20.0%), 100% tests PASS.

- [ ] **Step 3: Commit Task 2**
  ```bash
  git add CMakeLists.txt src/server/session_txn.hpp src/server/session_txn.cpp src/server/session.hpp src/server/session.cpp src/server/session_extended.cpp src/server/session_streaming.cpp src/server/session_utility.cpp src/server/txn_statement_scope.cpp
  git commit -m "refactor(server): extract SessionTxnController for explicit txn, MDL, and savepoint lifecycle"
  ```

---

### Task 3: Extract `ExtendedQueryRegistry` (`src/server/session_extended_state.{hpp,cpp}`)

**Files:**
- Create: `src/server/session_extended_state.hpp`
- Create: `src/server/session_extended_state.cpp`
- Remove: `src/server/session_extended.cpp`
- Modify: `CMakeLists.txt` (`rocksql_server`)
- Modify: `src/server/session.hpp`, `src/server/session.cpp`, `src/server/session_txn.cpp`, `src/server/session_streaming.cpp`, `src/server/copy/session_copy_coordinator.cpp`

**Interfaces:**
- Consumes: `server/plan_cache_manager.hpp`, `runtime/memory_pool.hpp`, `common/vector/data_chunk.hpp`, `common/types/type.hpp`, `common/types/value.hpp`, `ankerl/unordered_dense.h` (forward-declares `Session`, `StreamingQueryState`, `ResultBatchSink`, `ast::Statement` — ZERO `txn/txn.hpp` in `.hpp`!).
- Produces (`class ExtendedQueryRegistry` in `namespace rocksql`):
  - Owns `struct PreparedStatement`, `struct Portal`, `prepared_statements_`, `plan_cache_lru_`, `plan_cache_bytes_`, `portals_`, `active_portal_exec_started_at_`, `active_portal_exec_armed_`.
  - Extended Query protocol methods: `Parse`, `BindWithDecoder`, `BindValues`, `BindText`, `DescribeStatement`, `DescribePortal`, `ExecutePortal`, `ExecutePortalBatch`, `ExecutePortalWithSink`, `AbortActivePortalExecute`, `CloseStatement`, `ClosePortal`, `GetPreparedStatementStats`, `OnProtocolError`, `Sync`.
  - Plan-cache & portal lifecycle helpers: `CachedPlanCount`, `CachedPlanBytes`, `IsPreparedStatementCopy`, `IsPortalCopy`, `FindPortal`, `MarkPortalCopyCompleted`, `ClearPortals`, `PrunePortalsAfterSavepoint`, `CloseOrAbortPortalStream`, `MaterializePortalStream`, `MaterializeSuspendedInTxnPortals`, `MaterializeSuspendedIdlePortals`, `CloseAllStreamingPortals`, `PortalWorkloadTier`, `HasActivePortalStream`, `MaxActivePortalWorkloadTier`.

- [ ] **Step 1: Implement `ExtendedQueryRegistry` and replace `session_extended.cpp`**
  - Create `src/server/session_extended_state.{hpp,cpp}` moving `PreparedStatement`, `Portal`, LRU plan cache tracking, Extended Query protocol handlers, and portal stream materialization/cleanup out of `session.hpp`, `session.cpp`, `session_extended.cpp`, and `session_streaming.cpp`.
  - Delete `src/server/session_extended.cpp` and update `CMakeLists.txt`.
  - Update `Session` to own `ExtendedQueryRegistry extended_reg_;` (declared after `txn_ctrl_` and before `stream_runner_`) and delegate all Extended Query public APIs cleanly.

- [ ] **Step 2: Format, build, and verify Task 3**
  - Run `/opt/homebrew/bin/clang-format -i` on touched files, `python3 scripts/check_layer_deps.py`, `cmake --build build --target rocksql_server_wire_tests rocksql_integration_tests -j`, and run `./build/rocksql_server_wire_tests --gtest_filter="ExtendedWireTest.*"` plus `./build/rocksql_integration_tests --gtest_filter="PerTablePlanCacheTest.*:StreamingPortalTest.*:WindowPagedSpillIntegrationTest.SuspendedPortalChunkMaterializationWireAndEofCleanup"`.
  - Expected: 0 warnings, `check_layer_deps.py` PASS, 100% tests PASS.

- [ ] **Step 3: Commit Task 3**
  ```bash
  git add CMakeLists.txt src/server/session_extended_state.hpp src/server/session_extended_state.cpp src/server/session.hpp src/server/session.cpp src/server/session_txn.cpp src/server/session_streaming.cpp src/server/copy/session_copy_coordinator.cpp
  git rm src/server/session_extended.cpp
  git commit -m "refactor(server): extract ExtendedQueryRegistry for prepared statements, portals, and plan-cache LRU"
  ```

---

### Task 4: Extract `QueryStreamRunner` (`src/server/session_stream_runner.{hpp,cpp}`) & Finalize Thin `Session` Facade

**Files:**
- Create: `src/server/session_stream_runner.hpp`
- Create: `src/server/session_stream_runner.cpp`
- Remove: `src/server/session_streaming.cpp`
- Modify: `CMakeLists.txt` (`rocksql_server`)
- Modify: `src/server/session.hpp`, `src/server/session.cpp`, `src/server/session_internal.hpp`, `src/server/session_extended_state.cpp`, `src/server/copy/session_copy_coordinator.cpp`

**Interfaces:**
- Consumes: `common/base/status.hpp`, `common/types/type.hpp`, `common/types/value.hpp`, `runtime/workload_budget.hpp` (forward-declares `Session`, `StreamingQueryState`, `SimpleQueryStream`, `PointDirectSink`, `ResultBatchSink`, `PlanCacheState`, `ast::Statement` — ZERO `txn/txn.hpp` in `.hpp`!).
- Produces (`class QueryStreamRunner` in `namespace rocksql`, plus `StreamingQueryState` / `SimpleQueryStream` / `PointDirectSink` defined in `session_internal.hpp`):
  - Owns `simple_stream_` (`std::unique_ptr<SimpleQueryStream>`).
  - Shared streaming core: `OpenStreamingQuery`, `PullStreamingBatch`, `FinishStreamingState`, `AbortStreamingState`.
  - Simple Query streaming API: `ExecuteSimpleQueryFirstStep`, `BeginSimpleQueryStream`, `StartNextSimpleStatement`, `FetchNextSimpleBatch`, `AbortSimpleQueryStream`, `ActiveStreamWorkloadTier`, `FinalizeSimpleStreamCopyLifecycle`.

- [ ] **Step 1: Implement `QueryStreamRunner`, replace `session_streaming.cpp`, and audit thin `Session`**
  - Create `src/server/session_stream_runner.{hpp,cpp}` moving `OpenStreamingQuery`, `PullStreamingBatch`, `FinishStreamingState`, `AbortStreamingState`, and Simple Query streaming out of `session_streaming.cpp`.
  - Delete `src/server/session_streaming.cpp` and update `CMakeLists.txt`.
  - Verify `Session`'s member declaration order strictly enforces reverse teardown: `activity_` → `notify_state_` → `txn_ctrl_` → `extended_reg_` → `stream_runner_` → `copy_coord_`.
  - Verify `session.hpp` drops unused headers (`<list>`, `plan_cache_manager.hpp`, `metadata_lock_planner.hpp`, `txn_write_buffer.hpp` if no longer referenced directly) and stays clean and compact.

- [ ] **Step 2: Format, build, and verify Task 4**
  - Run `/opt/homebrew/bin/clang-format -i` on touched files, `python3 scripts/check_layer_deps.py`, `cmake --build build -j`, and run `./build/rocksql_server_wire_tests --gtest_filter="AsioServerTest.*:PgWireTest.*:ExtendedWireTest.*"` plus `./build/rocksql_integration_tests --gtest_filter="CopyIntegrationTest.*:StreamingPortalTest.*:ListenNotifyIntegrationTest.*"`.
  - Expected: 0 warnings across all targets, `check_layer_deps.py` PASS, every `src/server/session*.cpp` TU `<= 1,500 LOC`, 100% tests PASS.

- [ ] **Step 3: Commit Task 4**
  ```bash
  git add CMakeLists.txt src/server/session_stream_runner.hpp src/server/session_stream_runner.cpp src/server/session.hpp src/server/session.cpp src/server/session_internal.hpp src/server/session_extended_state.cpp src/server/copy/session_copy_coordinator.cpp
  git rm src/server/session_streaming.cpp
  git commit -m "refactor(server): extract QueryStreamRunner and trim Session to a thin facade"
  ```

---

### Task 5: Split `PgConnection` (`pg_connection_copy_notify.cpp`), Tighten Firewalls & Run Full Green Gate

**Files:**
- Create: `src/server/wire/pg_connection_internal.hpp`
- Create: `src/server/wire/pg_connection_copy_notify.cpp`
- Modify: `src/server/wire/pg_connection.cpp`
- Modify: `CMakeLists.txt` (`rocksql_server`)
- Modify: `scripts/check_layer_deps.py`

**Interfaces:**
- `src/server/wire/pg_connection_internal.hpp` (private to `pg_connection.cpp` and `pg_connection_copy_notify.cpp`):
  - Shares `wire_conn_detail::RunOnScheduler`, `wire_conn_detail::RunControlCleanupOnScheduler`, `wire_conn_detail::PostTaskCompletion`, `wire_conn_detail::SchedulerQueueFullStatus`, `wire_conn_detail::IdleTimerState`, `wire_conn_detail::NotifyWakeupGate`, and `wire_conn_detail::ArmLazyIdleTimer`.
- `src/server/wire/pg_connection_copy_notify.cpp`:
  - Implements `PgConnection::RunCopyInLoop`, `PgConnection::RunCopyOutLoop`, `PgConnection::AppendPendingNotificationsIfIdle`, `PgConnection::AppendNotificationsAndReadyForQuery`, `PgConnection::SendNotificationsAndReadyForQuery`, `PgConnection::FlushPendingNotificationsIfIdle`, and `PgConnection::Handle(CopyDataMsg/CopyDoneMsg/CopyFailMsg)`.
- `scripts/check_layer_deps.py`:
  - Update Rule 2k `<asio/...>` allowlist to include `server/wire/pg_connection_internal.hpp` and `server/wire/pg_connection_copy_notify.cpp`.
  - Add `server/wire/pg_connection_internal.hpp` to Rule 2ac private header confinement (allowed ONLY in `pg_connection.cpp` and `pg_connection_copy_notify.cpp`).
  - Add Rule 3i `server/copy/` & `Session` decomposition firewall:
    1. Inside `src/server/copy/`, ONLY `copy_executor.cpp` may include `txn/txn.hpp` or `server/session_internal.hpp`.
    2. `src/server/session.hpp`, `src/server/session_txn.hpp`, `src/server/session_extended_state.hpp`, `src/server/session_stream_runner.hpp`, and `src/server/copy/session_copy_coordinator.hpp` MUST have ZERO direct or transitive includes of `txn/txn.hpp`, `server/session_internal.hpp`, or `server/wire/*`.

- [ ] **Step 1: Split `pg_connection.cpp` into core + `pg_connection_copy_notify.cpp` + private `pg_connection_internal.hpp`**
  - Extract shared Asio-to-scheduler bridge helpers into `pg_connection_internal.hpp`.
  - Move COPY IN/OUT streaming loops and `LISTEN / NOTIFY` delivery helpers into `pg_connection_copy_notify.cpp`.
  - Register `src/server/wire/pg_connection_copy_notify.cpp` in `CMakeLists.txt`.

- [ ] **Step 2: Update `scripts/check_layer_deps.py` (Rule 2k, Rule 2ac, Rule 3i)**
  - Add the new wire allowlist entries, `pg_connection_internal.hpp` confinement, and Rule 3i `server/copy/` + `Session` collaborator header firewall.

- [ ] **Step 3: Format and run full Phase 6 verification green gate**
  - Run:
    - `/opt/homebrew/bin/clang-format -i` on all new/modified C++ files
    - `python3 scripts/check_layer_deps.py`
    - `cmake --build build -j` (verify 0 `src/` warnings)
    - `cmake --build build --target format-check`
    - `ctest --test-dir build --output-on-failure -LE e2e -j 4`
  - Expected: `check_layer_deps.py` PASS (0 SCCs, 0 `dynamic_cast`, Rule 3i PASS, `txn/txn.hpp` fan-in <= 20.0%), 0 `src/` warnings, `format-check` PASS, 100% CTest PASS (1,369+ tests), every refactored `src/server/**` TU `<= 1,600 LOC`.

- [ ] **Step 4: Commit Task 5**
  ```bash
  git add CMakeLists.txt src/server/wire/pg_connection_internal.hpp src/server/wire/pg_connection_copy_notify.cpp src/server/wire/pg_connection.cpp scripts/check_layer_deps.py
  git commit -m "refactor(server): split PgConnection COPY/NOTIFY loops and enforce server/copy firewall"
  ```

---

## Execution Handoff

After plan approval, execute Tasks 1–5 sequentially with grouped commits per task, followed by one fresh whole-branch Pro code review (`research` subagent, `Model: "pro"`) over the entire Phase 6 range, fix any Critical/Important/clean-Minor findings in one pass, re-verify the full green gate, and report results cleanly.
