# Phase 2.4a: Streaming `Portal` & Wire Backpressure Output — Design Specification

**Date**: 2026-12-01  
**Roadmap Item**: Phase 2 Item 4 (Part a) — 流式 `Portal` / Wire 输出（消除全量物化）  
**Base Commit**: `f6415af`

---

## 1. Goals & Non-Goals

### Goals
1. **Eliminate Full Result Materialization on Streaming Queries**:
   - Eliminate `QueryResultSink` / `Portal::materialized_result` full-result `std::vector<std::vector<Value>>` buffering on the wire hot path for both **Simple Query (`'Q'`)** and **Extended Query (`Execute` `'E'`, both `max_rows > 0` and `max_rows == 0`)**.
   - Keep server resident memory bounded at $O(\text{chunk})$ (`<= 1024` rows in `DataChunk` + bounded wire batch buffer ~64 KiB) regardless of result cardinality (`100K+` / `1M+` rows).
2. **True Lazy Resumable `Portal` Execution (`max_rows > 0`)**:
   - `ExecutePortal(portal, max_rows)` pulls strictly enough `DataChunk`s to emit `max_rows` rows, keeping at most `< 1024` residual rows from the final chunk buffered, and suspends with `PortalSuspended ('s')` without scanning the rest of the table/query.
   - Closing a suspended portal early (`ClosePortal`) immediately closes all open `TxnIterator`s and releases resources without ever scanning unread rows.
3. **True End-to-End TCP Backpressure Without Blocking `WorkerPool` or Asio I/O**:
   - `PgConnection` pulls bounded wire-encoded batches from `Session` on `WorkerPool` and `co_await`s `asio::async_write` between batches on the Asio I/O reactor.
   - A slow TCP consumer naturally backpressures query execution without allocating unbounded RAM and without pinning a `WorkerPool` thread during socket writes.
4. **Strict MVCC, Iterator Lifecycle, Savepoint, MDL, Timeout & Backward Compatibility Guarantees**:
   - Preserve `TxnWriteBuffer`'s `active_iterators_ == 0` invariant before EVERY `CommitStatement()`, `RollbackStatement()`, `RollbackToSavepoint()`, `Commit()`, `Abort()`, and `~Session()`.
   - Preserve 100% compatibility for embedded C++ `Session::Execute(sql)` and `Session::ExecutePortal(name, max_rows)` callers, PostgreSQL v3 framing (including mid-stream errors, `PortalSuspended` vs `CommandComplete` exact row counts, `Sync`, and `statement_timeout` across multi-batch streaming).

### Non-Goals (Deferred to Phase 2.4b & Phase 3)
- New SQL data types (`TIMESTAMPTZ`, `INTERVAL`, `UUID`, `BYTEA`, `JSONB`) and scalar functions (handled immediately next in Phase 2.4b).
- Spill-to-disk for blocking pipeline breakers (`Sort`, `HashAgg`, `HashJoin` build) (Phase 3 R3).
- Binary format result encoding (`result_formats == 1`); Phase 2.4a continues using PostgreSQL text wire format (`0`).

---

## 2. Architecture Overview

```
┌────────────────────────────────────────────────────────────────────────────┐
│ PgConnection (Asio C++20 Coroutine on I/O Reactor)                         │
│                                                                            │
│  SimpleQuery ('Q'):                        Extended Execute ('E'):         │
│   1. RunOnWorkerPool: BeginSimpleQuery      1. RunOnWorkerPool:            │
│   2. Loop per statement:                       BeginPortalWireExecute      │
│      - Non-streamable -> SendQueryResult    2. Loop until done/suspended:  │
│      - Streamable:                             - RunOnWorkerPool:          │
│          SendRowDescription ('T')                FetchNextPortalWireBatch  │
│          Loop until done:                      - co_await async_write      │
│            - RunOnWorkerPool:                    (TCP backpressure!)       │
│                FetchNextSimpleWireBatch     3. On socket error / cancel:   │
│            - co_await async_write                Close/Abort cleanly       │
│              (TCP backpressure!)                                           │
│          SendCommandComplete ('C')                                         │
│   3. SendReadyForQuery ('Z')                                               │
└───────────────────────────────────────┬────────────────────────────────────┘
                                        │ (encoded DataRow bytes <= ~64 KiB)
┌───────────────────────────────────────▼────────────────────────────────────┐
│ Session (WorkerPool Thread)                                                │
│                                                                            │
│  - Direct columnar `DataChunk` -> `PacketBuffer` DataRow encoder           │
│    (zero per-row `std::vector<Value>` allocation on wire hot path!)        │
│  - `StreamingQueryState` (shared by `SimpleQueryStream` & `Portal`):       │
│      * Owns `PipelineExecutor`, optional `owned_txn` (IDLE auto-commit),   │
│        one buffered `DataChunk` + `chunk_cursor` (<= 1024 rows),           │
│        and `total_rows_emitted`.                                           │
│  - Strict `IN_TXN` / `IDLE` portal lifecycle guards:                       │
│      * `MaterializeSuspendedInTxnPortals()` before interleaved `IN_TXN`    │
│        statements or `ROLLBACK TO SAVEPOINT`                               │
│      * `CloseAllStreamingPortals()` before `COMMIT` / `ROLLBACK` /         │
│        `AbortAndResetExplicitTxn()` / `~Session()`                         │
└───────────────────────────────────────┬────────────────────────────────────┘
                                        │ PullNextChunk(&chunk) (<= 1024 rows)
┌───────────────────────────────────────▼────────────────────────────────────┐
│ PipelineExecutor & Pipeline (src/execution/pipeline.{hpp,cpp})             │
│                                                                            │
│  - `ExecuteDependencies()`: runs pipelines `[0 .. N-2]` (breakers, hash    │
│    builds, sort, agg, DML RETURNING write stage) to completion.            │
│  - `PullNextChunk(DataChunk* out)`: iteratively steps root pipeline        │
│    `pipelines_[N-1]` (`Source -> Op[0] -> ... -> Op[k-1]`) maintaining     │
│    explicit per-stage `op_chunks`, `op_has_more`, `op_finished` state.     │
│  - `CloseStream() noexcept`: idempotently closes all operators + source    │
│    (also called in `~Pipeline()` and on error/exhaustion).                 │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Detailed Component Design

### 3.1 Zero-Copy `DataChunk::Reference` & Direct Columnar Wire Encoding

1. **`DataChunk::Reference` & `DataChunk::Clear` (`src/execution/data_chunk.hpp`, `src/execution/data_chunk.cpp`)**:
   ```cpp
   // Zero-copy shares every column Vector buffer from `other` and mirrors
   // `size_` and `capacity_`. Subsequent `Reset()` calls on `other` detach
   // safely via `Vector`'s copy-on-write `use_count() > 1` check.
   void Reference(const DataChunk& other);

   // Releases all column `Vector` handles and zeros `size_` / `capacity_` so
   // callers holding a referenced chunk drop `VectorBuffer` refcounts back to 1
   // without triggering CoW throwaway buffer allocations in `Vector::Reset()`.
   void Clear() noexcept;
   ```

2. **Direct Columnar `DataChunk` -> PostgreSQL `DataRow` Encoder (`src/server/wire_codec.hpp`, `src/server/pg_wire.cpp`)**:
   Add server-internal helpers in `rocksql::wire_detail` (`src/server/wire_codec.hpp`):
   ```cpp
   // Encodes rows `[start_row, end_row)` of `chunk` directly into `buf` as
   // PostgreSQL v3 `DataRow` ('D') frames without materializing intermediate
   // `std::vector<Value>` row tuples.
   void AppendDataChunkRows(PacketBuffer* buf, const DataChunk& chunk,
                            size_t start_row, size_t end_row);

   // Appends a `CommandComplete` ('C') or `PortalSuspended` ('s') frame to `buf`.
   void AppendCommandComplete(PacketBuffer* buf, std::string_view tag);
   void AppendPortalSuspended(PacketBuffer* buf);
   ```
   - For each row `r` in `[start_row, end_row)`:
     - Begins `'D'` frame (`buf->BeginFrame('D')`), writes `int16_t col_count = chunk.column_count()`.
     - For each column `c`:
       - If `vec.IsNull(r)`: `buf->AppendInt32(-1)`.
       - Fast-path non-NULL formatting directly into `buf` with zero heap allocation for hot types:
         - `BOOLEAN`: `len = 1`, byte `'t'` / `'f'`.
         - `INT4`: `std::to_chars` into stack buffer `[16]`.
         - `INT8`: `std::to_chars` into stack buffer `[24]`.
         - `TEXT`: `std::string_view sv = vec.GetText(r)` -> `AppendInt32(sv.size())` + `AppendBytes(sv)` (ZERO copy!).
         - `FLOAT8` / `NUMERIC` / `DATE` / `TIMESTAMP`: delegate to `vec.GetValue(r).ToPgText()` to guarantee 100% identical formatting with `Value::ToPgText()` (NaN/Inf, fixed-scale decimals, ISO calendar dates).
     - Finishes frame (`buf->FinishFrame(f)`).
   - Also expose `wire_async::SendRawBytes(AsyncStream& stream, std::string_view bytes)` in `src/server/pg_wire_async.hpp`.

---

### 3.2 Pull-Steppable Root `Pipeline` & `PipelineExecutor` (`src/execution/pipeline.hpp`, `src/execution/pipeline.cpp`)

#### 3.2.1 `Pipeline` Streaming State Machine
Add a pull-steppable API alongside `Pipeline::Execute()`:

```cpp
// Initializes streaming buffers and pulls at most ONE non-empty transformed
// `DataChunk` (<= `kStandardVectorSize` rows) from `source_ -> operators_`
// without invoking `sink_`.
//   - Returns `SourceResult::HAVE_MORE_OUTPUT` with `out_chunk->size() > 0`
//     when a batch is produced.
//   - Returns `SourceResult::FINISHED` with `out_chunk->size() == 0` once
//     exhausted or terminated early (e.g., `PhysicalLimit`), after closing
//     all operators and `source_`.
//   - On any error, closes all operators and `source_` before returning.
[[nodiscard]] Result<SourceResult> PullNextChunk(DataChunk* out_chunk);

// Idempotently closes all streaming operators and `source_` (releasing all
// open `TxnIterator`s). Also called automatically in `~Pipeline()`.
void CloseStream() noexcept;
```

**Iterative State (`struct StreamState`)**:
```cpp
struct StreamState {
  bool initialized = false;
  bool closed = false;
  bool source_exhausted = false;
  bool finished = false;
  DataChunk source_chunk;
  std::vector<DataChunk> op_chunks;
  std::vector<uint8_t> op_has_more;   // `op[i]` returned HAVE_MORE_OUTPUT
  std::vector<uint8_t> op_finished;   // `op[i]` returned FINISHED
};
```

**Exact `PullNextChunk(DataChunk* out_chunk)` Step Algorithm**:
1. Release caller's referenced buffers immediately via `out_chunk->Clear()` (dropping `VectorBuffer` refcounts back to 1 with zero CoW throwaway allocation).
2. Reject mixing `Execute()` and `PullNextChunk()` on the same `Pipeline` (`INTERNAL_ERROR`).
3. If `stream_.finished` -> ensure `CloseStream()`, return `SourceResult::FINISHED`.
4. On first call (`!stream_.initialized`):
   - Validate `source_ != nullptr` and all `operators_[i] != nullptr`.
   - Initialize `stream_.source_chunk` (`source_->OutputTypes()`) and `stream_.op_chunks[i]` (`operators_[i]->OutputTypes()`).
   - Size `op_has_more` and `op_finished` to `operators_.size()` (all `0`).
   - Set `stream_.initialized = true`.
5. Loop `while (true)`:
   - Check cooperative cancellation (`exec_ctx_->CheckCancelled()`): on error, `CloseStream()` + return error.
   - Find the **deepest** operator index `resume_idx` where `stream_.op_has_more[i] != 0`.
   - **If `resume_idx` exists**:
     - Start forward propagation at `start_op = resume_idx`.
   - **Else (no operator has pending `HAVE_MORE_OUTPUT`)**:
     - If `stream_.source_exhausted` or ANY `stream_.op_finished[i] != 0`:
       - `CloseStream(); return SourceResult::FINISHED;`
     - Drop downstream buffer refs in reverse order (`op_chunks[k-1 .. 0].Reset()`, then `source_chunk.Reset()`) so `use_count() == 1`.
     - Call `source_->GetData(&stream_.source_chunk)` (recording telemetry when enabled).
     - On error: `CloseStream()` + return error.
     - If `src_res == SourceResult::FINISHED`: `stream_.source_exhausted = true`.
     - If `stream_.source_chunk.size() == 0`:
       - If `stream_.source_exhausted`: `CloseStream(); return SourceResult::FINISHED;`
       - Else: `continue;`
     - If `operators_.empty()`:
       - `out_chunk->Reference(stream_.source_chunk);`
       - Return `SourceResult::HAVE_MORE_OUTPUT;`
     - Start forward propagation at `start_op = 0`.
   - **Forward propagation (`for size_t j = start_op; j < operators_.size(); ++j`)**:
     - Check `exec_ctx_->CheckCancelled()` (on error: `CloseStream()` + return error).
     - Reset `stream_.op_chunks[m]` for `m = operators_.size() - 1` down to `j` (leaving `input = (j == 0) ? stream_.source_chunk : stream_.op_chunks[j - 1]` untouched!).
     - Call `operators_[j]->Execute(input, &stream_.op_chunks[j])` (recording telemetry when enabled).
     - On error: `CloseStream()` + return error.
     - `stream_.op_has_more[j] = (tag == OperatorResult::HAVE_MORE_OUTPUT) ? 1 : 0;`
     - If `tag == OperatorResult::FINISHED`:
       - `stream_.op_finished[j] = 1;`
       - Clear `stream_.op_has_more[m] = 0` for all `m < j` (no further upstream fan-out needed once a downstream `LIMIT` finishes; downstream `m > j` still drains any final rows emitted by `j`!).
     - If `stream_.op_chunks[j].size() == 0`:
       - Break out of forward loop (skipping downstream operators for this 0-row filtered batch) and continue outer `while (true)`.
     - If `j + 1 == operators_.size()`:
       - `out_chunk->Reference(stream_.op_chunks[j]);`
       - Return `SourceResult::HAVE_MORE_OUTPUT;`

**Guarantees**:
- `CloseStream()` ALWAYS sets BOTH `stream_.closed = true; stream_.finished = true;` (and safely handles moved-from `source_ == nullptr` / empty `operators_`), guaranteeing a closed or errored `Pipeline` can NEVER re-enter `source_->GetData()` on a closed `PhysicalSeqScan` iterator!
- `Pipeline::Execute()` remains unchanged for non-root dependency pipelines and DML sinks (still uses `PipelineCloseGuard`), AND `~Pipeline()` calls `CloseStream()` so abandoning a partially drained `Pipeline` ALWAYS closes every `PhysicalOperator` and `PhysicalSource` before destruction!
- `PipelineExecutor::PullNextChunk()` validates `IsStreamable() && dependencies_executed_` before delegating to `pipelines_.back()->PullNextChunk(out_chunk)`.

#### 3.2.2 `PipelineExecutor` Streaming Methods
```cpp
// True iff this executor's root pipeline emits result rows (`SELECT` or
// `INSERT/UPDATE/DELETE ... RETURNING`) rather than a terminal DML sink.
[[nodiscard]] bool IsStreamable() const noexcept {
  return result_sink_ != nullptr && !pipelines_.empty();
}

// Executes all prerequisite dependency pipelines `[0 .. pipelines_.size() - 2]`
// in topological order (hash build sides, sort/agg/distinct breakers, and DML
// `RETURNING` write pipelines). Must be called once before `PullNextChunk()`.
[[nodiscard]] Status ExecuteDependencies();

// Pulls the next non-empty `DataChunk` from the root pipeline
// `pipelines_.back()`. On `FINISHED` or error, closes the root pipeline's
// source and operators cleanly.
[[nodiscard]] Result<SourceResult> PullNextChunk(DataChunk* out_chunk);

// Idempotently closes the root pipeline's streaming operators and source.
void CloseStream() noexcept;
```

---

### 3.3 Unified `StreamingQueryState` & `Session` Lifecycle (`src/server/session.hpp`, `src/server/session.cpp`, `src/server/session_extended.cpp`)

#### 3.3.1 `StreamingQueryState`
Shared by both suspended Extended Query `Portal`s and active Simple Query wire streams:

```cpp
// Holds live incremental execution state for a streamable `SELECT` or
// `DML ... RETURNING` statement.
//
// Strict Destruction Order:
//   `executor` (which holds `TxnIterator`s referencing `txn`) MUST be
//   destroyed BEFORE `owned_txn` and BEFORE `plan_keepalive` (whose
//   `PhysicalPlanNode` expressions / `TableCatalogEntry` pointers may be
//   referenced by operators) and BEFORE `bound_params_keepalive` (referenced
//   by `ExecContext::params`)!
struct StreamingQueryState {
  // Declared FIRST -> destroyed LAST:
  std::shared_ptr<const PhysicalPlanNode> plan_keepalive;
  std::vector<Value> bound_params_keepalive;
  std::unique_ptr<Transaction> owned_txn;  // Non-null ONLY for IDLE auto-commit

  // Non-owning pointer to either `owned_txn.get()` (IDLE) or `active_txn_.get()` (IN_TXN).
  Transaction* txn = nullptr;
  bool is_idle_autocommit = false;

  BoundStmtKind bound_kind = BoundStmtKind::SELECT;
  std::vector<ColumnSchema> columns;

  // Declared AFTER `owned_txn` & `plan_keepalive` -> destroyed FIRST:
  std::unique_ptr<PipelineExecutor> executor;

  // Single lookahead/residual chunk buffer (`<= 1024` rows) so arbitrary
  // `max_rows` slices never materialize the full query and still determine
  // `PortalSuspended` vs `CommandComplete` accurately via 1-chunk lookahead.
  DataChunk current_chunk;
  size_t chunk_cursor = 0;
  bool stream_exhausted = false;
  bool finalized = false;

  uint64_t total_rows_emitted = 0;
  std::string sql;
  std::chrono::steady_clock::time_point started_at;
};
```

Look closely at the **member declaration order & pointer stability** in `StreamingQueryState`:
- `plan_keepalive`, `bound_params_keepalive`, `owned_txn` are declared **BEFORE** `executor` and `current_chunk`!
- Therefore C++ reverse-order destruction ALWAYS destroys `current_chunk` and `executor` (closing all `TxnIterator`s) strictly BEFORE `owned_txn`, `bound_params_keepalive`, and `plan_keepalive`!
- **Heap Pointer Stability**: ALWAYS heap-allocate `auto state = std::make_unique<StreamingQueryState>();` and populate `state->bound_params_keepalive` **strictly BEFORE** taking `&state->bound_params_keepalive` for `ExecContext::params` and invoking `PipelineBuilder::BuildExecutor`, guaranteeing `ExecContext::params` never dangles.
- **Thread-Local Context Restoration**: Every `Session` entry point that initializes, pulls, materializes, or finishes a `StreamingQueryState` MUST install `ScopedSearchPath(gucs_.effective.search_path)` and `ScopedCatalogTxnView((state->is_idle_autocommit || state->txn == nullptr) ? 0 : state->txn->txn_id())` so lazy `CATALOG_DEPENDENT` / sequence expressions (`nextval`, `currval`, `pg_get_indexdef`, etc.) evaluated on batch #2+ always see the exact session `search_path` and transaction overlay!

#### 3.3.2 Finalization & Error Unwinding Helper (`FinishStreamingState` & `AbortStreamingState`)
- **On Normal Exhaustion (`stream_exhausted == true`, or normal `ClosePortal` on an active non-`FAILED_TXN` streaming portal)**:
  1. `state->executor->CloseStream();` (releases all `TxnIterator`s -> `active_iterators_ == 0`!).
  2. `state->current_chunk.Clear();`
  3. Compute final `command_tag`:
     - `BoundStmtKind::INSERT`: `fmt::format("INSERT 0 {}", state->executor->rows_affected())`
     - `BoundStmtKind::UPDATE`: `fmt::format("UPDATE {}", state->executor->rows_affected())`
     - `BoundStmtKind::DELETE`: `fmt::format("DELETE {}", state->executor->rows_affected())`
     - `BoundStmtKind::SELECT`: `fmt::format("SELECT {}", state->total_rows_emitted)`
  4. `Status stmt_st = state->txn->CommitStatement();`
     - If `!stmt_st.ok()`: `state->txn->RollbackStatement();` + if `is_idle_autocommit`: `txn_mgr->Abort(state->owned_txn.get())`; else `FailInTxn(...)`; return `stmt_st`.
  5. If `state->is_idle_autocommit`:
     - `Status commit_st = txn_mgr->Commit(state->owned_txn.get());`
     - If `!commit_st.ok()`: `txn_mgr->Abort(state->owned_txn.get());` return `commit_st`.
     - `state->owned_txn.reset();`
  6. Mark `state->finalized = true;` and destroy `state->executor.reset()`.
  7. For `Portal`: persist `portal.materialized_result.command_tag = command_tag;` and `portal.executed = true;` so re-executing an already-exhausted portal returns 0 rows + `CommandComplete(command_tag)` without re-running!
- **On Runtime / Cancellation Error Mid-Stream (or `AbortStreamingState(state, bool fail_in_txn)`)**:
  1. `state->executor->CloseStream();` (guaranteed `active_iterators_ == 0`!).
  2. `state->current_chunk.Clear();`
  3. `state->executor.reset();`
  4. If `state->txn != nullptr && !state->finalized`:
     - `state->txn->RollbackStatement();`
     - If `state->is_idle_autocommit && state->owned_txn`:
       - `txn_mgr->Abort(state->owned_txn.get());`
       - `state->owned_txn.reset();`
     - Else if `fail_in_txn` (`IN_TXN` runtime error — NOT clean abort during `ROLLBACK` / `FAILED_TXN` cleanup):
       - Transition `txn_state_ = TxnState::FAILED_TXN;` (or `AbortForTermination()` on `57P01`).
  5. Mark `state->finalized = true;`.

#### 3.3.3 Interleaved Statement & Transaction Boundary Guards (100% `active_iterators_ == 0` & Deadlock-Free Safety!)
These four guards make `TxnIterator` lifetimes, `TxnWriteBuffer` invariants, `FAILED_TXN` recovery, and lock safety airtight across EVERY possible command sequence:

1. **`MaterializeSuspendedInTxnPortals()`**:
   - Called at the start of `ExecuteInActiveTxnState` (for any non-`COMMIT`/non-`ROLLBACK`/non-`ROLLBACK_TO_SAVEPOINT` statement — including `SELECT`, `DML`, `DDL`, `SAVEPOINT`, `RELEASE_SAVEPOINT`, `EXPLAIN`, `SET_GUC`) AND when `ExecutePortal` / `FetchPortalWireBatch` switches to a different portal `P2` while `P1` is still streaming on `active_txn_` (**skipped** when `P2.is_txn_end || P2.is_rollback_to_savepoint || P2.is_empty`!).
   - Runs under `ScopedSearchPath` + `ScopedCatalogTxnView` and inside active statement activity (enforcing `statement_timeout` & `pg_cancel_backend`, handling `57P01` via `AbortForTermination()`).
   - For every portal `P` in `portals_` with `P.stream != nullptr && !P.stream->is_idle_autocommit`:
     - Sets `P.materialized_result.columns = P.stream->columns;`, drains buffered + unpulled chunks into `P.materialized_result.rows` (adding ONLY the newly drained row count to `P.stream->total_rows_emitted` BEFORE `FinishStreamingState` formats `"SELECT N"`), sets `P.row_cursor = 0` and `P.executed = true`, calls `FinishStreamingState(P.stream.get())` to save `P.materialized_result.command_tag` + close iterators + commit statement in `active_txn_`, and clears `P.stream.reset()`.
     - On error: aborts `P.stream` (`fail_in_txn = true`) and returns that error.
   - **`ExecuteRollbackToSavepoint(name)` special handling** (handles BOTH `IN_TXN` and `FAILED_TXN` recovery cleanly!):
     - After validating `FindSavepointIndex(name)` exists:
       1. For every portal `P` created strictly AFTER `sp` (`created_at_savepoint_depth > target_idx`): abort `P.stream` (`AbortStreamingState(..., /*fail_in_txn=*/false)`) and erase it WITHOUT materializing.
       2. For every surviving portal `P` (`created_at_savepoint_depth <= target_idx`) still holding `P.stream != nullptr`:
          - If `txn_state_ == TxnState::FAILED_TXN`: abort `P.stream` (`AbortStreamingState(..., /*fail_in_txn=*/false)`), `P.stream.reset()`, `P.executed = false` (NEVER call `CommitStatement()` in `FAILED_TXN`!).
          - If `txn_state_ == TxnState::IN_TXN`: materialize `P` cleanly BEFORE calling `active_txn_->RollbackToSavepoint(name)`!
       3. Now `active_iterators_ == 0` is 100% guaranteed before `active_txn_->RollbackToSavepoint(name)`!

2. **`MaterializeSuspendedIdlePortals()`**:
   - Called at the top of `ExecuteInIdleState` for ALL statements EXCEPT `SHOW_GUC` (handling `IDLE` `COMMIT`/`ROLLBACK` cleanly BEFORE `portals_.clear()`, preventing same-session row-lock self-deadlock on `FOR UPDATE`/DML, SSI `DEFERRABLE` safe-snapshot self-deadlock, `SET search_path` drift, and `DROP TABLE` MDL self-deadlock!), AND before starting a different portal `P2` in `ExecutePortal` / `FetchPortalWireBatch` (skipped when `P2.is_txn_end || P2.is_rollback_to_savepoint || P2.is_empty`).
   - Drains remaining rows of any suspended `IDLE` portal into `materialized_result` (under `ScopedSearchPath`), commits & releases its `owned_txn` (releasing all MDL/row/SSI locks cleanly!), and resets `P.stream.reset()`.

3. **`CloseAllStreamingPortals(bool abort_txns)`**:
   - Called at the **VERY TOP** of:
     - `COMMIT` in `ExecuteInActiveTxnState` (`abort_txns = false`: finishes each `IN_TXN` streaming portal cleanly via `FinishStreamingState` BEFORE `txn_mgr->Commit(active_txn_)`!)
     - `AbortAndResetExplicitTxn()` **unconditionally** (`abort_txns = true`, along with `AbortSimpleQueryStream()`: closes & destroys ALL `IN_TXN` AND `IDLE` streaming portals + `executor`s strictly BEFORE `txn_mgr->Abort(active_txn_)` and `active_txn_.reset()` — covering `ROLLBACK`, `OnIdleInTransactionTimeout()`, `AbortForTermination()`, and `~Session()`!)
   - Also in `ClosePortal(portal_name)` and `Bind(portal_name, ...)` (when overwriting an existing portal of the same name):
     - If the portal holds a live `stream`: if `!stream->is_idle_autocommit && txn_state_ == TxnState::FAILED_TXN`, call `AbortStreamingState(..., /*fail_in_txn=*/false)`; otherwise call `FinishStreamingState(...)` (if `FinishStreamingState` fails, still erase the portal, call `FailInTxn`, and propagate the error `Status`!).

4. **Plan Cache Integration**:
   - `Session::PreparePlanForExecution(...)` extracts the shared Plan Cache lookup / compilation logic from `ExecutePlanInTxn` so BOTH non-streaming and streaming execution share 100% identical Plan Cache behavior (`AUTO` 5-custom warmup -> 6th generic adoption, `FORCE_GENERIC_PLAN`, `FORCE_CUSTOM_PLAN`, `ddl_epoch` / `stats_version` / `search_path` invalidation, `HasActiveTxnOverlay` bypass, RR snapshot non-poisoning, and `post_bind_seq_mdl_targets` re-acquisition!).
   - Notice: for a `CachedGenericPlan`, `StreamingQueryState::plan_keepalive` simply holds a `std::shared_ptr<const PhysicalPlanNode>` copy of `cached.physical_plan` (zero cost!); for a Custom / uncached plan, it takes ownership via `std::shared_ptr<const PhysicalPlanNode>(std::move(phys_plan))`.

---

### 3.4 Streaming Wire API Between `Session` and `PgConnection`

#### 3.4.1 Batch Constants
```cpp
// Target batch limits per WorkerPool -> Asio async_write hop:
// bounds resident memory per connection while amortizing coroutine/pool hops.
static constexpr size_t kWireStreamBatchMaxRows = 4096;
static constexpr size_t kWireStreamBatchTargetBytes = 65536;  // 64 KiB
```

#### 3.4.2 Simple Query Streaming Protocol (`PgConnection::Handle(SimpleQueryMsg)`)
Add a session-owned `SimpleQueryStream` cursor exposed via three clean methods on `Session`:

```cpp
// Describes the outcome of advancing to the next statement in a Simple Query
// batch (`Session::StartNextSimpleStatement`).
struct SimpleStatementStart {
  bool done = false;                 // No more statements in batch
  bool empty_query = false;          // Input SQL had 0 statements
  bool is_streaming = false;         // True -> follow with FetchNextSimpleWireBatch
  std::vector<ColumnSchema> columns; // Populated when `is_streaming == true`
  QueryResult non_streaming_result;  // Populated when `is_streaming == false`
};

// One wire-encoded batch produced by `FetchNextSimpleWireBatch` or
// `FetchNextPortalWireBatch`.
struct WireStreamBatch {
  std::string wire_bytes;  // Ready-to-write PG v3 frames (`DataRow`s + optional `'s'`/`'C'`)
  bool finished = false;   // Statement/portal execution finished (or suspended)
  bool suspended = false;  // Extended Query only: `max_rows` reached before EOF
  bool empty_query = false;// Extended Query only: empty prepared statement
};
```

**`Session` methods used by `PgConnection`**:
1. `Status BeginSimpleQueryStream(std::string_view sql)`:
   - Clears any leftover `simple_stream_`, checks alive/idle timeout, parses `sql` once, stores `stmts`, `sql`, `next_idx = 0`, `started_at`.
   - On parse error: mirrors `Session::Execute` (`HandleParseError`, `UpdateStateAndQuery(IdleStateName(), sql, /*update_query_start=*/true)`, `RefreshIdleInTxnTimer()`, `LogQueryError`) and returns error immediately.
   - On empty `stmts`: refreshes idle timer (`RefreshIdleInTxnTimer()`).
2. `Result<SimpleStatementStart> StartNextSimpleStatement()`:
   - Checks `IsTerminated()`.
   - If `next_idx == stmts.size()`: ends stream, refreshes idle timer, returns `done = true` (or `empty_query = true` if 0 statements).
   - Starts `activity_->BeginStatementExecution(statement_timeout_ms)` + publishes `"active"` + `sql`!
   - If `stmt` is streamable (`SELECT` or `DML ... RETURNING`, and not `FAILED_TXN`):
     - Runs MDL + txn Begin (if `IDLE`) + `EnsureSafeSnapshot` + `PreparePlanForExecution` + `ExecuteDependencies()` (under `ScopedSearchPath` + `ScopedCatalogTxnView`).
     - On ANY error during setup: disarms `EndStatementExecution()`, restores `IdleStateName()`, refreshes idle-in-txn timer, clears `simple_stream_`, logs error, and returns the error `Status`!
     - Stores active `StreamingQueryState` on `simple_stream_->active_stmt`.
     - Returns `SimpleStatementStart{.is_streaming = true, .columns = state->columns}`.
   - Otherwise (DDL, transaction control, `SET`/`SHOW`, `VACUUM`, `ANALYZE`, `EXPLAIN`, non-`RETURNING` DML, or `FAILED_TXN` error):
     - Executes via `ExecuteStatement(*stmt)`, ends statement activity, logs completion/error (clearing `simple_stream_` on error), and returns `SimpleStatementStart{.is_streaming = false, .non_streaming_result = ...}`.
3. `Result<WireStreamBatch> FetchNextSimpleWireBatch()`:
   - Installs `ScopedSearchPath` + `ScopedCatalogTxnView`.
   - Pulls chunks from `simple_stream_->active_stmt` until either `wire_bytes.size() >= kWireStreamBatchTargetBytes`, `batch_rows >= kWireStreamBatchMaxRows`, or `stream_exhausted`.
   - Encodes directly via `wire_detail::AppendDataChunkRows(&pkt, chunk, start, end)`.
   - On exhaustion: calls `FinishStreamingState` (which closes iterators, commits statement/auto-commit txn!), appends `CommandComplete ('C')` to `pkt`, logs completion, ends statement activity (`EndStatementExecution` + idle state), and returns `finished = true`!
   - On error mid-stream: calls `AbortStreamingState` (rolls back statement/txn, transitions `IN_TXN` -> `FAILED_TXN`), logs error, ends statement activity, clears `simple_stream_`, and returns error `Status`!
4. `void AbortSimpleQueryStream() noexcept`:
   - Called by `PgConnection` if `co_await wire_async::SendRawBytes` or `SendQueryResult` fails mid-stream (client TCP reset): cleanly closes iterators, rolls back/aborts active stream txn, ends statement activity, and clears `simple_stream_`!

**`PgConnection::Handle(SimpleQueryMsg)` loop**:
```cpp
// 1. BeginSimpleQueryStream on WorkerPool
//    if error -> if (co_await TerminateIfFatal(st)) co_return false;
//                SendErrorResponse, SendReadyForQuery, co_return true
// 2. While true:
//      start = co_await RunOnWorkerPool(StartNextSimpleStatement)
//      if error -> if (co_await TerminateIfFatal(st)) co_return false;
//                  SendErrorResponse, SendReadyForQuery, co_return true
//      if start.empty_query -> SendEmptyQueryResponse, break
//      if start.done -> break
//      if !start.is_streaming:
//        if !(co_await SendQueryResult(*stream_, start.non_streaming_result)).ok():
//          co_await RunOnWorkerPool(AbortSimpleQueryStream); co_return false;
//      else:
//        // Emit RowDescription ('T') FIRST, then stream DataRow batches!
//        if !(co_await SendRowDescription(*stream_, start.columns)).ok():
//          co_await RunOnWorkerPool(AbortSimpleQueryStream); co_return false;
//        while true:
//          batch = co_await RunOnWorkerPool(FetchNextSimpleWireBatch)
//          if error -> if (co_await TerminateIfFatal(st)) co_return false;
//                      SendErrorResponse, SendReadyForQuery, co_return true
//          if !(co_await SendRawBytes(*stream_, batch.wire_bytes)).ok():
//            co_await RunOnWorkerPool(AbortSimpleQueryStream); co_return false;
//          if batch.finished -> break
// 3. SendReadyForQuery(*stream_, session_->TransactionStatusChar())
```
Also, in `PgConnection::Serve`'s `TerminateCallback`, post `stream_->cancel()` alongside `wake_timer->cancel()` so an external `pg_terminate_backend(pid)` interrupts even a stalled TCP `async_write` backpressure wait immediately!

#### 3.4.3 Extended Query Streaming Protocol (`PgConnection::Handle(ExecuteMsg)`)
Add two clean methods on `Session` for `PgConnection::Handle(ExecuteMsg)`:
1. `Result<WireStreamBatch> FetchPortalWireBatch(const std::string& portal_name, uint32_t max_rows, bool is_first_batch, uint64_t* rows_fetched_this_execute)`:
   - Installs `ScopedSearchPath` + `ScopedCatalogTxnView`.
   - On `is_first_batch == true`:
     - Checks alive/idle timeout, validates portal existence & `FAILED_TXN` guard.
     - Records per-`Execute` `execute_started_at = steady_clock::now()` (NOT `StreamingQueryState::started_at`, avoiding false `slow_query_ms` logs across client think-time pauses!).
     - Arms `statement_timeout` & publishes `"active"` (`activity_->BeginStatementExecution(...)`) ONCE for this entire `Execute` command (disarming cleanly on any early error!).
     - If `!portal.executed`: initializes `portal.stream` (for streamable `SELECT`/`DML ... RETURNING`) or runs non-streamable statement (`DDL`, `COMMIT`/`ROLLBACK`, `EXPLAIN`, non-`RETURNING` DML).
   - Pulls up to `min(remaining_for_max_rows, kWireStreamBatchMaxRows)` (or until `wire_bytes >= kWireStreamBatchTargetBytes`) directly from `portal.stream` — OR applies the **same** wire batching limits when draining a previously materialized `portal.materialized_result`! — encoding `DataRow` frames directly into `PacketBuffer`.
   - Performs exact **1-chunk lookahead** when `max_rows > 0` and `*rows_fetched_this_execute == max_rows`:
     - If more rows remain (buffered in `current_chunk` or returned by 1 lookahead `PullNextChunk`): appends `PortalSuspended ('s')`, ends statement activity (`EndStatementExecution` + `OnNonQueryProtocolStepEnd`), logs completion, and returns `finished = true, suspended = true`!
     - If EOF reached: calls `FinishStreamingState` (closes iterators, commits statement/auto-commit txn, persists `portal.materialized_result.command_tag` + `portal.executed = true`), appends `CommandComplete ('C')`, ends statement activity, logs completion, and returns `finished = true, suspended = false`!
   - When `max_rows == 0` (or `remaining > 0`) and not yet EOF:
     - Returns `finished = false` with `wire_bytes` so `PgConnection` `co_await`s `SendRawBytes` (TCP backpressure!) and loops for the next batch under the **same** armed `statement_timeout` deadline!
   - On error: aborts stream, ends statement activity, logs error, returns error `Status`!
2. `void AbortActivePortalExecute(const std::string& portal_name) noexcept`:
   - Called if `SendRawBytes` fails mid-`ExecuteMsg` (client disconnect): immediately closes/aborts `portal_name`'s `StreamingQueryState` (`AbortStreamingState(..., /*fail_in_txn=*/false)`) AND ends statement activity cleanly!

#### 3.4.4 Embedded C++ `Session::ExecutePortal(name, max_rows)`
- Keeps the exact existing public signature `Result<PortalExecuteResult> ExecutePortal(const std::string& portal_name, uint32_t max_rows)`.
- Internally uses the **exact same lazy `portal.stream`**!
  - When `max_rows > 0`, extracts strictly `max_rows` rows from `portal.stream` (using 1-chunk lookahead for `suspended`) without ever scanning the rest of the query!
  - When `max_rows == 0`, drains remaining chunks from `portal.stream` into `PortalExecuteResult::rows` and finishes the portal.
- This lets our embedded integration tests directly verify lazy row fetching (e.g., `ExecutePortal("p", 5)` on a 100,000-row `generate_series` or table scan completes in < 1 ms and never evaluates a `1 / 0` error on row 50,000!).

---

## 4. Critical Edge Cases & Verification Matrix

1. **Lazy Evaluation Proof (`max_rows` Never Evaluates Unread Rows)**:
   - `SELECT id, CASE WHEN id = 10000 THEN 1 / 0 ELSE id END FROM generate_series(1, 20000) AS id`:
     - `ExecutePortal("p", max_rows=5)` succeeds and returns rows `1..5` with `PortalSuspended`!
     - `ClosePortal("p")` succeeds with ZERO error and `active_iterators_ == 0`!
     - Resuming all the way to row 10,000 raises `22012` (`division_by_zero`) cleanly and aborts/rolls back the statement.
2. **Exact Boundary `max_rows == total_rows` & `max_rows > 1024`**:
   - 2-row query fetched with `max_rows = 2` -> `suspended == false`, `CommandComplete("SELECT 2")` (1-chunk lookahead!).
   - 2048-row query fetched with `max_rows = 1024` -> first call returns 1024 rows + `suspended == true`; second call returns 1024 rows + `suspended == false` + `"SELECT 2048"`.
   - 5000-row query fetched with `max_rows = 1500` -> 4 calls (`1500`, `1500`, `1500`, `500`), total 5000 rows, `"SELECT 5000"`.
3. **Nested `HAVE_MORE_OUTPUT` Operators (`HashJoinProbe` / `IndexNestedLoopProbeOp` + `Filter` + `Limit`)**:
   - Multi-chunk fanout (e.g., 1 outer row joining 3000 inner rows via `HashJoin` or `INLJ`) paused at `max_rows = 500` across multiple `ExecutePortal` calls yields every single row in exact order with zero loss/duplication.
4. **`IN_TXN` Interleaved Statements, Savepoints, `COMMIT`, `ROLLBACK` & `IDLE` DDL**:
   - Suspended portal `p1` in `BEGIN`:
     - Interleaved `UPDATE t SET v = v + 100` -> `p1` automatically materializes under its pre-UPDATE snapshot (`active_iterators_ == 0`), `UPDATE` succeeds, subsequent `ExecutePortal("p1", ...)` sees pre-UPDATE values!
     - `SAVEPOINT sp1` -> bind & suspend `p2` -> `ROLLBACK TO SAVEPOINT sp1` -> `p2` closed cleanly (`active_iterators_ == 0`), pre-savepoint `p1` survives intact!
     - `COMMIT` or `ROLLBACK` with open suspended portal -> closes iterators strictly before commit/abort (zero UAF, zero `active_iterators_` assertion failures!).
   - Suspended portal `p1` in `IDLE` mode followed by `DROP TABLE t` -> materializes & releases `p1`'s `owned_txn` before `DROP TABLE` so no same-session MDL self-deadlock occurs.
5. **`DML ... RETURNING` Streaming Portal**:
   - `INSERT INTO t SELECT g FROM generate_series(1, 3000) AS g RETURNING id` with `max_rows = 500` -> executes DML once, streams `RETURNING` rows in 500-row slices, emits `"INSERT 0 3000"` on final call.
6. **Large Result Wire Streaming + Real TCP Backpressure + Mid-Stream Disconnect / Timeout**:
   - 100,000-row `SELECT g, 'row_' || g::text FROM generate_series(1, 100000) AS g` over live TCP (`SimpleQuery` AND `Extended Query` `max_rows=0` AND `max_rows=1000`) returns all 100,000 rows cleanly.
   - Slow TCP reader (pausing socket reads mid-stream, or closing socket abruptly after reading 100 rows) -> server backpressures cleanly, releases `TxnIterator`s and locks immediately on disconnect, and stays healthy for subsequent connections.
   - Mid-stream runtime error (e.g., `SELECT CASE WHEN g = 5000 THEN 1 / 0 ELSE g END FROM generate_series(1, 10000) AS g`) -> server streams early batches, emits `ErrorResponse (22012)` + `ReadyForQuery`, and remains clean for next queries.
   - `statement_timeout` across multi-batch streaming -> deadline stays pinned to command start (not reset per batch) and cancels cleanly with `57014`.

---

## 5. Verification Plan

| Layer | Test File | Coverage |
|---|---|---|
| **Unit** | `tests/unit/p2_4a_streaming_pipeline_test.cpp` | `Pipeline::PullNextChunk` + `CloseStream` across 0-op, `Filter` (0-row batches), `Projection`, `Limit`, `HashJoinProbe` fan-out (`HAVE_MORE_OUTPUT`), `IndexNestedLoopProbeOp` fan-out, `Sort`/`HashAgg` dependency pipelines, and early close iterator release. |
| **Integration** | `tests/integration/p2_4a_streaming_portal_test.cpp` | Lazy `max_rows` (unread `1/0` never evaluated), exact boundary `max_rows == total_rows`, `DML ... RETURNING` pagination, `IN_TXN` interleaved `UPDATE` snapshot preservation, `SAVEPOINT`/`ROLLBACK TO`/`COMMIT`/`ROLLBACK` with open portals, `IDLE` portal + `DROP TABLE` MDL safety, `SimpleQueryStream` & `FetchPortalWireBatch` multi-batch framing + mid-stream error + `statement_timeout`. |
| **E2E (Live PG Wire)** | `tests/e2e/test_p2_4a_streaming_wire.py` | 100K-row `SimpleQuery` & `Extended Query` streaming, `PgRawClient` `max_rows` suspended portal pagination + early `Close` without evaluating unread `1/0`, mid-stream error recovery, abrupt TCP disconnect mid-stream with server health + zero leaked locks check. |
| **Regression** | Full `ctest --test-dir build -LE e2e` + `ctest --test-dir build -L e2e` | 0 compiler warnings (`-Wall -Wextra -Wpedantic`), 100% pass across all existing + new tests. |
