# Phase 7 Wave 2b Design Spec: Protocol-Agnostic `Session`, PG Wire Extraction, Unified `TxnStatementScope` / `DataChunk` Pipeline & `ResourceScheduler`

- **Date**: 2026-12-07
- **Status**: Completed
- **Parent Roadmap**: [2026-12-06-architecture-clean-slate-htap-roadmap.md](2026-12-06-architecture-clean-slate-htap-roadmap.md)
- **Targets**: `R2-wire/exec` (Protocol-agnostic `Session`, wire extraction into `src/server/wire/`, single `TxnStatementScope` + `DataChunk` execution pipeline, retirement of `QueryResultSink::cached_rows_`), `R9-sched` (Unified `ConcurrencyPolicy` & `ResourceScheduler` + `WorkerPool` relocation)
- **Predecessor**: [Wave 2a](2026-12-06-p7-w2a-session-extraction-ddl-o1-alter-design.md) (`Completed`, `33c05cd`)

---

## 1. Intent & Why Now

Wave 2a extracted DDL (`src/ddl/`), optimizer statistics (`src/execution/stats/`), `GucRegistry` / `SessionConfig`, `PlanCacheManager`, and `MetadataLockPlanner`, slashing `Session` by ~11k LOC. However, `src/server/` still retains three structural fractures that block Wave 3 (`PipelineDriver` / `TempBlockManager` / zero-TLS) and violate clean-slate guardrails **A-G2**, **A-G4**, and **A-G5**:

1. **PG Wire Inversion Inside `Session`**: `src/server/session_streaming.cpp` and `src/server/session_extended.cpp` still `#include "server/wire/wire_codec.hpp"`, allocate `wire_detail::PacketBuffer`, encode PG v3 `'D'`/`'C'`/`'s'` wire frames directly (`WireStreamBatch`, `FetchNextSimpleWireBatch`, `FetchPortalWireBatch`), and decode PG v3 binary/text format codes inside `Session::Bind`. Meanwhile `PgConnection::Handle(SimpleQueryMsg)` duplicates its statement + streaming-drain loop across statement #1 and statements #2..N.
2. **Duplicated Statement/Streaming Lifecycles & Legacy Dual Row Paths**: `Session` still spans **6,306 LOC** with 6 duplicated `Txn + MDL + SafeSnapshot + Statement` lifecycle blocks, 5 duplicated 17-argument `BuildEffectiveExecContext` call sites, 4 duplicated streaming/portal chunk-slicing loops, dual `chunks` vs `rows` branches in `Portal::materialized_result`, and zero-production-caller `QueryResultSink::cached_rows_`.
3. **Uncoordinated Thread Pools & Copy-Pasted Sizing**: Three files (`worker_pool.cpp`, `pg_server.cpp`, `database.cpp`) copy-paste the exact same `core`/`max_worker_threads` formulas (with `database.cpp` missing the `UINT32_MAX` overflow clamp). `WorkerPool` has zero Asio dependencies yet lives under `src/server/wire/`, and `olap_admission_gate.hpp` pulls `binder/bound_expr.hpp` and `planner/physical_plan.hpp` solely for `IsHeavyOlapPlan()`.

**Wave 2b** completes the entire Wave 2 roadmap checklist cleanly, leaving `Session` 100% protocol-agnostic, unifying statement/portal execution onto a single `TxnStatementScope` + `DataChunk` streaming engine, and unifying all concurrency sizing and maintenance threads under `Database`'s `ResourceScheduler`.

---

## 2. Goals, Non-Goals & Constraints

### Goals
1. **100% Protocol-Agnostic `Session`**: Remove every `#include "server/wire/..."`, `WireStreamBatch`, `PacketBuffer`, and PG wire format code (`int16_t param_formats`/`result_formats`) from `Session`.
2. **Zero Latency / Zero-Copy Regression (Phase 6.2 H6.2)**: Preserve single-hop `ExecuteSimpleQueryFirstStep`, single-hop Extended Query `Bind`, zero `Value` boxing (`AppendDataChunkRows`), exact 64 KiB encoded-wire flush budgeting, and zero CPU wire encoding on the single Asio `io_thread_`.
3. **Single `TxnStatementScope` & Single `DataChunk` Pipeline**: Collapse the 6 duplicated txn/MDL/SafeSnapshot lifecycles into moveable `TxnStatementScope`, collapse all 4 streaming/portal pull loops into one shared `PullStreamingBatch` / `ExecutePortalWithSink` engine, make `Portal::materialized_result` 100% `DataChunk`-only, delete `QueryResultSink::cached_rows_`, and collapse `PgConnection::Handle(SimpleQueryMsg)`'s duplicated loops.
4. **Unified `ConcurrencyPolicy` & `ResourceScheduler`**: Eliminate all 3 copy-pasted sizing formulas (fixing the `UINT32_MAX` clamp gap), relocate `WorkerPool` from `src/server/wire/` to `src/server/`, decouple `IsHeavyOlapPlan()` from `olap_admission_gate.hpp`, and unify `ParallelExecutor`, `OlapAdmissionGate`, `GcLoop`, `AutoAnalyzeLoop`, and lazy `WorkerPool` creation under `ResourceScheduler`.
5. **Compiler-Enforced Wire/Asio Firewall**: Enforce zero `server/wire/*` in non-wire `src/server/`, strict `<asio/...>` confinement in `src/server/wire/`, and `server/session_internal.hpp` privacy in `scripts/check_layer_deps.py`.

### Non-Goals
- Do **not** remove `QueryResult::rows` or `PortalExecuteResult::rows` from the embedded C++ API (`Session::Execute`, `Session::ExecutePortal`): ~50 test suites consume them directly. `Session::Execute` keeps calling `PipelineExecutor::Execute()` + `TakeResultRows()` (preserving `Pipeline::ExecuteParallel()` + `QueryResultSink` non-spillable `MemoryTracker` OOM enforcement tested by `Phase55aTest` / `Phase6_3Test`, while adopting `TxnStatementScope`, `BuildExecContext`, and `FormatPlanCommandTag`); `Session::ExecutePortal` populates `PortalExecuteResult::rows` via `RowMaterializingSink` over the unified `ExecutePortalWithSink` streaming engine.
- Do **not** touch `PipelineExecutor` internal push/pull stepping loops (`pipeline.cpp`), `TempBlockManager`, or `thread_local` session globals (`ScopedSearchPath`, `ScopedTimeZone`, `ScopedCatalogTxnView`) — those belong to Wave 3.
- Do **not** spawn `WorkerPool` OS threads eagerly during `Database::Open()` (embedded unit/integration tests open hundreds of `Database` instances without starting `PgServer`, and `asio_server_test.cpp` creates multiple `PgServer` instances with distinct worker overrides on one `Database*`).

### Constraints
- Preserve all PostgreSQL v3 protocol framing invariants: deferred `RowDescription` ('T') until batch #1 succeeds (`SELECT 1/0` errors before `'T'`), `PortalSuspended` ('s') vs `CommandComplete` ('C') 1-chunk lookahead, `TimeZone` `ParameterStatus` sync, `FAILED_TXN` (`25P02`) handling, `ADMIN_SHUTDOWN` (`57P01`) teardown order (always release `OlapAdmissionGuard`, destroy `StreamingQueryState`, and save local `sql` before `AbortForTermination()`), and `active_iterators_ == 0` before `CommitStatement()` / `RollbackStatement()`.
- Preserve TSan startup/teardown invariants: emit `spdlog::info("database_opened ...")` strictly BEFORE `ResourceScheduler::StartMaintenance()` spawns background threads; stop `ParallelExecutor`, `AutoAnalyze`, and `GcLoop` (setting `gc_cancel_requested_`) strictly BEFORE `catalog_` / `txn_manager_` / `engine_` tear down.
- 0 compiler warnings under `-Wall -Wextra -Wpedantic` across `default`, `asan-ubsan`, and `tsan`.

---

## 3. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
| :--- | :--- | :--- | :---: |
| **A. Push-into-`ResultBatchSink` + Full Wave 2b** | `Session` streams `DataChunk` slices into a protocol-agnostic `ResultBatchSink` (`PgWireBatchSink` in `server/wire/` encodes `PacketBuffer` directly inside the `WorkerPool` lambda; `RowMaterializingSink` serves embedded C++); wire `Bind` decode moves to `wire_codec` via `BindWithDecoder` + `BindValues`/`BindText`; full `TxnStatementScope` + `ResourceScheduler` + `WorkerPool` relocation. | Preserves 1-hop H6.2 OLTP latency, zero extra `DataChunk` copies, exact 64 KiB *wire-byte* flush threshold, zero `io_thread_` formatting CPU, and retires all Wave 2 roadmap items cleanly. | **Selected** |
| **B. Pull-based `ChunkBatch` Return Values** | `Session::FetchNextChunkBatch()` returns `std::vector<DataChunk>` to `PgConnection`, which encodes `PacketBuffer` afterward. | Extra `DataChunk` slicing/copies on `max_rows` boundaries and cannot stop at exact 64 KiB *encoded wire bytes* without over-pulling wide `TEXT`/`JSONB` rows. | Rejected |
| **C. Wire & Exec Only (Defer `ResourceScheduler` to Wave 3)** | Complete `R2-wire/exec` now and defer `R9-sched` (`ConcurrencyPolicy`, `ResourceScheduler`, `WorkerPool` move) to Wave 3. | Leaves 3x sizing formula duplication, missing `UINT32_MAX` clamp, and `olap_admission_gate.hpp` header inversion unresolved entering Wave 3's large execution overhaul. | Rejected |

---

## 4. Detailed Architecture & Interfaces

### 4.1 Protocol-Agnostic `Session` Streaming & PG Wire Extraction

#### `ResultBatchSink` & `StreamBatchStatus` (`src/server/session.hpp`)
Delete `WireStreamBatch`, `FetchNextSimpleWireBatch`, and `FetchPortalWireBatch`. Replace them with:

```cpp
// Outcome of pulling one bounded result batch from a Simple Query or Portal.
struct StreamBatchStatus {
  bool finished = false;
  bool suspended = false;
  bool empty_query = false;
};

// Protocol-agnostic sink receiving zero-copy `DataChunk` slices and statement
// completion markers during streaming execution.
//
// Implementations:
//   - `wire_detail::PgWireBatchSink` (`src/server/wire/wire_codec.{hpp,cpp}`):
//     encodes PG v3 `'D'`/`'C'`/`'s'` frames directly into a `PacketBuffer`
//     inside `WorkerPool` tasks (zero `io_thread_` CPU, exact 64 KiB / 4096-row
//     yield threshold, zero `Value` boxing).
//   - `RowMaterializingSink` (internal to `src/server/`): appends boxed `Value`
//     rows into `std::vector<std::vector<Value>>` for embedded
//     `Session::ExecutePortal`.
class ResultBatchSink {
 public:
  virtual ~ResultBatchSink() = default;

  // Consumes rows `[start_row, start_row + row_count)` of `chunk`.
  virtual void ConsumeChunkSlice(const DataChunk& chunk, size_t start_row,
                                 size_t row_count,
                                 const TimeZoneSpec* tz) = 0;

  // Returns `true` when the sink has accumulated enough rows or encoded bytes
  // to yield the current batch back to the caller.
  [[nodiscard]] virtual bool ShouldYieldBatch() const noexcept { return false; }

  // Framing notifications emitted at batch/statement boundaries.
  virtual void OnPortalSuspended() {}
  virtual void OnCommandComplete(std::string_view command_tag) {
    (void)command_tag;
  }
};
```

Updated `SimpleFirstStepResult` and `Session` streaming surface (`src/server/session.hpp`):
- `SimpleFirstStepResult::first_batch` changes from `WireStreamBatch` to `StreamBatchStatus`.
- `Session::ExecuteSimpleQueryFirstStep(std::string_view sql, ResultBatchSink& first_batch_sink) -> Result<SimpleFirstStepResult>`
- `Session::BeginSimpleQueryStream(std::string_view sql) -> Status`
- `Session::StartNextSimpleStatement() -> Result<SimpleStatementStart>`
- `Session::FetchNextSimpleBatch(ResultBatchSink& sink) -> Result<StreamBatchStatus>`
- `Session::ExecutePortalBatch(const std::string& portal_name, uint32_t max_rows, bool is_first_batch, uint64_t* rows_fetched_this_execute, ResultBatchSink& sink) -> Result<StreamBatchStatus>`
- `Session::AbortSimpleQueryStream() noexcept` and `Session::AbortActivePortalExecute(const std::string& portal_name) noexcept` remain unchanged.

#### `PgWireBatchSink` & `DecodeBindParams` (`src/server/wire/wire_codec.{hpp,cpp}`)
1. Move `kWireStreamBatchMaxRows = 4096` and `kWireStreamBatchTargetBytes = 64u * 1024u` out of `session_internal.hpp` into `src/server/wire/wire_codec.hpp`.
2. Implement `wire_detail::PgWireBatchSink : public ResultBatchSink`:
   - Holds `PacketBuffer pkt_` and `size_t rows_emitted_ = 0`.
   - `ConsumeChunkSlice`: delegates directly to `AppendDataChunkRows(&pkt_, chunk, start_row, start_row + row_count, tz)` and adds `row_count` to `rows_emitted_`.
   - `ShouldYieldBatch()`: returns `rows_emitted_ >= kWireStreamBatchMaxRows || pkt_.size() >= kWireStreamBatchTargetBytes`.
   - `OnPortalSuspended()`: calls `AppendPortalSuspended(&pkt_)`.
   - `OnCommandComplete(tag)`: calls `AppendCommandComplete(&pkt_, tag)`.
   - `TakeWireBytes() -> std::string`: moves encoded bytes out of `pkt_` for `PgConnection`'s async write.
3. Move `SupportsBinaryParamType`, `ReadBeU32`/`ReadBeU64`, `ValidateWireFormatCodes`, and PG v3 binary/text parameter decoding out of `src/server/session_extended.cpp` into `wire_detail::DecodeBindParams`:
   ```cpp
   // Validates PG v3 `param_formats` / `result_formats` (including exact
   // `result_formats` arity check against `result_column_count` -> `08P01`)
   // and decodes `param_values` against `param_types` under the caller's
   // active `ScopedTimeZone`.
   [[nodiscard]] Result<std::vector<Value>> DecodeBindParams(
       std::span<const LogicalType> param_types, size_t result_column_count,
       const std::vector<int16_t>& param_formats,
       const std::vector<std::optional<std::string>>& param_values,
       const std::vector<int16_t>& result_formats);
   ```
4. Replace wire-coupled `Session::Bind(portal, stmt, param_formats, param_values, result_formats)` with three clean, protocol-agnostic methods on `Session`:
   - `BindWithDecoder(const std::string& portal_name, const std::string& stmt_name, const std::function<Result<std::vector<Value>>(std::span<const LogicalType> param_types, size_t result_column_count)>& decode_fn) -> Status`:
     - Runs `CheckSessionAliveAndIdleTimeout()`, `OnNonQueryProtocolStepEnd()` guard, `ScopedTimeZone(config_.effective().timezone_spec)`, prepared-statement lookup (including unnamed-portal cleanup on missing statement), `decode_fn(stmt.param_types, stmt.columns.size())` (calling `FailInTxn` on `IN_TXN` decode errors and preserving exact PG v3 `08P01` / `0A000` / `22008` / `FAILED_TXN` parity with existing `Session::Bind`!), and portal construction.
     - `PgConnection::Handle(BindMsg)` passes a lambda invoking `wire_detail::DecodeBindParams(param_types, result_col_count, msg.param_formats, msg.param_values, msg.result_formats)` inside the **single** `WorkerPool` hop!
   - `BindValues(const std::string& portal_name, const std::string& stmt_name, std::vector<Value> bound_params) -> Status`:
     - Direct typed `Value` binding for embedded C++ callers (verifies arity and type compatibility).
   - `BindText(const std::string& portal_name, const std::string& stmt_name, const std::vector<std::optional<std::string>>& text_params) -> Status`:
     - Ergonomic embedded C++ helper decoding SQL text literals via `Value::ParseFromText` inside `BindWithDecoder` (zero wire format codes).
   - *(Test migration)*: Update existing `session->Bind(portal, stmt, {}, params, {})` calls across test suites to `BindText(portal, stmt, params)` (or `BindValues`), and update the 2 binary-format unit tests (`extended_wire_test.cpp:496–503` and `extended_types_functions_test.cpp:549`) to exercise `wire_detail::DecodeBindParams` via `BindWithDecoder`.

#### `PgConnection::Handle(SimpleQueryMsg)` Consolidation (`src/server/wire/pg_connection.cpp`)
- Collapse the duplicated statement #1 and statements #2..N handling loops into one unified statement-dispatch + batch-drain flow:
  - Statement #1 executes via `RunOnWorkerPool` calling `ExecuteSimpleQueryFirstStep(msg.query, sink)` (preserving 1-hop OLTP latency and deferred `'T'` on error).
  - A shared coroutine helper `DrainSimpleStatement(SimpleStatementStart& stmt, std::string first_wire_bytes, StreamBatchStatus first_status, bool has_pre_pulled_first_batch)` handles empty-query (`'I'`), non-streaming (`SendQueryResult`), and streaming (`SendRowDescription` -> write pre-pulled batch -> loop `FetchNextSimpleBatch(PgWireBatchSink)` until `finished`), reused identically for statement #1 and the `while (has_more_statements)` continuation loop!
  - Deduplicate the 4 repeated `SyncReportedTimeZone` + `SendErrorResponse` + `SendReadyForQuery` error exits into one helper.

---

### 4.2 Unified `TxnStatementScope` & Single `DataChunk` Execution Pipeline

#### `Session::BuildExecContext` (`src/server/session.hpp` / `session.cpp`)
- Replace all 5 duplicated 17-argument `session_detail::BuildEffectiveExecContext(...)` calls across `session.cpp`, `session_streaming.cpp`, and `session_utility.cpp` with a single private method:
  ```cpp
  [[nodiscard]] ExecContext BuildExecContext(
      const ExecContext* base_ctx = nullptr,
      bool allow_parallel = true) noexcept;
  ```
- `Session::BuildDdlContext` reuses the exact same `config_.effective()` fields with zero drift.

#### Moveable `TxnStatementScope` (`src/server/txn_statement_scope.{hpp,cpp}`)
Encapsulates the entire statement transaction + MDL + safe-snapshot lifecycle previously duplicated 6 times across `ExecuteInIdleState`, `ExecuteInActiveTxnState` (DDL and DML), `OpenStreamingQuery`, `ExecuteDdl`, and `ExecuteExplain`:

- **States / Modes**:
  - `IDLE_AUTOCOMMIT`: Pre-allocates `owner_id` (`ScopedLockOwnerGuard`), handles `IsLockFreeAdminSelect` bypass and `SERIALIZABLE READ ONLY DEFERRABLE` safe-snapshot-before-MDL ordering, begins owned `Transaction`, adopts `owner_id`.
  - `EXPLICIT_IN_TXN`: Operates on `Session::active_txn_` under `ScopedCatalogTxnView`; runs `EnsureSafeSnapshot` -> `AcquireStatementMdl` -> `MarkQueryExecuted` -> `BeginStatement`.
  - `EXPLAIN_TRANSIENT` (builder's call whether handled as a mode on `TxnStatementScope` or kept compact in `ExecuteExplain`): preserves `transient_explain_undo_mark` for plain `EXPLAIN` inside unstarted `DEFERRABLE` transactions.
- **Explicit Operations**:
  - `static Result<TxnStatementScope> BeginForStatement(Session* session, const ast::Statement& stmt, const TxnScopeOptions& opts)` (validates `CheckReadOnlyReject`, acquires safe snapshot + MDL in exact deadlock-free order, starts/refreshes statement snapshot).
  - `Status Commit()`: In `EXPLICIT_IN_TXN`, calls `txn_->CommitStatement()` (rolling back statement on error); in `IDLE_AUTOCOMMIT`, commits statement + calls `txn_mgr_->Commit(owned_txn_.get(), catalog_for_ddl)` and resets `owned_txn_`.
  - `void Abort(bool fail_in_txn) noexcept`: In `EXPLICIT_IN_TXN`, calls `txn_->RollbackStatement()` and transitions `IN_TXN -> FAILED_TXN` when `fail_in_txn == true`; in `IDLE_AUTOCOMMIT`, calls `txn_mgr_->Abort(owned_txn_.get())`.
  - **Destructor safety**: If destroyed while still armed (e.g., early return on error or disconnect), invokes `Abort(/*fail_in_txn=*/false)` strictly after any child `PipelineExecutor` is destroyed.
  - **Moveable into `StreamingQueryState`**: Declaring `TxnStatementScope scope` strictly BEFORE `std::unique_ptr<PipelineExecutor> executor` inside `StreamingQueryState` preserves C++ reverse-order destruction (`TxnIterator`s close before `Transaction` commits/aborts) and eliminates the separate `owned_txn` / `txn` / `is_idle_autocommit` / `fail_setup` duplication in `session_streaming.cpp`!

#### Single `DataChunk` Pipeline & Portal Unification
1. **Retire `QueryResultSink::cached_rows_`**:
   - Delete `cached_rows_`, `cached_rows_built_`, `QueryResultSink::rows()`, and `PipelineExecutor::result_rows()` from `src/execution/operator_base.hpp`, `src/execution/pipeline.hpp`, and `src/execution/pipeline.cpp`.
   - Update the 8 unit test files referencing `rows()` / `result_rows()` to use `TakeRows()` / `TakeResultRows()`.
2. **100% `DataChunk`-Backed `Portal::materialized_result` & Single-Column Helper**:
   - Add a small helper `BuildTextQueryResult(std::string command_tag, std::string col_name, std::vector<std::string> lines)` producing a `DataChunk` (for `SHOW` and `EXPLAIN`, while also populating `QueryResult::rows` only when called from embedded `Session::Execute`, or via a helper `MaterializeChunksToRows(chunks)`).
   - In `Portal`: store materialized results strictly as `std::vector<DataChunk> materialized_chunks` (removing `QueryResult materialized_result` dual `chunks` vs `rows` branching and `row_cursor`!).
   - In `PgWire` (`SendQueryResult`): encode `chunks` directly via `AppendDataChunkRows` when non-empty (and `rows` only for non-streaming 1-row `SHOW` / `EXPLAIN` if not converted — or convert `SHOW`/`EXPLAIN` to `DataChunk` in `Portal` so `Portal` has strictly ONE path!).
3. **Collapse All 4 Streaming/Portal Loops into ONE Shared Pull Helper**:
   - Shared helper `PullStreamingBatch(StreamingQueryState* state, uint32_t max_rows, bool is_portal, uint64_t* rows_fetched_this_execute, ResultBatchSink& sink) -> Result<StreamBatchStatus>`:
     - Acquires burst `OlapAdmissionGuard` once per batch (never held across suspended `Execute(max_rows)` pauses!).
     - Loops pulling `DataChunk`s from `state->executor->PullNextChunk()`, feeding slices `[chunk_cursor, chunk_cursor + take)` into `sink.ConsumeChunkSlice(...)`, stopping when `sink.ShouldYieldBatch()` or `max_rows` reached.
     - Performs the exact 1-chunk lookahead peek when `max_rows > 0` hits exact EOF so PostgreSQL emits `CommandComplete` (not `PortalSuspended` followed by an empty execute).
     - Calls `FinishStreamingState` on EOF (invoking `sink.OnCommandComplete(tag)`) or `sink.OnPortalSuspended()` when paused.
   - Both `Session::ExecutePortalBatch` (used by `PgConnection` with `PgWireBatchSink`) and `Session::ExecutePortal` (used by embedded C++ with `RowMaterializingSink`) call the exact same `ExecutePortalWithSink(...)` implementation — deleting ~400 LOC of duplicated portal execution code!
   - `Session::FetchNextSimpleBatch` delegates directly to `PullStreamingBatch(..., /*is_portal=*/false, ...)`!
   - Extract one shared `FormatPlanCommandTag(const PhysicalPlanNode& root, BoundStmtKind bound_kind, uint64_t rows_affected, uint64_t row_count) -> std::string` helper eliminating the 3x duplicated `CTE_ANCHOR` unwrapping + tag formatting across `session.cpp` and `session_streaming.cpp`.

---

### 4.3 Unified `ConcurrencyPolicy` & `ResourceScheduler` (`R9-sched`)

#### Relocate `WorkerPool` & Decouple `OlapAdmissionGate`
1. **Move `src/server/wire/worker_pool.{hpp,cpp}` -> `src/server/worker_pool.{hpp,cpp}`**:
   - `WorkerPool` has zero Asio or PG wire dependencies; moving it to `src/server/` allows `ResourceScheduler` and `Database` to reference it with **zero** `#include "server/wire/..."`.
2. **Split `IsHeavyOlapPlan()` out of `src/execution/olap_admission_gate.hpp`**:
   - Move `IsHeavyOlapPlan(const PhysicalPlanNode&)` into `src/execution/olap_plan_classifier.{hpp,cpp}` (keeping `olap_admission_gate.hpp` free of `binder/bound_expr.hpp` and `planner/physical_plan.hpp`!).

#### `ConcurrencyPolicy` (`src/server/concurrency_policy.hpp`)
Single source of truth replacing all 3 copy-pasted formulas (`worker_pool.cpp:49–72`, `pg_server.cpp:72–91`, `database.cpp:276–290`), fixing the missing `UINT32_MAX` overflow clamp in `database.cpp`:

```cpp
struct ConcurrencyPolicy {
  uint32_t core_worker_threads = 4;
  uint32_t max_worker_threads = 64;
  uint32_t reserved_high_threads = 2;
  uint32_t max_queued_tasks = 4096;
  uint64_t worker_idle_shrink_ms = 30'000;

  uint32_t parallel_query_threads = 4;
  uint32_t max_concurrent_olap = 2;
  uint32_t max_olap_waiters = 16;

  uint64_t gc_interval_ms = 30'000;
  uint64_t auto_analyze_interval_ms = 0;

  // Resolves effective concurrency parameters from `DbConfig` + optional
  // `PgServer` per-server worker overrides (0 = inherit hardware/policy default).
  [[nodiscard]] static ConcurrencyPolicy Resolve(
      const DbConfig& cfg, uint32_t hw_threads = 0,
      uint32_t worker_threads_override = 0,
      uint32_t max_worker_threads_override = 0) noexcept;
};
```

#### `ResourceScheduler` (`src/server/resource_scheduler.{hpp,cpp}`)
Owned by `Database` (declared strictly AFTER `catalog_` / `txn_manager_` / `engine_` and stopped first in `~Database()`):
- **Owns**:
  - `ConcurrencyPolicy policy_`
  - `std::unique_ptr<ParallelExecutor> parallel_executor_`
  - `std::unique_ptr<OlapAdmissionGate> olap_gate_`
  - Periodic background maintenance threads (`gc_thread_` + `auto_analyze_thread_`) with serialized manual triggers (`RunGcNow()`, `RunAutoAnalyzeNow()`), cooperative `gc_cancel_requested_` flag, and clean condition-variable shutdown.
- **Lazy `WorkerPool` Factory**:
  - `CreateWorkerPool(uint32_t override_core = 0, uint32_t override_max = 0) const -> std::unique_ptr<WorkerPool>`: resolves effective worker sizing via `ConcurrencyPolicy::Resolve(...)` and constructs a `WorkerPool` (retaining `WorkerPool`'s existing eager-start-in-constructor lifecycle with zero new two-phase `Start()` state machine). `PgServer::Impl::worker_pool_` stays `nullptr` until `PgServer::Start()` calls `CreateWorkerPool(...)` lazily and resets to `nullptr` in `PgServer::Stop()`, guaranteeing zero `WorkerPool` threads in embedded `Database::Open()` and preserving `AsioServerTest`'s exact pre-`Start()` all-zero `GetWorkerPoolStats()` invariant.
- **Observability Snapshot**:
  - `ResourceSchedulerSnapshot GetSnapshot() const noexcept` exposing `ConcurrencyPolicy` + live `OlapAdmissionGate` active/waiter counts + maintenance thread state.
- **Strict Lifecycle Ordering**:
  1. `Database::Open()` constructs `ResourceScheduler` (creating `ParallelExecutor` + `OlapAdmissionGate` with maintenance threads NOT yet started), emits `spdlog::info("database_opened ...")`, and THEN calls `resource_scheduler_->StartMaintenance(gc_fn, auto_analyze_fn)` (preserving the TSan happens-before edge for `spdlog` logger initialization).
  2. `~Database()` calls `resource_scheduler_->Stop()` first (setting `gc_cancel_requested_`, stopping `ParallelExecutor`, joining `auto_analyze_thread_` and `gc_thread_`) strictly BEFORE `catalog_`, `txn_manager_`, and `engine_` tear down.
- **Zero-Churn `Database` Accessors**:
  - `Database::parallel_executor()`, `Database::olap_gate()`, `Database::RunVacuum()`, and `Database::RunAutoAnalyzeOnce()` remain as thin forwarders to `resource_scheduler_` (plus new `Database::resource_scheduler()`).

---

### 4.4 Compile-Firewall Rules (`scripts/check_layer_deps.py`)

Add three permanent Wave 2b checks to `scripts/check_layer_deps.py`:
- **2j (`server/wire/` isolation)**: No file matching `server/*.{hpp,cpp}` (i.e. non-wire `src/server/`) may transitively include any `server/wire/*` header. Only `src/server/wire/*` and `src/main.cpp` may include `server/wire/*`.
- **2k (`<asio/...>` confinement)**: Transitive `<asio/...>` system includes are confined strictly to `src/server/wire/` (`pg_wire_async.hpp`, `pg_wire.cpp`, `pg_connection.{hpp,cpp}`, `pg_server.cpp`) — zero `<asio/...>` leakage into `Session`, `Database`, `ResourceScheduler`, `WorkerPool`, `pg_server.hpp`, or `main.cpp`.
- **2l (`session_internal.hpp` privacy)**: `server/session_internal.hpp` must NEVER be included by `server/session.hpp`, any file under `src/server/wire/`, or any file outside `src/server/`.

---

## 5. Verification Plan

1. **Compile-Firewall & Zero Warnings**:
   - `python3 scripts/check_layer_deps.py` passes with new checks **2j**, **2k**, **2l** (zero `server/wire/` in `Session`/`Database`/`ResourceScheduler`, zero `<asio/...>` leaks, zero `session_internal.hpp` leaks).
   - Zero compiler/linker warnings across `default`, `asan-ubsan`, and `tsan` under `-Wall -Wextra -Wpedantic`.
2. **Targeted New & Updated Tests**:
   - **Protocol-Agnostic Streaming & Wire Codec**:
     - Migrate the 6 streaming wire test files to `ResultBatchSink` / `PgWireBatchSink` and the Extended Query test call sites to `BindText` / `BindValues` / `wire_detail::DecodeBindParams`.
     - Add unit tests verifying `PgWireBatchSink` 64 KiB / 4096-row yield boundary, `DecodeBindParams` binary/text/error SQLSTATEs (`08P01`, `0A000`, `22008`, `22P02`), and `DataChunk`-only `Portal` materialization across `SELECT`, `SHOW`, and `EXPLAIN`.
   - **`TxnStatementScope` & Single-Hop H6.2**:
     - Verify `Phase6_2Test.H6SingleHopSimpleQueryAndExtendedParseBindReuse`, `StreamingPortalTest.*`, `TxnSavepointReadOnlyTest.*`, `SerializableSsi*`, and `SessionTimeoutsActivityTest.*` pass with zero latency or lock-order regressions (including `DEFERRABLE` safe-snapshot-before-MDL and `ADMIN_SHUTDOWN` teardown safety).
   - **`ConcurrencyPolicy` & `ResourceScheduler`**:
     - Add unit tests covering `ConcurrencyPolicy::Resolve` (default hardware sizing, explicit overrides, `UINT32_MAX` overflow clamping, `OlapAdmissionGate` derivation) and `ResourceScheduler` startup/manual-trigger/shutdown lifecycle.
     - Verify `WorkerPoolTest.*`, `AsioServerTest.*`, `AutoAnalyzeIntegrationTest.*`, `MvccGcTest.*`, and `Phase6_1*`/`Phase6_3*` pass cleanly.
3. **Full Fresh Regression & Sanitizer Gate**:
   - `ctest --preset default -LE e2e --output-on-failure -j4` (100% PASS).
   - `ctest --preset default -L e2e --output-on-failure` (100% PASS — all 100 live PostgreSQL wire E2E tests).
   - `ctest --preset asan-ubsan` on wire, extended query, streaming portal, session, scheduler, worker pool, GC, auto-analyze, and Phase 6 suites (0 errors).
   - `ctest --preset tsan` on concurrency, wire, worker pool, GC, auto-analyze, and Phase 6 suites (0 races).

---

## 6. Verification Summary

All implementation, adversarial review fixes, compile-firewall checks, and fresh regression/sanitizer gates cleared at commit `8e67a46` (branch `main`, commits `585d7be..8e67a46`):

- **Code & Footprint**:
  - `src/server/session*.cpp`: reduced from `6,306` LOC -> `4,759` LOC (`-1,547` LOC) with zero `#include "server/wire/..."`, zero `PacketBuffer`, and zero PG wire format codes inside `Session`.
  - Relocated `WorkerPool` to `src/server/worker_pool.{hpp,cpp}`, split `IsHeavyOlapPlan()` into `src/execution/olap_plan_classifier.{hpp,cpp}`, added `ConcurrencyPolicy`, `ResourceScheduler`, `TxnStatementScope`, `ResultBatchSink` / `PgWireBatchSink`, and `wire_detail::DecodeBindParams`, retired `QueryResultSink::cached_rows_`, converted `Portal` to 100% `DataChunk`-only, and collapsed `PgConnection::Handle(SimpleQueryMsg)`.
  - Resolved all whole-branch adversarial review findings in `8e67a46` (`ScopedCatalogTxnView` in `EXPLICIT_IN_TXN` MDL planning, key-based `portals_.erase(...)` UAF guard on `ADMIN_SHUTDOWN`, `WorkerPool::Priority::HIGH` for in-flight streaming continuations, and full `LogicalType` equality in `Session::BindValues`).
- **Compile-Firewall (`python3 scripts/check_layer_deps.py`)**: **PASS** (checks **2a–2l** PASS across 149 headers / 161 TUs; enforces `server/wire/*` isolation, `<asio/...>` confinement, `session_internal.hpp` privacy, and zero `binder/`/`planner/` in `olap_admission_gate.hpp`).
- **Zero Compiler Warnings (`-Wall -Wextra -Wpedantic`)**:
  - `cmake --build --preset default -j8`: **0 warnings**.
  - `cmake --build --preset asan-ubsan -j8`: **0 warnings**.
  - `cmake --build --preset tsan -j8`: **0 warnings**.
- **Fresh Test & Sanitizer Suites (all run after `8e67a46`)**:
  - `ctest --preset default -LE e2e --output-on-failure -j4`: **866/866 PASS (100%, 60.85s)** (`265` integration, `20` SLT, `581` unit).
  - `ctest --preset default -L e2e --output-on-failure`: **1/1 (`e2e_pytest`) PASS (100%, 19.27s)**.
  - `ctest --preset asan-ubsan` targeted suite: **145/145 PASS (100%, 14.43s, 0 sanitizer errors)**.
  - `ctest --preset tsan` targeted suite: **110/110 PASS (100%, 12.70s, 0 data races)**.
