# Phase 2.4a: Streaming `Portal` & Wire Backpressure Output — Implementation Plan

**Spec**: `docs/superpowers/specs/2026-12-01-p2-4a-streaming-portal-and-wire-backpressure-design.md` (audited by independent `pro` Builder Design Reviewer; all 11 findings incorporated)  
**Code Style**: Clear logical blank lines and detailed explanatory comments in all new/modified C++ files; zero warnings under `-Wall -Wextra -Wpedantic`.

---

## Task 1: Zero-Copy `DataChunk` Helpers, Pull-Steppable `Pipeline` / `PipelineExecutor` & Unit Tests
- **`src/execution/data_chunk.hpp`, `src/execution/data_chunk.cpp`**:
  - Add `DataChunk::Reference(const DataChunk& other)` and `DataChunk::Clear() noexcept`.
- **`src/execution/pipeline.hpp`, `src/execution/pipeline.cpp`**:
  - Add `Pipeline::StreamState`, `Pipeline::~Pipeline()` (calling `CloseStream()`), `Pipeline::PullNextChunk(DataChunk* out_chunk)`, and `Pipeline::CloseStream() noexcept` (setting both `closed = true` and `finished = true`, guarding against mixing `Execute()` and `PullNextChunk()`).
  - Add `PipelineExecutor::IsStreamable()`, `PipelineExecutor::ExecuteDependencies()`, `PipelineExecutor::PullNextChunk(DataChunk* out_chunk)`, and `PipelineExecutor::CloseStream() noexcept`.
- **Unit tests (`tests/unit/p2_4a_streaming_pipeline_test.cpp`, registered in `CMakeLists.txt`)**:
  - Cover 0-op `SeqScan`/`Values`, `Filter` (0-row chunks), `Projection`, `Limit`, `HashJoinProbe` / `IndexNestedLoopProbeOp` `HAVE_MORE_OUTPUT` fanout, `Sort`/`HashAgg` dependency pipelines, error/early-close `TxnIterator` release, and mixed `Execute()`/`PullNextChunk()` rejection.
- **Verify**: Zero warnings build + `ctest -R P24aStreamingPipelineTest`.

## Task 2: Direct Columnar Wire Encoder & `wire_async::SendRawBytes`
- **`src/server/wire_codec.hpp`, `src/server/pg_wire.cpp`, `src/server/pg_wire_async.hpp`**:
  - Declare and implement `wire_detail::AppendDataChunkRows(PacketBuffer*, const DataChunk&, size_t start_row, size_t end_row)` (zero-allocation fast paths for `BOOLEAN`/`INT4`/`INT8`/`TEXT`, `vec.GetValue(r).ToPgText()` for `FLOAT8`/`NUMERIC`/`DATE`/`TIMESTAMP`).
  - Export `wire_detail::AppendCommandComplete` and `wire_detail::AppendPortalSuspended` in `wire_codec.hpp`.
  - Add `wire_async::SendRawBytes(AsyncStream& stream, std::string_view bytes)` in `pg_wire_async.hpp` / `pg_wire.cpp`.
- **Verify**: Zero warnings build.

## Task 3: `Session` Streaming `Portal` / `SimpleQueryStream` & `PgConnection` Async Backpressure Loop
- **`src/server/session.hpp`, `src/server/session.cpp`, `src/server/session_extended.cpp`**:
  - Add `StreamingQueryState` (with strict declaration order `plan_keepalive`, `bound_params_keepalive`, `owned_txn` BEFORE `executor`, `current_chunk`; always heap-allocated before capturing `&bound_params_keepalive`!).
  - Extract `PreparePlanForExecution` from `ExecutePlanInTxn` so streaming and non-streaming execution share 100% identical Plan Cache logic.
  - Implement `FinishStreamingState`, `AbortStreamingState`, `MaterializeSuspendedInTxnPortals`, `MaterializeSuspendedIdlePortals`, `CloseAllStreamingPortals`, and `ScopedSearchPath` + `ScopedCatalogTxnView` restoration on every streaming entry point.
  - Handle `FAILED_TXN` cleanly in `ExecuteRollbackToSavepoint`, `ClosePortal`, and `Bind` overwrites; skip materializing on `COMMIT`/`ROLLBACK`/`ROLLBACK TO SAVEPOINT`/empty portals; save `command_tag` + `executed = true` on completion for re-executed portals.
  - Refactor `Session::ExecutePortal` to use lazy `portal.stream` (1-chunk lookahead for exact `PortalSuspended` vs `CommandComplete`).
  - Implement `BeginSimpleQueryStream`, `StartNextSimpleStatement`, `FetchNextSimpleWireBatch`, `AbortSimpleQueryStream`, `FetchPortalWireBatch`, and `AbortActivePortalExecute`.
- **`src/server/pg_connection.cpp`**:
  - Stream `SimpleQueryMsg` and `ExecuteMsg` via bounded `WorkerPool` batch hops + `co_await wire_async::SendRawBytes` (TCP backpressure!).
  - Update `TerminateCallback` in `PgConnection::Serve` to cancel `stream_` alongside `wake_timer` so external `pg_terminate_backend` wakes stalled TCP writes immediately.
- **Integration tests (`tests/integration/p2_4a_streaming_portal_test.cpp`, registered in `CMakeLists.txt`)**:
  - Lazy `max_rows` (unread `1/0` never evaluated), exact boundary `max_rows == total_rows`, `DML ... RETURNING` pagination, `IN_TXN` interleaved `UPDATE` snapshot preservation, `SAVEPOINT`/`ROLLBACK TO` (from both `IN_TXN` & `FAILED_TXN`), `COMMIT`/`ROLLBACK` with open portals, `IDLE` portal + `DROP TABLE` / row lock / `search_path`, re-executing exhausted portal, `SimpleQueryStream` & `FetchPortalWireBatch` multi-batch framing + mid-stream error + `statement_timeout`.
- **Verify**: Zero warnings build + full `ctest -LE e2e`.

## Task 4: Live Wire E2E Suite & Whole-Branch `pro` Code Audit
- **E2E tests (`tests/e2e/test_p2_4a_streaming_wire.py`)**:
  - 100K-row `SimpleQuery` & `Extended Query` streaming, `PgRawClient` `max_rows` suspended portal pagination + early `Close` avoiding unread `1/0`, mid-stream runtime error recovery, abrupt TCP disconnect mid-stream with server health + zero leaked locks verification.
- **Full regression**: `ctest --test-dir build -LE e2e` + `ctest --test-dir build -L e2e`.
- **Whole-branch `pro` Code Reviewer audit** (`f6415af..HEAD`), fix any valid findings with regression tests, and prepare seamless handoff to Phase 2.4b.
