# `src/server/` — Session State Machine, MDL & PG v3 Wire Server

Read root `AGENTS.md` first. This file covers `server`-specific invariants.

## File Ownership & Visibility
- `session.hpp` is the public C++ session API; `session_internal.hpp` MUST NEVER be included outside `src/server/`.
- Split by concern: `session.cpp` (txn state machine, execution), `session_streaming.cpp` (streaming portals & wire batching), `session_guc.cpp` (GUCs/characteristics), `session_mdl.cpp` + `session_ddl.cpp` + `session_alter_table.cpp` (MDL closure, DDL, `ANALYZE`, `EXPLAIN`), `session_extended.cpp` (Extended Query / prepared plan cache), `mdl_extractor.cpp` (table/view/index MDL target extraction), `wire/` (`pg_connection.cpp`, `pg_server.cpp`, `pg_wire.cpp`, `wire_codec.cpp`, `worker_pool.cpp` — Asio coroutine PG v3 wire layer & priority worker pool).

## Core Invariants
- **PG Transaction State Machine (`IDLE` / `IN_TXN` / `FAILED_TXN`)**:
  - `BEGIN` acquires zero MDL (`lazy per-statement MDL`). Failed statements in `IN_TXN` roll back only the failing statement and enter `FAILED_TXN`, where everything except `ROLLBACK`/`COMMIT`/`AND CHAIN`/`ROLLBACK TO SAVEPOINT` fails with `25P02`.
  - Reject `VACUUM` and `ANALYZE` inside `IN_TXN` with `0A000`.
  - Unwrap leading `PhysicalCteAnchorNode`s whenever inspecting root plan kind for non-`RETURNING` DML (`session.cpp`).
- **MDL & Teardown Ordering (CRITICAL)**:
  - `SERIALIZABLE READ ONLY DEFERRABLE` MUST call `EnsureSafeSnapshot()` **BEFORE** acquiring statement MDL (never sleep on `SsiManager::State::cv` while holding MDL).
  - `~Session()` MUST call `Catalog::AbortTxnOverlay()` **BEFORE** `TxnManager::Abort()` releases MDL/row locks so woken waiters never observe uncommitted catalog state.
  - Keep `mdl_extractor.cpp` synchronized with any new `BoundTableRefKind` / `BoundExprKind` / AST statement referencing tables, views, or sequences.
- **Extended Query & Prepared Plan Cache (`session_extended.cpp`)**:
  - `Parse` takes only transient `SHARE` MDL; `ExecutePortal` validates catalog/index watermarks and re-binds under full statement MDL if DDL intervened.
  - Clear open portals on `COMMIT`/`ROLLBACK` (`AND CHAIN`) and prune portals above target savepoint depth on `ROLLBACK TO SAVEPOINT`.
  - Propagate all `ExecContext` fields through `session_detail::BuildEffectiveExecContext` (`session_internal.hpp`).
- **Async Wire & WorkerPool (`pg_connection.cpp`, `worker_pool.cpp`)**:
  - Never block the Asio I/O reactor; offload `Session` calls to `WorkerPool`.
  - Dispatch `IN_TXN`/`FAILED_TXN` tasks at `Priority::HIGH` so lock holders never starve behind `IDLE` waiters.
  - Emit `ParameterStatus('TimeZone', ...)` whenever effective `TimeZone` changes; on fatal `25P03`/`57P01`, emit one `FATAL` `ErrorResponse` with NO `ReadyForQuery` and close the connection.

## Targeted Tests
- Unit/integration: `ctest --test-dir build -R "session|server|pg_wire|mdl|extended|portal|guc|worker_pool|stats_analyzer" -j 4 --output-on-failure`
- Live TCP E2E: `ctest --test-dir build -L e2e --output-on-failure`
