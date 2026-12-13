# Native Transactional `LISTEN / NOTIFY` Implementation Plan

> **For agentic workers:** Implementing inline task-by-task following RockSQL C++20 style conventions, logical blank lines, detailed comments, and grouped conventional commits.

**Goal:** Deliver PostgreSQL-compatible transactional `LISTEN` / `UNLISTEN` / `NOTIFY`, `pg_notify()`, `pg_listening_channels()`, `pg_catalog.rocksql_notify_stats`, and zero-polling PG v3 `'A'` (`NotificationResponse`) async wire push on RockSQL.

**Architecture:** Place `NotificationBroker`, `NotifyMailbox`, and thread-safe `SessionNotifyState` in Tier 3 `src/common/notification_broker.{hpp,cpp}` (with default limits in Tier 1 `src/common/base/config.hpp`). Wire transactional & savepoint hooks alongside `SessionConfig` and `TxnStatementScope`, and deliver `'A'` frames to idle clients via a zero-byte `BufferedAsyncStream::WaitReadable()` readiness wait that never cancels `ReadMessage()` mid-frame.

**Tech Stack:** C++20, `libpg-query` (PostgreSQL 18 protobuf-c), `ankerl::unordered_dense`, Asio C++20 coroutines, GoogleTest, `pytest` + `psycopg3` + `psql`.

**Spec:** `docs/superpowers/specs/2026-12-13-listen-notify-design.md`

## Global Constraints
- Channel name: `1..63` UTF-8 bytes, no NUL (`'\0'`), invalid -> `SqlState::INVALID_PARAMETER_VALUE` (`22023`).
- Payload: `0..8000` bytes, no NUL (`'\0'`), `NULL` payload in `pg_notify` coerced to `""`, invalid -> `22023`.
- Default per-session mailbox caps: `8,192` messages / `8 MiB` (`drop-oldest` on overflow, never stalling healthy publishers).
- Zero lock nesting between `NotificationBroker::mu_` and `NotifyMailbox::mu_`; wakeup callbacks invoked strictly outside all locks.
- Zero `dynamic_cast<...>`, canonical `src/`-relative `#include`, `0` `clang-tidy --warnings-as-errors='*'` warnings, `0` SCCs in `scripts/check_layer_deps.py`, `format-check` clean.

## Review Focus
1. `ReadOversizedMessageBody` (`> 8 KiB` client frame) concurrent with async `NOTIFY` wakeup MUST never lose bytes or desynchronize TCP framing (`WaitReadable()` only cancels before `ReadMessage()`).
2. Parallel `SELECT pg_notify('ch', col) FROM big_table` MUST be TSan-safe (`SessionNotifyState::stage_mu_`).
3. Failed statements (`SELECT pg_notify('ch', id::text), 1/0 FROM t`), `EXPLAIN ANALYZE SELECT pg_notify(...)`, `ROLLBACK TO SAVEPOINT`, and `COMMIT AND CHAIN` / `ROLLBACK AND CHAIN` MUST never leak or mis-stage notifications.
4. `BEGIN; LISTEN ch; NOTIFY ch, 'x'; COMMIT;` MUST apply `LISTEN` before publishing `NOTIFY` so self-notification works identically to PostgreSQL.
5. Disconnecting a session with undrained notifications MUST accurately decrement global `pending_notifications` / `pending_bytes` and clear `on_notify_ready_` before `Session` teardown.

---

### Milestone 1: Core `NotificationBroker`, `NotifyMailbox`, `SessionNotifyState` & Config
**Files:**
- Modify: `src/common/base/config.hpp`, `src/common/engine_telemetry.hpp`, `CMakeLists.txt`, `scripts/check_layer_deps.py`
- Create: `src/common/notification_broker.hpp`, `src/common/notification_broker.cpp`, `tests/unit/notification_broker_test.cpp`
- Verify: `NotificationBrokerTest.*`, `check_layer_deps.py`, `clang-tidy`.

### Milestone 2: Parser AST, Binder/MDL, SQL Built-Ins & Virtual Telemetry View
**Files:**
- Modify: `src/parser/ast.hpp`, `src/parser/parse_stmt.cpp`, `src/binder/binder.cpp`, `src/server/mdl_extractor.cpp`
- Modify: `src/function/function_context.hpp`, `src/execution/exec_context.hpp`, `src/ddl/ddl_context.hpp`
- Modify: `src/function/builtins/pg_catalog.cpp`, `src/function/builtins/table.cpp`, `src/catalog/pg_catalog/live_tables.cpp`
- Modify: `tests/unit/function_registry_test.cpp`, `tests/unit/virtual_catalog_test.cpp`
- Verify: `FunctionRegistryTest.*`, `VirtualCatalogTest.*`, `clang-tidy`.

### Milestone 3: `Database` / `Session` Transactional Wiring, Extended Query & Integration Tests
**Files:**
- Modify: `src/server/database.hpp`, `src/server/database.cpp`, `src/server/session.hpp`, `src/server/session.cpp`, `src/server/session_extended.cpp`, `src/server/session_utility.cpp`, `src/server/txn_statement_scope.cpp`, `CMakeLists.txt`
- Create: `tests/integration/listen_notify_integration_test.cpp`
- Verify: `ListenNotifyIntegrationTest.*`, `clang-tidy`.

### Milestone 4: PG v3 `'A'` Frames, Zero-Byte `WaitReadable()` Idle Push, E2E & Demo
**Files:**
- Modify: `src/server/wire/pg_wire_async.hpp`, `src/server/wire/pg_wire.cpp`, `src/server/wire/pg_connection.hpp`, `src/server/wire/pg_connection.cpp`
- Modify: `tests/unit/asio_server_test.cpp`, `tests/e2e/test_pg_ecosystem.py`, `examples/README.md`
- Create: `examples/11_listen_notify_pubsub.py`
- Verify: `AsioServerTest.*`, `test_pg_ecosystem.py`, `clang-tidy`.

### Milestone 5: Full Verification Gate & Whole-Branch Adversarial Code Review
- Run `format-check`, `check_layer_deps.py`, `clang-tidy --warnings-as-errors='*'`, full `ctest`, `AsioServerTest`, and `test_pg_ecosystem.py`.
- Dispatch fresh whole-branch code reviewer, fix any findings with regression tests, re-verify full gate, commit.
