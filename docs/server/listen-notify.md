# Transactional LISTEN/NOTIFY

RockSQL implements native PostgreSQL-compatible transactional asynchronous Pub/Sub (`LISTEN`, `UNLISTEN`, `NOTIFY`, `pg_notify()`, `pg_listening_channels()`) with zero-polling async PostgreSQL v3 `NotificationResponse` (`'A'`) wire delivery and bounded per-listener slow-client isolation.

The pub/sub core lives in standalone `src/notify/` (`rocksql_common`), depending strictly on `common/base/` and `common/obs/` (enforced by `scripts/check_layer_deps.py` `MODULE_ALLOWED_DEPS`) and consumed solely by `src/function/` and `src/server/`.

Related documentation:
- [Server Lifecycle](./server-lifecycle.md)
- [PostgreSQL v3 Wire Protocol](./wire-protocol.md)
- [SQL Reference](../query/sql-reference.md)
- [Observability](../operations/observability.md)

---

## 1. SQL Surface & Built-In Functions

```sql
LISTEN orders_channel;
NOTIFY orders_channel, '{"order_id": 42}';
SELECT pg_notify('orders_channel', 'hello');
SELECT * FROM pg_listening_channels();
UNLISTEN orders_channel;   -- or UNLISTEN *;
```

- **Channel & Payload Validation (`src/notify/notification_broker.hpp`)**:
  - `channel`: non-empty, `<= 63` bytes (`kMaxNotifyChannelBytes`), no embedded `'\0'` (`22023` on violation).
  - `payload`: `<= 8000` bytes (`kMaxNotifyPayloadBytes`), no embedded `'\0'` (`22023`). `pg_notify(ch, NULL)` coerces `NULL` payload to `""` (matching PostgreSQL).
- **`pg_notify(channel TEXT, payload TEXT) -> TEXT`** (`src/function/builtins/pg_catalog.cpp`): Registered `FunctionVolatility::VOLATILE` using `RunVolatileRowLoop` so `all_const` chunks execute row-by-row and the optimizer never constant-folds it; returns `""`.
- **`pg_listening_channels() -> (pg_listening_channels TEXT)`** (`src/function/builtins/table.cpp`): Table-valued SRF returning the session's committed subscribed channels sorted lexicographically.
- **Parser, Binder & Extended Query**: `LISTEN`, `UNLISTEN`, and `NOTIFY` parse in `src/parser/parse_utility.cpp`, require zero table MDL (`src/server/mdl_extractor.cpp`), are permitted in `READ ONLY` transactions (rejected with `25P02` in `FAILED_TXN`), and work in both Simple Query and Extended Query (`Parse`/`Bind`/`Describe`/`Execute`). `RESET ALL` never alters `LISTEN` subscriptions (matching PostgreSQL).

---

## 2. Broker, Per-Session Bounded Mailbox & Transactional Staging (`src/notify/`)

Unlike a single global circular queue where one wedged consumer can stall every publisher in the database, RockSQL routes events through `NotificationBroker` into **independent per-session bounded `NotifyMailbox` queues**:

```text
  Session A (Notifier)                                 Session B (Idle Listener)
  ────────────────────                                 ─────────────────────────
  BEGIN;                                               LISTEN orders;
    INSERT INTO jobs ...;                              (Reactor: WaitReadable() 0-byte wait)
    NOTIFY orders, '42';   ──▶ SessionNotifyState
  COMMIT;                       (staged in memory)
    │
    ├─ 1. RocksDB MVCC Commit succeeds (VisibleTs advances)
    ├─ 2. SessionNotifyState::OnCommit()
    │       ├── ApplyListenOps()
    │       └── Deduplicate (channel, payload) -> NotificationBroker::PublishBatch()
    │                                                   │
    │               (shared_lock resolves recipients;   │
    │                releases broker mu_ BEFORE enqueue)│
    │                                                   ▼
    │                                          NotifyMailbox::Enqueue()
    │                                           • drop-oldest if > 8192 msgs or > 8 MiB
    │                                           • releases mailbox mu_ BEFORE callback
    │                                           • asio::post(io_exec) -> CancelSocket()
    │                                                   │
    │                                                   ▼
    │                                          PgConnection wakes from WaitReadable()
    │                                          drains & flushes PG v3 'A' frame immediately!
```

### 2.1 `NotifyMailbox` (Slow-Listener Isolation)

Held as `std::shared_ptr<NotifyMailbox>` shared between `SessionNotifyState` and `NotificationBroker`:
- Lock-free fast-path atomic `pending_count_` (`HasPending()`).
- Leaf mutex `mu_` guarding `std::deque<NotificationEvent> queue_`, `queued_bytes_`, and `on_notify_ready_`.
- **Bounded `drop-oldest` Overflow Policy**: Configured via `DbConfig::notify_mailbox_max_messages` (default `8,192`) and `DbConfig::notify_mailbox_max_bytes` (default `8 MiB`). When a slow listener hits either cap, `Enqueue()` drops only that listener's oldest undelivered message(s), logs a warning, and increments `total_dropped` without ever blocking or failing healthy publishers or sibling listeners.
- **Lock-Ordering Safety**: `NotificationBroker::mu_` (`std::shared_mutex`) and `NotifyMailbox::mu_` are **never held simultaneously**, and `on_notify_ready_` callbacks are always copied and invoked **strictly outside** all locks.

### 2.2 `SessionNotifyState` (MVCC Commit, Savepoint & Parallel-Scan Safety)

Owned by `Session` and threaded into `FunctionContext::notify_state` (via `EngineServices`):
- **Parallel-Scan Safety**: All staging methods acquire a lightweight `stage_mu_` so `SELECT pg_notify('ch', col) FROM big_table` running on parallel workers is 100% TSan-safe.
- **Strict Transactional Lifecycle** (kept in exact lockstep with `SessionConfig` and `Transaction`):
  - `OnBegin()` (also called on `COMMIT/ROLLBACK AND CHAIN`): clears staging buffers and `savepoints_`.
  - `OnSavepoint()` / `OnRollbackToSavepoint(idx)` / `OnReleaseSavepoint(idx)`: pushes/truncates `{pending_listen_ops_.size(), pending_notifies_.size()}`.
  - `BeginStatement()` / `CommitStatement()` / `RollbackStatement()`: armed in `TxnStatementScope` and `EXPLAIN ANALYZE` so failed statements (e.g., `SELECT pg_notify('ch', x::text), 1/0`) never leak notifications.
  - `OnCommit()`: invoked **strictly after** RocksDB MVCC `TxnManager::Commit()` succeeds (guaranteeing awakened listeners immediately read the notifier's committed rows). Applies `pending_listen_ops_` first, then deduplicates `pending_notifies_` by `(channel, payload)` in first-occurrence order and calls `PublishBatch()` — so `BEGIN; LISTEN ch; NOTIFY ch, 'x'; COMMIT;` delivers `'x'` to itself.
  - `OnRollback()` / `UnregisterSession()`: discards staged events, clears wakeup callbacks, reconciles global `pending_notifications` / `pending_bytes`, and removes the session from all channels.
- **Autocommit Fast Path**: Standalone `LISTEN`, `UNLISTEN`, and `NOTIFY` statements in `IDLE` state apply directly to `NotificationBroker` without opening a RocksDB transaction.

---

## 3. Zero-Byte Idle Async Push (`src/server/wire/pg_connection_copy_notify.cpp`)

PostgreSQL v3 `NotificationResponse` (`'A'`) frames encode `[char 'A'][int32 len][int32 sender_pid][cstring channel][cstring payload]`:

1. **Centralized `ReadyForQuery` Drain**: All `ReadyForQuery` emission paths route through `AppendNotificationsAndReadyForQuery(txn_status)`. Whenever `txn_status == 'I'` (`IDLE`), pending `'A'` frames drain strictly **before** `'Z'`. When inside a transaction (`'T'` or `'E'`), notifications remain queued until `COMMIT` / `ROLLBACK` returns to `'I'`, preserving PostgreSQL's snapshot-visibility rule.
2. **Zero-Byte `WaitReadable()` Idle Wakeup (Zero Mid-Frame Tearing)**:
   - While `IDLE` with an empty read buffer, `PgConnection::Serve` arms `waiting_for_notify = true`, re-checks `HasPendingNotifications()` (closing any single-threaded reactor race), and awaits `stream_->WaitReadable()` (`async_wait(wait_read)`, consuming **0 bytes** from the kernel socket).
   - A `PublishBatch` wakeup posts `CancelSocket()` onto the connection's `io_exec` only when `!closed && waiting_for_notify && mailbox->HasPending()`.
   - When `WaitReadable()` returns `CANCELLED` with `woken_for_notify == true`, `PgConnection` flushes all pending `'A'` frames and loops back to `WaitReadable()`.
   - When client bytes arrive (`WaitReadableStatus::READY`), `waiting_for_notify` is disarmed to `false` for the entire duration of `ReadMessage()` and `ReadOversizedMessageBody()`, making mid-frame socket cancellation structurally impossible.
3. **Teardown Ordering**: Both normal exit and `ScopeExit` cleanup clear `SetWakeupCallback` and set `idle_state->closed = true` strictly before `session_.reset()`.

---

## 4. Telemetry (`pg_catalog.rocksql_notify_stats`)

Lock-free 1-row virtual view (`src/catalog/pg_catalog/rocksql_telemetry_views.cpp`, `INT8` columns):
`active_listeners`, `active_channels`, `total_subscriptions`, `pending_notifications`, `pending_bytes`, `total_published`, `total_delivered`, `total_dropped`.
