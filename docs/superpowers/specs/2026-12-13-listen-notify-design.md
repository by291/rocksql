# Native Transactional `LISTEN / NOTIFY` Design Specification

**Date:** 2026-12-13
**Status:** Approved
**Scope:** Roadmap Item 3A — PostgreSQL-compatible transactional asynchronous Pub/Sub (`LISTEN`, `UNLISTEN`, `NOTIFY`, `pg_notify()`, `pg_listening_channels()`, PG v3 `'A'` `NotificationResponse` wire push, and `pg_catalog.rocksql_notify_stats`).

---

## 1. Intent & Why

RockSQL already supports full PostgreSQL v3 Simple & Extended Query wire protocols over an Asio C++20 coroutine reactor, ACID MVCC/SSI transactions with savepoints, and live observability virtual views. Adding native transactional `LISTEN / NOTIFY` unlocks real-time event-driven workflows directly inside the database — job queue wakeups (`FOR UPDATE SKIP LOCKED` + `NOTIFY`), cache invalidation, RAG index/pipeline eventing, and reactive application backends using standard PostgreSQL drivers (`psycopg3` `conn.notifies()`, `psql`, `asyncpg`, `pgx`, JDBC) with zero external message broker.

### Goals
1. **Full PostgreSQL SQL & Function Surface:**
   - `LISTEN <channel>`
   - `UNLISTEN <channel>` and `UNLISTEN *`
   - `NOTIFY <channel> [, '<payload>']`
   - Scalar function `pg_notify(channel TEXT, payload TEXT) -> TEXT` (returning empty string `""`, matching RockSQL's `pg_sleep` void-like scalar convention).
   - Table-valued SRF `pg_listening_channels() -> (pg_listening_channels TEXT)` usable in `FROM` (`SELECT * FROM pg_listening_channels()`, matching `generate_series` and `unnest`).
   - Live lock-free observability view `pg_catalog.rocksql_notify_stats`.
2. **Strict Transactional Semantics:**
   - Both `LISTEN`/`UNLISTEN` and `NOTIFY`/`pg_notify` are strictly transactional: staged during explicit `BEGIN ... COMMIT` blocks, honoring nested `SAVEPOINT`, `ROLLBACK TO SAVEPOINT`, `RELEASE SAVEPOINT`, `ROLLBACK`, `COMMIT AND CHAIN` / `ROLLBACK AND CHAIN`, and statement-level rollback on execution errors (`TxnStatementScope` & `EXPLAIN ANALYZE`).
   - Notifications are published **strictly after** the committing transaction's RocksDB MVCC commit succeeds, guaranteeing any listener that wakes up and runs `SELECT` immediately observes the notifier's committed rows.
   - Identical `(channel, payload)` pairs emitted multiple times within the same transaction are deduplicated (preserving first-occurrence order), matching PostgreSQL.
   - Allowed in `READ ONLY` transactions (matching PostgreSQL).
   - Session teardown automatically unsubscribes all channels; `RESET ALL` does **not** alter `LISTEN` subscriptions (matching PostgreSQL).
3. **Zero-Polling Async Wire Delivery (`'A'` `NotificationResponse`):**
   - Idle connected clients receive PG v3 `'A'` (`[char 'A'][int32 len][int32 sender_pid][cstring channel][cstring payload]`) frames immediately without polling or sending a query, using a zero-byte `WaitReadable()` readiness wait so `ReadMessage()` / `ReadOversizedMessageBody()` is **never** cancelled mid-frame.
   - Listeners currently inside an open transaction (`IN_TXN` / `FAILED_TXN`) defer wire delivery until returning to `IDLE` (immediately before `ReadyForQuery('I')`), matching PostgreSQL's snapshot-visibility invariant.
   - Self-notifications (`LISTEN ch; NOTIFY ch, 'x';`) arrive immediately before `ReadyForQuery('I')` in the same round-trip.
4. **Slow-Listener Isolation & Bounded Memory:**
   - Per-listener bounded FIFO mailbox (default `8,192` messages / `8 MiB` byte cap, configurable via `DbConfig`) prevents a stalled client from head-of-line blocking healthy publishers or other listeners.
   - Overflow drops the oldest undelivered notification(s) (`drop-oldest`) for that slow listener only, emits a structured warning log, and increments `total_dropped` in `pg_catalog.rocksql_notify_stats`.
5. **Strict Layer-Firewall & Zero-Dependency Compliance:**
   - Default limits live in `src/common/base/config.hpp` (Tier 1 `common/base`); `NotificationBroker`, `NotifyMailbox`, and `SessionNotifyState` live in `src/common/notification_broker.{hpp,cpp}` (Tier 3 `common/observability`, registered in `COMMON_OBS_FILES` alongside `session_activity.{hpp,cpp}`), keeping every module 100% acyclic with zero new external dependencies.

### Non-Goals & Anti-Goals
- **Non-Goal:** Durable/persistent queues surviving server restart (matching PostgreSQL, `LISTEN / NOTIFY` is in-memory ephemeral pub/sub).
- **Non-Goal:** Wildcard/regex channel subscriptions (`LISTEN orders.*`) — exact channel matching only for pure PG compatibility.
- **Non-Goal:** Target-list SRF expansion (`SELECT pg_listening_channels()` without `FROM`), which RockSQL's binder does not support for any table function yet.
- **Anti-Goal (Failure Modes to Prevent):**
  - Never deliver notifications from rolled-back transactions, rolled-back savepoints, or failed autocommit statements.
  - Never stall or fail healthy `NOTIFY` commits because an unrelated listener stopped reading its TCP socket.
  - Never cancel a socket inside `ReadMessage()` / `ReadOversizedMessageBody()` or drop/tear bytes from an in-progress client TCP frame.
  - Never hold `NotificationBroker` or `NotifyMailbox` locks while invoking external connection wakeup callbacks (`asio::post`).
  - Never race on unsynchronized staging buffers when `SELECT pg_notify(...) FROM big_table` runs under parallel projection workers.

---

## 2. Approaches Considered

| Approach | Summary | Trade-Offs | Decision |
|---|---|---|---|
| **A. Dedicated `NotificationBroker` (`src/common/`) + Per-Session Bounded Mailbox + `WaitReadable()` Zero-Byte Idle Wakeup** | Central `NotificationBroker` maps `channel -> set<listener_pid>` and owns per-session `NotifyMailbox` objects (`drop-oldest` cap). Reuses `SessionConfig`-style savepoint hooks, `TxnStatementScope`, and a zero-byte `async_wait(wait_read)` before `ReadMessage()` in `PgConnection`. | Small per-listener queue memory overhead, but **complete slow-listener isolation**, zero head-of-line blocking, zero risk of mid-frame TCP tearing, zero concurrent socket writers, and 100% compile-firewall clean. | **Selected** |
| **B. Global Shared 8 MiB Circular Queue (PostgreSQL `async.c` style)** | Single global ring buffer with per-listener read cursors; commits fail with `53000` when the slowest listener pins the tail. | Mirrors PG internals, but suffers from PG's well-known global head-of-line blocking failure mode where one wedged listener breaks all publishers. | Rejected |
| **C. Piggyback on `TxnManager::ChangeStream`** | Route `NOTIFY` through the CDC ring buffer used by columnar/vector/BM25 replicas. | `ChangeStream` is `table_id`-keyed and handles overflow via table-scan `RESYNC_REQUIRED`; `NOTIFY` is table-free, channel-keyed, and ephemeral. Mixing them would pollute CDC ring capacity and conflate unrelated lifecycles. | Rejected |

---

## 3. Architecture & Data Structures

### 3.1 Layer Placement & Compile-Firewall Compliance

- **Tier 1 (`src/common/base/config.hpp`):**
  Define constants and `DbConfig` fields here (preserving Rule 2d `"common/base": {"common/base"}`):
  - `inline constexpr size_t kMaxNotifyChannelBytes = 63;`
  - `inline constexpr size_t kMaxNotifyPayloadBytes = 8000;`
  - `inline constexpr size_t kDefaultNotifyMailboxMaxMessages = 8192;`
  - `inline constexpr size_t kDefaultNotifyMailboxMaxBytes = 8u * 1024u * 1024u;`
  - `DbConfig::notify_mailbox_max_messages = kDefaultNotifyMailboxMaxMessages;`
  - `DbConfig::notify_mailbox_max_bytes = kDefaultNotifyMailboxMaxBytes;`
- **Tier 3 (`src/common/notification_broker.{hpp,cpp}`):**
  Register in `COMMON_OBS_FILES` (`scripts/check_layer_deps.py`) and `rocksql_common` (`CMakeLists.txt`). Depends strictly on `common/base/config.hpp`, `common/base/status.hpp`, `common/logging.hpp`, `<ankerl/unordered_dense.h>`, and standard C++20 headers — zero upward module or `<asio/...>` includes.
- **Telemetry & Context Threading:**
  - `src/common/engine_telemetry.hpp`: add `NotifyStatsSnapshot` POD struct and `virtual NotifyStatsSnapshot GetNotifyStats() const { return {}; }` (defaulted so test mocks need no changes).
  - `src/function/function_context.hpp`: add `SessionNotifyState* notify_state = nullptr;`.
  - `src/execution/exec_context.hpp`: add `SessionNotifyState* notify_state = nullptr;` to `EngineServices` and project it inside `ExecContext::AsFunctionContext()`.
  - `src/ddl/ddl_context.hpp`: thread `SessionNotifyState* notify_state = nullptr;` into `DdlContext` and `BuildDdlExecContext()` so `CTAS` / `DEFAULT` expressions evaluating `pg_notify` stay wired.
  - `src/server/database.{hpp,cpp}`: declare `std::unique_ptr<NotificationBroker> notify_broker_;` strictly **before** `catalog_` (next to `session_registry_`) so `catalog_` and `SetTelemetryProvider(nullptr)` always tear down before `notify_broker_`.
  - `src/server/session.{hpp,cpp}`: own `SessionNotifyState notify_state_;` (constructed with `conn_id_` and `db_->notification_broker()`) and populate `EngineServices::notify_state` in `Session::BuildExecContext()`.

### 3.2 Core Types (`src/common/notification_broker.hpp`)

```cpp
struct NotificationEvent {
  uint32_t sender_pid = 0;
  std::string channel;
  std::string payload;
};

struct NotificationBrokerConfig {
  size_t max_mailbox_messages = kDefaultNotifyMailboxMaxMessages;
  size_t max_mailbox_bytes = kDefaultNotifyMailboxMaxBytes;
};

struct NotifyBrokerStats {
  uint64_t active_listeners = 0;       // Sessions subscribed to >= 1 channel
  uint64_t active_channels = 0;        // Channels with >= 1 subscriber
  uint64_t total_subscriptions = 0;    // Sum of (session, channel) pairs
  uint64_t pending_notifications = 0;  // Current queued messages across all mailboxes
  uint64_t pending_bytes = 0;          // Current queued bytes across all mailboxes
  uint64_t total_published = 0;        // Committed NOTIFY/pg_notify events published
  uint64_t total_delivered = 0;        // Notifications drained to clients/sessions
  uint64_t total_dropped = 0;          // Notifications dropped by drop-oldest overflow
};
```

#### Validation Helpers (`ValidateNotifyChannel` / `ValidateNotifyPayload`)
- `ValidateNotifyChannel(std::string_view ch)`: rejects empty (`ch.empty()`), length `> kMaxNotifyChannelBytes` (`63`), or embedded `'\0'` with `SqlState::INVALID_PARAMETER_VALUE` (`22023`).
- `ValidateNotifyPayload(std::string_view payload)`: rejects length `> kMaxNotifyPayloadBytes` (`8000`) or embedded `'\0'` with `SqlState::INVALID_PARAMETER_VALUE` (`22023`).

#### `NotifyMailbox` (Per-Session Delivery Queue)
Held as `std::shared_ptr<NotifyMailbox>` shared between `SessionNotifyState` and `NotificationBroker`:
- Lock-free fast-path atomic `pending_count_{0}` (`HasPending()`).
- Leaf mutex `mu_` guarding:
  - `std::deque<NotificationEvent> queue_;`
  - `size_t queued_bytes_ = 0;`
  - `std::function<void()> on_notify_ready_;`
- `Enqueue(NotificationEvent ev, size_t max_msgs, size_t max_bytes, uint64_t* out_dropped, int64_t* out_delta_msgs, int64_t* out_delta_bytes)`:
  - Under `mu_`: computes `ev_bytes = ev.channel.size() + ev.payload.size() + sizeof(NotificationEvent)`. While `!queue_.empty() && (queue_.size() >= max_msgs || queued_bytes_ + ev_bytes > max_bytes)`, pops front (`drop-oldest`), decrements `queued_bytes_`, and increments `*out_dropped`. Pushes `ev`, updates `queued_bytes_` and `pending_count_.store(queue_.size(), release)`.
  - Copies `on_notify_ready_` to a local `std::function<void()>` and releases `mu_` **strictly before** invoking it.
- `DrainAll(std::vector<NotificationEvent>* out, uint64_t* out_drained_bytes)`:
  - Under `mu_`: moves all queued events to `*out`, sets `queued_bytes_ = 0` and `pending_count_.store(0, release)`.
- `SetWakeupCallback(std::function<void()> cb)` / `ClearWakeupCallback()`: sets/clears `on_notify_ready_` under `mu_`.

#### `NotificationBroker` (Database-Scoped Pub/Sub Router)
- **Lock-Ordering Invariant:** `NotificationBroker::mu_` (`std::shared_mutex`) and `NotifyMailbox::mu_` are **never held simultaneously**, and `on_notify_ready_` callbacks are **never invoked under any lock**.
  - `PublishBatch`: takes `std::shared_lock` on `mu_`, resolves recipient `std::vector<std::shared_ptr<NotifyMailbox>>` per event (preserving `shared_ptr` lifetime across concurrent disconnects), releases `mu_`, and then calls `mailbox->Enqueue(...)` on each recipient and updates atomic global stats (`total_published_`, `total_dropped_`, `pending_notifications_`, `pending_bytes_`).
- State guarded by `mu_`:
  - `ankerl::unordered_dense::map<uint32_t, SessionEntry> sessions_;` (`SessionEntry { std::shared_ptr<NotifyMailbox> mailbox; ankerl::unordered_dense::set<std::string> channels; }`)
  - `ankerl::unordered_dense::map<std::string, ankerl::unordered_dense::set<uint32_t>> channel_subscribers_;`
- Lifecycle & Operations:
  - `RegisterSession(uint32_t pid) -> std::shared_ptr<NotifyMailbox>`
  - `UnregisterSession(uint32_t pid)`: clears mailbox wakeup callback, drains any remaining undrained messages/bytes from the mailbox to decrement global `pending_notifications_` / `pending_bytes_` accurately, removes `pid` from every channel in `channel_subscribers_` (erasing empty channel buckets), and erases `sessions_[pid]`.
  - `ApplyListenOps(uint32_t pid, std::span<const ListenOp> ops)`: atomically applies committed `LISTEN ch`, `UNLISTEN ch`, `UNLISTEN *` under one `unique_lock`.
  - `PublishBatch(uint32_t sender_pid, std::span<const PendingNotify> notifies)`
  - `ListeningChannels(uint32_t pid) -> std::vector<std::string>`: returns committed channels sorted lexicographically.
  - `RecordDelivered(uint64_t count, uint64_t bytes)`
  - `SnapshotStats() -> NotifyBrokerStats`

#### `SessionNotifyState` (Thread-Safe Per-Session Staging & Savepoint Stack)
Owned by `Session`, referenced via `FunctionContext::notify_state`:
- **Parallel-Execution Safety:** Because `PhysicalProjection` and `PhysicalFilter` run in parallel across worker threads on large scans (`SELECT pg_notify('ch', col) FROM big_table`), all staging/lifecycle methods on `SessionNotifyState` acquire a lightweight `mutable std::mutex stage_mu_` (uncontended on serial queries, 100% TSan-safe under parallel scans).
- State guarded by `stage_mu_`:
  - `std::vector<ListenOp> pending_listen_ops_;`
  - `std::vector<PendingNotify> pending_notifies_;`
  - `struct SavepointMark { size_t listen_len; size_t notify_len; };`
  - `std::vector<SavepointMark> savepoints_;` (kept in exact lockstep with `SessionConfig` & `Transaction::savepoint_depth()`)
  - `std::optional<SavepointMark> stmt_mark_;`
  - `bool in_txn_ = false;`
- **Commit Semantics (`OnCommit()`):**
  - Moves `pending_listen_ops_` and `pending_notifies_` into local vectors, clears `savepoints_` and `stmt_mark_`, sets `in_txn_ = false`, and **releases `stage_mu_`** before calling `broker_`.
  - Step 1: If `!listen_ops.empty()`, calls `broker_->ApplyListenOps(pid_, listen_ops)`.
  - Step 2: Deduplicates `notifies` in first-occurrence order by `(channel, payload)` and calls `broker_->PublishBatch(pid_, deduped)`.
  - Because Step 1 precedes Step 2, `BEGIN; LISTEN ch; NOTIFY ch, 'x'; COMMIT;` delivers `'x'` to itself (matching PostgreSQL).
- **Transaction, Chained-Txn & Savepoint Hooks (1-to-1 with `SessionConfig`):**
  - `OnBegin()`: invoked in `Session::BeginTransaction` AND `Session::BeginChainedTxn` (`COMMIT AND CHAIN` / `ROLLBACK AND CHAIN`). Clears staging buffers & `savepoints_`, sets `in_txn_ = true`.
  - `OnSavepoint()`: pushes `{pending_listen_ops_.size(), pending_notifies_.size()}`.
  - `OnRollbackToSavepoint(size_t target_idx)`: truncates both staging vectors back to `savepoints_[target_idx]`, resizes `savepoints_` to `target_idx + 1`, and clears `stmt_mark_`.
  - `OnReleaseSavepoint(size_t target_idx)`: resizes `savepoints_` to `target_idx` (retaining staged ops).
  - `OnRollback()`: invoked inside `Session::AbortAndResetExplicitTxn` (covering `ROLLBACK`, `COMMIT` failure, `OnIdleInTransactionTimeout`, `AbortForTermination`, and `~Session()`). Clears staging buffers, `savepoints_`, `stmt_mark_`, sets `in_txn_ = false`.
  - `BeginStatement()` / `CommitStatement()` / `RollbackStatement()`:
    - Armed in `TxnStatementScope::BeginForStatement` (at the final return sites after any DDL retry loop) AND in `Session::ExecuteExplain` (`analyze == true`).
    - In `TxnStatementScope::Commit()`:
      - `IDLE_AUTOCOMMIT`: calls `notify_state_.OnCommit()` **strictly after** `txn_mgr_->Commit(...)` succeeds (or `RollbackStatement()` if `Commit` fails). Note: even `IsLockFreeAdminSelect` queries run through `IDLE_AUTOCOMMIT` + `txn_mgr_->Commit()`, so `SELECT pg_notify('ch', 'hi')` publishes cleanly on commit.
      - `EXPLICIT_IN_TXN`: calls `notify_state_.CommitStatement()` after `raw_txn->CommitStatement()` succeeds.
    - In `TxnStatementScope::Abort(...)` and `Session::ExecuteExplain` error path: calls `notify_state_.RollbackStatement()`, discarding any `pg_notify(...)` calls staged by the failed statement (e.g., `SELECT pg_notify('ch', x::text), 1/0`).
- **Direct Autocommit Fast Path:**
  - Standalone `LISTEN`, `UNLISTEN`, `NOTIFY` statements executed while `IDLE` (`!in_txn_`) apply directly to `broker_` without opening a RocksDB transaction.

---

## 4. SQL Surface, Parser, Binder & Built-In Functions

### 4.1 AST, Parser, Binder & MDL (`src/parser/`, `src/binder/`, `src/server/mdl_extractor.cpp`)
- **`src/parser/ast.hpp`:** add `StmtKind::LISTEN`, `StmtKind::UNLISTEN`, `StmtKind::NOTIFY` and structs:
  - `struct ListenStmt : Statement { std::string channel; };`
  - `struct UnlistenStmt : Statement { std::string channel; bool unlisten_all = false; };`
  - `struct NotifyStmt : Statement { std::string channel; std::string payload; };`
- **`src/parser/parse_stmt.cpp` (`ParseSingleStatement`):**
  - `PG_QUERY__NODE__NODE_LISTEN_STMT`: `PbStr(node->listen_stmt->conditionname)` -> `ast::ListenStmt`.
  - `PG_QUERY__NODE__NODE_UNLISTEN_STMT`: `const std::string_view ch = PbStr(node->unlisten_stmt->conditionname);` -> `unlisten_all = ch.empty()` (`UNLISTEN *` unpacks to empty string in protobuf-c) -> `ast::UnlistenStmt`.
  - `PG_QUERY__NODE__NODE_NOTIFY_STMT`: `PbStr(node->notify_stmt->conditionname)` + `PbStr(node->notify_stmt->payload)` -> `ast::NotifyStmt`.
- **Exhaustive `switch (stmt.kind)` Updates:**
  - `src/binder/binder.cpp` (`BindStatement`): add `LISTEN`, `UNLISTEN`, `NOTIFY` to the direct-session-utility arm returning `FEATURE_NOT_SUPPORTED` (alongside `SET_GUC` / `SHOW_GUC`).
  - `src/server/mdl_extractor.cpp` (`WalkStatement`): add `LISTEN`, `UNLISTEN`, `NOTIFY` to the zero-MDL arm (alongside `SET_GUC` / `SHOW_GUC` / `VACUUM`).

### 4.2 Session Execution & Extended Query (`src/server/session.cpp`, `src/server/session_extended.cpp`)
- **Simple Query & Direct Dispatch (`Session::ExecuteStatement`):**
  - `LISTEN`: validates channel, calls `notify_state_.StageOrApplyListen(ch)`, returns `command_tag = "LISTEN"`.
  - `UNLISTEN`: if `!unlisten_all`, validates channel; calls `notify_state_.StageOrApplyUnlisten(ch, unlisten_all)`, returns `command_tag = "UNLISTEN"`.
  - `NOTIFY`: validates channel & payload, calls `notify_state_.StageOrApplyNotify(ch, payload)`, returns `command_tag = "NOTIFY"`.
  - Permitted in `READ ONLY` transactions; rejected with `25P02` in `FAILED_TXN`.
- **Extended Query (`src/server/session_extended.cpp`):**
  - Add `StmtKind::LISTEN`, `StmtKind::UNLISTEN`, `StmtKind::NOTIFY` to the direct-execution bypass allowlist in `Session::Parse` (alongside `SET_GUC`, `SHOW_GUC`, `ALTER_TABLE`, `CREATE_TABLE_AS`). `DescribeStatement`/`DescribePortal` return `returns_rows = false` (`NoData 'n'`, 0 params), and `ExecutePortalBatch` routes them cleanly to `Session::ExecuteStatement`.

### 4.3 Built-In SQL Functions (`src/function/`)
1. **Scalar Function `pg_notify(channel TEXT, payload TEXT) -> TEXT`** (`src/function/builtins/pg_catalog.cpp`):
   - Registered with `FunctionVolatility::VOLATILE`, `min_args = 2`, `max_args = 2`, using `RunVolatileRowLoop<&EvalPgNotifyRow>` (matching `pg_sleep` so `all_const` chunks still evaluate row-by-row and optimizer never constant-folds it).
   - Return value: `LogicalType{TypeId::TEXT}` with empty string `""` (`dst->SetText(out_idx, "")`, matching `EvalPgSleep`).
   - Argument validation per row:
     - `channel` is `NULL` or fails `ValidateNotifyChannel` -> `Status::Error(SqlState::INVALID_PARAMETER_VALUE, ...)`.
     - `payload` is `NULL` -> coerced to `""` (matching PostgreSQL).
     - `payload` fails `ValidateNotifyPayload` -> `Status::Error(SqlState::INVALID_PARAMETER_VALUE, ...)`.
   - Stages via `ctx->notify_state->StageNotify(ch, payload)` (no-op if `ctx == nullptr || ctx->notify_state == nullptr` in standalone unit tests).
2. **Table-Valued Function `pg_listening_channels() -> (pg_listening_channels TEXT)`** (`src/function/builtins/table.cpp`):
   - Registered with `min_args = 0`, `max_args = 0`.
   - In `InitPgListeningChannels`, snapshots sorted committed channels from `ctx->notify_state->ListeningChannels()` (empty vector if `ctx == nullptr || ctx->notify_state == nullptr`) and streams them in standard `DataChunk` batches via `SELECT * FROM pg_listening_channels()`.

### 4.4 Virtual Observability Table (`pg_catalog.rocksql_notify_stats`)
- Registered in `src/catalog/pg_catalog/live_tables.cpp` via `EngineTelemetryProvider::GetNotifyStats()` (1 summary row; guards `if (!catalog || catalog.telemetry_provider() == nullptr) return rows;` for `VirtualCatalogTest`).
- Added to `IsLockFreeTableRef` (`src/server/session.cpp`) alongside `rocksql_log_stats` and `rocksql_flight_recorder`.
- Columns (`INT8` each): `active_listeners`, `active_channels`, `total_subscriptions`, `pending_notifications`, `pending_bytes`, `total_published`, `total_delivered`, `total_dropped`.

---

## 5. Wire Protocol & Zero-Byte Idle Async Push (`src/server/wire/`)

### 5.1 PG v3 `'A'` `NotificationResponse` & `WaitReadable()`
Add to `src/server/wire/pg_wire_async.hpp` & `src/server/wire/pg_wire.cpp`:
- **Frame Appender:**
  ```cpp
  void AppendNotificationResponse(BufferedAsyncStream& stream,
                                  uint32_t sender_pid,
                                  std::string_view channel,
                                  std::string_view payload);
  ```
  Encodes `[char 'A'][uint32 len][int32 sender_pid][cstring channel][cstring payload]` directly into `stream.write_buf()`.
- **Zero-Byte Readiness Wait (`BufferedAsyncStream::WaitReadable()`):**
  ```cpp
  enum class WaitReadableStatus : uint8_t { READY, CANCELLED, ERROR };
  [[nodiscard]] asio::awaitable<WaitReadableStatus> WaitReadable();
  ```
  Implemented via `stream_->async_wait(asio::socket_base::wait_read, kAsTuple)`:
  - Returns `READY` if `HasBufferedInput()` is already true or `ec == 0` (client bytes or EOF are ready in the kernel buffer — **zero bytes consumed**).
  - Returns `CANCELLED` strictly when `ec == asio::error::operation_aborted`.
  - Returns `ERROR` on any other socket error.

### 5.2 Delivery Rules & Exact Flush Points in `PgConnection`
1. **Single Centralized `ReadyForQuery` Helper (All 10 Call Sites):**
   Add `AppendNotificationsAndReadyForQuery(char txn_status)` and `SendNotificationsAndReadyForQuery(char txn_status)` on `PgConnection` and route all 10 `ReadyForQuery` sites (`EmitSimpleErrorAndReady`, all 6 sites in `ExecuteFusedBindExecuteSync`, `Handle(SyncMsg)`, and both sites in `Handle(SimpleQueryMsg)`) through them:
   - Whenever `txn_status == 'I'` (`Session::TxnState::IDLE`), drain `session_->DrainPendingNotifications()` and append `'A'` frames to `stream_->write_buf()` **strictly before** `AppendReadyForQuery(*stream_, 'I')`.
   - Never emit `'A'` frames when `txn_status != 'I'` (`'T'` or `'E'`).
2. **Zero-Polling Idle Connection Async Push (Zero Risk of Mid-Frame Tearing):**
   - On connection startup (right alongside `SetTerminateCallback`), register the notify wakeup hook:
     ```cpp
     auto mailbox = conn.session_->notify_state().mailbox();
     conn.session_->notify_state().SetWakeupCallback(
         [exec, weak_stream, idle_state, mailbox]() {
           asio::post(exec, [weak_stream, idle_state, mailbox]() noexcept {
             if (idle_state->closed || !idle_state->waiting_for_notify ||
                 !mailbox->HasPending()) {
               return;
             }
             if (auto s = weak_stream.lock()) {
               idle_state->woken_for_notify = true;
               s->CancelSocket();
             }
           });
         });
     ```
   - Inside `PgConnection::Serve`'s main loop, strictly **before** entering `ReadMessage(*conn.stream_)`:
     - When `conn.session_->txn_state() == Session::TxnState::IDLE && !conn.stream_->HasBufferedInput()`:
       1. Drain & flush any already-pending `'A'` frames immediately.
       2. Arm `idle_state->woken_for_notify = false; idle_state->waiting_for_notify = true;`.
       3. Re-check `if (conn.session_->HasPendingNotifications())`: disarm `waiting_for_notify = false`, drain & flush `'A'` frames, `continue`. (Closes the single-threaded `io_exec` race window completely!)
       4. `const auto wait_st = co_await conn.stream_->WaitReadable();` (consumes **0 bytes** from the socket!)
       5. Disarm `idle_state->waiting_for_notify = false;`.
       6. Check priority wake reasons (`stop_requested` -> `IsTerminated()` -> `idle_state->timed_out`).
       7. If `wait_st == WaitReadableStatus::CANCELLED && idle_state->woken_for_notify`:
          drain & flush all pending `'A'` frames (`if (!flush.ok()) break;`) and `continue`!
       8. If `wait_st == WaitReadableStatus::ERROR`: disconnect (`io_error`) and `break`.
       9. Otherwise (`wait_st == WaitReadableStatus::READY`), fall straight into `co_await wire_async::ReadMessage(*conn.stream_)` — **`waiting_for_notify` is `false` for the ENTIRE duration of `ReadMessage()` and `ReadOversizedMessageBody()`**, making mid-frame cancellation and disconnect spin structurally impossible!
   - When `txn_state() != IDLE` (`IN_TXN` / `FAILED_TXN`): skip `WaitReadable()` and go straight into `ReadMessage()` with the existing lazy `idle_in_transaction_session_timeout` timer (notifications remain queued until `COMMIT`/`ROLLBACK` returns to `IDLE`).
   - **Teardown Safety (Both Exit Paths):** Clear `conn.session_->notify_state().ClearWakeupCallback()` AND set `idle_state->closed = true` strictly **before** `session_.reset()` in **both** the normal exit block (`pg_connection.cpp` before `RunControlCleanupOnScheduler`) and the `ScopeExit cleanup_session` backstop!

---

## 6. Verification Plan & Expected Existing-Test Updates

1. **Existing Registry Count Updates:**
   - `tests/unit/function_registry_test.cpp`: update total scalars `144u -> 145u` and user-facing `134u -> 135u`, and add `"pg_notify"` to the `FunctionVolatility::VOLATILE` verification list.
   - `tests/unit/virtual_catalog_test.cpp`: update `pg_catalog` virtual table count `35u -> 36u` (for `rocksql_notify_stats`).
2. **Unit Tests (`tests/unit/notification_broker_test.cpp`):**
   - Channel/payload validation (`empty`, `63B` vs `64B`, `8000B` vs `8001B`, embedded `'\0'`).
   - Multi-channel `LISTEN`/`UNLISTEN`/`UNLISTEN *`, fan-out, callback invocation outside locks, `UnregisterSession` pending-counter reconciliation.
   - `drop-oldest` slow-listener overflow isolation (message cap & byte cap) verifying `total_dropped` and zero impact on healthy sibling listeners.
   - Multi-threaded concurrent `PublishBatch` + `ApplyListenOps` + `UnregisterSession` stress test.
   - `SessionNotifyState` nested savepoints, deduplication preserving first-occurrence order, statement rollback, and concurrent `StageNotify` safety.
3. **Integration Tests (`tests/integration/listen_notify_integration_test.cpp`):**
   - `LISTEN`, `UNLISTEN`, `UNLISTEN *`, `NOTIFY`, `pg_notify()`, `SELECT * FROM pg_listening_channels()`, `pg_catalog.rocksql_notify_stats`.
   - Full transactional matrix: `BEGIN; LISTEN; ROLLBACK`, `BEGIN; LISTEN; SAVEPOINT; UNLISTEN; ROLLBACK TO; COMMIT`, `BEGIN; NOTIFY 'a'; SAVEPOINT; NOTIFY 'b'; ROLLBACK TO; COMMIT`, same-txn deduplication, `COMMIT AND CHAIN` / `ROLLBACK AND CHAIN`, `BEGIN READ ONLY; NOTIFY; COMMIT`, failed-statement rollback (`SELECT pg_notify('ch', id::text), 1/0 FROM t`), `EXPLAIN ANALYZE SELECT pg_notify(...)`, parallel scan `SELECT pg_notify(...) FROM big_table`, self-notification, and MVCC commit-visibility ordering.
   - Extended query (`Parse`/`Bind`/`Describe`/`Execute`) for `LISTEN`/`UNLISTEN`/`NOTIFY` and parameterized `SELECT pg_notify($1, $2)`.
4. **Wire Protocol Unit Tests (`tests/unit/asio_server_test.cpp`):**
   - Socketpair async push: idle listener receives `'A'` immediately without sending any client bytes; in-transaction listener receives `'A'` strictly upon `COMMIT` before `ReadyForQuery('I')`; oversized `> 8 KiB` client frame arriving concurrently with notifications completes intact with zero torn bytes.
5. **Live Ecosystem E2E (`tests/e2e/test_pg_ecosystem.py`):**
   - Dual-connection `psycopg3` (`conn.notifies(timeout=...)`) verifying real-time async notification push on idle connection, transactional commit/rollback isolation, parameterized `pg_notify(%t, %t)`, `pg_listening_channels()`, `rocksql_notify_stats`, and `psql` async notification output.
6. **Interactive Demo (`examples/11_listen_notify_pubsub.py` + `examples/README.md`):**
   - Zero-dependency Python 3 dual-connection showcase demonstrating real-time `LISTEN / NOTIFY` + `FOR UPDATE SKIP LOCKED` reactive worker queue.
