# Observability

RockSQL separates operational visibility into **three distinct, non-overlapping observability planes** so high-frequency metrics never spam logs, discrete state transitions and errors are always captured cleanly, and rare multi-threaded incidents can be reconstructed post-mortem without reproducing under `EXPLAIN ANALYZE`:

1. **Pull-Based Live Metrics (`pg_catalog` & 17 `rocksql_*` views)**: Zero-spam atomic snapshots for memory, storage, spilling, scheduling, three-mode columnar/PAX encodings, continuous aggregates, KV engine, all 5 sidecars, pub/sub, COPY, and logging health.
2. **Push-Based Structured Event Logging (`src/common/obs/logging.{hpp,cpp}`)**: Component-scoped, dual-track (`async` + emergency `sync` bypass), correlation-tagged (`conn_id`, `txn_id`, `qid`, `tier`) logs with RocksDB diagnostics bridging and runtime GUC tunability.
3. **Always-On In-Memory Flight Recorder (`src/common/obs/flight_recorder.{hpp,cpp}`)**: 2 MiB lock-free 16-shard ring buffer capturing fine-grained internal engine causality at ~10–15 ns per event, auto-dumped on `CRITICAL` and inspectable via lock-free SQL.

Related documentation:
- [Server Configuration](./configuration.md)
- [Operational Runbooks](./runbooks.md)
- [Performance Profiling](../development/profiling.md)
- [Transactional Catalog](../storage/catalog.md)

---

## 1. Structured Logging Infrastructure (`src/common/obs/logging.{hpp,cpp}`)

All engine logs flow through `RSQL_LOG*` macros in `src/common/obs/logging.hpp`. `spdlog::spdlog` is linked strictly `PRIVATE` on `rocksql_common` and `<spdlog/...>` is confined exclusively to `src/common/obs/logging.cpp` (enforced by `scripts/check_layer_deps.py` third-party confinement).

### 1.1 Components, Macros & Zero-Overhead Filtering

Nine fixed `LogComp` components map to an atomic per-component level table (`std::atomic<uint8_t>`):
`OPS`, `AUDIT`, `SQL`, `STORAGE`, `TXN`, `COLUMNAR`, `GOVERNANCE`, `EXEC`, `OPTIMIZER`.

- **Inline Fast-Path Guard**: `RSQL_LOG(comp, level, event, KV(...)...)` checks an inline `memory_order_relaxed` atomic level comparison first — disabled logs pay `< 1 ns` and never evaluate arguments or allocate strings.
- **Built-In Lock-Free Rate Limiting**: `RSQL_LOG_EVERY_N_MS(comp, level, interval_ms, ...)` and `RSQL_LOG_ONCE(...)` maintain per-callsite atomic timestamps + `suppressed` counters to prevent hot-loop log storms.
- **No-Silent-Swallow Contract**: Best-effort cleanup and teardown paths use `LogIfError(comp, level, event, status)` rather than `(void)FallibleCall()`.
- **Never Log Under Core Mutexes**: Engine code captures diagnostic fields into stack locals under lock, releases the mutex, and emits `RSQL_LOG*` strictly outside locks.

### 1.2 Correlation Context (`ScopedLogContext`)

`thread_local LogContext` (`conn_id`, `txn_id`, `query_id`, `workload_tier`) attaches automatically via RAII `ScopedLogContext` at `Session` execution entry points and propagates across `CooperativeScheduler` worker hops so deep subsystems (`LockManager`, `SpillEngine`, `RootMemoryPool`, `HashJoinSpill`, sidecar scans) emit `conn_id=... txn_id=... qid=...` without threading context through 20 call frames.

### 1.3 Dual-Track Pipeline, Encoding & Unified SQLSTATE Classification

- **Dual-Track Pipeline**:
  - **Standalone server (`log_async = true`)**: `TRACE..WARN` records dispatch through a bounded 8,192-message `overrun_oldest` async queue with `flush_every(2s)` (never backpressuring Asio reactors or `L0_OLTP` commits; tracking drops in `rocksql_log_stats.dropped_messages`).
  - **Emergency Sync Bypass**: `ERROR` and `CRITICAL` records write synchronously and flush immediately so fail-stop or pre-crash diagnostics survive `SIGKILL` / `abort()`.
  - **Embedded / Test Mode (`DbConfig{}`)**: Lightweight synchronous default spawning zero extra threads, paired with `ScopedLogCapture` for deterministic regression testing.
- **Safe Framing & Formats**: `QuoteLogValue()` escapes `\`, `"`, control bytes, and `\r\n\t` with UTF-8-safe truncation. Supports `--log-format=text` (single-line logfmt) and `--log-format=json` (RFC 8259 NDJSON with zero ANSI escapes).
- **Unified `SqlStateLogLevel(SqlState)` (`src/common/base/status.hpp`)**: Exhaustive `-Wswitch`-checked mapping:
  - `ERROR`: internal invariant / corruption (`XX000`, etc.).
  - `WARN`: operational contention, timeouts, and resource limits (`40001`, `40P01`, `53100`, `53200`, `53300`, `53400`, `55P03`, `57014`, `57P01`, `25P03`, `08P01`, `2200H`).
  - `DEBUG`: routine user/syntax/constraint errors.
- **RocksDB Bridge (`src/storage/rocks_engine.cpp`)**: `TeeRocksLogger` bridges RocksDB `WARN`/`ERROR`/`FATAL` messages into `LogComp::STORAGE`, and `RocksEventListener` bridges `OnStallConditionsChanged`, `OnBackgroundError`, `OnErrorRecoveryCompleted`, `OnFlushCompleted`, and `OnCompactionCompleted`.
- **Active-Only Periodic `health_summary`**: In standalone mode (`--health-log-interval-ms`, default `60000` ms), `Database::EmitHealthSummaryNow()` emits one `OPS INFO health_summary` snapshot whenever commits, spills, drops, yields, or any backlog changed, and stays silent when idle and healthy.
- **`SIGHUP` Log Reopen (`src/main.cpp`)**: `BlockShutdownSignals()` runs strictly before `InitLogging()` so async logger threads inherit blocked `SIGHUP`/`SIGINT`/`SIGTERM`; receiving `SIGHUP` invokes `ReopenLogFile()` in place while preserving live `rocksql.log_*` levels and monotonic `dropped_messages`.

---

## 2. Always-On Lock-Free Flight Recorder (`src/common/obs/flight_recorder.{hpp,cpp}`)

RockSQL maintains an always-on **2 MiB** sharded ring buffer (`16` shards × `2,048` slots × `64 B` cache-line-aligned atomic `FlightSlot`) with **zero `thread_local` variables** and **zero locks** (~10–15 ns write cost, 100% TSan-clean):

- **Seqlock-Style Atomic Protocol**: All 8 64-bit words of every `FlightSlot` are `std::atomic<uint64_t>` using per-shard `write_seq` and odd/even `seq` release/acquire bracketing (`0` = empty, odd = writing, even = committed). `SnapshotFlightRecorder(max_events)` reads consistent slots lock-free and sorts newest-first by `(ts_ns, shard_id, local_seq)`.
- **Captured Transitions (`FlightEvent`)**:
  - `OPS`: `DB_OPEN`, `DB_CLOSE`, `LOG_REOPEN`
  - `TXN`: `WAL_SYNC_POISONED`, `WAL_SYNC_SLOW`, `DEADLOCK_DETECTED`, `LOCK_TIMEOUT`, `LOCK_ESCALATED`, `SSI_ABORT`, `CHANGE_STREAM_RESYNC`
  - `STORAGE`: `ROCKSDB_STALL`, `ROCKSDB_BG_ERROR`, `SPILL_QUOTA_EXCEEDED`
  - `GOVERNANCE`: `MEM_POOL_EXHAUSTED`, `ELASTIC_CACHE_RESIZED`, `SCHED_QUEUE_FULL`
  - `COLUMNAR`: `COL_REPLICA_ACTIVATED`, `COL_RESYNC_REBUILD`, `COL_COMPACT_COMPLETE`, `COL_SCAN_FALLBACK`
  - `EXEC`: `AQE_EMPTY_BUILD_SKIP`, `AQE_INLJ_TO_HJ`, `AQE_DOP_ADJUST`, `PARALLEL_GATHER_FALLBACK`, `OP_SPILL_START`, `HJ_SKEW_SLICE`, `SORT_MULTIPASS_COMPACT`, `DAG_CYCLE_DETECTED`
  - `OPTIMIZER`: `DPHYP_BUDGET_EXCEEDED`, `JOIN_GOO_FALLBACK`, `JOIN_AST_FALLBACK`, `OPT_NON_CONVERGE`, `PSP_VARIANT_EVICT`, `PLAN_CACHE_INVALIDATE`
- **`CRITICAL` Auto-Dump**: Any `LogLevel::CRITICAL` record automatically flushes up to 64 newest Flight Recorder events (`flight_recorder_dump_begin` / `flight_recorder_event` / `flight_recorder_dump_end`) synchronously via the emergency track with re-entrancy protection.
- **Lock-Free SQL Inspection**: Both scalar `SELECT rocksql_dump_diagnostics([max_events])` (returns `TEXT`; default `100`, range `[1, 4096]`) and `SELECT * FROM pg_catalog.rocksql_flight_recorder` bypass table MDL and `DEFERRABLE` safe-snapshot waits so operators can always pull diagnostics even during lock or DDL pile-ups.

---

## 3. `pg_catalog` & All 44 Virtual Relations (17 `rocksql_*` Views)

`VirtualCatalogRegistry` (`src/catalog/pg_catalog/`) exposes **44 virtual relations**:
- **12 live schema relations** (`pg_live_catalog_tables.cpp`): `pg_namespace` (4), `pg_type` (15), `pg_class` (32), `pg_attribute` (22), `pg_index` (21), `pg_attrdef` (4), `pg_constraint` (21), `pg_views` (4), `pg_sequence` (8), `pg_depend` (7), `pg_inherits` (4), `pg_partitioned_table` (5).
- **21 live runtime & telemetry relations** (`rocksql_telemetry_views.cpp`): **4 `pg_*`** (`pg_stat_activity`, `pg_locks`, `pg_statistic_ext`, `pg_stats_ext`) + **17 `rocksql_*`** views.
- **3 static built-ins** (`static_tables.cpp`): `pg_am` (4 cols, **9 rows**: table AMs `heap`, `pax` + index AMs `btree`, `hnsw`, `bm25`, `trigram`, `graph`, `gin`, `gist`), `pg_collation` (9), `pg_roles` (10).
- **8 empty compatibility views** (`empty_views.cpp`): `pg_tablespace`, `pg_publication`, `pg_publication_namespace`, `pg_publication_rel`, `pg_policy`, `pg_rewrite`, `pg_trigger`, `pg_rules`.

### 3.1 `pg_catalog.pg_stat_activity` (17 Columns)

| Column | Type | Meaning |
| :--- | :--- | :--- |
| `datid` / `datname` | `INT8` / `TEXT` | Database OID (`16384`) and name (`'rocksql'`). |
| `pid` | `INT4` | Unique backend PID (for `pg_cancel_backend` / `pg_terminate_backend`). |
| `usename` / `application_name` / `client_addr` | `TEXT` | Connected user, `application_name` GUC, and remote peer address. |
| `backend_start`, `xact_start`, `query_start`, `state_change` | `TIMESTAMP` | UTC timestamps of session, open txn, query, and last state change. |
| `state` | `TEXT` | `'active'`, `'idle'`, `'idle in transaction'`, `'idle in transaction (aborted)'`. |
| `backend_xid` / `backend_xmin` | `INT8` | Active transaction ID and pinned MVCC snapshot `read_ts`. |
| `query` | `TEXT` | Active or most recent SQL text. |
| `wait_event_type` / `wait_event` | `TEXT` | Live blocking wait state (e.g., `('CPU', 'OlapThrottle')`, `('WAL', 'WalSync')`, `('IPC', 'SafeSnapshot')`, `('Lock', ...)`). |
| `workload_tier` | `TEXT` | Active MLFQ tier (`'L0_TXN_CONTROL'`, `'L0_OLTP'`, `'L1_INTERACTIVE'`, `'L2_OLAP'`). |

### 3.2 `pg_catalog.pg_locks` (8 Columns)

| Column | Type | Meaning |
| :--- | :--- | :--- |
| `locktype` | `TEXT` | `'tuple'`, `'relation'`, or `'object'`. |
| `database` / `relation` | `INT8` | Database OID (`16384`) and `pg_class.oid` (`16384 + table_id`). |
| `transactionid` / `pid` | `INT8` / `INT4` | Owning transaction ID and backend PID (`NULL` for post-commit retained SSI records). |
| `mode` | `TEXT` | `ShareLock`, `ExclusiveLock`, `AccessShareLock`, `RowExclusiveLock`, `ShareUpdateExclusiveLock`, `ShareRowExclusiveLock`, `AccessExclusiveLock`, `SIReadLock`. |
| `granted` / `waitstart` | `BOOLEAN` / `TIMESTAMP` | `true` for held locks; `false` with wait timestamp for blocked waiters. |

### 3.3 `pg_catalog.rocksql_memory_pools` (6 Columns, 10 Rows)

Emits `root`, `oltp_shielded`, `olap_spillable`, `non_spillable`, `txn_write`, `columnar_cache`, `vector_index`, `text_index`, `graph_index`, `spatial_index` (12 `MemoryPoolKind` enums including `QUERY` and `OPERATOR` child scopes):
`pool_name (TEXT)`, `used_bytes (INT8)`, `peak_bytes (INT8)`, `limit_bytes (INT8)`, `active_spillable_groups (INT4)`, `elastic_block_cache_bytes (INT8)`.

### 3.4 `pg_catalog.rocksql_storage_stats` (17 Columns, 1 Row)

`block_cache_capacity_bytes`, `block_cache_min_bytes`, `block_cache_max_bytes`, `block_cache_usage_bytes`, `block_cache_hits`, `block_cache_misses`, `write_buffer_capacity_bytes`, `write_buffer_usage_bytes`, `l0_file_count`, `pending_compaction_bytes`, `is_write_stopped (BOOLEAN)`, `delayed_write_rate_bps`, `total_sst_bytes`, `current_ts`, `oldest_active_read_ts`, `full_history_ts_low`, `pending_deferred_drops` (all others `INT8`).

### 3.5 `pg_catalog.rocksql_spill_stats` (13 Columns, 1 Row)

`active_blocks`, `resident_blocks`, `pinned_blocks`, `resident_bytes`, `live_disk_bytes`, `max_disk_bytes`, `total_spilled_bytes_disk`, `total_spilled_bytes_raw`, `eviction_count`, `reload_count`, `active_stream_files`, `active_sorted_files`, `write_rate_limit_bps` (all `INT8`).

### 3.6 `pg_catalog.rocksql_scheduler_stats` (20 Columns, 1 Row)

`compute_cores (INT4)`, `olap_max_cores (INT4)`, `interactive_max_cores (INT4)`, `max_threads (INT4)`, `active_compute_threads (INT4)`, `active_l1_threads (INT4)`, `active_l2_threads (INT4)`, `blocked_threads (INT4)`, `live_os_threads (INT4)`, `peak_os_threads (INT4)`, `l0_control_queued (INT8)`, `l0_oltp_queued (INT8)`, `l1_queued (INT8)`, `l2_queued (INT8)`, `demotions_l0_to_l1 (INT8)`, `demotions_l1_to_l2 (INT8)`, `cooperative_yields (INT8)`, `rejected_submissions (INT8)`, `gc_thread_running (BOOLEAN)`, `auto_analyze_thread_running (BOOLEAN)`.

### 3.7 Sidecar, Columnar, Time-Series & KV Views

- **`pg_catalog.rocksql_columnar_replicas`** (21 Columns): `table_id`, `schema_name`, `table_name`, `replica_id`, `state`, `compression`, `row_group_target_rows`, `applied_ts`, `visible_ts`, `lag_ts`, `segment_count`, `row_group_count`, `live_rows`, `deleted_rows`, `delta_rows`, `compressed_bytes`, `uncompressed_bytes`, `compaction_count`, `order_by`, `sorted_segments`, `ledger_segments`.
- **`pg_catalog.rocksql_columnar_tables`** (13 Columns): `table_id`, `schema_name`, `table_name`, `parent_table_name`, `columnar_mode`, `storage_tier`, `ledger_segments`, `total_rows`, `pax_disk_bytes`, `patch_rows`, `order_by`, `tier_after`, `retention`.
- **`pg_catalog.rocksql_pax_encoding_stats`** (11 Columns): `table_id`, `schema_name`, `table_name`, `columnar_mode`, `column_name`, `encoding`, `mini_block_count`, `row_count`, `encoded_bytes`, `compressed_bytes`, `compression_ratio`.
- **`pg_catalog.rocksql_continuous_aggregates`** (14 Columns): `schema_name`, `view_name`, `source_table`, `bucket_width`, `realtime`, `is_populated`, `materialized_watermark`, `pending_dirty_ranges`, `refresh_interval_ms`, `refresh_lag_ms`, `last_refresh_commit_ts`, `backing_partitions`, `backing_pax_segments`, `backing_pax_bytes`.
- **`pg_catalog.rocksql_kv_stats`** (16 Columns, 1 Row): `gets`, `get_hits`, `get_misses`, `puts`, `deletes`, `prefix_deletes`, `incrs`, `cas_successes`, `cas_failures`, `scans`, `ttl_expired_reads`, `ttl_compacted_keys`, `direct_plan_hits`, `estimated_keys`, `sst_bytes`, `memtable_bytes`.
- **`pg_catalog.rocksql_vector_indexes`** (21 Columns): `table_id`, `index_id`, `schema_name`, `table_name`, `index_name`, `artifact_id`, `state`, `metric`, `dim`, `m`, `ef_construction`, `applied_ts`, `visible_ts`, `lag_ts`, `live_vectors`, `deleted_vectors`, `delta_vectors`, `graph_bytes`, `compaction_count`, `quantization`, `reload_count`.
- **`pg_catalog.rocksql_text_indexes`** (22 Columns): `table_id`, `index_id`, `schema_name`, `table_name`, `index_name`, `artifact_id`, `state`, `tokenizer`, `k1`, `b`, `weights`, `applied_ts`, `visible_ts`, `lag_ts`, `live_docs`, `deleted_docs`, `delta_docs`, `num_terms`, `segment_bytes`, `compaction_count`, `reload_count`, `access_method`.
- **`pg_catalog.rocksql_graph_indexes`** (21 Columns): `index_id`, `schema_name`, `table_name`, `index_name`, `state`, `key_type`, `directed`, `has_weights`, `has_labels`, `node_count`, `live_edge_count`, `deleted_edge_count`, `delta_edge_count`, `segment_gen`, `resident_bytes`, `applied_ts`, `durable_applied_ts`, `lag_ts`, `evict_count`, `reload_count`, `last_error`.
- **`pg_catalog.rocksql_spatial_indexes`** (19 Columns): `table_id`, `index_id`, `schema_name`, `table_name`, `index_name`, `artifact_id`, `state`, `opclass`, `node_capacity`, `applied_ts`, `visible_ts`, `lag_ts`, `live_items`, `empty_items`, `delta_versions`, `index_bytes`, `uniform_srid`, `compaction_count`, `reload_count`.
  - Graph TVF `FunctionScan` nodes under `EXPLAIN (ANALYZE, BUFFERS)` additionally emit structured counters: `(index=..., visited_nodes=..., expanded_edges=..., csr_hits=..., delta_hits=..., ryow_edges=...)` plus `workers=...`, `fallback=ephemeral_mvcc`, and `ephemeral_bytes=...` when active.

### 3.8 Protocol, Logging & Diagnostics Views (`rocksql_notify_stats`, `rocksql_copy_stats`, `rocksql_log_stats`, `rocksql_flight_recorder`)

- **`pg_catalog.rocksql_notify_stats`** (8 Columns, 1 Row): `active_listeners`, `active_channels`, `total_subscriptions`, `pending_notifications`, `pending_bytes`, `total_published`, `total_delivered`, `total_dropped`.
- **`pg_catalog.rocksql_copy_stats`** (8 Columns, 1 Row): `active_copy_sessions`, `total_copy_in`, `total_copy_out`, `total_rows_imported`, `total_rows_exported`, `total_rows_skipped`, `total_bytes_in`, `total_bytes_out`.
- **`pg_catalog.rocksql_log_stats`** (12 Columns, 1 Row): `global_level`, `format`, `component_levels`, `async_mode`, `async_queue_size`, `dropped_messages`, `emitted_{trace,debug,info,warn,error,critical}`.
- **`pg_catalog.rocksql_flight_recorder`** (11 Columns, Newest-First): `seq (INT8)`, `ts (TIMESTAMP)`, `tid (INT8)`, `comp (TEXT)`, `event (TEXT)`, `conn_id (INT4)`, `txn_id (INT8)`, `query_id (INT8)`, `arg0 (INT8)`, `arg1 (INT8)`, `arg2 (INT8)`.
