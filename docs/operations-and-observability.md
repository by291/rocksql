# Operations, Configuration, GUCs & Observability

This guide covers server startup configuration (CLI flags, environment variables, and INI/TOML config files), all 49 runtime GUCs, `pg_catalog` live observability views, and operational recipes.

---

## 1. Standalone Server vs. Embedded Defaults

Standalone `rocksql-server` (`ParseServerConfig` in `src/server/cli_config.cpp`) applies **safe out-of-the-box HTAP governance defaults** automatically, whereas embedded C++ `DbConfig{}` keeps background/throttling knobs off (`0`) so unit tests remain deterministic:

| Setting | Standalone `rocksql-server` Default | Embedded `DbConfig{}` Default |
| :--- | :--- | :--- |
| `--total-memory-budget` | `clamp(host_RAM / 2, 512 MiB, 144 GiB)` (disabled if manual sub-budget flag is set) | `0` (independent knobs) |
| `--idle-in-transaction-timeout-ms` | `300000` (5 min) | `0` (disabled) |
| `--rocksdb-rate-limit-bytes-per-sec` | `100 MiB/s` | `0` (unthrottled) |
| `--temp-file-limit` | `4 GiB` | `0` (unlimited) |
| `--auto-analyze-interval-ms` | `5000` ms | `0` (disabled) |

---

## 2. CLI Flags, Environment Variables & Config Files

`rocksql-server` accepts options via CLI flags, `ROCKSQL_*` environment variables, or `--config <file.toml|file.ini>` (CLI overrides env overrides config file). Byte-size options accept IEC/SI suffixes (`64KiB`, `16MiB`, `4GiB`, etc.).

### Network, Storage & Logging

| CLI Flag | Environment Variable | Default | Range / Values | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--config` | — | *(none)* | file path | INI/TOML configuration file |
| `--host` | `ROCKSQL_HOST` | `127.0.0.1` | IP / hostname | TCP bind address |
| `--port` | `ROCKSQL_PORT` | `15432` | `0..65535` | PostgreSQL v3 TCP listen port |
| `--data-dir` | `ROCKSQL_DATA_DIR` | `./rocksql_data` | directory path | RocksDB & columnar data directory |
| `--sync-wal` | `ROCKSQL_SYNC_WAL` | `true` | `true \| false` | `fsync` WAL on commit |
| `--log-level` | `ROCKSQL_LOG_LEVEL` | `info` | `trace\|debug\|info\|warn\|error\|off` | Structured log verbosity |
| `--log-file` | `ROCKSQL_LOG_FILE` | *(empty = stderr)* | file path | Rotating log file (50 MiB x 5) + stderr |
| `--slow-query-ms` | `ROCKSQL_SLOW_QUERY_MS` | `200` | `>= 0` (`0` disables) | Slow-query warning threshold (ms) |

### Concurrency, Timeouts & Locking

| CLI Flag | Environment Variable | Default | Range | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--worker-threads` | `ROCKSQL_WORKER_THREADS` | `0` (`max(4, hw)`) | `>= 0` | Compute core concurrency |
| `--max-worker-threads` | `ROCKSQL_MAX_WORKER_THREADS` | `0` (`max(cores*8, 64)`) | `0..4096` | Max OS threads incl. blocking compensation |
| `--olap-max-cores` | `ROCKSQL_OLAP_MAX_CORES` | `0` (`max(1, cores/2)`) | `0..64` | Hard core cap for `L2_OLAP`, `AUTO-ANALYZE`, parallel fanout |
| `--max-connections` | `ROCKSQL_MAX_CONNECTIONS` | `1024` | `>= 0` (`0` unlimited) | Max concurrent TCP connections |
| `--max-parallel-workers-per-gather` | `ROCKSQL_MAX_PARALLEL_WORKERS_PER_GATHER` | `2` | `0..64` | Default session parallel worker cap |
| `--statement-timeout-ms` | `ROCKSQL_STATEMENT_TIMEOUT_MS` | `0` | `0..INT32_MAX` | Default per-statement timeout (ms) |
| `--idle-in-transaction-timeout-ms` | `ROCKSQL_IDLE_IN_TRANSACTION_TIMEOUT_MS` | `300000` | `0..INT32_MAX` | Default idle-in-txn timeout (ms) |
| `--lock-timeout-ms` | `ROCKSQL_LOCK_TIMEOUT_MS` | `0` | `0..INT32_MAX` | Default lock wait timeout (ms) |
| `--lock-escalation-threshold` | `ROCKSQL_LOCK_ESCALATION_THRESHOLD` | `5000` | `0..10000000` | Row locks per `(txn, table)` before non-blocking escalation (`0` disables) |

### Memory, Spill & Storage Governance

| CLI Flag | Environment Variable | Default | Range | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--total-memory-budget` | `ROCKSQL_TOTAL_MEMORY_BUDGET` | `RAM/2` (`512MiB..144GiB`) | `0` or `32MiB..144GiB` | Unified memory budget coordinating RocksDB & query memory |
| `--work-mem` | `ROCKSQL_WORK_MEM` | `4MiB` | `64KiB..1GiB` | Default per-operator `work_mem` |
| `--max-query-memory` | `ROCKSQL_MAX_QUERY_MEMORY` | `0` (derived when budget set) | `0..64GiB` | Instance-wide query memory ceiling |
| `--block-cache-bytes` | `ROCKSQL_BLOCK_CACHE_BYTES` | `128MiB` (derived when budget set) | `0` or `1MiB..64GiB` | RocksDB shared LRU block cache |
| `--rocksdb-write-buffer-bytes` | `ROCKSQL_ROCKSDB_WRITE_BUFFER_BYTES` | `64MiB` (derived when budget set) | `0` or `4MiB..16GiB` | Independent RocksDB `WriteBufferManager` |
| `--rocksdb-background-jobs` | `ROCKSQL_ROCKSDB_BACKGROUND_JOBS` | `0` (`clamp(hw, 4, 8)`) | `0..64` | RocksDB background flush/compaction jobs |
| `--rocksdb-rate-limit-bytes-per-sec` | `ROCKSQL_ROCKSDB_RATE_LIMIT_BYTES_PER_SEC` | `100MiB` | `0..10GiB` | RocksDB background write rate limit |
| `--spill-compression` | `ROCKSQL_SPILL_COMPRESSION` | `lz4` | `lz4\|zstd\|none\|off` | Default spill stream compression |
| `--temp-file-limit` | `ROCKSQL_TEMP_FILE_LIMIT` | `4GiB` | `0..1TiB` | Cumulative spill disk quota (`53100`) |
| `--spill-io-limit-bytes-per-sec` | `ROCKSQL_SPILL_IO_LIMIT_BYTES_PER_SEC` | `0` (unlimited) | `0..10GiB` | Spill write rate limit (bytes/s) |

### Transactions, Group Commit, GC & Auto-Analyze

| CLI Flag | Environment Variable | Default | Range | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--group-commit-delay-us` | `ROCKSQL_GROUP_COMMIT_DELAY_US` | `0` | `0..1000000` | Optional leader batching wait (us) |
| `--group-commit-max-batch-size` | `ROCKSQL_GROUP_COMMIT_MAX_BATCH_SIZE` | `64` | `1..10000` | Max txns per coalesced WriteBatch |
| `--group-commit-max-batch-bytes` | `ROCKSQL_GROUP_COMMIT_MAX_BATCH_BYTES` | `4MiB` | `1B..1GiB` | Soft byte cap per coalesced WriteBatch |
| `--txn-buffer-spill-bytes` | `ROCKSQL_TXN_BUFFER_SPILL_BYTES` | `16MiB` | `0..1GiB` | Per-txn write buffer spill threshold |
| `--txn-max-write-bytes` | `ROCKSQL_TXN_MAX_WRITE_BYTES` | `0` (unlimited) | `0..64GiB` | Optional hard per-txn payload cap (`53400`) |
| `--txn-commit-chunk-bytes` | `ROCKSQL_TXN_COMMIT_CHUNK_BYTES` | `16MiB` | `64KiB..1GiB` | Per-chunk WriteBatch cap for large streaming commits |
| `--gc-interval-ms` | `ROCKSQL_GC_INTERVAL_MS` | `30000` | `>= 0` (`0` disables) | Background MVCC GC interval (ms) |
| `--auto-analyze-interval-ms` | `ROCKSQL_AUTO_ANALYZE_INTERVAL_MS` | `5000` | `0..3600000` | Background `AUTO-ANALYZE` poll interval (ms) |
| `--auto-analyze-threshold` | `ROCKSQL_AUTO_ANALYZE_THRESHOLD` | `50` | `1..100000000` | Min committed mutations before `AUTO-ANALYZE` |
| `--auto-analyze-scale-factor` | `ROCKSQL_AUTO_ANALYZE_SCALE_FACTOR` | `0.1` | `0.0..10.0` | Table row fraction added to threshold |
| `--enable-runtime-filter` | `ROCKSQL_ENABLE_RUNTIME_FILTER` | `true` | `true \| false` | Default session `enable_runtime_filter` |

---

## 3. Session & System GUCs (`SET` / `SET LOCAL` / `SHOW` / `RESET`)

RockSQL registers **49 GUC parameters** (`src/server/guc_registry.cpp`):

### Writable `USERSET` Parameters (30 + `"time zone"` alias)
- **Timeouts**: `statement_timeout`, `idle_in_transaction_session_timeout`, `lock_timeout` (PostgreSQL duration syntax: `500ms`, `5s`, `1min`, `0`)
- **Memory & Parallelism**: `work_mem` (`64kB..1GB`, default `4MB`), `max_parallel_workers_per_gather` (`0..64`, default `2`)
- **Optimizer Plan Toggles**: `enable_seqscan`, `enable_columnar_scan`, `enable_indexscan`, `enable_hashjoin`, `enable_mergejoin`, `enable_nestloop`, `enable_inlj`, `enable_runtime_filter`, `enable_eager_aggregation`, `enable_partitioned_topn`, `enable_cost_based_cte`, `enable_multi_index_scan`, `enable_extended_stats`, `enable_exponential_backoff`
- **Execution & Caching**: `enable_aqe`, `enable_psp_cache`, `plan_cache_mode` (`auto` | `force_generic_plan` | `force_custom_plan`), `spill_compression` (`lz4` | `zstd` | `none`), `enable_spill_compression` (`on` | `off`)
- **Cost Weights**: `seq_page_cost`, `random_page_cost`, `parallel_setup_cost`, `parallel_tuple_cost`
- **Session Context**: `application_name`, `search_path`, `timezone` (alias `time zone`)

### Startup Read-Only `POSTMASTER_RO` Parameters (12)
Inspectable via `SHOW <name>` (reject `SET` with `55P02`):
`total_memory_budget`, `max_query_memory`, `block_cache_bytes`, `rocksdb_write_buffer_bytes`, `rocksdb_max_background_jobs`, `rocksdb_rate_limit_bytes_per_sec`, `temp_file_limit`, `spill_io_limit_bytes_per_sec`, `gc_interval_ms`, `auto_analyze_interval_ms`, `worker_threads`, `olap_max_cores`.

### Internal Read-Only `INTERNAL_RO` Parameters (7)
`server_version`, `transaction_isolation`, `transaction_read_only`, `transaction_deferrable`, `default_transaction_isolation`, `default_transaction_read_only`, `default_transaction_deferrable`.

---

## 4. `pg_catalog` & Live Observability Views

RockSQL exposes standard PostgreSQL metadata views (`pg_namespace`, `pg_type`, `pg_class`, `pg_attribute`, `pg_index`, `pg_attrdef`, `pg_constraint`, `pg_views`, `pg_statistic_ext`, `pg_stats_ext`, `pg_am`, `pg_collation`, `pg_roles`, `pg_stat_activity`, `pg_locks`) alongside **5 live HTAP telemetry views** under `pg_catalog`:

### `pg_catalog.rocksql_memory_pools`
Per-tier memory utilization across `ROOT`, `OLTP_SHIELDED`, `OLAP_SPILLABLE`, `NON_SPILLABLE`, `TXN_WRITE`, and `COLUMNAR_CACHE`:
- Columns: `pool_name`, `used_bytes`, `peak_bytes`, `limit_bytes`, `active_spillable_groups`, `elastic_block_cache_bytes`

### `pg_catalog.rocksql_storage_stats`
Live RocksDB cache, write-buffer, stall, and MVCC watermark telemetry:
- Columns: `block_cache_capacity_bytes`, `block_cache_min_bytes`, `block_cache_max_bytes`, `block_cache_usage_bytes`, `block_cache_hits`, `block_cache_misses`, `write_buffer_capacity_bytes`, `write_buffer_usage_bytes`, `l0_file_count`, `pending_compaction_bytes`, `is_write_stopped`, `delayed_write_rate_bps`, `total_sst_bytes`, `current_ts`, `oldest_active_read_ts`, `full_history_ts_low`, `pending_deferred_drops`

### `pg_catalog.rocksql_spill_stats`
Live `SpillEngine` block, disk quota, compression ratio, and rate-limiter telemetry:
- Columns: `active_blocks`, `resident_blocks`, `pinned_blocks`, `resident_bytes`, `live_disk_bytes`, `max_disk_bytes`, `total_spilled_bytes_disk`, `total_spilled_bytes_raw`, `eviction_count`, `reload_count`, `active_stream_files`, `active_sorted_files`, `write_rate_limit_bps`

### `pg_catalog.rocksql_scheduler_stats`
Live `CooperativeScheduler` 4-tier MLFQ queue depths, thread counts, demotions, and cooperative yields:
- Columns: `compute_cores`, `olap_max_cores`, `interactive_max_cores`, `max_threads`, `active_compute_threads`, `active_l1_threads`, `active_l2_threads`, `blocked_threads`, `live_os_threads`, `peak_os_threads`, `l0_control_queued`, `l0_oltp_queued`, `l1_queued`, `l2_queued`, `demotions_l0_to_l1`, `demotions_l1_to_l2`, `cooperative_yields`, `rejected_submissions`, `gc_thread_running`, `auto_analyze_thread_running`

### `pg_catalog.rocksql_columnar_replicas`
Per-table native PAX columnar replica health, lag, compression, and compaction state (18 columns):
- Columns: `table_id`, `schema_name`, `table_name`, `replica_id`, `state`, `compression`, `row_group_target_rows`, `applied_ts`, `visible_ts`, `lag_ts`, `segment_count`, `row_group_count`, `live_rows`, `deleted_rows`, `delta_rows`, `compressed_bytes`, `uncompressed_bytes`, `compaction_count`

---

## 5. Diagnostic SQL Recipes

```sql
-- 1. Check active sessions, workload tiers, and running queries
SELECT pid, application_name, state, workload_tier, query
FROM pg_stat_activity;

-- 2. Inspect memory pool pressure and elastic BlockCache size
SELECT pool_name,
       used_bytes / 1048576 AS used_mb,
       peak_bytes / 1048576 AS peak_mb,
       limit_bytes / 1048576 AS limit_mb,
       active_spillable_groups,
       elastic_block_cache_bytes / 1048576 AS block_cache_mb
FROM pg_catalog.rocksql_memory_pools;

-- 3. Monitor PAX columnar replica lag, compression ratio, and delete density
SELECT schema_name || '.' || table_name AS relation,
       state, compression, lag_ts, segment_count,
       live_rows, deleted_rows, delta_rows,
       compressed_bytes, uncompressed_bytes, compaction_count
FROM pg_catalog.rocksql_columnar_replicas;

-- 4. Inspect MVCC watermark lag and RocksDB health
SELECT current_ts, oldest_active_read_ts, full_history_ts_low,
       l0_file_count, is_write_stopped, pending_deferred_drops
FROM pg_catalog.rocksql_storage_stats;

-- 5. Cancel a runaway query by backend PID
SELECT pg_cancel_backend(1002);
```
