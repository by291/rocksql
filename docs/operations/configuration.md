# Server Configuration

This reference covers standalone `rocksql-server` vs. embedded `DbConfig{}` defaults, unified memory budget partitioning, every CLI flag / `ROCKSQL_*` environment variable / TOML config key (**50 flags**: `--config` + 49 `ROCKSQL_*` options), and all **78 runtime GUC parameters** (**79 lookup keys**) registered in `GucRegistry`.

Related documentation:
- [Observability](./observability.md)
- [Operational Runbooks](./runbooks.md)
- [Hierarchical Memory Governance](../runtime/memory-governance.md)
- [Cooperative MLFQ Scheduler](../runtime/scheduler.md)
- [Server Lifecycle](../server/server-lifecycle.md)

---

## 1. Standalone Server vs. Embedded `DbConfig{}` Defaults

Standalone `rocksql-server` (`ParseServerConfig` in `src/server/cli_config.cpp`) enables safe out-of-the-box HTAP governance automatically before applying config-file, environment, and CLI overrides. By contrast, programmatic embedded `DbConfig{}` (`src/common/base/config.hpp`) leaves background/throttling knobs at `0` so C++ tests remain deterministic:

| Parameter | Standalone `rocksql-server` Default | Embedded `DbConfig{}` Default | Rationale |
| :--- | :--- | :--- | :--- |
| `--total-memory-budget` | `clamp(host_RAM / 2, 512 MiB, 144 GiB)` (`512 MiB` if host RAM undetectable) | `0` (independent knobs) | Prevents OOM out of the box while coordinating RocksDB BlockCache + WBM + query RAM. |
| `--idle-in-transaction-timeout-ms` | `300000` (5 min) | `0` (disabled) | Protects MVCC GC (`full_history_ts_low`) and SSI history from abandoned client transactions. |
| `--rocksdb-rate-limit-bytes-per-sec` | `104857600` (`100 MiB/s`) | `0` (unthrottled) | Bounds RocksDB background flush/compaction disk bandwidth so OLTP tail latency stays flat. |
| `--temp-file-limit` | `4294967296` (`4 GiB`) | `0` (unlimited) | Caps cumulative spill files under `<data_dir>/tmp` across queries and large transactions (`53100`). |
| `--auto-analyze-interval-ms` | `5000` ms | `0` (disabled) | Keeps CBO table/column/extended statistics fresh automatically in production servers. |
| `--partition-maintenance-interval-ms` | `10000` ms | `0` (disabled) | Drives `PartitionLifecycleManager` auto-interval creation and O(1) TTL drops. |
| `--append-only-maintenance-interval-ms` | `1000` ms | `0` (disabled) | Drives `AppendOnlyStorageManager` `S_stage` flushes and `.pax` compaction. |
| `--cagg-refresh-interval-ms` | `5000` ms | `0` (disabled) | Drives `ContinuousAggManager` incremental continuous aggregate refreshes. |
| `--unix-socket-dir` | `"/tmp"` (disable with `""`) | `""` (disabled) | Enables PostgreSQL-compatible local `AF_UNIX` (`.s.PGSQL.<port>`, `0700`) access out of the box while keeping embedded C++ tests isolated. |
| `--health-log-interval-ms` | `60000` ms (60 s) | `0` (disabled) | Emits active-only `OPS INFO health_summary` snapshots every 60 s in standalone servers while spawning zero extra threads in embedded tests. |
| `log_async` *(internal)* | `true` (bounded 8192-msg async queue + sync emergency bypass) | `false` (synchronous) | Keeps `TRACE..WARN` file/stderr I/O off OLTP commit threads in standalone servers while keeping embedded tests deterministic. |

### Unified Memory Budget Partitioning & Suppression Rule

When `--total-memory-budget` (`B`, clamped to `[32 MiB, 144 GiB]`) is active in `Database::Open()` (`src/server/database.cpp`), uncustomized sub-budgets are partitioned automatically:
- **10% static headroom**: Reserved for RocksDB table readers, pinned L0 filter/index blocks, and OS/allocator overhead (`usable_budget = 0.90 * B`).
- **15% `rocksdb_write_buffer_bytes`**: `clamp(0.15 * B, 4 MiB, 16 GiB)` for RocksDB's shared `WriteBufferManager` (independent of BlockCache so write bursts never evict hot read blocks).
- **75% shared elastic pool** (`BlockCache` + `RootMemoryPool`):
  - `min_oltp_block_cache = clamp(0.25 * B, 1 MiB, 64 GiB)`
  - `max_block_cache = clamp(0.50 * B, min_oltp_block_cache, 64 GiB)`
  - `max_query_memory = clamp(0.50 * B, 4 MiB, 64 GiB)` (capped to `usable_budget - wbm - min_oltp_block_cache`)
  - **Auto-derived `work_mem`**: When `work_mem` is not explicitly overridden, `Database::Open()` sets default session `work_mem = floor_1MiB(clamp(max_query_memory / 16, 4 MiB, 64 MiB))`.
  - **OLTP shield reserve**: `eff_oltp_shield = min(max_query_memory / 4, 16 MiB)` reserved for `MemoryClass::OLTP_SHIELDED`.
  - **Sidecar index sub-caps**: `VECTOR_INDEX`, `TEXT_INDEX`, `GRAPH_INDEX`, and `SPATIAL_INDEX` each default to `25%` of `OlapCapBytes()` (`--graph-index-memory-limit` / `--spatial-index-memory-limit` override `GRAPH_INDEX` / `SPATIAL_INDEX` explicitly).

**Manual sub-budget suppression**: Passing `--block-cache-bytes`, `--rocksdb-write-buffer-bytes`, or `--max-query-memory` *without* `--total-memory-budget` sets `total_memory_budget_bytes = 0` automatically. Passing `--total-memory-budget` alongside explicit sub-budgets validates `block_cache + wbm + max_query_memory <= 0.90 * B`, failing fast with `22023` otherwise.

---

## 2. CLI Flags, Environment Variables & `--config` Reference

`rocksql-server` parses configuration via `CLI11` with strict unknown-key rejection (`config_extras_mode::error`) and precedence **CLI flags > `ROCKSQL_*` environment variables > `--config <file.toml|file.ini>` > standalone defaults**. Any non-empty out-of-range environment variable fails startup loudly (`ValidateUnconsumedEnvVars`). Byte-size flags accept IEC (`KiB`/`MiB`/`GiB`/`TiB`), SI (`kB`/`MB`/`GB`), or raw bytes.

### 2.1 Network, Storage & Logging

| CLI Flag | Env Variable | Default | Valid Range / Values | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--config <path>` | *(none)* | *(none)* | File path | INI or TOML configuration file (option names match long CLI flags without `--`). |
| `--host` | `ROCKSQL_HOST` | `127.0.0.1` | IP / hostname | TCP bind address for PostgreSQL v3 listener. |
| `--port` | `ROCKSQL_PORT` | `7654` | `0..65535` | TCP listen port (`0` selects an ephemeral OS port). |
| `--io-threads` | `ROCKSQL_IO_THREADS` | `0` (`clamp(hw/2, 1, 4)`) | `0..64` | Number of Asio network I/O reactor threads. |
| `--unix-socket-dir` | `ROCKSQL_UNIX_SOCKET_DIR` | `/tmp` | Directory path (`""` disables) | Directory for `.s.PGSQL.<port>` Unix domain socket (`0700` owner-only permissions). |
| `--data-dir` | `ROCKSQL_DATA_DIR` | `./rocksql_data` | Path | Root directory holding RocksDB CFs, `tmp/` spills, `columnar/`, `vector_index/`, `text_index/`, `graph_index/`, and `spatial_index/`. |
| `--sync-wal` | `ROCKSQL_SYNC_WAL` | `true` | `true \| false` | Enables RocksDB `WriteOptions::sync` (`fsync` per commit/group-commit batch). |
| `--log-level` | `ROCKSQL_LOG_LEVEL` | `info` | `trace\|debug\|info\|warn\|warning\|error\|err\|critical\|crit\|off` | Case-insensitive global log verbosity. |
| `--log-file` | `ROCKSQL_LOG_FILE` | *(empty)* | Path | Optional rotating log file (`50 MiB × 5` files) written in addition to stderr. Supports live reopen on `SIGHUP`. |
| `--log-format` | `ROCKSQL_LOG_FORMAT` | `text` | `text\|json` | Structured encoding: `text` (single-line logfmt) or `json` (RFC 8259 NDJSON). |
| `--log-components` | `ROCKSQL_LOG_COMPONENTS` | *(empty)* | `comp=level[,...]` | Comma-separated per-component verbosity overrides across `ops\|audit\|sql\|storage\|txn\|columnar\|governance\|exec\|optimizer`. |
| `--slow-query-ms` | `ROCKSQL_SLOW_QUERY_MS` | `200` | `>= 0` (`0` disables) | Initial session `log_min_duration_statement` threshold in ms (`0` initializes GUC to `-1`). |
| `--health-log-interval-ms` | `ROCKSQL_HEALTH_LOG_INTERVAL_MS` | `60000` | `0..86400000` (`0` disables) | Active-only periodic `OPS INFO health_summary` interval in ms. |

### 2.2 Concurrency, Scheduling, Timeouts & Locking

| CLI Flag | Env Variable | Default | Valid Range | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--worker-threads` | `ROCKSQL_WORKER_THREADS` | `0` (`max(4, hw)`) | `>= 0` | `CooperativeScheduler` `compute_cores` budget. |
| `--max-worker-threads` | `ROCKSQL_MAX_WORKER_THREADS` | `0` (`max(cores*8, 64)`) | `0..4096` | Hard ceiling on general OS threads (core + elastic compensation). |
| `--olap-max-cores` | `ROCKSQL_OLAP_MAX_CORES` | `0` (`max(1, cores/2)`) | `0..64` | Hard core cap for `L2_OLAP`, `AUTO-ANALYZE`, and intra-query parallel fanout. |
| `--max-connections` | `ROCKSQL_MAX_CONNECTIONS` | `1024` | `>= 0` (`0` unlimited) | Max concurrent TCP + UDS connections across all reactor shards. |
| `--max-parallel-workers-per-gather` | `ROCKSQL_MAX_PARALLEL_WORKERS_PER_GATHER` | `2` | `0..64` | Default session `max_parallel_workers_per_gather`. |
| `--enable-runtime-filter` | `ROCKSQL_ENABLE_RUNTIME_FILTER` | `true` | `true \| false` | Default session `enable_runtime_filter` toggle. |
| `--statement-timeout-ms` | `ROCKSQL_STATEMENT_TIMEOUT_MS` | `0` (disabled) | `0..2147483647` | Default per-statement timeout in ms (`57014`). |
| `--idle-in-transaction-timeout-ms` | `ROCKSQL_IDLE_IN_TRANSACTION_TIMEOUT_MS` | `300000` | `0..2147483647` | Default idle-in-transaction timeout in ms (`25P03`). |
| `--lock-timeout-ms` | `ROCKSQL_LOCK_TIMEOUT_MS` | `0` (disabled) | `0..2147483647` | Default wait timeout for row locks and MDL (`55P03`). |
| `--lock-escalation-threshold` | `ROCKSQL_LOCK_ESCALATION_THRESHOLD` | `5000` | `0..10000000` | Per-`(txn, table)` tuple lock count before non-blocking escalation (`0` disables). |

### 2.3 Memory, Storage & Spill Governance

| CLI Flag | Env Variable | Default | Valid Range | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--total-memory-budget` | `ROCKSQL_TOTAL_MEMORY_BUDGET` | `RAM/2` (`512MiB..144GiB`) | `0` or `32MiB..144GiB` | Unified instance memory budget; `0` selects independent sub-knobs. |
| `--work-mem` | `ROCKSQL_WORK_MEM` | `4MiB` (auto `4MiB..64MiB`) | `64KiB..1GiB` | Default per-operator spill threshold. |
| `--max-query-memory` | `ROCKSQL_MAX_QUERY_MEMORY` | `0` (derived if budget set) | `0..64GiB` | Instance-wide `RootMemoryPool` resident ceiling (`0` = unlimited). |
| `--graph-index-memory-limit` | `ROCKSQL_GRAPH_INDEX_MEMORY_LIMIT` | `0` (`25%` of OLAP cap if budget set) | `0..144GiB` | Hard memory sub-cap for resident CSR/CSC graph indexes (`GRAPH_INDEX` tier). |
| `--spatial-index-memory-limit` | `ROCKSQL_SPATIAL_INDEX_MEMORY_LIMIT` | `0` (`25%` of OLAP cap if budget set) | `0..144GiB` | Hard memory sub-cap for resident STR-Tree spatial indexes (`SPATIAL_INDEX` tier). |
| `--block-cache-bytes` | `ROCKSQL_BLOCK_CACHE_BYTES` | `128MiB` (derived if budget set) | `0` or `1MiB..64GiB` | RocksDB shared LRU BlockCache size (`0` = `128MiB`). |
| `--rocksdb-write-buffer-bytes` | `ROCKSQL_ROCKSDB_WRITE_BUFFER_BYTES` | `64MiB` (derived if budget set) | `0` or `4MiB..16GiB` | RocksDB shared `WriteBufferManager` capacity (`0` = `64MiB`). |
| `--rocksdb-background-jobs` | `ROCKSQL_ROCKSDB_BACKGROUND_JOBS` | `0` (`clamp(hw, 4, 8)`) | `0..64` | RocksDB background flush + compaction thread count. |
| `--rocksdb-rate-limit-bytes-per-sec` | `ROCKSQL_ROCKSDB_RATE_LIMIT_BYTES_PER_SEC` | `100MiB` | `0..10GiB` | RocksDB background write rate ceiling (`0` disables). |
| `--spill-compression` | `ROCKSQL_SPILL_COMPRESSION` | `lz4` | `lz4\|zstd\|none\|off` | Default session `spill_compression` codec. |
| `--temp-file-limit` | `ROCKSQL_TEMP_FILE_LIMIT` | `4GiB` | `0..1TiB` | Cumulative spill disk quota (`0` = unlimited; `53100` on breach). |
| `--spill-io-limit-bytes-per-sec` | `ROCKSQL_SPILL_IO_LIMIT_BYTES_PER_SEC` | `0` (unlimited) | `0..10GiB` | Write bandwidth limit for spill files (`SpillEngine`). |

### 2.4 Group Commit, Large Transactions, Maintenance & `COPY`

| CLI Flag | Env Variable | Default | Valid Range | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--group-commit-delay-us` | `ROCKSQL_GROUP_COMMIT_DELAY_US` | `0` | `0..1000000` | Optional leader batching wait window (`0` enables EMA-scaled adaptive coalescing under multi-writer `sync_wal = true` when `ema >= 300 µs`). |
| `--group-commit-max-batch-size` | `ROCKSQL_GROUP_COMMIT_MAX_BATCH_SIZE` | `64` | `1..10000` | Max DML transactions coalesced into one `WriteBatch`. |
| `--group-commit-max-batch-bytes` | `ROCKSQL_GROUP_COMMIT_MAX_BATCH_BYTES` | `4MiB` | `1B..1GiB` | Soft byte cap per coalesced `WriteBatch`. |
| `--txn-buffer-spill-bytes` | `ROCKSQL_TXN_BUFFER_SPILL_BYTES` | `16MiB` | `0..1GiB` | Per-txn write-buffer RAM threshold before spilling (`0` disables). |
| `--txn-max-write-bytes` | `ROCKSQL_TXN_MAX_WRITE_BYTES` | `0` (unlimited) | `0..64GiB` | Hard cap on total active write payload per txn (`53400`). |
| `--txn-commit-chunk-bytes` | `ROCKSQL_TXN_COMMIT_CHUNK_BYTES` | `16MiB` | `64KiB..1GiB` | Per-chunk `WriteBatch` ceiling for large streaming DML/DDL commits. |
| `--gc-interval-ms` | `ROCKSQL_GC_INTERVAL_MS` | `30000` | `>= 0` (`0` disables) | Background MVCC GC, deferred-drop reclamation, and sidecar compaction interval. |
| `--auto-analyze-interval-ms` | `ROCKSQL_AUTO_ANALYZE_INTERVAL_MS` | `5000` | `0..3600000` | Background `AUTO-ANALYZE` polling interval (`0` disables). |
| `--partition-maintenance-interval-ms` | `ROCKSQL_PARTITION_MAINTENANCE_INTERVAL_MS` | `10000` | `0..3600000` | Background partition lifecycle maintenance polling interval (`0` disables). |
| `--append-only-maintenance-interval-ms` | `ROCKSQL_APPEND_ONLY_MAINTENANCE_INTERVAL_MS` | `1000` | `0..3600000` | Background `APPEND_ONLY` (`USING pax`) staging-flush / compaction interval (`0` disables). |
| `--cagg-refresh-interval-ms` | `ROCKSQL_CAGG_REFRESH_INTERVAL_MS` | `5000` | `0..3600000` | Background Continuous Aggregate refresh polling interval (`0` disables). |
| `--auto-analyze-threshold` | `ROCKSQL_AUTO_ANALYZE_THRESHOLD` | `50` | `1..100000000` | Base committed row modifications before `AUTO-ANALYZE`. |
| `--auto-analyze-scale-factor` | `ROCKSQL_AUTO_ANALYZE_SCALE_FACTOR` | `0.1` | `0.0..10.0` | Fraction of table rows added to threshold: `threshold + floor(scale_factor * rows)`. |
| `--copy-dir` | `ROCKSQL_COPY_DIR` | `""` (disabled) | Existing directory path | Allowed root directory for server-side `COPY TO/FROM '<path>'` file access (wire `STDIN`/`STDOUT` `COPY` is always enabled). |
| `--copy-max-xlsx-bytes` | `ROCKSQL_COPY_MAX_XLSX_BYTES` | `128MiB` | `1MiB..4GiB` | Maximum staged Excel `.xlsx` `COPY` payload / decompressed XML bytes. |

#### Example TOML Configuration (`rocksql.toml`)

```toml
host = "0.0.0.0"
port = 7654
io-threads = 0
unix-socket-dir = "/tmp"
data-dir = "/var/lib/rocksql/data"
sync-wal = true
total-memory-budget = "8GiB"
worker-threads = 8
olap-max-cores = 4
work-mem = "8MiB"
rocksdb-rate-limit-bytes-per-sec = "150MiB"
temp-file-limit = "8GiB"
idle-in-transaction-timeout-ms = 120000
slow-query-ms = 250
log-level = "info"
log-file = "/var/log/rocksql/server.log"
```

---

## 3. Complete GUC Reference (All 78 Parameters / 79 Lookup Keys)

`GucRegistry` (`src/server/guc_registry.cpp`) registers **78 configuration parameters** (**79 lookup keys** including PostgreSQL's `"time zone"` alias: `48 USERSET`, `13 POSTMASTER_RO`, `7 INTERNAL_RO`, `10 GLOBAL_ADMIN`) via `SET [SESSION | LOCAL] <name> {= | TO} <val | DEFAULT>`, `RESET <name | ALL>`, and `SHOW <name>`. (`SHOW ALL` is rejected with `0A000`.)

- `SET` updates both `session` and `effective`; `SET LOCAL` updates only `effective` inside an active transaction; `ROLLBACK` and `ROLLBACK TO SAVEPOINT` unwind GUC changes atomically.
- `GLOBAL_ADMIN` parameters apply process-wide immediately (8 non-logging knobs live in `GlobalRuntimeConfig`), reject `SET LOCAL` (`55P02`), and survive `RESET ALL` and `SIGHUP` log reopens.
- Unknown names return `42704`; `SET` on `POSTMASTER_RO` returns `55P02`; `SET` on `INTERNAL_RO` returns `0A000`.

### 3.1 Writable `USERSET` Parameters (48 + `"time zone"` alias)

| Parameter | Default | Accepted Values / Range | Description |
| :--- | :--- | :--- | :--- |
| `statement_timeout` | `0` (from CLI) | `0..2147483647ms` (`ms`, `s`, `min`, `h`, `d`) | Per-statement execution timeout (`0` disables; `57014`). |
| `idle_in_transaction_session_timeout` | `5min` (CLI) / `0` (embedded) | `0..2147483647ms` | Max idle time inside an open transaction (`25P03`). |
| `lock_timeout` | `0` (from CLI) | `0..2147483647ms` | Max wait time for row locks and table MDL (`55P03`). |
| `log_min_duration_statement` | `200ms` (from `--slow-query-ms`, `-1` if `0`) | `-1`, `0`, or `1..2147483647ms` | Per-session slow-statement logging threshold (`-1` disables, `0` logs every statement). |
| `work_mem` | `4MB` (or auto `4MB..64MB`) | `64kB..1GB` (bare integer = `kB`) | Per-operator memory threshold before spilling. |
| `max_parallel_workers_per_gather` | `2` (from CLI) | `0..64` | Max intra-query parallel workers (`0` disables; capped by `olap_max_cores`). |
| `enable_seqscan` | `on` | PG bool | Soft-disables (`+1e10` cost) row-store `SeqScan`. |
| `enable_columnar_scan` | `on` | PG bool | Enables/disables optimizer routing to `ColumnarScan`. |
| `enable_indexscan` | `on` | PG bool | Soft-disables `IndexScan` candidates. |
| `enable_multi_index_scan` | `on` | PG bool | Enables/disables `MultiIndexScan` (`BitmapOr`/`BitmapAnd`). |
| `enable_hashjoin` | `on` | PG bool | Soft-disables `HashJoin`. |
| `enable_mergejoin` | `on` | PG bool | Soft-disables `MergeJoin`. |
| `enable_nestloop` | `on` | PG bool | Soft-disables `NestedLoopJoin`. |
| `enable_inlj` | `on` | PG bool | Soft-disables `IndexNestedLoopJoin`. |
| `enable_runtime_filter` | `on` (from CLI) | PG bool | Enables/disables HashJoin-to-scan Runtime Filter pushdown. |
| `enable_eager_aggregation` | `on` | PG bool | Enables/disables partial aggregation pushdown below joins. |
| `enable_partitioned_topn` | `on` | PG bool | Enables/disables `ROW_NUMBER`/`RANK`/`DENSE_RANK <= k` -> `PartitionedTopN`. |
| `enable_cost_based_cte` | `on` | PG bool | Enables/disables cost-based CTE inlining vs. materialization. |
| `enable_extended_stats` | `on` | PG bool | Enables/disables multi-column `mcv`/`dependencies`/`ndistinct` selectivity. |
| `enable_exponential_backoff` | `on` | PG bool | Enables/disables exponential-backoff selectivity damping. |
| `enable_aqe` | `on` | PG bool | Enables/disables Adaptive Query Execution. |
| `enable_psp_cache` | `on` | PG bool | Enables/disables Parameter-Sensitive Plan (PSP) variant caching. |
| `spill_compression` | `lz4` (from CLI) | `lz4 \| zstd \| none \| off` | Codec for spilled blocks and framed spill streams (see `CHANGELOG.md` for removed `0.1.0` GUC). |
| `seq_page_cost` | `1` | Finite double in `[0, 1e9]` | Optimizer `SeqScan` per-row I/O weight. |
| `random_page_cost` | `4` | Finite double in `[0, 1e9]` | Optimizer non-covering secondary `IndexScan` / INLJ I/O weight. |
| `parallel_setup_cost` | `1000` | Finite double in `[0, 1e9]` | Optimizer parallel worker spawn & barrier cost weight. |
| `parallel_tuple_cost` | `0.1` | Finite double in `[0, 1e9]` | Optimizer per-tuple parallel combine cost weight. |
| `application_name` | `""` (or client startup) | Arbitrary string | Session label mirrored live into `pg_stat_activity.application_name`. |
| `search_path` | `"$user", public` | Comma-separated identifiers (`''` allowed) | Schema resolution order for unqualified names. |
| `plan_cache_mode` | `auto` | `auto \| force_generic_plan \| force_custom_plan` | Controls prepared-statement Generic vs. Custom plan selection. |
| `timezone` (alias `time zone`) | `UTC` (or startup) | IANA name, `UTC`, or fixed offset (`+08:00`) | Active session timezone for `TIMESTAMPTZ` formatting and casts. |
| `hnsw.ef_search` | `40` | Integer `[1, 1000]` | HNSW search candidate beam width. |
| `hnsw.iterative_scan` | `relaxed_order` | `off \| relaxed_order \| strict_order` | Iterative filtered HNSW expansion mode. |
| `hnsw.max_scan_tuples` | `20000` | Integer `[1, 1000000]` | Max HNSW candidates visited during iterative filtered scan. |
| `hnsw.catchup_timeout_ms` | `200` | Integer `[0, 60000]` | Max wait for HNSW `visible_ts` catch-up / cold reload before exact fallback. |
| `hnsw.rerank_factor` | `0` (auto) | Integer `[0, 64]` | Exact `float32` reranking oversampling multiplier (`0` = auto: `none=1`, `fp16=1`, `sq8=2`, `bq=4`). |
| `bm25.catchup_timeout_ms` | `200` | Integer `[0, 60000]` | Max wait for BM25 `visible_ts` catch-up / cold reload before exact fallback. |
| `trigram.catchup_timeout_ms` | `200` | Integer `[0, 60000]` | Max wait for Trigram `visible_ts` catch-up / cold reload before exact fallback. |
| `graph.sync_wait_timeout_ms` | `5000` | Integer `[0, 300000]` | Max wait for graph index `visible_ts` catch-up / cold reload before `57014`. |
| `graph.max_hops` | `32` | Integer `[1, 1024]` | Safety hop ceiling for `graph_bfs`, `graph_shortest_path`, and `graph_reachable` (`22023`). |
| `graph.max_visited_nodes` | `1000000` | Integer `[1000, 100000000]` | Safety frontier-node cap for graph traversals (`53200`). |
| `spatial.enable_indexscan` | `on` | PG bool | Enables/disables optimizer routing to `USING gist` `SpatialIndexScan`. |
| `spatial.enable_join` | `on` | PG bool | Enables/disables parallel block-spill `SPATIAL_JOIN`. |
| `spatial.catchup_timeout_ms` | `200` | Integer `[0, 60000]` | Max wait for spatial STR-Tree `visible_ts` catch-up / cold reload before exact fallback. |
| `spatial.knn_batch_size` | `64` | Integer `[1, 10000]` | Best-First spatial KNN (`<->`) base-row hydration batch size. |
| `rocksql.pax_direct_write_min_rows` | `4096` | Integer `[0, 10000000]` | Row threshold promoting `APPEND_ONLY` writes to Direct-to-PAX (`0` = immediate). |
| `rocksql.max_gapfill_buckets` | `1000000` | Integer `[1, 100000000]` | Per-group synthetic bucket cap for `time_bucket_gapfill` (`54000`). |
| `rocksql.kv_sync_wal` | `sync_wal` (CLI/DbConfig) | PG bool | Controls RocksDB `WriteOptions::sync` on `cf_kv` point/batch mutations. |

### 3.2 Process-Global Runtime `GLOBAL_ADMIN` Parameters (10)

| Parameter | Default | Accepted Values | Description |
| :--- | :--- | :--- | :--- |
| `rocksql.log_level` | `info` (from `--log-level`) | `trace\|debug\|info\|warn\|warning\|error\|err\|critical\|crit\|off` | Live process-global minimum log level. `RESET` restores startup `--log-level`. |
| `rocksql.log_components` | `""` (from `--log-components`) | `comp=level[,...]` or `""` | Live per-component verbosity overrides (`ops`, `audit`, `sql`, `storage`, `txn`, `columnar`, `governance`, `exec`, `optimizer`). |
| `rocksql.tiered_patch_compact_rows` | `8192` | Integer `[1, 100000000]` | `GlobalRuntimeConfig`: `S_patch` row count triggering cold re-compaction. |
| `rocksql.tiered_patch_compact_bytes` | `8MiB` | Bytes `[4KiB, 1GiB]` | `GlobalRuntimeConfig`: `S_patch` byte size triggering cold re-compaction. |
| `rocksql.pax_staging_flush_rows` | `16384` | Integer `[1, 100000000]` | `GlobalRuntimeConfig`: `S_stage` row threshold triggering background flush to `.pax`. |
| `rocksql.pax_staging_flush_bytes` | `8MiB` | Bytes `[4KiB, 4GiB]` | `GlobalRuntimeConfig`: `S_stage` byte threshold triggering background flush. |
| `rocksql.pax_staging_flush_interval_ms` | `5000` | Integer `[100, 3600000]` | `GlobalRuntimeConfig`: max `S_stage` age before background flush. |
| `rocksql.pax_compaction_min_segments` | `8` | Integer `[2, 1024]` | `GlobalRuntimeConfig`: fragmented `.pax` segment count triggering `L2_OLAP` compaction. |
| `rocksql.pax_enable_ts_codecs` | `true` | PG bool | `GlobalRuntimeConfig`: enables adaptive `DELTA_OF_DELTA`/`ALP`/`CHIMP128` PAX v2 codecs. |
| `rocksql.cagg_refresh_interval_ms` | `5000` (CLI) / `0` (embedded) | Integer `[0, 3600000]` | `GlobalRuntimeConfig` (with live observer): wakes/pauses `maint_coord_thread_` CAGG refresh timer. |

### 3.3 Startup Read-Only `POSTMASTER_RO` Parameters (13)

Inspectable via `SHOW <name>`; `SET` returns `55P02`:
`total_memory_budget`, `max_query_memory`, `block_cache_bytes`, `rocksdb_write_buffer_bytes`, `rocksdb_max_background_jobs`, `rocksdb_rate_limit_bytes_per_sec`, `temp_file_limit`, `spill_io_limit_bytes_per_sec`, `gc_interval_ms`, `auto_analyze_interval_ms`, `partition_maintenance_interval_ms`, `worker_threads`, `olap_max_cores`.

### 3.4 Internal Read-Only `INTERNAL_RO` Parameters (7)

Inspectable via `SHOW <name>`; `SET` returns `0A000`:
`server_version` (`"16.0 (RockSQL 0.2.0)"`), `transaction_isolation`, `transaction_read_only`, `transaction_deferrable`, `default_transaction_isolation`, `default_transaction_read_only`, `default_transaction_deferrable`.
