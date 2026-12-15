# Operations, Configuration, GUCs & Observability

This guide is the operational specification for running and tuning `rocksql-server`. It documents standalone vs. embedded startup defaults, every CLI flag / environment variable / config-file option, runtime GUCs (including `hnsw.*`, `bm25.*`, and `trigram.*`), all 37 `pg_catalog` virtual relations (including all 11 `rocksql_*` live HTAP, sidecar index, pub/sub, `COPY`, logging, and Flight Recorder telemetry views), structured logging / `SIGHUP` log rotation, the lock-free in-memory Flight Recorder (`rocksql_dump_diagnostics()`), and production runbooks for memory sizing, sidecar sync, write stalls, lock contention, graceful shutdown, and crash recovery.

Related documentation:
- [Architecture Overview](./architecture.md)
- [Storage Engine](./storage-engine.md)
- [Columnar Engine](./columnar-engine.md)
- [HTAP Governance & Scheduling](./htap-governance-and-scheduling.md)
- [Transactions & Concurrency](./transactions-and-concurrency.md)
- [Server & Wire Protocol](./server-and-wire-protocol.md)
- [SQL Reference](./sql-reference.md)
- [Benchmarking & Profiling](./benchmarking-and-profiling.md)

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
| `--unix-socket-dir` | `"/tmp"` (disable with `""`) | `""` (disabled) | Enables PostgreSQL-compatible local `AF_UNIX` (`.s.PGSQL.<port>`, `0700`) access out of the box while keeping embedded C++ tests isolated. |
| `--health-log-interval-ms` | `60000` ms (60 s) | `0` (disabled) | Emits active-only `OPS INFO health_summary` snapshots every 60 s in standalone servers while spawning zero extra threads in embedded tests. |
| `log_async` *(internal)* | `true` (bounded 8192-msg async queue + sync emergency bypass) | `false` (synchronous) | Keeps `TRACE..WARN` file/stderr I/O off OLTP commit threads in standalone servers while keeping embedded tests deterministic. |

### Unified Memory Budget Partitioning & Suppression Rule

When `--total-memory-budget` (`B`, clamped to `[32 MiB, 144 GiB]`) is active in `Database::Open()` (`src/server/database.cpp`), uncustomized sub-budgets are partitioned automatically:
- **10% static headroom**: Reserved for RocksDB table readers, pinned L0 filter/index blocks, and OS/allocator overhead (`usable_budget = 0.90 * B`).
- **15% `rocksdb_write_buffer_bytes`**: `clamp(0.15 * B, 4 MiB, 16 GiB)` for RocksDB's shared `WriteBufferManager` (strictly independent of BlockCache so OLTP write bursts never evict hot read blocks).
- **75% shared elastic pool** (`BlockCache` + `RootMemoryPool`):
  - `min_oltp_block_cache = clamp(0.25 * B, 1 MiB, 64 GiB)`
  - `max_block_cache = clamp(0.50 * B, min_oltp_block_cache, 64 GiB)`
  - `max_query_memory = clamp(0.50 * B, 4 MiB, 64 GiB)` (capped to `usable_budget - wbm - min_oltp_block_cache`)
  - **Auto-derived `work_mem`**: When `work_mem` is not explicitly overridden (`!work_mem_bytes_explicit && work_mem_bytes == 4 MiB`), `Database::Open()` sets default session `work_mem = floor_1MiB(clamp(max_query_memory / 16, 4 MiB, 64 MiB))` (clamped `<= max_query_memory` and `[64 KiB, 1 GiB]`), while leaving embedded `DbConfig{}` (`total_memory_budget_bytes == 0`) at `4 MiB`.
  - **OLTP shield reserve**: `eff_oltp_shield = min(max_query_memory / 4, 16 MiB)` reserved for `MemoryClass::OLTP_SHIELDED` queries.
  - **Elastic BlockCache resizing**: `RootMemoryPool` dynamically adjusts RocksDB's BlockCache capacity within `[min_oltp_block_cache, max_block_cache]` based on `shared_budget - total_tracked_bytes_`, guarded by a `100 ms` throttle and `max(4 MiB, max_cache / 32)` hysteresis to prevent thrashing.

**Manual sub-budget suppression**: If you explicitly pass `--block-cache-bytes`, `--rocksdb-write-buffer-bytes`, or `--max-query-memory` (via CLI, env, or `--config`) *without* passing `--total-memory-budget`, `ParseServerConfig()` automatically sets `total_memory_budget_bytes = 0` so standalone sub-knob tuning is never rejected against the implicit `RAM/2` default. If you pass `--total-memory-budget` alongside explicit sub-budgets, `Database::Open()` validates that `block_cache_bytes + rocksdb_write_buffer_bytes + max_query_memory_bytes <= 0.90 * B` (leaving at least `4 MiB` for queries), failing fast with `22023` otherwise.

---

## 2. CLI Flags, Environment Variables & `--config` Reference

`rocksql-server` parses configuration via `CLI11` with strict unknown-key rejection (`config_extras_mode::error`) and precedence **CLI flags > `ROCKSQL_*` environment variables > `--config <file.toml|file.ini>` > standalone defaults**. Any non-empty out-of-range environment variable fails startup loudly (`ValidateUnconsumedEnvVars`) instead of silently falling back to a default.

Byte-size flags use `CLI::AsSizeValue(false)` (binary IEC suffixes `KiB`/`MiB`/`GiB`/`TiB` or SI `kB`/`MB`/`GB` or raw bytes).

### 2.1 Network, Storage & Logging

| CLI Flag | Env Variable | Default | Valid Range / Values | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--config <path>` | *(none)* | *(none)* | File path | INI or TOML configuration file (option names match long CLI flags without `--`). |
| `--host` | `ROCKSQL_HOST` | `127.0.0.1` | IP / hostname | TCP bind address for PostgreSQL v3 listener. |
| `--port` | `ROCKSQL_PORT` | `7654` | `0..65535` | TCP listen port (`0` selects an ephemeral OS port). |
| `--io-threads` | `ROCKSQL_IO_THREADS` | `0` (`clamp(hw/2, 1, 4)`) | `0..64` | Number of Asio network I/O reactor threads (`0` = auto `clamp(hw_cores / 2, 1, 4)`, `1` = single-reactor, `>= 2` = multi-reactor). |
| `--unix-socket-dir` | `ROCKSQL_UNIX_SOCKET_DIR` | `/tmp` | Directory path (`""` disables) | Directory for PostgreSQL-compatible Unix domain socket (`.s.PGSQL.<port>`, `0700` owner-only permissions, stale-vs-live probe on startup); empty string disables UDS. |
| `--data-dir` | `ROCKSQL_DATA_DIR` | `./rocksql_data` | Path | Root directory holding RocksDB (`cf_meta`/`cf_data`/`cf_index`/`cf_sys`), `tmp/` spills, and `columnar/` PAX segments. |
| `--sync-wal` | `ROCKSQL_SYNC_WAL` | `true` | `true \| false` | Enables RocksDB `WriteOptions::sync` (`fsync` per commit/group-commit batch). |
| `--log-level` | `ROCKSQL_LOG_LEVEL` | `info` | `trace\|debug\|info\|warn\|warning\|error\|err\|critical\|crit\|off` | Case-insensitive global log verbosity. |
| `--log-file` | `ROCKSQL_LOG_FILE` | *(empty)* | Path | Optional rotating log file (`50 MiB × 5` files) written in addition to stderr. Supports live reopen on `SIGHUP`. |
| `--log-format` | `ROCKSQL_LOG_FORMAT` | `text` | `text\|json` | Structured encoding: `text` (single-line logfmt) or `json` (RFC 8259 NDJSON with zero ANSI escapes). |
| `--log-components` | `ROCKSQL_LOG_COMPONENTS` | *(empty)* | `comp=level[,...]` | Comma-separated per-component verbosity overrides across `ops\|audit\|sql\|storage\|txn\|columnar\|governance\|exec\|optimizer` (e.g. `columnar=debug,txn=trace`). |
| `--slow-query-ms` | `ROCKSQL_SLOW_QUERY_MS` | `200` | `>= 0` (`0` disables) | Initial session `log_min_duration_statement` threshold in ms (`0` initializes session GUC to `-1` disabled). |
| `--health-log-interval-ms` | `ROCKSQL_HEALTH_LOG_INTERVAL_MS` | `60000` | `0..86400000` (`0` disables) | Active-only periodic `OPS INFO health_summary` interval in ms (skips silently when idle with zero backlog). |

### 2.2 Concurrency, Scheduling, Timeouts & Locking

| CLI Flag | Env Variable | Default | Valid Range | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--worker-threads` | `ROCKSQL_WORKER_THREADS` | `0` (`max(4, hw)`) | `>= 0` | `CooperativeScheduler` `compute_cores` budget. |
| `--max-worker-threads` | `ROCKSQL_MAX_WORKER_THREADS` | `0` (`max(cores*8, 64)`) | `0..4096` | Hard ceiling on general OS threads (core + elastic blocking-compensation threads). |
| `--olap-max-cores` | `ROCKSQL_OLAP_MAX_CORES` | `0` (`max(1, cores/2)`) | `0..64` | Hard core cap for `L2_OLAP`, `AUTO-ANALYZE`, and intra-query parallel fanout (clamped to `[1, compute_cores]`). |
| `--max-connections` | `ROCKSQL_MAX_CONNECTIONS` | `1024` | `>= 0` (`0` unlimited) | Max concurrent TCP + UDS client connections across all reactor shards before rejecting new connections. |
| `--max-parallel-workers-per-gather` | `ROCKSQL_MAX_PARALLEL_WORKERS_PER_GATHER` | `2` | `0..64` | Default session `max_parallel_workers_per_gather` (`0` disables intra-query parallelism). |
| `--enable-runtime-filter` | `ROCKSQL_ENABLE_RUNTIME_FILTER` | `true` | `true \| false` | Default session `enable_runtime_filter` toggle. |
| `--statement-timeout-ms` | `ROCKSQL_STATEMENT_TIMEOUT_MS` | `0` (disabled) | `0..2147483647` | Default per-statement timeout in ms (`57014` on expiry). |
| `--idle-in-transaction-timeout-ms` | `ROCKSQL_IDLE_IN_TRANSACTION_TIMEOUT_MS` | `300000` | `0..2147483647` | Default idle-in-transaction session timeout in ms (`25P03` on expiry). |
| `--lock-timeout-ms` | `ROCKSQL_LOCK_TIMEOUT_MS` | `0` (disabled) | `0..2147483647` | Default wait timeout for both row locks and table MDL (`55P03` on expiry). |
| `--lock-escalation-threshold` | `ROCKSQL_LOCK_ESCALATION_THRESHOLD` | `5000` | `0..10000000` | Per-`(txn, table)` tuple lock count before non-blocking row-to-table escalation (`0` disables). |

### 2.3 Memory, Storage & Spill Governance

| CLI Flag | Env Variable | Default | Valid Range | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--total-memory-budget` | `ROCKSQL_TOTAL_MEMORY_BUDGET` | `RAM/2` (`512MiB..144GiB`) | `0` or `32MiB..144GiB` | Unified instance memory budget; `0` selects independent sub-knobs. |
| `--work-mem` | `ROCKSQL_WORK_MEM` | `4MiB` (auto `4MiB..64MiB` if budget set) | `64KiB..1GiB` | Default per-operator `work_mem` before spilling (`Sort`, `Distinct`, `HashAgg`, `HashJoin`, `Window`). |
| `--max-query-memory` | `ROCKSQL_MAX_QUERY_MEMORY` | `0` (derived if budget set) | `0..64GiB` | Instance-wide `RootMemoryPool` resident ceiling (`0` = unlimited). |
| `--block-cache-bytes` | `ROCKSQL_BLOCK_CACHE_BYTES` | `128MiB` (derived if budget set) | `0` or `1MiB..64GiB` | RocksDB shared LRU BlockCache size (`0` = `128MiB`). |
| `--rocksdb-write-buffer-bytes` | `ROCKSQL_ROCKSDB_WRITE_BUFFER_BYTES` | `64MiB` (derived if budget set) | `0` or `4MiB..16GiB` | RocksDB shared `WriteBufferManager` capacity (`0` = `64MiB`). |
| `--rocksdb-background-jobs` | `ROCKSQL_ROCKSDB_BACKGROUND_JOBS` | `0` (`clamp(hw, 4, 8)`) | `0..64` | RocksDB background flush + compaction thread count. |
| `--rocksdb-rate-limit-bytes-per-sec` | `ROCKSQL_ROCKSDB_RATE_LIMIT_BYTES_PER_SEC` | `100MiB` | `0..10GiB` | RocksDB background flush/compaction write rate ceiling (`0` disables). |
| `--spill-compression` | `ROCKSQL_SPILL_COMPRESSION` | `lz4` | `lz4\|zstd\|none\|off` | Default session `spill_compression` codec. |
| `--temp-file-limit` | `ROCKSQL_TEMP_FILE_LIMIT` | `4GiB` | `0..1TiB` | Cumulative spill disk quota across all sessions/txns (`0` = unlimited; `53100` on breach). |
| `--spill-io-limit-bytes-per-sec` | `ROCKSQL_SPILL_IO_LIMIT_BYTES_PER_SEC` | `0` (unlimited) | `0..10GiB` | Write bandwidth limit for spill files (`SpillEngine`). |

### 2.4 Group Commit, Large Transactions, MVCC GC & `AUTO-ANALYZE`

| CLI Flag | Env Variable | Default | Valid Range | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--group-commit-delay-us` | `ROCKSQL_GROUP_COMMIT_DELAY_US` | `0` | `0..1000000` | Optional leader batching wait window in microseconds. `0` uses natural backlog coalescing on fast disks (`< 300 µs`), single writers, or `sync_wal = false`, and automatically enables cross-platform EMA-scaled adaptive coalescing (`min(ema / 16, 200 µs)`) under multi-writer `sync_wal = true` pressure when `ema_wal_sync_us >= 300 µs` and `max_batch_size >= 2`. |
| `--group-commit-max-batch-size` | `ROCKSQL_GROUP_COMMIT_MAX_BATCH_SIZE` | `64` | `1..10000` | Max DML transactions coalesced into one RocksDB `WriteBatch`. |
| `--group-commit-max-batch-bytes` | `ROCKSQL_GROUP_COMMIT_MAX_BATCH_BYTES` | `4MiB` | `1B..1GiB` | Soft byte cap per coalesced `WriteBatch` (oversized solo txns still commit). |
| `--txn-buffer-spill-bytes` | `ROCKSQL_TXN_BUFFER_SPILL_BYTES` | `16MiB` | `0..1GiB` | Per-txn write-buffer RAM threshold before spilling to `<data_dir>/tmp` (`0` disables). |
| `--txn-max-write-bytes` | `ROCKSQL_TXN_MAX_WRITE_BYTES` | `0` (unlimited) | `0..64GiB` | Optional hard cap on total active write payload per txn (`53400` on breach). |
| `--txn-commit-chunk-bytes` | `ROCKSQL_TXN_COMMIT_CHUNK_BYTES` | `16MiB` | `64KiB..1GiB` | Per-chunk `WriteBatch` ceiling for large streaming DML/DDL commits. |
| `--gc-interval-ms` | `ROCKSQL_GC_INTERVAL_MS` | `30000` | `>= 0` (`0` disables) | Background MVCC GC, deferred-drop reclamation, and columnar compaction sweep interval. |
| `--auto-analyze-interval-ms` | `ROCKSQL_AUTO_ANALYZE_INTERVAL_MS` | `5000` | `0..3600000` | Background `AUTO-ANALYZE` polling interval (`0` disables). |
| `--auto-analyze-threshold` | `ROCKSQL_AUTO_ANALYZE_THRESHOLD` | `50` | `1..100000000` | Base committed row modifications before a table is due for `AUTO-ANALYZE`. |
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

```bash
./build/rocksql-server --config /etc/rocksql/rocksql.toml
```

---

## 3. Complete GUC Reference (All 60 Parameters)

`GucRegistry` (`src/server/guc_registry.cpp`) registers **60 configuration parameters** (61 lookup keys including PostgreSQL's `"time zone"` alias) via `SET [SESSION | LOCAL] <name> {= | TO} <val | DEFAULT>`, `RESET <name | ALL>`, and `SHOW <name>`. (`SHOW ALL` is rejected with `0A000`.)

**Transactional GUC semantics**:
- `SET` updates both `session` and `effective` values (persisting past `COMMIT`).
- `SET LOCAL` updates only `effective` inside an active transaction (reverted on `COMMIT`; outside a transaction it validates and acts as a no-op).
- `ROLLBACK` restores pre-`BEGIN` values for both `SET` and `SET LOCAL`; `ROLLBACK TO SAVEPOINT` unwinds post-savepoint changes.
- `GLOBAL_ADMIN` parameters (`rocksql.log_level`, `rocksql.log_components`) apply process-wide immediately on `SET`/`RESET`, reject `SET LOCAL` with `55P02`, and are preserved across `RESET ALL` so connection pooler resets never clobber live operator debug verbosity.
- Unknown GUC names return `42704`; `SET` on `POSTMASTER_RO` returns `55P02`; `SET` on `INTERNAL_RO` returns `0A000`.

### 3.1 Writable `USERSET` Parameters (39 + `"time zone"` alias)

| Parameter | Default | Accepted Values / Range | Description |
| :--- | :--- | :--- | :--- |
| `statement_timeout` | `0` (from CLI) | `0..2147483647ms` (`ms`, `s`, `min`, `h`, `d`) | Per-statement execution timeout (`0` disables; `57014` on expiry). |
| `idle_in_transaction_session_timeout` | `5min` (CLI) / `0` (embedded) | `0..2147483647ms` | Max idle time inside an open transaction (`25P03` on expiry). |
| `lock_timeout` | `0` (from CLI) | `0..2147483647ms` | Max wait time for row locks and table MDL (`55P03` on expiry). |
| `log_min_duration_statement` | `200ms` (from `--slow-query-ms`, `-1` if `0`) | `-1`, `0`, or `1..2147483647ms` | Per-session slow-statement logging threshold (`-1` disables, `0` logs every statement, `> 0` logs statements `>= N ms`). |
| `work_mem` | `4MB` (or auto `4MB..64MB` from budget) | `64kB..1GB` (bare integer = `kB`; units `B`, `kB`, `MB`, `GB`) | Per-operator memory threshold before spilling to `SpillEngine`. |
| `max_parallel_workers_per_gather` | `2` (from CLI) | `0..64` | Max intra-query parallel workers (`0` disables parallelism; further capped by `olap_max_cores`). |
| `enable_seqscan` | `on` | PG bool (`on/off`, `true/false`, `t/f`, `yes/no`, `y/n`, `1/0`) | Soft-disables (`+1e10` cost) row-store `SeqScan`. |
| `enable_columnar_scan` | `on` | PG bool | Enables/disables optimizer routing to `ColumnarScan` on PAX replicas. |
| `enable_indexscan` | `on` | PG bool | Soft-disables `IndexScan` candidates. |
| `enable_multi_index_scan` | `on` | PG bool | Enables/disables `MultiIndexScan` (`BitmapOr` / `BitmapAnd` PK-RID merge). |
| `enable_hashjoin` | `on` | PG bool | Soft-disables `HashJoin`. |
| `enable_mergejoin` | `on` | PG bool | Soft-disables `MergeJoin`. |
| `enable_nestloop` | `on` | PG bool | Soft-disables `NestedLoopJoin`. |
| `enable_inlj` | `on` | PG bool | Soft-disables `IndexNestedLoopJoin`. |
| `enable_runtime_filter` | `on` (from CLI) | PG bool | Enables/disables HashJoin-to-scan Runtime Filter pushdown. |
| `enable_eager_aggregation` | `on` | PG bool | Enables/disables partial aggregation pushdown below joins. |
| `enable_partitioned_topn` | `on` | PG bool | Enables/disables `ROW_NUMBER`/`RANK`/`DENSE_RANK` `<= k` -> `PartitionedTopN` rewrite. |
| `enable_cost_based_cte` | `on` | PG bool | Enables/disables cost-based CTE inlining vs. materialization. |
| `enable_extended_stats` | `on` | PG bool | Enables/disables multi-column `mcv`/`dependencies`/`ndistinct` selectivity estimation. |
| `enable_exponential_backoff` | `on` | PG bool | Enables/disables exponential-backoff selectivity damping for uncorrelated predicates. |
| `enable_aqe` | `on` | PG bool | Enables/disables Adaptive Query Execution (`empty-build-skip`, `inlj-to-hashjoin`, `dop-adjusted`). |
| `enable_psp_cache` | `on` | PG bool | Enables/disables Parameter-Sensitive Plan (PSP) variant caching. |
| `enable_spill_compression` | `on` | PG bool | Sets `spill_compression` to `none` (`off`) or `lz4` if previously `none` (`on`). |
| `spill_compression` | `lz4` (from CLI) | `lz4 \| zstd \| none \| off` | Codec for spilled blocks and framed spill streams. |
| `seq_page_cost` | `1` | Finite double in `[0, 1e9]` | Optimizer `SeqScan` per-row I/O weight. |
| `random_page_cost` | `4` | Finite double in `[0, 1e9]` | Optimizer non-covering secondary `IndexScan` / INLJ I/O weight. |
| `parallel_setup_cost` | `1000` | Finite double in `[0, 1e9]` | Optimizer parallel worker spawn & barrier cost weight. |
| `parallel_tuple_cost` | `0.1` | Finite double in `[0, 1e9]` | Optimizer per-tuple parallel combine cost weight. |
| `application_name` | `""` (or client startup) | Arbitrary string | Session label mirrored live into `pg_stat_activity.application_name`. |
| `search_path` | `"$user", public` | Comma-separated identifiers (empty `''` allowed) | Schema resolution order for unqualified relation/type names. |
| `plan_cache_mode` | `auto` | `auto \| force_generic_plan \| force_custom_plan` | Controls prepared-statement Generic vs. Custom plan selection. |
| `timezone` (alias `time zone`) | `UTC` (or startup) | IANA name (`America/New_York`), `UTC`, or fixed offset (`+08:00`) | Active session timezone for `TIMESTAMPTZ` formatting, casts, `current_date`, and `date_trunc`. |
| `hnsw.ef_search` | `40` | Integer `[1, 1000]` | HNSW search candidate beam width (`PhysicalVectorIndexScan`). |
| `hnsw.iterative_scan` | `relaxed_order` | `off \| relaxed_order \| strict_order` | Iterative filtered HNSW expansion mode when a `WHERE` filter rejects ANN candidates. |
| `hnsw.max_scan_tuples` | `20000` | Integer `[1, 1000000]` | Maximum HNSW candidates visited during iterative filtered scan before exact fallback. |
| `hnsw.catchup_timeout_ms` | `200` | Integer `[0, 60000]` | Max wait for HNSW `visible_ts` catch-up before falling back to exact row-store scan. |
| `hnsw.rerank_factor` | `0` (auto) | Integer `[0, 64]` | Exact re-ranking oversampling multiplier for quantized HNSW graphs (`0` = automatic per-quantization default: `none=1`, `fp16=1`, `sq8=2`, `bq=4`; `1..64` = explicit multiplier). |
| `bm25.catchup_timeout_ms` | `200` | Integer `[0, 60000]` | Max wait for BM25 `visible_ts` catch-up before exact row-store fallback. |
| `trigram.catchup_timeout_ms` | `200` | Integer `[0, 60000]` | Max wait for Trigram `visible_ts` catch-up before exact row-store fallback. |

### 3.2 Process-Global Runtime `GLOBAL_ADMIN` Parameters (2)

Mutable via `SET` / `RESET` / `= DEFAULT` (takes effect immediately across all threads via lock-free atomics, audited via `AUDIT INFO`, preserved across `RESET ALL`, and preserved across `SIGHUP` log reopen); `SET LOCAL` returns `55P02`:

| Parameter | Default | Accepted Values | Description |
| :--- | :--- | :--- | :--- |
| `rocksql.log_level` | `info` (from `--log-level`) | `trace\|debug\|info\|warn\|warning\|error\|err\|critical\|crit\|off` | Live process-global minimum log level. `RESET` restores startup `--log-level`. |
| `rocksql.log_components` | `""` (from `--log-components`) | Comma-separated `comp=level` pairs (or `""` / `comp=default`) | Live per-component verbosity overrides (`ops`, `audit`, `sql`, `storage`, `txn`, `columnar`, `governance`, `exec`, `optimizer`). `RESET` restores startup `--log-components`. |

### 3.3 Startup Read-Only `POSTMASTER_RO` Parameters (12)

Inspectable via `SHOW <name>`; `SET` returns `55P02` (`cant_change_runtime_param`):

| Parameter | Formatting | Source |
| :--- | :--- | :--- |
| `total_memory_budget` | Size (`B`/`kB`/`MB`/`GB`) | Effective `DbConfig::total_memory_budget_bytes` |
| `max_query_memory` | Size | Effective `DbConfig::max_query_memory_bytes` |
| `block_cache_bytes` | Size | Effective `DbConfig::block_cache_bytes` |
| `rocksdb_write_buffer_bytes` | Size | Effective `DbConfig::rocksdb_write_buffer_bytes` |
| `rocksdb_max_background_jobs` | Integer | `DbConfig::rocksdb_max_background_jobs` |
| `rocksdb_rate_limit_bytes_per_sec` | Integer (bytes/s) | `DbConfig::rocksdb_rate_limit_bytes_per_sec` |
| `temp_file_limit` | Size | `DbConfig::temp_file_limit_bytes` |
| `spill_io_limit_bytes_per_sec` | Integer (bytes/s) | `DbConfig::spill_io_limit_bytes_per_sec` |
| `gc_interval_ms` | Integer (ms) | `DbConfig::gc_interval_ms` |
| `auto_analyze_interval_ms` | Integer (ms) | `DbConfig::auto_analyze_interval_ms` |
| `worker_threads` | Integer | Resolved `ConcurrencyPolicy::compute_cores` |
| `olap_max_cores` | Integer | Resolved `ConcurrencyPolicy::olap_max_cores` |

### 3.4 Internal Read-Only `INTERNAL_RO` Parameters (7)

Inspectable via `SHOW <name>`; `SET` returns `0A000` (`feature_not_supported`):
- `server_version` -> `"16.0 (RockSQL)"`
- `transaction_isolation`, `transaction_read_only`, `transaction_deferrable` -> active transaction characteristics (or session defaults when idle)
- `default_transaction_isolation` (`"repeatable read"`), `default_transaction_read_only` (`"off"`), `default_transaction_deferrable` (`"off"`) -> controlled via `SET SESSION CHARACTERISTICS AS TRANSACTION`

---

## 4. `pg_catalog` Virtual Tables & Live Telemetry Views

`VirtualCatalogRegistry` (`src/catalog/pg_catalog/`) exposes **37 virtual relations** under `pg_catalog`: **25 live** relations (`10` schema relations in `pg_live_catalog_tables.cpp` + `15` runtime/telemetry views in `rocksql_telemetry_views.cpp`), **3 static** relations, and **9 empty** compatibility views for `psql` introspection.

### 4.1 Complete Inventory of All 37 Virtual Relations

| Category | Count | Relations |
| :--- | :---: | :--- |
| **Live Metadata** | 12 | `pg_namespace`, `pg_type`, `pg_class` (tables `'r'`, indexes `'i'`, sequences `'S'`, views `'v'`), `pg_attribute`, `pg_index`, `pg_attrdef`, `pg_constraint` (`'p'`, `'u'`, `'c'`, `'f'`), `pg_views`, `pg_sequence`, `pg_depend`, `pg_statistic_ext`, `pg_stats_ext` |
| **Live Activity & Locks** | 2 | `pg_stat_activity`, `pg_locks` |
| **Live RockSQL Telemetry** | 11 | `rocksql_memory_pools`, `rocksql_storage_stats`, `rocksql_spill_stats`, `rocksql_scheduler_stats`, `rocksql_columnar_replicas`, `rocksql_vector_indexes`, `rocksql_text_indexes`, `rocksql_notify_stats`, `rocksql_copy_stats`, `rocksql_log_stats`, `rocksql_flight_recorder` |
| **Static Built-Ins** | 3 | `pg_am` (`heap`=2, `btree`=403, `hnsw`=600, `bm25`=601, `trigram`=602), `pg_collation` (`default`=100), `pg_roles` (`rocksql`=10 superuser) |
| **Empty Compatibility Views** | 9 | `pg_inherits`, `pg_tablespace`, `pg_publication`, `pg_publication_namespace`, `pg_publication_rel`, `pg_policy`, `pg_rewrite`, `pg_trigger`, `pg_rules` |

### 4.2 `pg_catalog.pg_stat_activity` (17 Columns)

| Column | Type | Meaning |
| :--- | :--- | :--- |
| `datid` / `datname` | `INT8` / `TEXT` | Database OID (`16384`) and name (`'rocksql'`). |
| `pid` | `INT4` | Unique session backend PID (pass to `pg_cancel_backend` / `pg_terminate_backend`). |
| `usename` / `application_name` / `client_addr` | `TEXT` | Connected user, `application_name` GUC, and remote peer address (`NULL` for embedded sessions). |
| `backend_start`, `xact_start`, `query_start`, `state_change` | `TIMESTAMP` | UTC timestamps of session creation, open transaction start, current/last query start, and last state transition. |
| `state` | `TEXT` | `'active'`, `'idle'`, `'idle in transaction'`, `'idle in transaction (aborted)'`. |
| `backend_xid` / `backend_xmin` | `INT8` | Active transaction ID and its pinned MVCC snapshot `read_ts` (`NULL` when idle). |
| `query` | `TEXT` | Currently executing or most recently executed SQL text. |
| `wait_event_type` / `wait_event` | `TEXT` | Live blocking wait state (e.g., `('CPU', 'OlapThrottle')`, `('Timeout', 'PgSleep')`, `('WAL', 'WalSync')`, `('WAL', 'WalSyncWait')`, `('WAL', 'GroupCommit')`, and lock/replica catch-up waits; `NULL` when running on CPU or idle). |
| `workload_tier` | `TEXT` | Active MLFQ tier (`'L0_TXN_CONTROL'`, `'L0_OLTP'`, `'L1_INTERACTIVE'`, `'L2_OLAP'`; `NULL` when idle). |

### 4.3 `pg_catalog.pg_locks` (8 Columns)

| Column | Type | Meaning |
| :--- | :--- | :--- |
| `locktype` | `TEXT` | `'tuple'` (row lock or tuple-granularity SSI predicate), `'relation'` (table MDL or escalated SSI relation lock), `'object'` (index/sequence/type/schema MDL). |
| `database` / `relation` | `INT8` | Database OID (`16384`) and `pg_class.oid` (`16384 + table_id`, or `NULL` for unresolved object MDL). |
| `transactionid` / `pid` | `INT8` / `INT4` | Owning transaction ID and backend PID (`NULL` for post-commit retained SSI records). |
| `mode` | `TEXT` | Tuple: `ShareLock`, `ExclusiveLock`. Relation/Object MDL: `AccessShareLock`, `RowExclusiveLock`, `ShareUpdateExclusiveLock`, `ShareLock`, `ShareRowExclusiveLock`, `AccessExclusiveLock`. SSI: `SIReadLock`. |
| `granted` / `waitstart` | `BOOLEAN` / `TIMESTAMP` | `true` for held locks; `false` with wait enqueue timestamp for blocked waiters. |

### 4.4 `pg_catalog.rocksql_memory_pools` (6 Columns, 8 Rows)

Emits one row per pool tier (`root`, `oltp_shielded`, `olap_spillable`, `non_spillable`, `txn_write`, `columnar_cache`, `vector_index`, `text_index`):

| Column | Type | Meaning |
| :--- | :--- | :--- |
| `pool_name` | `TEXT` | Tier name: `root`, `oltp_shielded`, `olap_spillable`, `non_spillable`, `txn_write`, `columnar_cache`, `vector_index`, `text_index`. |
| `used_bytes` | `INT8` | Current live tracked bytes in this tier (`root` = unified total across all 7 tiers). |
| `peak_bytes` | `INT8` | High-water mark since startup. |
| `limit_bytes` | `INT8` | Effective ceiling (`global_limit` for `root`/`txn_write`/`columnar_cache`; `oltp_shield` for `oltp_shielded`; `global_limit - oltp_shield` for `olap_spillable`/`non_spillable`; configured sub-caps for `vector_index`/`text_index`; `0` = unlimited). |
| `active_spillable_groups` | `INT4` | Number of active spillable operator stages currently sharing fair-share memory arbitration. |
| `elastic_block_cache_bytes` | `INT8` | Current dynamically sized RocksDB BlockCache capacity (`0` when elastic cache is disabled). |

### 4.5 `pg_catalog.rocksql_storage_stats` (17 Columns, 1 Row)

| Column | Type | Meaning |
| :--- | :--- | :--- |
| `block_cache_capacity_bytes` | `INT8` | Current RocksDB LRU BlockCache capacity. |
| `block_cache_min_bytes` / `block_cache_max_bytes` | `INT8` | Lower and upper elastic BlockCache bounds (equal when fixed). |
| `block_cache_usage_bytes` | `INT8` | Current resident bytes inside RocksDB BlockCache. |
| `block_cache_hits` / `block_cache_misses` | `INT8` | Cumulative RocksDB block cache hit/miss counters. |
| `write_buffer_capacity_bytes` / `write_buffer_usage_bytes` | `INT8` | Independent RocksDB `WriteBufferManager` limit and current MemTable usage. |
| `l0_file_count` | `INT8` | Current Level-0 SST file count across RocksDB column families. |
| `pending_compaction_bytes` | `INT8` | Estimated RocksDB bytes queued for background compaction. |
| `is_write_stopped` | `BOOLEAN` | `true` if RocksDB has engaged hard write stall protection. |
| `delayed_write_rate_bps` | `INT8` | Active RocksDB write slowdown rate in bytes/sec (`0` when unstalled). |
| `total_sst_bytes` | `INT8` | Total live SST disk footprint across all column families. |
| `current_ts` | `INT8` | Latest durably published MVCC commit timestamp (`CommitWatermarkTracker::VisibleTs()`). |
| `oldest_active_read_ts` | `INT8` | Lowest `read_ts` pinned by any active transaction (`current_ts` when idle). |
| `full_history_ts_low` | `INT8` | Harmonized RocksDB UDT GC watermark across `cf_meta`, `cf_data`, and `cf_index`. |
| `pending_deferred_drops` | `INT8` | Queued physical drop ranges / retired columnar replica directories awaiting GC safety. |

### 4.6 `pg_catalog.rocksql_spill_stats` (13 Columns, 1 Row)

| Column | Type | Meaning |
| :--- | :--- | :--- |
| `active_blocks` / `resident_blocks` / `pinned_blocks` | `INT8` | Live `SpillEngine` logical blocks, currently in-RAM blocks, and pinned blocks. |
| `resident_bytes` | `INT8` | Resident RAM bytes held by `SpillEngine` blocks. |
| `live_disk_bytes` / `max_disk_bytes` | `INT8` | Currently live spilled disk bytes vs. `--temp-file-limit` (`0` = unlimited). |
| `total_spilled_bytes_disk` / `total_spilled_bytes_raw` | `INT8` | Cumulative compressed disk bytes and uncompressed payload bytes spilled since startup. |
| `eviction_count` / `reload_count` | `INT8` | Cumulative block evictions to disk and reloads from disk. |
| `active_stream_files` / `active_sorted_files` | `INT8` | `active_stream_files` counts open `SpillStream` (`Sort`, `MergeJoin`, `CTE`) and single-fd `SpillBackingFile` (`HashJoin`, `HashAgg`, `Distinct`, `SetOp`, `RecursiveUnion`, `StreamAgg`) files; `active_sorted_files` counts `SortedSpillFile`s (`TxnWriteBuffer`, `UpdatePlanBuffer`, `DmlTargetPkSet`). |
| `write_rate_limit_bps` | `INT8` | Configured `--spill-io-limit-bytes-per-sec` (`0` = unlimited). |

### 4.7 `pg_catalog.rocksql_scheduler_stats` (20 Columns, 1 Row)

| Column | Type | Meaning |
| :--- | :--- | :--- |
| `compute_cores` | `INT4` | Resolved general compute core budget (`--worker-threads` or `max(4, hw)`). |
| `olap_max_cores` / `interactive_max_cores` | `INT4` | Hard core cap for `L2_OLAP` (`max(1, cores/2)`) and combined `L1+L2` (`ceil(3/4 * cores)`). |
| `max_threads` | `INT4` | Hard general OS thread ceiling including elastic blocking compensation. |
| `active_compute_threads`, `active_l1_threads`, `active_l2_threads` | `INT4` | Non-blocked threads currently executing compute across all tiers / `L1` / `L2`. |
| `blocked_threads`, `live_os_threads`, `peak_os_threads` | `INT4` | Currently parked blocking-wait threads, live OS threads, and peak OS thread count. |
| `l0_control_queued`, `l0_oltp_queued`, `l1_queued`, `l2_queued` | `INT8` | Current queue depths across the 4 MLFQ tiers. |
| `demotions_l0_to_l1`, `demotions_l1_to_l2` | `INT8` | Cumulative mid-flight query tier demotions. |
| `cooperative_yields` | `INT8` | Cumulative cooperative yields by `L1`/`L2` workers deferring to waiting `L0` tasks. |
| `rejected_submissions` | `INT8` | Tasks rejected due to `max_queued_tasks` (`4096`) backpressure (`L0_TXN_CONTROL` bypasses). |
| `gc_thread_running` / `auto_analyze_thread_running` | `BOOLEAN` | Liveness flags for background MVCC GC and `AUTO-ANALYZE` loops. |

### 4.8 `pg_catalog.rocksql_columnar_replicas` (18 Columns, 1 Row per Replicated Table)

| Column | Type | Meaning |
| :--- | :--- | :--- |
| `table_id`, `schema_name`, `table_name`, `replica_id` | `INT4`/`TEXT`/`INT8` | Table identifier, qualified name, and monotonic `r_<replica_id>` directory ID. |
| `state` | `TEXT` | `'READY'`, `'BACKFILLING'`, `'RESYNCING'`, or `'DROPPING'`. |
| `compression` | `TEXT` | Outer PAX block codec (`'zstd'`, `'lz4'`, `'none'`). |
| `row_group_target_rows` | `INT4` | Target rows per PAX RowGroup (`1024..1048576`, default `65536`). |
| `applied_ts` | `INT8` | Highest commit timestamp durably persisted in `manifest.pb`. |
| `visible_ts` | `INT8` | Highest commit timestamp visible to `ColumnarScan` (including in-memory `DeltaStore`). |
| `lag_ts` | `INT8` | `max(0, current_ts - visible_ts)` — real-time visibility lag behind OLTP commits. |
| `segment_count` / `row_group_count` | `INT8` | Number of live immutable `.pax` segment files and total RowGroups. |
| `live_rows` / `deleted_rows` / `delta_rows` | `INT8` | Live rows in `.pax` segments, soft-deleted rows in `.del` bitmaps, and unflushed rows in `DeltaStore`. |
| `compressed_bytes` / `uncompressed_bytes` | `INT8` | On-disk compressed `.pax` payload vs. uncompressed logical size. |
| `compaction_count` | `INT8` | Cumulative PAX background compactions completed for this replica. |

### 4.9 `pg_catalog.rocksql_log_stats` (12 Columns, 1 Row)

| Column | Type | Meaning |
| :--- | :--- | :--- |
| `global_level` | `TEXT` | Active process-global minimum log level (`trace`..`off`). |
| `format` | `TEXT` | Active structured encoding (`text` or `json`). |
| `component_levels` | `TEXT` | Active per-component verbosity overrides sorted by component (empty string if none). |
| `async_mode` | `BOOLEAN` | `true` when `TRACE..WARN` records use the bounded async queue (standalone default). |
| `async_queue_size` | `INT8` | Configured async ring capacity (`8192` in standalone mode, `0` when synchronous). |
| `dropped_messages` | `INT8` | Monotonic cumulative async overrun drops (preserved across `SIGHUP` log reopens). |
| `emitted_trace`, `emitted_debug`, `emitted_info`, `emitted_warn`, `emitted_error`, `emitted_critical` | `INT8` | Cumulative emitted log records per severity level since startup. |

### 4.10 `pg_catalog.rocksql_flight_recorder` (11 Columns, Newest-First Snapshot)

Lock-free SQL view over RockSQL's 2 MiB sharded in-memory Flight Recorder ring buffer (`16 × 2048 × 64B` cache-line-aligned atomic slots). Like `pg_stat_activity`, `pg_locks`, and `rocksql_log_stats`, both `rocksql_flight_recorder` and `SELECT rocksql_dump_diagnostics([max_events])` bypass table MDL acquisition (`IsLockFreeTableRef` / `IsLockFreeExpr`), ensuring operators can inspect recent internal engine causality even during severe lock or DDL pile-ups:

| Column | Type | Meaning |
| :--- | :--- | :--- |
| `seq` | `INT8` | Per-shard monotonic committed slot sequence number. |
| `ts` | `TIMESTAMP` | UTC wall-clock timestamp of the recorded transition (microsecond precision). |
| `tid` | `INT8` | OS thread identifier (`GetCurrentOsTid()`). |
| `comp` | `TEXT` | Engine logging component (`ops`, `storage`, `txn`, `columnar`, `governance`, `exec`, `optimizer`). |
| `event` | `TEXT` | Canonical snake_case Flight Recorder event code (e.g., `aqe_inlj_to_hj`, `op_spill_start`, `hj_skew_slice`, `dphyp_budget_exceeded`, `join_goo_fallback`, `psp_variant_evict`, `plan_cache_invalidate`, `wal_sync_slow`, `deadlock_detected`, `mem_pool_exhausted`). |
| `conn_id` | `INT4` | Active session connection ID from `CurrentLogContext()` (`0` for background threads). |
| `txn_id` | `INT8` | Active transaction ID (`0` when outside a transaction). |
| `query_id` | `INT8` | Active query ID (`0` for background tasks). |
| `arg0`, `arg1`, `arg2` | `INT8` | Event-specific compact numeric telemetry payload (e.g., row counts, elapsed µs, partition depth, join leaf counts, bucket keys). |

### 4.11 Sidecar Index, Pub/Sub & `COPY` Telemetry Views (`rocksql_telemetry_views.cpp`)

- **`pg_catalog.rocksql_vector_indexes`**: Per-index HNSW state (`table_id`, `index_id`, `schema_name`, `table_name`, `index_name`, `artifact_id`, `state`, `metric`, `dim`, `m`, `ef_construction`, `applied_ts`, `visible_ts`, `lag_ts`, `live_vectors`, `deleted_vectors`, `delta_vectors`, `graph_bytes`, `compaction_count`, `quantization`, `reload_count`).
- **`pg_catalog.rocksql_text_indexes`**: Per-index BM25/Trigram state (`table_id`, `index_id`, `schema_name`, `table_name`, `index_name`, `artifact_id`, `state`, `tokenizer`, `k1`, `b`, `weights`, `applied_ts`, `visible_ts`, `lag_ts`, `live_docs`, `deleted_docs`, `delta_docs`, `num_terms`, segment/memory fields).
- **`pg_catalog.rocksql_notify_stats`** (1 Row): `active_listeners`, `active_channels`, `total_subscriptions`, `pending_notifications`, `pending_bytes`, `total_published`, `total_delivered`, `total_dropped`.
- **`pg_catalog.rocksql_copy_stats`** (1 Row): `active_copy_sessions`, `total_copy_in`, `total_copy_out`, `total_rows_imported`, `total_rows_exported`, `total_rows_skipped`, `total_bytes_in`, `total_bytes_out`.

---

## 5. Operational Runbooks

### 5.1 Memory Sizing & Diagnosing Pressure (`53200`)

1. **Default production sizing**: Prefer `--total-memory-budget` (e.g., 50%–70% of container RAM) rather than tuning sub-budgets manually. This enables elastic BlockCache resizing so idle OLAP RAM automatically boosts OLTP read caching and shrinks cleanly under analytical spikes.
2. **Inspect tier distribution**:
   ```sql
   SELECT pool_name,
          used_bytes / 1048576 AS used_mb,
          peak_bytes / 1048576 AS peak_mb,
          limit_bytes / 1048576 AS limit_mb,
          active_spillable_groups,
          elastic_block_cache_bytes / 1048576 AS elastic_cache_mb
   FROM pg_catalog.rocksql_memory_pools;
   ```
3. **If queries fail with `53200` (`out_of_memory`)**:
   - Check `non_spillable` and `txn_write` rows. High `txn_write` indicates oversized uncommitted transactions: lower `--txn-buffer-spill-bytes` (default `16MiB`) or set `--txn-max-write-bytes` to guard against runaway writes.
   - Lower session `work_mem` (default `4MB`, or auto-derived `4MB..64MB` when `--total-memory-budget` is set) if many concurrent analytical queries hold high `active_spillable_groups`.
   - Ensure `columnar_cache` is accounted within budget when many wide tables hold active PAX replicas.

### 5.2 Columnar Replica Lifecycle & Lag Monitoring

1. **Enable online without blocking OLTP** (must run outside `BEGIN`):
   ```sql
   ALTER TABLE orders SET (
       columnar_replica = on,
       columnar_compression = 'zstd',
       columnar_row_group_rows = 65536
   );
   ```
2. **Monitor replica health, lag, and delete bloat**:
   ```sql
   SELECT schema_name || '.' || table_name AS relation,
          state, compression, lag_ts,
          segment_count, live_rows, deleted_rows, delta_rows,
          CASE WHEN compressed_bytes > 0
               THEN ROUND(CAST(uncompressed_bytes AS NUMERIC) / compressed_bytes, 2)
               ELSE 0 END AS comp_ratio,
          compaction_count
   FROM pg_catalog.rocksql_columnar_replicas;
   ```
3. **Interpreting anomalies**:
   - **Growing `lag_ts` or `fallback=row_store` in `EXPLAIN ANALYZE`**: Check `rocksql_scheduler_stats` (`l1_queued`, `active_l1_threads`) since `ReplicaSyncWorker` runs cooperatively at `L1_INTERACTIVE`. If a long-running query pins CPU without yielding, increase `--worker-threads` or reduce `--olap-max-cores`.
   - **High `delta_rows` or `deleted_rows` (>20% of `live_rows`)**: `DeltaStore` auto-flushes at `16 MiB` and compaction triggers automatically at `>= 8` segments or `>= 20%` reclaimable deletes during GC sweeps (`--gc-interval-ms`). Run `VACUUM;` manually to force an immediate flush and compaction once no older snapshots pin `oldest_active_read_ts`.
   - **Disable cleanly**: `ALTER TABLE orders RESET (columnar_replica);` detaches the replica and schedules physical directory removal (`<data_dir>/columnar/r_<id>`) via `DeferredDropQueue`.

### 5.3 Diagnosing Write Stalls, Spill Exhaustion (`53100`) & Lock Contention

- **RocksDB write stalls & MVCC GC lag**:
  ```sql
  SELECT l0_file_count,
         pending_compaction_bytes / 1048576 AS pending_comp_mb,
         is_write_stopped, delayed_write_rate_bps,
         current_ts - oldest_active_read_ts AS mvcc_pin_lag,
         current_ts - full_history_ts_low AS gc_lag,
         pending_deferred_drops
  FROM pg_catalog.rocksql_storage_stats;
  ```
  - If `is_write_stopped = true` or `l0_file_count` climbs persistently: raise `--rocksdb-rate-limit-bytes-per-sec` (default `100 MiB/s`) and/or `--rocksdb-background-jobs`, and check if a stalled transaction is pinning `oldest_active_read_ts`.
  - Find pinning sessions:
    ```sql
    SELECT pid, state, backend_xmin, xact_start, wait_event_type, wait_event, query
    FROM pg_stat_activity
    WHERE backend_xmin IS NOT NULL
    ORDER BY backend_xmin ASC;
    ```
- **Spill quota exhaustion (`53100 disk_full`)**:
  ```sql
  SELECT live_disk_bytes / 1048576 AS live_mb,
         max_disk_bytes / 1048576 AS limit_mb,
         active_stream_files, active_sorted_files,
         eviction_count, reload_count
  FROM pg_catalog.rocksql_spill_stats;
  ```
  - Raise `--temp-file-limit` (default `4 GiB`), verify `spill_compression` is `lz4` or `zstd` (not `none`), or cancel the offending analytical query with `SELECT pg_cancel_backend(<pid>);`.
- **Lock contention & blocked sessions**:
  ```sql
  SELECT l.pid, a.state, l.locktype, c.relname, l.mode, l.granted, l.waitstart, a.query
  FROM pg_locks l
  LEFT JOIN pg_stat_activity a ON a.pid = l.pid
  LEFT JOIN pg_class c ON c.oid = l.relation
  ORDER BY l.granted ASC, l.waitstart ASC;
  ```
  - Cancel a blocked/blocking query (`SELECT pg_cancel_backend(<pid>);`) or sever an idle-in-transaction holder (`SELECT pg_terminate_backend(<pid>);`). Set `--lock-timeout-ms` and `--idle-in-transaction-timeout-ms` to prevent indefinite piling.

### 5.4 Graceful Shutdown & Crash Recovery

#### Graceful Shutdown (`SIGINT` / `SIGTERM`)
`PgServer::Stop()` cancels active sessions, closes both TCP and UDS acceptors on Reactor 0, FIFO-drains and closes client connections across all reactor shards `0..N-1`, joins every reactor thread, waits for all in-flight `CooperativeScheduler` wire tasks (`InflightWireTaskTracker::WaitDrained()`), unlinks `<unix_socket_dir>/.s.PGSQL.<port>`, and then tears down `Database::~Database()` in a strict 4-step order (`src/server/database.cpp`):
1. Stops `ResourceScheduler` (`CooperativeScheduler`, MVCC GC loop, and `AUTO-ANALYZE` loop) and joins all worker threads.
2. Detaches all cross-subsystem callbacks and flushes dirty `AUTO-ANALYZE` mutation counters to `cf_sys`.
3. Calls `SidecarCoordinator::FlushAndStopAll()` (flushing and stopping Columnar PAX, HNSW Vector, and BM25/Trigram Text sidecars cleanly).
4. Closes `ChangeStream`, detaches the elastic BlockCache hook, and closes RocksDB cleanly.

#### Automatic Crash Recovery (Post-`SIGKILL` / Power Loss)
On `Database::Open()`, recovery runs deterministically with zero manual intervention:
1. **RocksDB WAL replay & UDT watermark harmonization**: `RocksEngine::Open()` replays the RocksDB WAL and harmonizes `full_history_ts_low` across `cf_meta`, `cf_data`, and `cf_index`.
2. **Stale spill cleanup**: After acquiring RocksDB's exclusive directory `LOCK`, `CleanupStaleSpillFiles()` sweeps all orphaned `.spill` files under `<data_dir>/tmp`.
3. **Large-transaction rollback**: `TxnManager` recovers `meta:last_commit_ts` (harmonized with `FullHistoryTsLow()`) and idempotently rolls back any uncommitted `cf_sys["pending_large_txn:<ts>:*"]` streaming chunks back to exact `pending_ts - 1` state (safe across repeated crashes mid-recovery).
4. **Catalog & sequence recovery**: `Catalog::Load()` reloads UDT `cf_meta` definitions and restores durable sequence leases (advancing past any pre-crash lease boundary so `nextval()` / `_rowid` never collide).
5. **Zero-WAL sidecar recovery**: `SidecarCoordinator::RecoverOnOpen()` recovers Columnar PAX, HNSW Vector, and BM25/Trigram Text sidecars in deterministic order — sweeping stray staging dirs, validating checksums, and replaying `(applied_ts, recovered_ts]` from RocksDB UDT `cf_data` when `applied_ts + 1 >= FullHistoryTsLow()` (or rebuilding cleanly otherwise).

### 5.5 Structured Logging, Runtime Verbosity Tuning & `SIGHUP` Log Rotation

RockSQL emits all diagnostics through a single unified structured pipeline (`RSQL_LOG`, `src/common/obs/logging.hpp`; `spdlog` strictly `PRIVATE` inside `src/common/obs/logging.cpp`) across 9 components (`ops`, `audit`, `sql`, `storage`, `txn`, `columnar`, `governance`, `exec`, `optimizer`) with automatic thread-local correlation (`conn_id`, `txn_id`, `qid`, `tier`) propagated across `CooperativeScheduler` parallel workers:

- **Dual-track pipeline**: In standalone mode (`log_async = true`), `TRACE..WARN` records dispatch through a bounded 8192-message `overrun_oldest` async queue so disk/stderr stalls never block OLTP commits, while `ERROR` and `CRITICAL` bypass synchronously with immediate flush so fatal diagnostics survive abrupt crashes.
- **SQLSTATE severity classification**: Internal invariants (`XX000`) emit `ERROR`; operational contention, timeouts, and resource pressure (`40001`, `40P01`, `53100`, `53200`, `53300`, `53400`, `55P03`, `57014`, `57P01`, `25P03`, `08P01`, `2200H`) emit `WARN` at default `INFO`; routine application/syntax errors remain at `DEBUG`.
- **Live runtime verbosity tuning without restart**:
  ```sql
  -- Temporarily trace transactions and debug columnar sync across the node
  SET rocksql.log_components = 'txn=trace,columnar=debug';

  -- Log every statement in the current session only (transactional)
  SET log_min_duration_statement = 0;

  -- Inspect live log configuration, emitted counts, and async drops
  SELECT * FROM pg_catalog.rocksql_log_stats;

  -- Restore startup logging defaults
  RESET rocksql.log_components;
  RESET log_min_duration_statement;
  ```
- **External `logrotate` integration (`SIGHUP`)**: `rocksql-server` blocks `SIGHUP` before spawning logger/worker threads and handles it synchronously via `sigwait()` by reopening `--log-file` in place (`OPS INFO log_reopened`) while preserving live GUC log levels and monotonic `dropped_messages` counters:
  ```text
  /var/log/rocksql/server.log {
      daily
      rotate 14
      compress
      missingok
      notifempty
      postrotate
          kill -HUP $(cat /run/rocksql-server.pid) 2>/dev/null || true
      endscript
  }
  ```
- **Active-only 60s `health_summary` heartbeat**: Standalone servers emit one `OPS INFO health_summary` line every `--health-log-interval-ms` (`60000` ms) summarizing `active_conns`, `mem_used_bytes`, `block_cache_bytes`, `l0_files`, `pending_compaction_bytes`, `write_stopped`, `gc_ts_lag`, `pending_drops`, `spill_disk_bytes`, `sched_queued`, `columnar_max_lag_ts`, and `dropped_logs` whenever activity or any backlog exists, and stay completely silent when idle and healthy.
- **Lock-free in-memory Flight Recorder & on-demand diagnostics dump**: RockSQL maintains an always-on 2 MiB lock-free 16-shard ring buffer (`src/common/obs/flight_recorder.{hpp,cpp}`, ~10–15 ns write cost, zero heap allocations, zero `thread_local` state) capturing recent high-signal internal transitions across storage, transactions, governance, sidecar sync, execution (AQE adaptations, spill activations, hash-join skew slicing, sort multi-pass compaction, parallel gather fallbacks, DAG cycles), and optimizer/plan cache (DPhyp budget exhaustion, GOO/AST fallbacks, Stage 2 non-convergence, PSP variant evictions, plan cache invalidations).
  - **Automatic crash/fail-stop dump**: Any `CRITICAL` log event synchronously flushes up to 64 newest Flight Recorder records (`flight_recorder_dump_begin` / `flight_recorder_event` / `flight_recorder_dump_end`) via the emergency sync track with re-entrancy protection.
  - **On-demand SQL inspection (lock-free)**:
    ```sql
    -- Self-contained text report (live log stats + newest 100 Flight Recorder events; optional max_events 1..4096)
    SELECT rocksql_dump_diagnostics();
    SELECT rocksql_dump_diagnostics(50);

    -- Structured SQL filtering over recent internal transitions
    SELECT ts, comp, event, conn_id, txn_id, query_id, arg0, arg1, arg2
    FROM pg_catalog.rocksql_flight_recorder
    WHERE comp IN ('exec', 'optimizer')
    LIMIT 50;

    -- Enable verbose execution or optimizer tracing on demand without restart
    SET rocksql.log_components = 'exec=debug,optimizer=debug';
    ```
