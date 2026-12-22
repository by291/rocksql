#pragma once

// =============================================================================
// common/base/config.hpp — Engine & Server Configuration
// =============================================================================
//
// Centralizes the runtime knobs passed into `Database::Open`, `InitLogging`,
// and `PgServer` (populated either programmatically in embedded tests or from
// `rocksql-server` CLI flags, environment variables, or `--config` files).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <string>

namespace rocksql {

// Compression codec applied to spilled blocks, framed spill streams, and
// session `spill_compression` defaults.
enum class SpillCompressionCodec : uint8_t {
  NONE = 0,
  LZ4 = 1,
  ZSTD = 2,
};

// Filtered HNSW iterative scan policy controlled by session GUC
// `hnsw.iterative_scan` (matches `pgvector` 0.8+ semantics).
enum class HnswIterativeScanMode : uint8_t {
  OFF = 0,
  RELAXED_ORDER = 1,
  STRICT_ORDER = 2,
};

inline constexpr uint32_t kDefaultHnswEfSearch = 40;
inline constexpr uint32_t kMinHnswEfSearch = 1;
inline constexpr uint32_t kMaxHnswEfSearch = 1000;
inline constexpr uint32_t kDefaultHnswMaxScanTuples = 20000;
inline constexpr uint32_t kMaxHnswMaxScanTuples = 1000000;
inline constexpr uint64_t kDefaultHnswCatchupTimeoutMs = 200;
inline constexpr uint64_t kMaxHnswCatchupTimeoutMs = 60000;
// Rerank oversampling factor for quantized HNSW scans (`0` = automatic default
// per quantization mode: NONE=1, FP16=1, SQ8=2, BQ=4; `1..64` = explicit).
inline constexpr uint32_t kDefaultHnswRerankFactor = 0;
inline constexpr uint32_t kMaxHnswRerankFactor = 64;

// Catch-up wait timeout bounds for native BM25 full-text indexes
// (`bm25.catchup_timeout_ms`) and native Trigram indexes
// (`trigram.catchup_timeout_ms`).
inline constexpr uint64_t kDefaultBm25CatchupTimeoutMs = 200;
inline constexpr uint64_t kMaxBm25CatchupTimeoutMs = 60000;
inline constexpr uint64_t kDefaultTrigramCatchupTimeoutMs = 200;
inline constexpr uint64_t kMaxTrigramCatchupTimeoutMs = 60000;

// Runtime traversal and synchronization bounds for native CSR/CSC graph indexes
// (`graph.sync_wait_timeout_ms`, `graph.max_hops`, `graph.max_visited_nodes`).
inline constexpr uint64_t kDefaultGraphSyncWaitTimeoutMs = 5000;
inline constexpr uint64_t kMaxGraphSyncWaitTimeoutMs = 300000;
inline constexpr uint32_t kDefaultGraphMaxHops = 32;
inline constexpr uint32_t kMinGraphMaxHops = 1;
inline constexpr uint32_t kMaxGraphMaxHops = 1024;
inline constexpr uint64_t kDefaultGraphMaxVisitedNodes = 1000000;
inline constexpr uint64_t kMinGraphMaxVisitedNodes = 1000;
inline constexpr uint64_t kMaxGraphMaxVisitedNodes = 100000000;

// Runtime query and synchronization bounds for native STR-Tree spatial indexes
// (`spatial.catchup_timeout_ms`, `spatial.knn_batch_size`).
inline constexpr uint64_t kDefaultSpatialCatchupTimeoutMs = 200;
inline constexpr uint64_t kMaxSpatialCatchupTimeoutMs = 60000;
inline constexpr uint32_t kDefaultSpatialKnnBatchSize = 64;
inline constexpr uint32_t kMinSpatialKnnBatchSize = 1;
inline constexpr uint32_t kMaxSpatialKnnBatchSize = 4096;

// Tiered cold-partition `S_patch` automatic re-compaction trigger thresholds
// (`rocksql.tiered_patch_compact_rows`, `rocksql.tiered_patch_compact_bytes`).
inline constexpr uint64_t kDefaultTieredPatchCompactRows = 8192;
inline constexpr uint64_t kMinTieredPatchCompactRows = 1;
inline constexpr uint64_t kMaxTieredPatchCompactRows = 100000000ULL;
inline constexpr uint64_t kDefaultTieredPatchCompactBytes =
    8ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kMinTieredPatchCompactBytes = 4096ULL;
inline constexpr uint64_t kMaxTieredPatchCompactBytes =
    1024ULL * 1024ULL * 1024ULL;

// Stage 2C `APPEND_ONLY` (`USING pax`) dual-path write, background `S_stage`
// flush, and `L2_OLAP` compaction threshold defaults and bounds.
inline constexpr uint64_t kMinPaxDirectWriteMinRows = 0;
inline constexpr uint64_t kDefaultPaxDirectWriteMinRows = 4096;
inline constexpr uint64_t kMaxPaxDirectWriteMinRows = 10000000ULL;

inline constexpr uint64_t kMinPaxStagingFlushRows = 1;
inline constexpr uint64_t kDefaultPaxStagingFlushRows = 16384;
inline constexpr uint64_t kMaxPaxStagingFlushRows = 100000000ULL;

inline constexpr uint64_t kMinPaxStagingFlushBytes = 4096ULL;
inline constexpr uint64_t kDefaultPaxStagingFlushBytes =
    8ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kMaxPaxStagingFlushBytes =
    4ULL * 1024ULL * 1024ULL * 1024ULL;

inline constexpr uint64_t kMinPaxStagingFlushIntervalMs = 100;
inline constexpr uint64_t kDefaultPaxStagingFlushIntervalMs = 5000;
inline constexpr uint64_t kMaxPaxStagingFlushIntervalMs = 3600000ULL;

inline constexpr uint64_t kMinPaxCompactionMinSegments = 2;
inline constexpr uint64_t kDefaultPaxCompactionMinSegments = 8;
inline constexpr bool kDefaultPaxEnableTsCodecs = true;
inline constexpr uint64_t kMaxPaxCompactionMinSegments = 1024;

// Stage 3C Continuous Aggregate background refresh polling interval defaults
// and bounds (`0` disables background CAGG polling).
inline constexpr int64_t kDefaultCaggRefreshIntervalMs = 5000;
inline constexpr int64_t kMaxCaggRefreshIntervalMs = 3'600'000;

// Shared upper bounds for background maintenance worker intervals
// (`auto_analyze_interval_ms`, `partition_maintenance_interval_ms`,
// `append_only_maintenance_interval_ms`) and `auto_analyze_threshold`.
inline constexpr uint64_t kMaxMaintenanceIntervalMs = 3'600'000;
inline constexpr uint64_t kMaxAutoAnalyzeThreshold = 100'000'000;

// PostgreSQL-compatible `work_mem` bounds shared by CLI parsing, `DbConfig`,
// `ExecContext`, and `Session` GUC validation: default 4 MiB, range [64 KiB,
// 1 GiB], and 64 MiB auto-derived ceiling when `total_memory_budget_bytes > 0`.
inline constexpr uint64_t kMinWorkMemBytes = 64ULL * 1024ULL;
inline constexpr uint64_t kDefaultWorkMemBytes = 4ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kMaxWorkMemBytes = 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kMaxAutoWorkMemBytes = 64ULL * 1024ULL * 1024ULL;

// PostgreSQL-compatible `max_parallel_workers_per_gather` GUC bounds:
// default 2, range [0, 64] (0 disables intra-query parallelism).
inline constexpr uint32_t kDefaultMaxParallelWorkersPerGather = 2;
inline constexpr uint32_t kMaxParallelWorkersPerGather = 64;

// RocksDB storage cache & write-buffer bounds shared by `DbConfig`,
// `CliConfig`, `Database::Open`, and `RocksEngine::Open`.
inline constexpr uint64_t kMinBlockCacheBytes = 1ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kDefaultBlockCacheBytes = 128ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kMaxBlockCacheBytes =
    64ULL * 1024ULL * 1024ULL * 1024ULL;

inline constexpr uint64_t kMinRocksDbWriteBufferBytes =
    4ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kDefaultRocksDbWriteBufferBytes =
    64ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kMaxRocksDbWriteBufferBytes =
    16ULL * 1024ULL * 1024ULL * 1024ULL;

// RocksDB Integrated BlobDB target file size bounds for `cf_blob` (`0x04`):
// default 256 MiB; tests may override smaller (down to 64 KiB) to exercise
// BlobDB garbage collection deterministically.
inline constexpr uint64_t kMinBlobFileSizeBytes = 64ULL * 1024ULL;
inline constexpr uint64_t kDefaultBlobFileSizeBytes =
    256ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kMaxBlobFileSizeBytes =
    4ULL * 1024ULL * 1024ULL * 1024ULL;

inline constexpr uint32_t kMaxRocksDbBackgroundJobs = 64;
inline constexpr uint64_t kMaxRocksDbRateLimitBytesPerSec =
    10ULL * 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint32_t kMaxOlapMaxCoresCeiling = 64;

// Maximum number of Asio network I/O reactor threads allowed for `PgServer`.
inline constexpr uint32_t kMaxIoThreads = 64;

// PostgreSQL-compatible `LISTEN / NOTIFY` channel/payload length bounds and
// default per-session delivery mailbox ceilings (isolating slow listeners via
// `drop-oldest` overflow without blocking healthy publishers).
inline constexpr size_t kMaxNotifyChannelBytes = 63;
inline constexpr size_t kMaxNotifyPayloadBytes = 8000;
inline constexpr size_t kDefaultNotifyMailboxMaxMessages = 8192;
inline constexpr size_t kDefaultNotifyMailboxMaxBytes = 8u * 1024u * 1024u;

// Default and maximum byte ceiling for staged Excel `.xlsx` COPY streams and
// `sharedStrings.xml` / zip-bomb decompression guards.
inline constexpr uint64_t kDefaultCopyMaxXlsxBytes = 128ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kMaxCopyMaxXlsxBytes =
    4ULL * 1024ULL * 1024ULL * 1024ULL;

inline constexpr uint64_t kMinQueryMemoryBytes = 4ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kMaxQueryMemoryBytes =
    64ULL * 1024ULL * 1024ULL * 1024ULL;

inline constexpr uint64_t kMaxTempFileLimitBytes =
    1024ULL * 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kMaxSpillIoLimitBytesPerSec =
    10ULL * 1024ULL * 1024ULL * 1024ULL;

// Unified instance memory budget bounds: `0` disables
// top-level coordination (legacy independent-knob mode); when non-zero,
// must be in `[32 MiB, 144 GiB]`.
inline constexpr uint64_t kMinTotalMemoryBudgetBytes =
    32ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kMaxTotalMemoryBudgetBytes =
    144ULL * 1024ULL * 1024ULL * 1024ULL;

// Configuration knobs controlling `TxnManager`'s Leader-Follower group-commit
// WAL batch coalescing pipeline.
struct GroupCommitConfig {
  // Optional microsecond wait window for a Leader to accumulate additional
  // concurrent writers before sealing a batch. Default 0 = pure natural
  // backlog coalescing with zero extra single-connection latency.
  uint64_t delay_us = 0;

  // Maximum number of DML transactions coalesced into one WriteBatch.
  // Clamped to >= 1.
  uint32_t max_batch_size = 64;

  // Soft byte ceiling on estimated key+value payload per coalesced WriteBatch.
  // A single transaction exceeding this ceiling still commits alone as a 1-txn
  // batch. Clamped to >= 1.
  uint64_t max_batch_bytes = 4ULL * 1024ULL * 1024ULL;  // 4 MiB
};

// Configuration knobs controlling per-transaction write-buffer memory
// governance, automatic spill-to-disk, hard write-payload limits, and
// streaming chunked pre-write sizing for large commits.
inline constexpr uint64_t kMinTxnCommitChunkBytes = 64ULL * 1024ULL;
inline constexpr uint64_t kDefaultTxnCommitChunkBytes =
    16ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kMaxTxnCommitChunkBytes = 1024ULL * 1024ULL * 1024ULL;

struct TxnBufferConfig {
  // Soft in-memory resident-byte threshold per transaction before spilling
  // write-buffer tiers, savepoint undo logs, or PhysicalUpdate slow-path
  // staging to temporary `.spill` files. Set to 0 to disable spilling.
  uint64_t spill_bytes = 16ULL * 1024ULL * 1024ULL;  // 16 MiB

  // Hard ceiling on total active write payload (memory + spilled) per
  // transaction. Exceeding a non-zero limit fails only the offending statement
  // with SQLSTATE 53400 (`configuration_limit_exceeded`). Defaults to 0
  // (unbounded; large transactions commit via bounded-RAM chunked pre-write).
  uint64_t max_write_bytes = 0;

  // Target per-chunk RocksDB `WriteBatch` byte ceiling when streaming large
  // transactions (DML or DDL whose `EstimatedWriteBytes() > commit_chunk_bytes`)
  // in bounded RAM. Set to 0 to disable chunked pre-write in programmatic
  // callers; CLI/server enforces `[64 KiB, 1 GiB]`, default 16 MiB.
  uint64_t commit_chunk_bytes = kDefaultTxnCommitChunkBytes;

  // Directory for transaction-private temporary `.spill` files. When empty,
  // `TxnManager` defaults to `<engine->data_dir()>/tmp`.
  std::string spill_dir;
};

// Row-to-table lock escalation threshold bounds shared by `LockManagerConfig`,
// `DbConfig`, CLI parsing, and `Database::Open`: default `5000`, range
// `[0, 10'000'000]` (`0` disables row-to-table escalation).
inline constexpr uint64_t kDefaultLockEscalationThreshold = 5000;
inline constexpr uint64_t kMaxLockEscalationThreshold = 10'000'000;

// Maximum synthetic bucket count allowed per group in a single
// `time_bucket_gapfill` query before aborting with SQLSTATE `54000`
// (`program_limit_exceeded`).
inline constexpr uint64_t kMinMaxGapfillBuckets = 1ULL;
inline constexpr uint64_t kDefaultMaxGapfillBuckets = 1'000'000ULL;
inline constexpr uint64_t kMaxMaxGapfillBuckets = 100'000'000ULL;

// Configuration knobs controlling `LockManager` row-to-table escalation.
struct LockManagerConfig {
  // Per-(transaction, table) held row-lock count at which `LockManager`
  // attempts a non-blocking row-to-table data-lock escalation. `0` disables
  // escalation.
  size_t row_lock_escalation_threshold = kDefaultLockEscalationThreshold;
};

struct DbConfig {
  // Filesystem directory holding the single RocksDB instance (`cf_meta` +
  // `cf_data`).
  std::string data_dir = "./rocksql_data";

  // Controls RocksDB `WriteOptions::sync` on transaction & catalog commits.
  // True enforces strict fsync durability per commit; tests/benchmarks may set
  // false for higher throughput while still keeping WAL enabled.
  bool sync_wal = true;

  // Bind address and port for the PostgreSQL v3 wire TCP listener.
  // Defaults to 7654 to avoid colliding with a local PostgreSQL on 5432.
  std::string host = "127.0.0.1";
  uint16_t port = 7654;

  // Number of Asio network I/O reactor threads driving `PgServer` socket I/O
  // and wire framing (`0` = auto-select, `1` = single-reactor mode,
  // `[2, kMaxIoThreads]` = multi-reactor mode).
  uint32_t io_threads = 0;

  // Directory for the PostgreSQL-compatible Unix domain socket listener
  // (`<unix_socket_dir>/.s.PGSQL.<port>`). Empty string disables UDS (default
  // in `DbConfig{}` so embedded tests avoid creating socket files; standalone
  // `rocksql-server` CLI defaults to `"/tmp"`).
  std::string unix_socket_dir;

  // Background MVCC garbage-collection sweep interval in milliseconds.
  // Defaults to 30 seconds; set to 0 to disable the background GC thread (e.g.
  // for deterministic unit tests invoking `Database::RunVacuum()` manually).
  uint64_t gc_interval_ms = 30000;

  // Global log verbosity (`trace`, `debug`, `info`, `warn`, `error`, `critical`,
  // `off`).
  std::string log_level = "info";

  // Optional rotating log file path. When empty, logs are emitted only to
  // stderr; when non-empty, logs are written to both stderr and a rotating file
  // sink (50 MiB × 5 files).
  std::string log_file;

  // Structured log output encoding (`text` = human-readable single-line logfmt;
  // `json` = RFC 8259 NDJSON with zero ANSI escape sequences).
  std::string log_format = "text";

  // Optional comma-separated per-component verbosity overrides applied on top
  // of `log_level`, e.g. `"columnar=debug,txn=trace"`.
  std::string log_components;

  // Enables the bounded asynchronous logging pipeline (`overrun_oldest` queue +
  // periodic flush) for `TRACE..WARN` records while keeping `ERROR`/`CRITICAL`
  // synchronous with immediate flush. Defaults to `false` in embedded
  // `DbConfig{}` so unit tests, `TSan`, and `SIGKILL` harnesses spawn zero
  // extra background threads; standalone `ParseServerConfig()` enables `true`.
  bool log_async = false;

  // Slow-query warning threshold in milliseconds. Queries whose execution
  // duration meets or exceeds this value emit a `WARN` log entry. Set to 0 to
  // disable slow-query logging.
  uint64_t slow_query_ms = 200;

  // Periodic active-only operational health summary log interval in
  // milliseconds (`OPS INFO health_summary`). Defaults to `0` (disabled) in
  // embedded `DbConfig{}` so C++ unit tests spawn zero extra background
  // threads; standalone `ParseServerConfig()` sets `60000` (60 seconds).
  uint64_t health_log_interval_ms = 0;

  // Number of compute/storage worker threads executing SQL queries offloaded
  // from the Asio network I/O reactor. Set to 0 to auto-select
  // `max(4, hardware_concurrency)`.
  uint32_t worker_threads = 0;

  // Hard ceiling on general worker pool threads (core + compensation threads
  // spawned when workers enter blocking engine waits). Set to 0 to auto-select
  // `max(worker_threads * 8, 64)`. Valid CLI/env range: [0, 4096].
  uint32_t max_worker_threads = 0;

  // Maximum number of concurrent TCP client connections accepted by `PgServer`.
  // Set to 0 to disable the connection cap.
  uint32_t max_connections = 1024;

  // Default per-statement execution timeout in milliseconds for newly created
  // sessions (0 disables). Bounded to `kMaxPgTimeoutMs` (`INT32_MAX`). Sessions
  // may override this dynamically via `SET [LOCAL] statement_timeout`.
  uint64_t statement_timeout_ms = 0;

  // Default idle-in-transaction session timeout in milliseconds for newly
  // created sessions (0 disables). Bounded to `kMaxPgTimeoutMs` (`INT32_MAX`).
  // Sessions may override this via `SET [LOCAL] idle_in_transaction_session_timeout`.
  uint64_t idle_in_transaction_timeout_ms = 0;

  // Default lock acquisition wait timeout in milliseconds for newly created
  // sessions (0 disables). Bounded to `kMaxPgTimeoutMs` (`INT32_MAX`).
  // Enforced uniformly on both row-level locks and table-level MDL inside
  // `LockManager`, failing with SQLSTATE `55P03` on expiration.
  // Sessions may override this via `SET [LOCAL] lock_timeout`.
  uint64_t lock_timeout_ms = 0;

  // Per-(transaction, table) row-lock count threshold forwarded to
  // `LockManager` before attempting non-blocking row-to-table escalation
  // (`0` disables escalation; range `[0, 10'000'000]`, default `5000`).
  uint64_t lock_escalation_threshold = kDefaultLockEscalationThreshold;

  // Group-commit WAL coalescing parameters forwarded to `TxnManager`.
  // `group_commit_delay_us` in [0, 1000000] (0 disables artificial delay),
  // `group_commit_max_batch_size` in [1, 10000], and
  // `group_commit_max_batch_bytes` in [1, 1 GiB].
  uint64_t group_commit_delay_us = 0;
  uint32_t group_commit_max_batch_size = 64;
  uint64_t group_commit_max_batch_bytes = 4ULL * 1024ULL * 1024ULL;

  // Per-transaction write-buffer spill, optional hard-ceiling, and large-txn
  // chunked pre-write parameters forwarded to `TxnManager` and `PhysicalUpdate`:
  //   - `txn_buffer_spill_bytes` in [0, 1 GiB] (0 disables spilling; default
  //     16 MiB).
  //   - `txn_max_write_bytes` in [0, 64 GiB] (0 = unbounded default; any
  //     non-zero value raises SQLSTATE 53400 when exceeded).
  //   - `txn_commit_chunk_bytes` in [64 KiB, 1 GiB] (default 16 MiB; bounds
  //     RocksDB `WriteBatch` memory during large DML & DDL commits).
  uint64_t txn_buffer_spill_bytes = 16ULL * 1024ULL * 1024ULL;
  uint64_t txn_max_write_bytes = 0;
  uint64_t txn_commit_chunk_bytes = kDefaultTxnCommitChunkBytes;

  // Per-operator query execution memory budget (`SET work_mem` session default,
  // range [64 KiB, 1 GiB], default 4 MiB). Buffering operators (`Sort`,
  // `Distinct`, `HashAgg`, `HashJoin`) spill to `<data_dir>/tmp` once resident
  // memory exceeds this threshold.
  uint64_t work_mem_bytes = kDefaultWorkMemBytes;

  // Optional instance-wide resident query-operator memory ceiling across all
  // concurrent sessions (`0` disables the global ceiling; range [0, 64 GiB]).
  uint64_t max_query_memory_bytes = 0;

  // Background `AUTO-ANALYZE` worker configuration (PostgreSQL-style):
  //   - `auto_analyze_interval_ms`: polling interval in ms (`0` disables the
  //     background worker thread so embedded C++ tests remain deterministic;
  //     the standalone `rocksql-server` CLI defaults to `5000` ms).
  //   - `auto_analyze_threshold` & `auto_analyze_scale_factor`: a table becomes
  //     due once committed row modifications since its last `ANALYZE` reach
  //     `threshold + floor(scale_factor * baseline_rows)`.
  //   - `analyze_sampling_threshold_bytes`: minimum table-scoped approximate
  //     storage footprint (SSTs + MemTables) at which `ANALYZE` switches from
  //     an exact full scan to bounded multi-bucket range sampling (default
  //     `4 MiB`).
  static constexpr uint64_t kDefaultAnalyzeSamplingThresholdBytes =
      4ULL * 1024ULL * 1024ULL;
  uint64_t auto_analyze_interval_ms = 0;
  uint64_t auto_analyze_threshold = 50;
  double auto_analyze_scale_factor = 0.1;
  uint64_t analyze_sampling_threshold_bytes =
      kDefaultAnalyzeSamplingThresholdBytes;

  // Background `PartitionLifecycleWorker` polling interval in milliseconds
  // (lookahead pre-creation + TTL `retention` reclamation + Stage 2B
  // auto-tiering & cold `S_patch` re-compaction). Defaults to `0` (disabled)
  // in embedded `DbConfig{}` so unit tests remain deterministic
  // (`Database::RunPartitionMaintenanceNow()` runs passes synchronously);
  // standalone `rocksql-server` CLI defaults to `10000` ms (10 seconds).
  uint64_t partition_maintenance_interval_ms = 0;

  // Automatic cold-partition `S_patch` re-compaction triggers (rows & bytes).
  uint64_t tiered_patch_compact_rows = kDefaultTieredPatchCompactRows;
  uint64_t tiered_patch_compact_bytes = kDefaultTieredPatchCompactBytes;

  // Stage 2C `APPEND_ONLY` (`USING pax`) background maintenance worker polling
  // interval (`0` = disabled in embedded `DbConfig{}` so unit tests remain
  // deterministic; standalone server defaults to `1000` ms) and default
  // staging-flush / direct-write / compaction thresholds.
  uint64_t append_only_maintenance_interval_ms = 0;
  uint64_t pax_direct_write_min_rows = kDefaultPaxDirectWriteMinRows;
  uint64_t pax_staging_flush_rows = kDefaultPaxStagingFlushRows;
  uint64_t pax_staging_flush_bytes = kDefaultPaxStagingFlushBytes;
  uint64_t pax_staging_flush_interval_ms = kDefaultPaxStagingFlushIntervalMs;
  uint64_t pax_compaction_min_segments = kDefaultPaxCompactionMinSegments;
  bool pax_enable_ts_codecs = kDefaultPaxEnableTsCodecs;

  // Stage 3C Continuous Aggregate background refresh polling cadence in
  // milliseconds (`0` disables background CAGG refresh thread in embedded
  // `DbConfig{}` so unit tests remain deterministic; standalone server
  // defaults to `kDefaultCaggRefreshIntervalMs`).
  int64_t cagg_refresh_interval_ms = 0;

  // Guardrail capping synthetic bucket generation in `time_bucket_gapfill`.
  uint64_t max_gapfill_buckets = kDefaultMaxGapfillBuckets;

  // Dedicated low-latency non-MVCC KV engine (`cf_kv`) defaults:
  //   - `kv_sync_wal`: `std::nullopt` inherits `sync_wal`; explicit `true`/`false`
  //     overrides per-write WAL fsync durability for `KvStore` operations.
  //   - `kv_max_key_bytes`: hard ceiling on single KV user key size (default 64 KiB).
  //   - `kv_max_value_bytes`: hard ceiling on single KV value payload size (default 16 MiB).
  std::optional<bool> kv_sync_wal;
  uint64_t kv_max_key_bytes = 64ULL * 1024ULL;
  uint64_t kv_max_value_bytes = 16ULL * 1024ULL * 1024ULL;

  // Intra-query morsel-driven parallel execution and Runtime Filter pushdown:
  //   - `max_parallel_workers_per_gather`: session GUC default `[0, 64]`.
  //   - `enable_runtime_filter`: session GUC default (`on`/`off`).
  uint32_t max_parallel_workers_per_gather =
      kDefaultMaxParallelWorkersPerGather;
  bool enable_runtime_filter = true;

  // HTAP storage cache, write-buffer, background job, and OLAP core-budget
  // isolation knobs:
  //   - `block_cache_bytes`: RocksDB shared LRU block cache budget across all
  //     column families (`0` = 128 MiB default; range `[1 MiB, 64 GiB]`).
  //   - `rocksdb_write_buffer_bytes`: RocksDB shared `WriteBufferManager`
  //     budget across all column families (`0` = 64 MiB default; range
  //     `[4 MiB, 16 GiB]`). Accounted independently of `block_cache_bytes` so
  //     OLTP write bursts do not silently evict hot OLTP read blocks.
  //   - `rocksdb_max_background_jobs`: RocksDB background flush + compaction
  //     concurrency (`0` = auto `clamp(hw, 4, 8)`; range `[0, 64]`).
  //   - `rocksdb_rate_limit_bytes_per_sec`: RocksDB background flush &
  //     compaction write rate ceiling in bytes/sec (`0` = disabled in embedded
  //     `DbConfig{}` for deterministic unit tests; range `[0, 10 GiB/s]`).
  //   - `olap_max_cores`: hard compute-core cap for `WorkloadTier::L2_OLAP`
  //     execution, `AUTO-ANALYZE`, and intra-query parallel worker fanout
  //     (`0` = auto `max(1, compute_cores / 2)`; range `[0, 64]`, clamped to
  //     `[1, compute_cores]` by `ConcurrencyPolicy::Resolve`).
  uint64_t block_cache_bytes = kDefaultBlockCacheBytes;
  uint64_t rocksdb_write_buffer_bytes = kDefaultRocksDbWriteBufferBytes;
  uint32_t rocksdb_max_background_jobs = 0;
  uint64_t rocksdb_rate_limit_bytes_per_sec = 0;
  uint32_t olap_max_cores = 0;

  // Target `.blob` file size for RocksDB Integrated BlobDB on `cf_blob`
  // (`0` = 256 MiB default; clamped to `[kMinBlobFileSizeBytes,
  // kMaxBlobFileSizeBytes]`).
  uint64_t blob_file_size_bytes = 0;

  // Spill disk quota, write I/O rate ceiling, and default session codec
  // (all `0` / `LZ4` in `DbConfig{}` so embedded unit tests stay
  // deterministic; standalone `rocksql-server` CLI defaults `temp_file_limit`
  // to `4 GiB` and `rocksdb_rate_limit_bytes_per_sec` to `100 MiB/s`):
  //   - `temp_file_limit_bytes`: `[0, 1 TiB]` (`0` = unlimited)
  //   - `spill_io_limit_bytes_per_sec`: `[0, 10 GiB/s]` (`0` = unlimited)
  //   - `default_spill_compression`: initial per-session `spill_compression`
  uint64_t temp_file_limit_bytes = 0;
  uint64_t spill_io_limit_bytes_per_sec = 0;
  SpillCompressionCodec default_spill_compression = SpillCompressionCodec::LZ4;

  // Optional unified instance memory ceiling coordinating RocksDB caches/
  // memtables and query execution memory (`0` = disabled / independent knobs;
  // when non-zero, range `[32 MiB, 144 GiB]`). Uncustomized budgets partition
  // as 10% static headroom, 15% `rocksdb_write_buffer_bytes` (clamped
  // `[4 MiB, 16 GiB]`), and a 75% elastic shared pool (`BlockCache` bounds
  // `[25%, 50%]`, `max_query_memory_bytes` `50%` clamped `[4 MiB, 64 GiB]`,
  // with 25% of query memory up to 16 MiB reserved as OLTP shield headroom).
  uint64_t total_memory_budget_bytes = 0;
  bool block_cache_bytes_explicit = false;
  bool rocksdb_write_buffer_bytes_explicit = false;
  bool work_mem_bytes_explicit = false;

  // Bounded per-session compiled plan-cache LRU caps (`0` disables the
  // corresponding cap). Evicting an entry frees its compiled plan payloads
  // (`generic_plan`, `point_plan`, `psp_variants`, `cached_parse_bind`, and
  // `cached_stmt_mdl`) while retaining named `PreparedStatement` metadata so
  // `EXECUTE <name>` never fails with SQLSTATE `26000`.
  uint32_t max_cached_plans_per_session = 256;
  uint64_t max_plan_cache_bytes_per_session = 8ULL * 1024ULL * 1024ULL;

  // Optional explicit memory sub-cap for resident HNSW vector indexes
  // (`MemoryPoolKind::VECTOR_INDEX`, `0` = auto `25%` of `OlapCapBytes()` when
  // global query memory cap is enabled, or unlimited otherwise).
  uint64_t vector_index_memory_budget_bytes = 0;

  // Optional explicit memory sub-cap for resident BM25 full-text indexes
  // (`MemoryPoolKind::TEXT_INDEX`, `0` = auto `25%` of `OlapCapBytes()` when
  // global query memory cap is enabled, or unlimited otherwise).
  uint64_t text_index_memory_budget_bytes = 0;

  // Optional explicit memory sub-cap for resident native CSR graph indexes
  // (`MemoryPoolKind::GRAPH_INDEX`, `0` = auto `25%` of `OlapCapBytes()` when
  // global query memory cap is enabled, or unlimited otherwise).
  uint64_t graph_index_memory_budget_bytes = 0;

  // Optional explicit memory sub-cap for resident native STR-Tree spatial indexes
  // (`MemoryPoolKind::SPATIAL_INDEX`, `0` = auto `25%` of `OlapCapBytes()` when
  // global query memory cap is enabled, or unlimited otherwise).
  uint64_t spatial_index_memory_budget_bytes = 0;

  // Per-session bounded FIFO mailbox caps for asynchronous `LISTEN / NOTIFY`
  // delivery (`drop-oldest` on overflow so one stalled listener never blocks
  // healthy publishers or sibling listeners).
  size_t notify_mailbox_max_messages = kDefaultNotifyMailboxMaxMessages;
  size_t notify_mailbox_max_bytes = kDefaultNotifyMailboxMaxBytes;

  // Optional canonical root directory permitting server-side file `COPY ...
  // FROM/TO '<path>'`. Empty by default (denies server-side file paths with
  // SQLSTATE `42501`, while client-side `STDIN`/`STDOUT` streaming such as
  // `psql \copy` and `psycopg3` always works).
  std::string copy_allowed_dir;

  // Hard ceiling on staged Excel `.xlsx` COPY payload and uncompressed XML
  // bytes (protects against zip-bomb OOM during `COPY ... FORMAT xlsx`).
  uint64_t copy_max_xlsx_bytes = kDefaultCopyMaxXlsxBytes;
};

}  // namespace rocksql
