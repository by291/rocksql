#pragma once

// =============================================================================
// common/obs/engine_telemetry.hpp — Layer-Neutral Live Engine Telemetry API
// =============================================================================
//
// Declares plain POD snapshot structs and the pure abstract
// `EngineTelemetryProvider` interface consumed by `Catalog` / `pg_catalog`
// virtual views (`rocksql_memory_pools`, `rocksql_storage_stats`,
// `rocksql_spill_stats`, `rocksql_scheduler_stats`) and implemented by
// `Database` without introducing any upward `catalog -> server/storage/txn`
// library dependency cycle.
// =============================================================================

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace rocksql {

// Point-in-time row exposed by `pg_catalog.rocksql_memory_pools` for each
// memory pool tier (`root`, `oltp_shielded`, `olap_spillable`,
// `non_spillable`, `txn_write`, `columnar_cache`).
struct MemoryPoolSnapshotRow {
  std::string pool_name;
  uint64_t used_bytes = 0;
  uint64_t peak_bytes = 0;
  uint64_t limit_bytes = 0;
  uint32_t active_spillable_groups = 0;
  uint64_t elastic_block_cache_bytes = 0;
};

// Point-in-time summary row exposed by `pg_catalog.rocksql_storage_stats`.
struct StorageStatsSnapshot {
  uint64_t block_cache_capacity_bytes = 0;
  uint64_t block_cache_min_bytes = 0;
  uint64_t block_cache_max_bytes = 0;
  uint64_t block_cache_usage_bytes = 0;
  uint64_t block_cache_hits = 0;
  uint64_t block_cache_misses = 0;
  uint64_t write_buffer_capacity_bytes = 0;
  uint64_t write_buffer_usage_bytes = 0;
  uint64_t l0_file_count = 0;
  uint64_t pending_compaction_bytes = 0;
  bool is_write_stopped = false;
  uint64_t delayed_write_rate_bps = 0;
  uint64_t total_sst_bytes = 0;
  uint64_t current_ts = 0;
  uint64_t oldest_active_read_ts = 0;
  uint64_t full_history_ts_low = 0;
  uint64_t pending_deferred_drops = 0;
};

// Point-in-time summary row exposed by `pg_catalog.rocksql_spill_stats`.
struct SpillStatsSnapshot {
  uint64_t active_blocks = 0;
  uint64_t resident_blocks = 0;
  uint64_t pinned_blocks = 0;
  uint64_t resident_bytes = 0;
  uint64_t live_disk_bytes = 0;
  uint64_t max_disk_bytes = 0;
  uint64_t total_spilled_bytes_disk = 0;
  uint64_t total_spilled_bytes_raw = 0;
  uint64_t eviction_count = 0;
  uint64_t reload_count = 0;
  uint64_t active_stream_files = 0;
  uint64_t active_sorted_files = 0;
  uint64_t write_rate_limit_bps = 0;
};

// Point-in-time summary row exposed by `pg_catalog.rocksql_scheduler_stats`.
struct SchedulerStatsSnapshot {
  uint32_t compute_cores = 0;
  uint32_t olap_max_cores = 0;
  uint32_t interactive_max_cores = 0;
  uint32_t max_threads = 0;
  uint32_t active_compute_threads = 0;
  uint32_t active_l1_threads = 0;
  uint32_t active_l2_threads = 0;
  uint32_t blocked_threads = 0;
  uint32_t live_os_threads = 0;
  uint32_t peak_os_threads = 0;
  uint64_t l0_control_queued = 0;
  uint64_t l0_oltp_queued = 0;
  uint64_t l1_queued = 0;
  uint64_t l2_queued = 0;
  uint64_t demotions_l0_to_l1 = 0;
  uint64_t demotions_l1_to_l2 = 0;
  uint64_t cooperative_yields = 0;
  uint64_t rejected_submissions = 0;
  bool gc_thread_running = false;
  bool auto_analyze_thread_running = false;
};

// Point-in-time row exposed by `pg_catalog.rocksql_columnar_replicas` for each
// active per-table native PAX columnar replica.
struct ColumnarReplicaTelemetryRow {
  uint32_t table_id = 0;
  std::string schema_name;
  std::string table_name;
  uint64_t replica_id = 0;
  std::string state;
  std::string compression;
  uint32_t row_group_target_rows = 0;
  uint64_t applied_ts = 0;
  uint64_t visible_ts = 0;
  uint64_t lag_ts = 0;
  uint64_t segment_count = 0;
  uint64_t row_group_count = 0;
  uint64_t live_rows = 0;
  uint64_t deleted_rows = 0;
  uint64_t delta_rows = 0;
  uint64_t compressed_bytes = 0;
  uint64_t uncompressed_bytes = 0;
  uint64_t compaction_count = 0;
  std::string order_by;
  uint64_t sorted_segments = 0;
  uint64_t ledger_segments = 0;
};

// Point-in-time row exposed by `pg_catalog.rocksql_columnar_tables` (13
// columns) covering every table or partition whose effective columnar storage
// mode is non-`NONE` (`REPLICA`, `TIERED`, or `APPEND_ONLY`).
struct ColumnarTableTelemetryRow {
  uint32_t table_id = 0;
  std::string schema_name;
  std::string table_name;
  std::optional<std::string> parent_table_name;
  std::string columnar_mode;
  std::optional<std::string> storage_tier;
  uint64_t ledger_segments = 0;
  uint64_t total_rows = 0;
  uint64_t pax_disk_bytes = 0;
  uint64_t patch_rows = 0;
  std::string order_by;
  std::optional<std::string> tier_after;
  std::optional<std::string> retention;
};

// Point-in-time row exposed by `pg_catalog.rocksql_pax_encoding_stats` (11
// columns) aggregating Mini-Block encoding distribution and end-to-end
// compression ratios from active `.pax` segment footers across `REPLICA`,
// `TIERED`, and `APPEND_ONLY` tables (zero data-page I/O).
struct PaxEncodingTelemetryRow {
  uint32_t table_id = 0;
  std::string schema_name;
  std::string table_name;
  std::string columnar_mode;
  std::string column_name;
  std::string encoding;
  uint64_t mini_block_count = 0;
  uint64_t row_count = 0;
  uint64_t encoded_bytes = 0;
  uint64_t compressed_bytes = 0;
  double compression_ratio = 0.0;
};

// Point-in-time row exposed by `pg_catalog.rocksql_vector_indexes` for each
// active persistent HNSW vector index.
struct VectorIndexTelemetryRow {
  uint32_t table_id = 0;
  uint32_t index_id = 0;
  std::string schema_name;
  std::string table_name;
  std::string index_name;
  uint64_t artifact_id = 0;
  std::string state;
  std::string metric;
  uint16_t dim = 0;
  uint16_t m = 0;
  uint16_t ef_construction = 0;
  uint64_t applied_ts = 0;
  uint64_t visible_ts = 0;
  uint64_t lag_ts = 0;
  uint64_t live_vectors = 0;
  uint64_t deleted_vectors = 0;
  uint64_t delta_vectors = 0;
  uint64_t graph_bytes = 0;
  uint64_t compaction_count = 0;
  std::string quantization;
  uint64_t reload_count = 0;
};

// Point-in-time row exposed by `pg_catalog.rocksql_text_indexes` for each
// active persistent BM25/BM25F full-text index.
struct TextIndexTelemetryRow {
  uint32_t table_id = 0;
  uint32_t index_id = 0;
  std::string schema_name;
  std::string table_name;
  std::string index_name;
  uint64_t artifact_id = 0;
  std::string state;
  std::string tokenizer;
  float k1 = 1.2f;
  float b = 0.75f;
  std::string weights;
  uint64_t applied_ts = 0;
  uint64_t visible_ts = 0;
  uint64_t lag_ts = 0;
  uint64_t live_docs = 0;
  uint64_t deleted_docs = 0;
  uint64_t delta_docs = 0;
  uint64_t num_terms = 0;
  uint64_t segment_bytes = 0;
  uint64_t compaction_count = 0;
  uint64_t reload_count = 0;
  std::string access_method = "bm25";
};

// Point-in-time row exposed by `pg_catalog.rocksql_graph_indexes` for each
// active persistent native CSR/CSC graph index (21 columns).
struct GraphIndexTelemetryRow {
  uint32_t index_id = 0;
  std::string schema_name;
  std::string table_name;
  std::string index_name;
  std::string state;
  std::string key_type;
  bool directed = true;
  bool has_weights = false;
  bool has_labels = false;
  uint64_t node_count = 0;
  uint64_t live_edge_count = 0;
  uint64_t deleted_edge_count = 0;
  uint64_t delta_edge_count = 0;
  uint64_t segment_gen = 0;
  uint64_t resident_bytes = 0;
  uint64_t applied_ts = 0;
  uint64_t durable_applied_ts = 0;
  uint64_t lag_ts = 0;
  uint64_t evict_count = 0;
  uint64_t reload_count = 0;
  std::string last_error;
};

// Point-in-time row exposed by `pg_catalog.rocksql_spatial_indexes` for each
// active persistent native STR-Tree spatial index (19 columns).
struct SpatialIndexTelemetryRow {
  uint32_t table_id = 0;
  uint32_t index_id = 0;
  std::string schema_name;
  std::string table_name;
  std::string index_name;
  uint64_t artifact_id = 0;
  std::string state;
  std::string opclass;
  uint16_t node_capacity = 16;
  uint64_t applied_ts = 0;
  uint64_t visible_ts = 0;
  uint64_t lag_ts = 0;
  uint64_t live_items = 0;
  uint64_t empty_items = 0;
  uint64_t delta_versions = 0;
  uint64_t index_bytes = 0;
  int32_t uniform_srid = 0;
  uint64_t compaction_count = 0;
  uint64_t reload_count = 0;
};

// Point-in-time summary row exposed by `pg_catalog.rocksql_notify_stats`.
struct NotifyStatsSnapshot {
  uint64_t active_listeners = 0;
  uint64_t active_channels = 0;
  uint64_t total_subscriptions = 0;
  uint64_t pending_notifications = 0;
  uint64_t pending_bytes = 0;
  uint64_t total_published = 0;
  uint64_t total_delivered = 0;
  uint64_t total_dropped = 0;
};

// Point-in-time summary row exposed by `pg_catalog.rocksql_copy_stats`.
struct CopyStatsSnapshot {
  uint64_t active_copy_sessions = 0;
  uint64_t total_copy_in = 0;
  uint64_t total_copy_out = 0;
  uint64_t total_rows_imported = 0;
  uint64_t total_rows_exported = 0;
  uint64_t total_rows_skipped = 0;
  uint64_t total_bytes_in = 0;
  uint64_t total_bytes_out = 0;
};

// Point-in-time Continuous Aggregate observability row exposed by
// `pg_catalog.rocksql_continuous_aggregates` (footer-only + `cf_sys` prefix
// count; zero data-page I/O).
struct ContinuousAggTelemetryRow {
  std::string schema_name;
  std::string view_name;
  std::string source_table;
  std::string bucket_width;
  bool realtime = true;
  bool is_populated = false;
  bool has_watermark = false;
  std::string materialized_watermark;
  int64_t pending_dirty_ranges = 0;
  int64_t refresh_interval_ms = 0;
  int64_t refresh_lag_ms = 0;
  int64_t last_refresh_commit_ts = 0;
  int64_t backing_partitions = 0;
  int64_t backing_pax_segments = 0;
  int64_t backing_pax_bytes = 0;
};

// Point-in-time low-latency KV engine observability snapshot exposed by
// `pg_catalog.rocksql_kv_stats` (O(1) atomic counters + RocksDB `cf_kv`
// properties; zero SST scan I/O).
struct KvTelemetrySnapshot {
  uint64_t gets = 0;
  uint64_t get_hits = 0;
  uint64_t get_misses = 0;
  uint64_t puts = 0;
  uint64_t deletes = 0;
  uint64_t prefix_deletes = 0;
  uint64_t incrs = 0;
  uint64_t cas_successes = 0;
  uint64_t cas_failures = 0;
  uint64_t scans = 0;
  uint64_t ttl_expired_reads = 0;
  uint64_t ttl_compacted_keys = 0;
  uint64_t direct_plan_hits = 0;
  uint64_t estimated_keys = 0;
  uint64_t sst_bytes = 0;
  uint64_t memtable_bytes = 0;
};

// Non-owning observability provider registered on `Catalog` by `Database`.
// Lifetime: caller (`Database`) MUST call `catalog->SetTelemetryProvider(nullptr)`
// before tearing down `engine_`, `memory_pool_`, `spill_engine_`, or
// `resource_scheduler_`.
class EngineTelemetryProvider {
 public:
  virtual ~EngineTelemetryProvider() = default;

  [[nodiscard]] virtual std::vector<MemoryPoolSnapshotRow> SnapshotMemoryPools()
      const = 0;

  [[nodiscard]] virtual StorageStatsSnapshot SnapshotStorageStats() const = 0;

  [[nodiscard]] virtual SpillStatsSnapshot SnapshotSpillStats() const = 0;

  [[nodiscard]] virtual SchedulerStatsSnapshot SnapshotSchedulerStats()
      const = 0;

  [[nodiscard]] virtual std::vector<ColumnarReplicaTelemetryRow>
  GetColumnarReplicaStats() const = 0;

  [[nodiscard]] virtual std::vector<ColumnarTableTelemetryRow>
  GetColumnarTableStats() const {
    return {};
  }

  [[nodiscard]] virtual std::vector<PaxEncodingTelemetryRow>
  GetPaxEncodingStats() const {
    return {};
  }

  [[nodiscard]] virtual std::vector<VectorIndexTelemetryRow>
  GetVectorIndexStats() const {
    return {};
  }

  [[nodiscard]] virtual std::vector<TextIndexTelemetryRow> GetTextIndexStats()
      const {
    return {};
  }

  [[nodiscard]] virtual std::vector<GraphIndexTelemetryRow> GetGraphIndexStats()
      const {
    return {};
  }

  [[nodiscard]] virtual std::vector<SpatialIndexTelemetryRow>
  GetSpatialIndexStats() const {
    return {};
  }

  [[nodiscard]] virtual NotifyStatsSnapshot GetNotifyStats() const {
    return {};
  }

  [[nodiscard]] virtual KvTelemetrySnapshot SnapshotKvStats() const {
    return {};
  }

  [[nodiscard]] virtual CopyStatsSnapshot GetCopyStats() const { return {}; }

  [[nodiscard]] virtual std::vector<ContinuousAggTelemetryRow>
  GetContinuousAggStats() const {
    return {};
  }
};

}  // namespace rocksql
