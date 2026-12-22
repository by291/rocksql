-- =============================================================================
-- 07_observability_pg_catalog.sql — Live Engine Introspection (pg_catalog)
-- =============================================================================
-- What to watch:
--   RockSQL exposes live memory governance, RocksDB cache & MVCC watermarks,
--   SpillEngine disk usage, MLFQ CooperativeScheduler metrics, PAX columnar
--   replica health, logging stats, and lock-free FlightRecorder diagnostics
--   directly as standard SQL virtual views under `pg_catalog.rocksql_*`.
-- =============================================================================

-- 1. Unified RootMemoryPool usage (10 pool rows across 12 MemoryPoolKind enums)
--    and elastic RocksDB BlockCache budget
SELECT pool_name,
       used_bytes,
       peak_bytes,
       limit_bytes,
       active_spillable_groups,
       elastic_block_cache_bytes
FROM pg_catalog.rocksql_memory_pools
ORDER BY pool_name;

-- 2. RocksDB storage stats, BlockCache hit/miss counts, and MVCC watermarks
SELECT block_cache_capacity_bytes,
       block_cache_usage_bytes,
       block_cache_hits,
       block_cache_misses,
       l0_file_count,
       total_sst_bytes,
       current_ts,
       oldest_active_read_ts,
       full_history_ts_low
FROM pg_catalog.rocksql_storage_stats;

-- 3. Unified SpillEngine disk quota & compressed spill telemetry
SELECT active_blocks,
       resident_bytes,
       live_disk_bytes,
       max_disk_bytes,
       total_spilled_bytes_raw,
       total_spilled_bytes_disk,
       eviction_count,
       reload_count
FROM pg_catalog.rocksql_spill_stats;

-- 4. 4-tier MLFQ CooperativeScheduler threads, demotions & background maintenance
SELECT compute_cores,
       olap_max_cores,
       interactive_max_cores,
       live_os_threads,
       peak_os_threads,
       demotions_l0_to_l1,
       demotions_l1_to_l2,
       cooperative_yields,
       gc_thread_running,
       auto_analyze_thread_running
FROM pg_catalog.rocksql_scheduler_stats;

-- 5. Active native PAX columnar replicas (if any tables currently have replicas)
SELECT table_name,
       state,
       compression,
       live_rows,
       deleted_rows,
       delta_rows,
       segment_count,
       compressed_bytes,
       uncompressed_bytes,
       lag_ts
FROM pg_catalog.rocksql_columnar_replicas;

-- 6. Unified columnar tables & continuous aggregates telemetry (0.2.0)
SELECT table_name,
       columnar_mode,
       storage_tier,
       ledger_segments,
       total_rows,
       pax_disk_bytes,
       patch_rows
FROM pg_catalog.rocksql_columnar_tables
ORDER BY table_name;

SELECT schema_name,
       view_name,
       source_table,
       bucket_width,
       realtime,
       is_populated,
       materialized_watermark,
       pending_dirty_ranges
FROM pg_catalog.rocksql_continuous_aggregates
ORDER BY schema_name, view_name;

-- 7. Spatial STR-Tree sidecar indexes & non-MVCC KV engine telemetry (0.2.0)
SELECT table_name,
       index_name,
       state,
       live_items,
       delta_versions,
       index_bytes
FROM pg_catalog.rocksql_spatial_indexes
ORDER BY table_name, index_name;

SELECT gets,
       get_hits,
       get_misses,
       puts,
       deletes,
       direct_plan_hits,
       estimated_keys,
       sst_bytes,
       memtable_bytes
FROM pg_catalog.rocksql_kv_stats;

-- 8. Structured logging stats & latest 10 lock-free FlightRecorder events
SELECT global_level,
       format,
       async_mode,
       emitted_info,
       emitted_warn,
       emitted_error,
       dropped_messages
FROM pg_catalog.rocksql_log_stats;

SELECT seq, comp, event, arg0, arg1, arg2
FROM pg_catalog.rocksql_flight_recorder
LIMIT 10;
