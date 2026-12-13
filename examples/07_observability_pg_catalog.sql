-- =============================================================================
-- 07_observability_pg_catalog.sql — 引擎实时内省（pg_catalog.rocksql_*）
-- =============================================================================
-- 看点：
--   RockSQL 将内存治理、RocksDB 缓存、临时落盘、MLFQ 调度器和 PAX 列存副本的
--   实时状态全部暴露为标准 SQL 虚拟视图，直接用 SELECT 即可监控诊断！
-- =============================================================================

-- 1. 统一 5 层内存池实时占用与弹性 RocksDB BlockCache 大小
SELECT pool_name,
       used_bytes,
       peak_bytes,
       limit_bytes,
       active_spillable_groups,
       elastic_block_cache_bytes
FROM pg_catalog.rocksql_memory_pools
ORDER BY pool_name;

-- 2. RocksDB 存储引擎、缓存命中率与 MVCC 水位线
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

-- 3. 统一落盘引擎（SpillEngine）磁盘配额与压缩落盘统计
SELECT active_blocks,
       resident_bytes,
       live_disk_bytes,
       max_disk_bytes,
       total_spilled_bytes_raw,
       total_spilled_bytes_disk,
       eviction_count,
       reload_count
FROM pg_catalog.rocksql_spill_stats;

-- 4. 4 级 MLFQ 协同调度器（L0_OLTP / L1_INTERACTIVE / L2_OLAP）线程与降级统计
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

-- 5. 当前活跃的 PAX 列存副本（若刚跑完 02/06 留有副本表即可看到实时指标）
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

-- 6. 结构化日志统计 & 最近 10 条无锁内存 Flight Recorder 诊断事件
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
