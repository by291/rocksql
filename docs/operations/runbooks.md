# Operational Runbooks

Day-2 operational playbooks for diagnosing memory pressure, sidecar lag, RocksDB write stalls, spill exhaustion, lock contention, live verbosity tuning, `logrotate` integration, graceful shutdown, and post-`SIGKILL` crash recovery.

Related documentation:
- [Server Configuration](./configuration.md)
- [Observability](./observability.md)
- [Hierarchical Memory Governance](../runtime/memory-governance.md)
- [MVCC Transaction Engine](../storage/transactions.md)

---

## 1. Memory Sizing & Diagnosing Pressure (`53200`)

1. **Default production sizing**: Prefer `--total-memory-budget` (50%–70% of container RAM) over tuning individual sub-budgets so elastic BlockCache resizing shifts idle OLAP RAM into OLTP read caching and shrinks cleanly during analytical bursts.
2. **Inspect tier distribution across all 10 rows**:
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
   - Check `non_spillable` and `txn_write`: high `txn_write` indicates oversized uncommitted transactions — lower `--txn-buffer-spill-bytes` (default `16MiB`) or set `--txn-max-write-bytes`.
   - Lower session `work_mem` when many concurrent analytical queries hold high `active_spillable_groups`.
   - Inspect `columnar_cache`, `vector_index`, `text_index`, `graph_index`, and `spatial_index`: if HNSW graphs consume too much RAM, consider recreating indexes with `quantization = 'fp16'` (2×), `'sq8'` (~3.8×), or `'bq'` (32×) with automatic exact reranking; if CSR/CSC graph indexes or STR-Tree spatial indexes hit `53200`, raise `--graph-index-memory-limit` / `--spatial-index-memory-limit` or run `VACUUM;` to compact delta/tombstone overhead into compact v2 segments.

---

## 2. Sidecar Replica & Index Lag Monitoring

### 2.1 PAX Columnar Replicas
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
- **Growing `lag_ts` or `fallback=row_store` in `EXPLAIN ANALYZE`**: Check `rocksql_scheduler_stats` (`l1_queued`, `active_l1_threads`); increase `--worker-threads` or reduce `--olap-max-cores` if analytical queries saturate compute.
- **High `delta_rows` or `deleted_rows` (> 20% of `live_rows`)**: Run `VACUUM;` once no old snapshot pins `oldest_active_read_ts` to force synchronous flush and compaction.
- **Disable cleanly**: `ALTER TABLE orders SET (columnar_mode = 'none');` detaches the replica and schedules physical removal via `DeferredDropQueue`. For `TIERED` tables, inspect `pg_catalog.rocksql_columnar_tables` (13 cols) and flip child partitions manually via `ALTER TABLE <part> SET (columnar_tier = 'cold' | 'hot');`. For `APPEND_ONLY` (`USING pax`) tables, run targeted `VACUUM <table>;` outside `BEGIN` to flush `S_stage` and compact fragmented `.pax` segments.

### 2.2 HNSW Vector & BM25 / Trigram Text Indexes
```sql
SELECT schema_name || '.' || table_name || '.' || index_name AS idx,
       state, metric, quantization, lag_ts,
       live_vectors, deleted_vectors, delta_vectors,
       graph_bytes / 1048576 AS graph_mb, reload_count
FROM pg_catalog.rocksql_vector_indexes;

SELECT schema_name || '.' || table_name || '.' || index_name AS idx,
       access_method, state, tokenizer, lag_ts,
       live_docs, deleted_docs, delta_docs,
       segment_bytes / 1048576 AS seg_mb, reload_count
FROM pg_catalog.rocksql_text_indexes;
```
- **`state = 'EVICTED'` with rising `reload_count`**: Indicates the index sub-cap (`25%` of `OlapCapBytes()` by default) is smaller than the active working set. Increase `--total-memory-budget` or switch HNSW indexes to `quantization = 'sq8'` / `'bq'`.

### 2.3 Native CSR/CSC Graph Indexes
```sql
SELECT schema_name || '.' || table_name || '.' || index_name AS idx,
       state, key_type, directed, node_count, live_edge_count,
       deleted_edge_count, delta_edge_count, lag_ts,
       resident_bytes / 1048576 AS ram_mb, evict_count, reload_count, last_error
FROM pg_catalog.rocksql_graph_indexes;
```
- **Query fails with `53200` on `EVICTED` graph or traversal cap**: An evicted graph larger than `--graph-index-memory-limit` fails fast rather than amplifying RAM via ephemeral fallback—raise `--graph-index-memory-limit` or `--total-memory-budget`. If a deep traversal hits `graph.max_visited_nodes`, raise it per-session (`SET graph.max_visited_nodes = ...`) or tighten `max_hops`/label filters.
- **Query fails with `57014` (`sync_wait_timeout_ms` / `RESYNCING`)**: Check `lag_ts` and `rocksql_scheduler_stats` (`l1_queued`), raise `SET graph.sync_wait_timeout_ms`, or run `VACUUM;` to flush and compact stale deltas/tombstones.

### 2.4 Spatial STR-Tree Indexes, Continuous Aggregates & `cf_kv` / `cf_blob`
- **Spatial (`USING gist`)**: Inspect `pg_catalog.rocksql_spatial_indexes` (19 cols); raise `--spatial-index-memory-limit` or `SET spatial.catchup_timeout_ms` on evictions/lag.
- **Continuous Aggregates**: Inspect `pg_catalog.rocksql_continuous_aggregates` (14 cols) for rising `pending_dirty_ranges` or stale `materialized_watermark`. Trigger immediate refresh via `REFRESH MATERIALIZED VIEW CONCURRENTLY <mv>;` or `SELECT rocksql_refresh_continuous_aggregate('<mv>', start_ts, end_ts);` (outside `BEGIN`), and tune `SET rocksql.cagg_refresh_interval_ms = ...` (`0` pauses background polling). On crash mid-refresh, chunks roll back atomically and resume cleanly on reopen (see [Time-Series & CAGGs](../query/timeseries-cagg.md)).
- **`cf_kv` & `cf_blob` TOAST GC**: Inspect `pg_catalog.rocksql_kv_stats` (16 cols) for `ttl_expired_reads`, `ttl_compacted_keys`, and `sst_bytes`; invoke `SELECT rocksql_kv_compact();` to reclaim expired KV keys immediately. Large TOAST payloads in `cf_blob` (`min_blob_size = 1024`) reclaim automatically as MVCC GC advances `full_history_ts_low` and drops expired `DeferredDropQueue` ranges.

---

## 3. Diagnosing Write Stalls, Spill Exhaustion (`53100`) & Lock Contention

### 3.1 RocksDB Write Stalls & MVCC GC Lag
```sql
SELECT l0_file_count,
       pending_compaction_bytes / 1048576 AS pending_comp_mb,
       is_write_stopped, delayed_write_rate_bps,
       current_ts - oldest_active_read_ts AS mvcc_pin_lag,
       current_ts - full_history_ts_low AS gc_lag,
       pending_deferred_drops
FROM pg_catalog.rocksql_storage_stats;
```
- If `is_write_stopped = true` or `l0_file_count` climbs persistently: raise `--rocksdb-rate-limit-bytes-per-sec` (default `100 MiB/s`) and/or `--rocksdb-background-jobs`, and check for transactions pinning `oldest_active_read_ts`:
  ```sql
  SELECT pid, state, backend_xmin, xact_start, wait_event_type, wait_event, query
  FROM pg_stat_activity
  WHERE backend_xmin IS NOT NULL
  ORDER BY backend_xmin ASC;
  ```

### 3.2 Spill Quota Exhaustion (`53100 disk_full`)
```sql
SELECT live_disk_bytes / 1048576 AS live_mb,
       max_disk_bytes / 1048576 AS limit_mb,
       active_stream_files, active_sorted_files,
       eviction_count, reload_count
FROM pg_catalog.rocksql_spill_stats;
```
- Raise `--temp-file-limit` (default `4 GiB`), verify `spill_compression` is `lz4` or `zstd`, or cancel the offending analytical query with `SELECT pg_cancel_backend(<pid>);`.

### 3.3 Lock Contention & Blocked Sessions
```sql
SELECT l.pid, a.state, l.locktype, c.relname, l.mode, l.granted, l.waitstart, a.query
FROM pg_locks l
LEFT JOIN pg_stat_activity a ON a.pid = l.pid
LEFT JOIN pg_class c ON c.oid = l.relation
ORDER BY l.granted ASC, l.waitstart ASC;
```
- Cancel a blocked/blocking query (`SELECT pg_cancel_backend(<pid>);`) or sever an idle-in-transaction holder (`SELECT pg_terminate_backend(<pid>);`). Configure `--lock-timeout-ms` and `--idle-in-transaction-timeout-ms` to prevent indefinite piling.

---

## 4. Live Verbosity Tuning, Flight Recorder & `SIGHUP` Log Rotation

### 4.1 Zero-Restart Debugging
```sql
-- Temporarily trace transactions and debug optimizer/execution across the node
SET rocksql.log_components = 'txn=trace,exec=debug,optimizer=debug';

-- Log every statement in the current session only (transactional)
SET log_min_duration_statement = 0;

-- Inspect live log configuration, emitted counts, and async drops (lock-free)
SELECT * FROM pg_catalog.rocksql_log_stats;

-- Pull lock-free Flight Recorder diagnostics even during lock/DDL pile-ups
SELECT rocksql_dump_diagnostics(50);

SELECT ts, comp, event, conn_id, txn_id, query_id, arg0, arg1, arg2
FROM pg_catalog.rocksql_flight_recorder
WHERE comp IN ('exec', 'optimizer')
LIMIT 50;

-- Restore startup logging defaults
RESET rocksql.log_components;
RESET log_min_duration_statement;
```

### 4.2 External `logrotate` Integration (`SIGHUP`)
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
`SIGHUP` reopens `--log-file` in place (`OPS INFO log_reopened`) while preserving runtime-tuned `rocksql.log_*` levels and monotonic `dropped_messages`.

---

## 5. Graceful Shutdown & Automatic Crash Recovery

### 5.1 Graceful Shutdown (`SIGINT` / `SIGTERM`)
`PgServer::Stop()` cancels active sessions, closes TCP and UDS acceptors on Reactor 0, FIFO-drains and closes client connections across all reactor shards, joins every reactor thread, waits for all in-flight `CooperativeScheduler` wire tasks (`InflightWireTaskTracker::WaitDrained()`), unlinks `<unix_socket_dir>/.s.PGSQL.<port>`, and tears down `Database::~Database()` in 4 ordered steps:
1. Stops `ResourceScheduler` (joins `maint_coord_thread_`, drains async `L2_OLAP` tasks, joins `gc_thread_`, stops `CooperativeScheduler`) and clears `GlobalRuntimeConfig` observers.
2. Detaches cross-subsystem callbacks and flushes dirty `AUTO-ANALYZE` mutation counters to `cf_sys`.
3. Calls `SidecarCoordinator::FlushAndStopAll()` (flushing and stopping all **5 sidecars** cleanly via `Database::FlushSidecar(SidecarKind)` semantics: Columnar PAX, HNSW Vector, BM25/Trigram Text, CSR/CSC Graph, and STR-Tree Spatial).
4. Closes `ChangeStream`, detaches the elastic BlockCache hook, and closes RocksDB.

### 5.2 On-Disk Format v2 Requirement & Automatic Post-`SIGKILL` Crash Recovery
- **On-Disk Format v2 (`0.2.0` breaking change)**: Fresh `0.2.0` clusters stamp `cf_sys["meta:format_version"] = "2"`. Opening a non-empty legacy `0.1.0` data directory fails fast with a clear error requiring a fresh data directory / logical dump-restore.
- On `Database::Open()`, recovery runs deterministically with zero manual intervention:
1. **RocksDB WAL replay & UDT watermark harmonization** across `cf_meta`, `cf_data`, and `cf_index` (plus non-UDT `cf_blob` and `cf_kv` open).
2. **Stale spill cleanup** (`<data_dir>/tmp/*.spill`) after acquiring RocksDB's exclusive `LOCK`.
3. **Idempotent large-transaction rollback** of any uncommitted `cf_sys["pending_large_txn:<ts>:*"]` streaming chunks back to `pending_ts - 1`.
4. **Catalog & sequence recovery** (`cf_meta` reload, `seq:next_sidecar_artifact_id`, + monotonic sequence lease advancement).
5. **Zero-WAL 5-sidecar recovery** (`SidecarCoordinator::RecoverAllOnOpen()`): sweeps stray staging/temp dirs (`atomic_file::SweepOrphanPrefixDirs`/`SweepTempFiles`), validates `SidecarBinaryFrame` v2 `XXH3-64` checksums, and replays `(applied_ts, recovered_ts]` from RocksDB UDT `cf_data` when `applied_ts + 1 >= FullHistoryTsLow()` (rebuilding cleanly otherwise). All 5 sidecars pass real `fork() + execve()` `SIGKILL` crash recovery.
