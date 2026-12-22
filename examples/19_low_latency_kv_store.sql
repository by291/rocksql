-- =============================================================================
-- 19_low_latency_kv_store.sql — Low-Latency Embedded & Unified-PG KV Engine
-- =============================================================================
-- Demonstrates RockSQL's dedicated non-MVCC `cf_kv` Key-Value engine exposed
-- directly over standard PostgreSQL SQL on the same single port:
--   1. Basic Put / Get / Exists / Del with optional TTL & NX / XX modes
--   2. Atomic Rate-Limiting Counter (`rocksql_kv_incr`)
--   3. Distributed Lock & Compare-and-Delete (`rocksql_kv_cas`)
--   4. Binary-Safe Payloads (`*_bytes` with `BYTEA`)
--   5. Batched `mput` / `mget` and Prefix Range Wipe (`del_prefix`)
--   6. Streaming Prefix Scan TVF (`rocksql_kv_scan`) joined with SQL tables
--   7. Durability Control (`rocksql.kv_sync_wal`), Compaction & Telemetry
--
-- Tip: In production clients (Go pgx, Python psycopg3, Rust tokio-postgres,
-- Java JDBC), use Extended Query prepared statements:
--   PREPARE / Parse:  SELECT rocksql_kv_get($1, $2)
-- RockSQL permanently caches a catalog-free `KvDirectPlan` on the prepared
-- statement, completely bypassing Parser, Catalog, MDL, TxnManager, Optimizer,
-- and PipelineExecutor on every Bind + Execute!
-- =============================================================================

-- =============================================================================
-- Isolate demo tables in a dedicated schema and clean up namespaces for
-- idempotent re-runs.
-- =============================================================================
DROP SCHEMA IF EXISTS demo_kv CASCADE;
CREATE SCHEMA demo_kv;
SET search_path TO demo_kv, public;

SELECT rocksql_kv_del_prefix('session', '');
SELECT rocksql_kv_del_prefix('ratelimit', '');
SELECT rocksql_kv_del_prefix('locks', '');
SELECT rocksql_kv_del_prefix('blobs', '');
SELECT rocksql_kv_del_prefix('feature_flags', '');
SELECT rocksql_kv_del_prefix('ephemeral', '');
SELECT rocksql_kv_del_prefix('config', '');

-- -----------------------------------------------------------------------------
-- 1. Basic KV Operations, TTL, and Conditional Writes (NX / XX)
-- -----------------------------------------------------------------------------
SELECT rocksql_kv_put('session', 'user:1001', '{"role":"admin","tier":"pro"}', 60000);
SELECT rocksql_kv_get('session', 'user:1001');
SELECT rocksql_kv_exists('session', 'user:1001');
SELECT rocksql_kv_ttl('session', 'user:1001');

-- Conditional Put: 'NX' only inserts if absent; 'XX' only updates if present.
SELECT rocksql_kv_put('session', 'user:1001', 'duplicate', NULL, 'NX'); -- false
SELECT rocksql_kv_put('session', 'user:1001', '{"role":"admin","tier":"max"}', 120000, 'XX'); -- true

-- Extend or clear TTL (`0` clears TTL / PERSIST and makes the key persistent).
SELECT rocksql_kv_expire('session', 'user:1001', 300000);
SELECT rocksql_kv_expire('session', 'user:1001', 0);
SELECT rocksql_kv_ttl('session', 'user:1001'); -- -1 (no expiration)

-- -----------------------------------------------------------------------------
-- 2. Atomic Rate-Limiter / Counter (`rocksql_kv_incr`)
-- -----------------------------------------------------------------------------
-- First increment initializes from 0; attach a 60-second window TTL via expire.
SELECT rocksql_kv_incr('ratelimit', 'api:/v1/orders:tenant_42', 1);      -- 1
SELECT rocksql_kv_expire('ratelimit', 'api:/v1/orders:tenant_42', 60000);
SELECT rocksql_kv_incr('ratelimit', 'api:/v1/orders:tenant_42', 5);      -- 6
SELECT rocksql_kv_incr('ratelimit', 'api:/v1/orders:tenant_42', -2);     -- 4

-- -----------------------------------------------------------------------------
-- 3. Distributed Lease Lock & Compare-and-Delete (`rocksql_kv_cas`)
-- -----------------------------------------------------------------------------
-- Acquire lock only if absent (`expected = NULL`), with a 30-second lease TTL.
SELECT rocksql_kv_cas('locks', 'leader:billing', NULL, 'worker-a', 30000);       -- true
SELECT rocksql_kv_cas('locks', 'leader:billing', NULL, 'worker-b', 30000);       -- false
-- Renew or hand off atomically when current owner matches.
SELECT rocksql_kv_cas('locks', 'leader:billing', 'worker-a', 'worker-b', 30000); -- true
-- Compare-and-Delete (`desired = NULL`) safely releases only if still owned.
SELECT rocksql_kv_cas('locks', 'leader:billing', 'worker-a', NULL);              -- false
SELECT rocksql_kv_cas('locks', 'leader:billing', 'worker-b', NULL);              -- true

-- -----------------------------------------------------------------------------
-- 4. Binary-Safe Payloads (`*_bytes` with `BYTEA`)
-- -----------------------------------------------------------------------------
-- Preserves arbitrary raw bytes including embedded NULs (`0x00`).
SELECT rocksql_kv_put_bytes('blobs', 'proto:1', '\x000102feff'::bytea);
SELECT octet_length(rocksql_kv_get_bytes('blobs', 'proto:1'));
SELECT rocksql_kv_cas_bytes('blobs', 'proto:1', '\x000102feff'::bytea, '\xdeadbeef'::bytea);

-- -----------------------------------------------------------------------------
-- 5. Batched Multi-Put / Multi-Get and Prefix Delete
-- -----------------------------------------------------------------------------
SELECT rocksql_kv_mput(
    'feature_flags',
    ARRAY['flag:checkout_v2', 'flag:dark_mode', 'flag:ai_search'],
    ARRAY['on', 'on', 'canary'],
    NULL
);

-- Order-preserving MultiGet (`NULL` for missing keys).
SELECT rocksql_kv_mget(
    'feature_flags',
    ARRAY['flag:checkout_v2', 'flag:nonexistent', 'flag:ai_search']
);

-- Prefix-scoped range delete via RocksDB DeleteRange.
SELECT rocksql_kv_put('ephemeral', 'tmp:job1', 'a');
SELECT rocksql_kv_put('ephemeral', 'tmp:job2', 'b');
SELECT rocksql_kv_put('ephemeral', 'keep:job3', 'c');
SELECT rocksql_kv_del_prefix('ephemeral', 'tmp:');
SELECT key, value FROM rocksql_kv_scan('ephemeral');

-- -----------------------------------------------------------------------------
-- 6. Unified SQL + KV Hybrid Query (`rocksql_kv_scan` + `LEFT JOIN`)
-- -----------------------------------------------------------------------------
CREATE TABLE accounts (
    account_id INT PRIMARY KEY,
    kv_key     TEXT NOT NULL,
    plan       TEXT NOT NULL
);

INSERT INTO accounts VALUES
    (1001, 'user:1001', 'enterprise'),
    (1002, 'user:1002', 'starter');

-- Join live KV session metadata directly with relational SQL tables!
SELECT a.account_id,
       a.plan,
       s.value AS active_session,
       s.ttl_ms
FROM accounts AS a
LEFT JOIN rocksql_kv_scan('session', 'user:', 100) AS s
       ON s.key = a.kv_key
ORDER BY a.account_id;

-- Keyset pagination over a namespace using `after_key`:
SELECT key, value, ttl_ms
FROM rocksql_kv_scan('feature_flags', 'flag:', 2, 'flag:ai_search');

-- -----------------------------------------------------------------------------
-- 7. Durability Override, Compaction & Telemetry Observability
-- -----------------------------------------------------------------------------
-- Toggle per-session KV WAL fsync durability (`on` | `off` | `default`).
SET rocksql.kv_sync_wal = on;
SHOW rocksql.kv_sync_wal;
SELECT rocksql_kv_put('config', 'durable_flag', 'committed_with_fsync');
SET rocksql.kv_sync_wal = default;

-- Trigger manual compaction of `cf_kv` to reclaim expired TTL entries & tombstones.
SELECT rocksql_kv_compact();

-- Inspect KV-specific latency/hit counters and dedicated `cf_kv` storage metrics.
SELECT gets,
       get_hits,
       get_misses,
       puts,
       deletes,
       prefix_deletes,
       incrs,
       cas_successes,
       cas_failures,
       scans,
       direct_plan_hits,
       ttl_expired_reads,
       ttl_compacted_keys,
       estimated_keys,
       sst_bytes,
       memtable_bytes
FROM pg_catalog.rocksql_kv_stats;

-- Cleanup demo schema and namespaces.
DROP SCHEMA demo_kv CASCADE;
RESET search_path;
SELECT rocksql_kv_del_prefix('session', '');
SELECT rocksql_kv_del_prefix('ratelimit', '');
SELECT rocksql_kv_del_prefix('locks', '');
SELECT rocksql_kv_del_prefix('blobs', '');
SELECT rocksql_kv_del_prefix('feature_flags', '');
SELECT rocksql_kv_del_prefix('ephemeral', '');
SELECT rocksql_kv_del_prefix('config', '');
