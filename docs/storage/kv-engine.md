# Low-Latency Non-MVCC KV Engine (`cf_kv`)

RockSQL embeds a microsecond-grade, multi-namespace, TTL-aware key-value engine (`KvStore`, `src/storage/kv_store.{hpp,cpp}`) directly inside the same RocksDB instance as the transactional row store, backed by the dedicated non-UDT **`cf_kv`** column family (the 6th active CF alongside `default`). KV calls bypass MVCC UDT version chains, catalog snapshots, MDL locks, and relational query pipelines — and eligible top-level SQL calls compile into permanent, catalog-independent **`KvDirectPlan`** objects for sub-pipeline execution over standard PostgreSQL connections.

Related documentation:
- [RocksDB Row Store](./row-store.md)
- [MVCC Transaction Engine](./transactions.md)
- [Concurrency Control](./concurrency-control.md)
- [System Architecture Overview](../architecture/overview.md)

---

## 1. Architecture & `cf_kv` Column Family Configuration

In RockSQL `0.2.0`, `Database` owns `KvStore` directly and exposes it as a raw non-owning **`KvStore*`** via `Database::kv()`, `EngineServices::kv_store`, and `FunctionContext::kv_store` (no provider-adapter indirection layer).

```text
  PG Wire / SQL Client                 Embedded C++ Caller
  SELECT rocksql_kv_get('ns', 'k')     db->kv()->Get("ns", "k")
          │                                       │
          ├─ Simple/Extended top-level            │
          │  TryCompileKvDirectPlan()             │
          │    (zero Catalog/Txn/MDL/Optimizer)   │
          │                                       │
          ▼ (complex SQL falls back to Binder)    ▼
     ExecuteKvDirectPlan() ─────────────▶ KvStore (1,024 alignas(64) RMW stripes)
                                                  │
                                                  ▼
                                         RocksEngine::*Kv()
                                                  │
                                                  ▼
                                    cf_kv (non-UDT, 6th active CF)
                          4 KiB blocks • 14b Whole-Key Bloom • All LZ4
                     KvNamespacePrefixTransform • KvTtlCompactionFilterFactory
```

### Exact `cf_kv` Options (`src/storage/rocks_engine.cpp`)

| Parameter | Value | Rationale |
|---|---|---|
| Comparator | Plain non-UDT `BytewiseComparator` | Zero 8-byte UDT timestamp trailer; native bytewise lexicographical ordering per namespace |
| Block size | `4 KiB` (`kCfIndexBlockSizeBytes`) | Minimizes point-read decompression amplification for small KV payloads |
| Bloom filter | `14-bit` Full Filter, `whole_key_filtering = true` (`use_block_based_builder = false`) | ~99.9% negative point-lookup rejection across all 7 levels |
| Prefix extractor | `KvNamespacePrefixTransform` (variable-length `[ns_len: 4B BE][ns][0x00]`) | Prefix-bloom-accelerated namespace scans while keeping whole-key blooms for `Get`/`MultiGet` |
| Compression | All 7 levels + bottommost: `LZ4` | Low CPU overhead on hot point reads and compaction |
| Write buffer | `clamp(write_buffer_bytes / 4, 4 MiB, 64 MiB)` × `4` | Shares the independent stalling `WriteBufferManager` (`cache = nullptr`) |
| Compaction filter | `KvTtlCompactionFilterFactory` | Drops expired SST entries (`expire_at_us > 0 && compaction_now_us >= expire_at_us`) with zero per-key clock syscalls |
| Shared block cache | Engine-wide LRU (`25%` high-pri index/filter blocks, L0 pinned) | No separate KV cache fragmentation |

---

## 2. Binary Key & Value Wire Layout (`src/storage/kv_codec.hpp`)

`kv_codec.hpp` is header-only with zero `<rocksdb/...>` dependencies so `RocksEngine` (inside `rocks_engine.cpp` for prefix extraction and TTL compaction) and `KvStore` share one canonical encoding:

### Key Layout

```text
  ┌────────────────┬───────────────────────┬──────────┬──────────────────────┐
  │ ns_len (4B BE) │ ns_bytes (1..255 B)   │ sep 0x00 │ user_key (0..64 KiB) │
  └────────────────┴───────────────────────┴──────────┴──────────────────────┘
  ◄───────────── namespace prefix ─────────────────────►
```

- **Namespace validation**: `1 <= ns.size() <= 255` (`kMaxKvNamespaceBytes = 255`), else SQLSTATE `22023`.
- **Key ceiling**: `user_key.size() <= DbConfig::kv_max_key_bytes` (default `64 KiB`), else SQLSTATE `22023`. Binary keys with embedded `\0` bytes are fully supported.
- **Overflow-free exclusive upper bound**: `EncodeKvNamespaceEnd(ns)` emits `[ns_len: 4B BE][ns_bytes][0x01]`. Even when `user_prefix` consists exclusively of `0xFF` bytes, `EncodeKvPrefixRange(ns, user_prefix)` carries cleanly into the `0x00 -> 0x01` separator byte without overflowing into adjacent namespaces.
- **`KvNamespacePrefixTransform`**: Extracts `4 + ns_len + 1` bytes when `ns_len in [1, 255]` and byte `4 + ns_len == 0x00`.

### Value Layout

```text
  ┌───────────────────┬───────────────────┬───────────────────────┬────────────────────────┐
  │ version = 0x01 1B │ flags = 0x00 (1B) │ expire_at_us (8B LE)  │ payload (0..16 MiB)    │
  └───────────────────┴───────────────────┴───────────────────────┴────────────────────────┘
```

- **Value ceiling**: `payload.size() <= DbConfig::kv_max_value_bytes` (default `16 MiB`), else SQLSTATE `22023`.
- **TTL representation**:
  - `expire_at_us == 0`: persistent key (no expiration; `rocksql_kv_ttl` returns `-1`).
  - `expire_at_us > 0`: absolute UTC Unix epoch deadline in microseconds; live iff `now_unix_us < expire_at_us`, expired iff `now_unix_us >= expire_at_us` (absent or expired returns `-2` from `rocksql_kv_ttl`, matching Redis `PTTL`).
- **Numeric counter interoperability**: `IncrBy` stores strict ASCII base-10 signed 64-bit decimal bytes (no leading/trailing whitespace or junk), so `Get`, `Put`, `IncrBy`, and `CompareAndSwap` operate seamlessly on the same key.

### TTL Reclamation (`KvTtlCompactionFilter`)

- **Lazy read filtering**: `Get`, `MultiGet`, `Exists`, `TtlMs`, and `KvPrefixScanCursor` compare `expire_at_us` against `RocksEngine::NowKvUnixUs()` (lock-free fast path reading `std::chrono::system_clock`, or injectable test clock via `KvClockHolder`), returning miss/skip and incrementing `ttl_expired_reads`.
- **Background SST reclamation**: `KvTtlCompactionFilterFactory::CreateCompactionFilter()` snapshots `KvClockHolder::NowUnixUs()` **once per compaction job**, passes it to `KvTtlCompactionFilter::FilterV2()`, drops expired `kValue` entries, and increments `ttl_compacted_keys`.
- **Manual reclamation**: `KvStore::Compact()` / `SELECT rocksql_kv_compact()` runs `RocksEngine::CompactKv()` with `BottommostLevelCompaction::kForce` to reclaim expired bottommost SST keys and `DeleteRange` tombstones immediately.

---

## 3. Concurrency, Stripe Locking & Linearizability

| Operation Class | Concurrency Mechanism | Atomicity / Isolation |
|---|---|---|
| `Get`, `MultiGet`, `Exists`, `TtlMs`, `PrefixScan`, `ForEachPrefix`, `NewPrefixScanCursor` | **100% lock-free** inside `KvStore`; direct RocksDB `DB::Get` / `DB::MultiGet(..., sorted_input = true)` / prefix-bloom `StorageIterator` | Atomic point read or RocksDB snapshot-free prefix iteration |
| `Put` (`UPSERT`/`NX`/`XX`), `Delete`, `IncrBy`, `CompareAndSwap`, `Expire` | **1,024 cache-line-aligned (`alignas(64)`) RMW stripe mutexes** (`stripes_[ankerl::unordered_dense::hash<std::string_view>(encoded_key) & 1023]`, wyhash-backed) | Strictly linearizable per-key Read-Modify-Write (~15 ns uncontended) |
| `MultiPut` | Acquires deduplicated stripe indices in **strictly ascending order** (deadlock-free) | Single atomic RocksDB `StorageWriteBatch` |
| `DeletePrefix` | Lock-free `O(1)` RocksDB `DeleteRange` over `EncodeKvPrefixRange(ns, prefix)` | Atomic single-tombstone range deletion (`prefix == ""` clears entire namespace) |

---

## 4. Non-Transactional Semantics & `SIGKILL` Durability

`cf_kv` mutations are intentionally **non-transactional** (non-MVCC) and take effect immediately on write regardless of enclosing SQL `BEGIN ... ROLLBACK` blocks:
- **No MVCC rollback / no savepoint undo**: KV writes never enter `TxnWriteBuffer`, never acquire `LockManager` row/MDL locks, never register `SsiManager` `SIRead` predicates, and are never undone by `ROLLBACK` or `ROLLBACK TO SAVEPOINT`.
- **`READ ONLY` enforcement (`25006`)**: Mutating KV operations reject execution inside `READ ONLY` transactions (and `default_transaction_read_only = on`) with SQLSTATE `25006` (`READ_ONLY_SQL_TRANSACTION`) in both `ExecuteKvDirectPlan()` and `RequireKvStore()`.
- **Aborted transaction state (`25P02`)**: Inside an aborted explicit SQL transaction block, `Session` rejects all commands (other than `ROLLBACK`/`COMMIT`) with SQLSTATE `25P02` (`IN_FAILED_SQL_TRANSACTION`).
- **Parallel worker safety (`0A000`)**: Mutating KV functions invoked inside parallel worker pipelines fail with SQLSTATE `0A000` (`FEATURE_NOT_SUPPORTED`).
- **WAL Durability & `rocksql.kv_sync_wal`**: Every KV write enters the RocksDB WAL (`disableWAL = false`). Per-call `sync_wal` defaults to session GUC `rocksql.kv_sync_wal` (`USERSET`), which inherits `DbConfig::kv_sync_wal.value_or(DbConfig::sync_wal)`. When `sync_wal = true`, acknowledged writes survive `SIGKILL` unconditionally across reopen (verified by `tests/integration/sigkill_crash_recovery_test.cpp`).

---

## 5. Complete SQL API Surface (`src/function/builtins/kv.cpp`)

### 5.1 Scalar Data Functions (16)

| Function | Signature & Return | Notes |
|---|---|---|
| `rocksql_kv_get` | `(ns TEXT, key TEXT) -> TEXT` | Returns `NULL` when absent or expired |
| `rocksql_kv_get_bytes` | `(ns TEXT, key TEXT) -> BYTEA` | Binary-safe counterpart |
| `rocksql_kv_put` | `(ns TEXT, key TEXT, val TEXT [, ttl_ms INT8 [, mode TEXT]]) -> BOOL` | `mode`: `'UPSERT'` (default), `'NX'` (if absent/expired), `'XX'` (if live); returns `true` iff written |
| `rocksql_kv_put_bytes` | `(ns TEXT, key TEXT, val BYTEA [, ttl_ms INT8 [, mode TEXT]]) -> BOOL` | Binary-safe counterpart |
| `rocksql_kv_del` | `(ns TEXT, key TEXT) -> BOOL` | Returns `true` iff a live key existed before delete |
| `rocksql_kv_del_prefix` | `(ns TEXT, prefix TEXT) -> BOOL` | `O(1)` RocksDB `DeleteRange` (`''` clears entire namespace) |
| `rocksql_kv_exists` | `(ns TEXT, key TEXT) -> BOOL` | Checks liveness without copying value payload |
| `rocksql_kv_ttl` | `(ns TEXT, key TEXT) -> BIGINT` | `>= 0` remaining ms, `-1` persistent, `-2` absent/expired |
| `rocksql_kv_expire` | `(ns TEXT, key TEXT, ttl_ms INT8) -> BOOL` | `ttl_ms = 0` persists (clears expiry); returns `false` if absent/expired |
| `rocksql_kv_incr` | `(ns TEXT, key TEXT [, delta INT8]) -> BIGINT` | Missing/expired initializes to `0` (persistent); live key preserves existing TTL; `22P02` / `22003` on non-integer or `int64` overflow |
| `rocksql_kv_cas` | `(ns TEXT, key TEXT, expected TEXT, new_val TEXT [, ttl_ms INT8]) -> BOOL` | `expected IS NULL` matches absent/expired; `new_val IS NULL` deletes atomically (CAD) |
| `rocksql_kv_cas_bytes` | `(ns TEXT, key TEXT, expected BYTEA, new_val BYTEA [, ttl_ms INT8]) -> BOOL` | Binary-safe counterpart |
| `rocksql_kv_mget` | `(ns TEXT, keys TEXT[]) -> TEXT[]` | Batched `DB::MultiGet(..., sorted_input = true)`; preserves order and duplicates |
| `rocksql_kv_mget_bytes` | `(ns TEXT, keys TEXT[]) -> BYTEA[]` | Binary-safe counterpart |
| `rocksql_kv_mput` | `(ns TEXT, keys TEXT[], vals TEXT[] [, ttl_ms INT8]) -> BIGINT` | Atomic `WriteBatch` upsert; returns entry count (`22023` on mismatched array lengths) |
| `rocksql_kv_mput_bytes` | `(ns TEXT, keys TEXT[], vals BYTEA[] [, ttl_ms INT8]) -> BIGINT` | Binary-safe counterpart |

### 5.2 Scalar Admin Function (1) & Streaming TVFs (2)

- **`rocksql_kv_compact() -> BOOL`**: Triggers manual bottommost `cf_kv` compaction (`BottommostLevelCompaction::kForce`) to reclaim expired TTL entries and `DeleteRange` tombstones immediately.
- **`rocksql_kv_scan(ns TEXT [, prefix TEXT [, limit_rows INT8 [, after_key TEXT]]])`**: Streams `(key TEXT, value TEXT, ttl_ms BIGINT)` lazily via `KvPrefixScanCursor` with keyset pagination (`user_key > after_key`, default `limit = 1000`, `0` = unbounded).
- **`rocksql_kv_scan_bytes(ns TEXT [, prefix TEXT [, limit_rows INT8 [, after_key TEXT]]])`**: Binary-safe `(key TEXT, value BYTEA, ttl_ms BIGINT)` counterpart.

---

## 6. `KvDirectPlan` Zero-Txn / Zero-Pipeline Fast Path

`src/plan/kv_plan.hpp` and `src/server/kv_direct_planner.{hpp,cpp}` compile eligible top-level single-expression `SELECT rocksql_kv_<op>(...)` statements (all 16 scalar data operations; no `FROM`, `WHERE`, `JOIN`, subqueries, or `rocksql_kv_compact()`) directly from the `libpg_query` AST into an immutable, catalog-independent **`KvDirectPlan`**:

- **Zero Engine Overhead**: Bypasses `Binder`, `Catalog` snapshot acquisition, `MetadataLockPlanner`, `TxnManager::Begin`, `PlanCacheManager`, `Optimizer`, `PipelineBuilder`, and `QueryMemoryPool`.
- **Permanent Prepared Caching**: Cached permanently on `ExtendedQueryRegistry::PreparedStatement` (and invoked post-parse on Simple Query in `Session::ExecuteInIdleState()`). Because `KvDirectPlan` touches zero catalog objects, it never invalidates on table, view, or schema DDL.
- **Direct Execution & Wire Output**: `ExecuteKvDirectPlan()` calls `KvStore*` directly and returns a single `Result<Value>` (incrementing `direct_plan_hits`). On the wire streaming path (`materialize_rows == false`), `Session` wraps that single `Value` via `BuildSingleRowChunks()` into a 1-row `DataChunk` without creating a pipeline executor; callers needing full SQL semantics fall back seamlessly when `TryCompileKvDirectPlan()` returns `nullptr`.

---

## 7. Observability (`pg_catalog.rocksql_kv_stats`)

`pg_catalog.rocksql_kv_stats` exposes a single-row live snapshot of `KvStore` atomic counters and `cf_kv` RocksDB properties (lock-free, bypasses MDL):

| Column | Meaning |
|---|---|
| `gets`, `get_hits`, `get_misses` | Total point/batch reads, live hits, and misses (including expired reads) |
| `puts`, `deletes`, `prefix_deletes` | Single/batch writes, single-key deletes, and `O(1)` `DeleteRange` namespace/prefix clears |
| `incrs`, `cas_successes`, `cas_failures` | Atomic counter increments and CAS/CAD outcomes |
| `scans` | Prefix scan invocations (`rocksql_kv_scan*` / `PrefixScan` / `ForEachPrefix`) |
| `ttl_expired_reads`, `ttl_compacted_keys` | Entries skipped lazily on read vs. physically dropped by `KvTtlCompactionFilter` |
| `direct_plan_hits` | Calls executed through zero-txn / zero-pipeline `KvDirectPlan` |
| `estimated_keys`, `sst_bytes`, `memtable_bytes` | Point-in-time `cf_kv` RocksDB properties (`GetKvCfStats()`) |

---

## 8. SQL Examples & SQLSTATE Reference

```sql
-- Conditional upsert (NX) with 60s TTL, atomic increment, and CAS
SELECT rocksql_kv_put('sessions', 'tok_1', '{"uid":42}', 60000, 'NX');
SELECT rocksql_kv_incr('ratelimit', 'u42:20261222', 1);
SELECT rocksql_kv_cas('locks', 'job_7', NULL, 'worker_a', 30000);

-- Batched read/write & paginated prefix scan
SELECT rocksql_kv_mput('cfg', ARRAY['a', 'b'], ARRAY['1', '2'], 0);
SELECT rocksql_kv_mget('cfg', ARRAY['a', 'b', 'missing']);
SELECT * FROM rocksql_kv_scan('cfg', '', 100, '');

-- Per-session durability override and manual TTL reclamation
SET rocksql.kv_sync_wal = off;
SELECT rocksql_kv_del_prefix('sessions', 'tok_');
SELECT rocksql_kv_compact();
SELECT * FROM pg_catalog.rocksql_kv_stats;
```

| SQLSTATE | Trigger Condition |
|---|---|
| `0A000` | Mutating `rocksql_kv_*` function invoked inside a parallel worker |
| `22003` | `rocksql_kv_incr` overflows signed 64-bit integer range |
| `22023` | Invalid namespace length (`0` or `> 255B`), key `> 64 KiB`, value `> 16 MiB`, negative `ttl_ms`, invalid `mode`, or mismatched `mput` array lengths |
| `22P02` | `rocksql_kv_incr` executed against a non-integer payload |
| `25006` | Mutating KV operation attempted inside a `READ ONLY` transaction |
| `25P02` | Command issued inside an already-aborted explicit SQL transaction block |
