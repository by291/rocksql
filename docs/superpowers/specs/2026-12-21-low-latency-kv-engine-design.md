# RockSQL Low-Latency Embedded & Unified-PG KV Engine — Architecture Design

**Status:** Approved (Builder Check Passed)
**Date:** 2026-12-21
**Scope:** Dedicated non-MVCC RocksDB `cf_kv` storage engine, `KvStore` embedded C++ API, unified PG-protocol SQL scalar & table-valued functions (`rocksql_kv_*`), zero-txn/zero-pipeline `KvDirectPlan` cached in Extended Protocol & reused post-parse in Simple Query, native CompactionFilter TTL reclamation, and `pg_catalog.rocksql_kv_stats` observability.

---

## 1. Intent, Motivation & Architectural Position

RockSQL already owns a high-performance embedded RocksDB instance (`RocksEngine`), a zero-pipeline single-row point reader (`ExecutePointSelect`), and an ASIO multi-reactor PostgreSQL v3 wire server. However, even the OLTP SQL fast path pays inherent relational costs: MVCC UDT version chains, `TxnManager::Begin/Commit`, `Catalog` snapshot acquisition, `MetadataLockPlanner`, `RowCodec` tuple framing, and SQL `Value` boxing.

Users frequently need **microsecond-grade, Redis/RawKV-like key-value operations** (session state, rate-limit counters, feature flags, distributed leases/CAS locks, hot caches, ephemeral metadata with TTL) inside the **same single-binary RockSQL instance** without deploying a separate Redis/RocksDB service and without fracturing RockSQL's **single PostgreSQL protocol, single GUC/config system, and single `pg_catalog` observability surface**.

### Goals
1. **Embedded C++ physical-limit latency (1–5 µs hot read):** Expose `Database::kv()` returning a thread-safe `KvStore*` directly backed by a dedicated non-UDT RocksDB Column Family `cf_kv` with 4 KiB blocks, 14-bit Whole-Key Full Bloom Filters, and namespace prefix extraction.
2. **Unified single-port PG interface (no alien second protocol):** Expose a cohesive `rocksql_kv_*` built-in scalar function family (`TEXT` primary + `*_bytes` `BYTEA` overloads) and a read-only `rocksql_kv_scan(...)` table-valued function over the existing PostgreSQL wire protocol, usable seamlessly both standalone and inside arbitrary SQL queries (`JOIN` / `WHERE` / `GROUP BY`).
3. **Clean AST-compiled Extended Protocol fast path (no string-sniffer hacks):** Parse exclusively via `libpg_query`. When a top-level statement is a pure single `SELECT rocksql_kv_<op>(...)`, compile a permanent, catalog-independent `KvDirectPlan` cached on `ExtendedQueryRegistry::PreparedStatement` (and reused post-parse on Simple Query), bypassing `TxnManager`, `Catalog`, `MetadataLockPlanner`, `Optimizer`, `PipelineBuilder`, and `DataChunk`.
4. **Native multi-namespace isolation & zero-overhead TTL:** Support logical namespaces (`ns`), millisecond-precision absolute deadlines (`expire_at_us`), atomic read-side expiration filtering, and background space reclamation via a RocksDB `CompactionFilter` on `cf_kv`.
5. **Atomic single-key RMW & batch primitives:** Provide `Get`, `MultiGet`, `Put` (with `NONE` / `IF_NOT_EXISTS` / `IF_EXISTS` mode and optional TTL), `MultiPut`, `Delete`, `DeletePrefix`, `Exists`, `TtlMs`, `Expire`, `IncrBy`, `CompareAndSwap` (`CAS`), and `PrefixScan` with deterministic shard-lock atomicity and crash-safe WAL durability.
6. **Zero-debt long-term extensibility:** Keep `KvStore` strictly decoupled from `pg_wire`, `Catalog`, and `TxnManager` so an optional future binary/RESP adapter could plug into `KvStore` without changing a single line of storage or KV semantics.

### Non-Goals & Anti-Goals
- **No SQL-table dual view / row interoperability:** `cf_kv` entries are NOT SQL tables, do NOT appear in `pg_class`, do NOT support secondary indexes or `JOIN` without calling `rocksql_kv_scan(...)`.
- **No multi-statement SQL MVCC transaction participation:** `cf_kv` is intentionally non-UDT and non-MVCC. `rocksql_kv_put/del/incr/cas` commit atomically per call and do **not** roll back on SQL `ROLLBACK` / `ROLLBACK TO SAVEPOINT`. (This is documented explicitly and enforced cleanly with read-only / aborted-txn guards.)
- **No hand-rolled pre-parser SQL string sniffer:** Every SQL string enters through `libpg_query`; zero regex/prefix-scanning hacks in front of the parser.
- **No second network port or Redis RESP protocol in this project.**
- **No Lua scripting or rich Redis collection data structures** (Sorted Sets / Streams / PubSub — RockSQL already has SQL tables, Time-Series, and `LISTEN/NOTIFY`).

---

## 2. Approaches Considered

| Approach | Description | Trade-offs | Decision |
|---|---|---|---|
| **A. Dedicated non-UDT `cf_kv` + `KvStore` + Unified PG `rocksql_kv_*` + AST-Compiled `KvDirectPlan` (Chosen)** | Add 6th non-UDT CF `cf_kv` in `RocksEngine`; build self-contained `KvStore` (`db->kv()`); expose `rocksql_kv_*` (`TEXT` + `*_bytes`) + `rocksql_kv_scan` + `pg_catalog.rocksql_kv_stats`; cache `KvDirectPlan` on `PreparedStatement` from real `libpg_query` AST. | Best latency (1–5 µs C++, ~20–40 µs PG Extended), 100% unified PG protocol & observability, zero parser hacks, clean `CompactionFilter` TTL, independent `KvStore` layer. Trades away SQL `BEGIN/ROLLBACK` rollback for KV writes. | **Selected** |
| **B. Separate Redis RESP Port alongside PG Server** | Expose a second ASIO listener speaking Redis RESP2/3 over `cf_kv`. | Familiar for Redis clients, but creates split-brain product UX (two protocols, two client ecosystems, duplicate auth/config/observability). | Rejected (kept cleanly pluggable on top of `KvStore` if ever requested later) |
| **C. SQL Table Access Method (`CREATE TABLE ... USING kv`)** | Model KV namespaces as catalog tables with `RowCodec`, MDL, and MVCC. | Purest SQL DDL syntax, but inherits Catalog/MDL/MVCC/RowCodec latency floor and awkward SQL syntax for `CAS`/`INCR`/per-key `TTL`. | Rejected |
| **D. Pre-Parser String Sniffer for Simple Query** | Bypass `libpg_query` via custom lexer on raw SQL text. | Fragile against SQL quoting/comments/Unicode edge cases and duplicates parser grammar ("奇淫巧技"). | Rejected (user explicitly chose clean `libpg_query` + Extended `PreparedStatement` cache) |

---

## 3. Layer Architecture & Compile-Firewall Placement

All new components strictly preserve RockSQL's acyclic module graph (`scripts/check_layer_deps.py`):

```
src/common/obs/engine_telemetry.hpp      [existing] + KvTelemetrySnapshot / KvNamespaceTelemetryRow
src/storage/kv_codec.hpp                 [NEW] Pure key/value binary codec (zero RocksDB, zero upward deps)
src/storage/rocks_engine.{hpp,cpp}       [MOD] 6th CF `cf_kv` + KvTtlCompactionFilter + Pimpl KV I/O ops
src/storage/rocks_engine_io.cpp          [MOD] GetKv / MultiGetKv / PutKv / DeleteKv / WriteKvBatch
src/storage/rocks_engine_range.cpp       [MOD] NewKvPrefixIterator / DeleteRangeKv / CompactKvRange
src/storage/kv_store.{hpp,cpp}           [NEW] Thread-safe KvStore engine (sharded RMW locks, TTL, stats)
src/function/kv_store_provider.hpp       [NEW] Pure-virtual KvStoreProvider interface (zero storage/ deps)
src/function/function_context.hpp        [MOD] + KvStoreProvider* kv_provider = nullptr
src/function/builtins/kv.cpp             [NEW] Scalar `rocksql_kv_*` builtins + `rocksql_kv_scan` TVF
src/plan/kv_plan.hpp                     [NEW] Binder-free `KvDirectPlan` IR (sibling to `point_plan.hpp`)
src/catalog/pg_catalog/rocksql_telemetry_views.cpp [MOD] + `pg_catalog.rocksql_kv_stats` virtual view
src/server/kv_provider_adapter.{hpp,cpp} [NEW] Thin adapter implementing `KvStoreProvider` over `KvStore`
src/server/database.{hpp,cpp}            [MOD] Owns `KvStore` + exposes `Database::kv()`, telemetry hook
src/server/session_extended_state.{hpp,cpp} [MOD] Caches `KvDirectPlan` on `PreparedStatement` + fast Execute
src/server/session_stream_runner.cpp     [MOD] Post-parse `KvDirectPlan` execution for Simple Query
src/server/session.cpp / guc_registry.cpp [MOD] Injects `kv_provider` into `ExecContext`; adds KV GUCs
```

### Firewall Invariants
- **`<rocksdb/...>` confinement:** Strictly confined to `src/storage/rocks_engine*.cpp` (`KvTtlCompactionFilter` lives inside `src/storage/rocks_engine.cpp`, importing only `src/storage/kv_codec.hpp`). Zero `<rocksdb/...>` includes in `kv_store.{hpp,cpp}` or any header.
- **`src/storage/` zero upward deps:** `kv_codec.hpp` and `kv_store.{hpp,cpp}` depend ONLY on `src/common/{base,types,obs}` and `src/storage/rocks_engine.hpp`.
- **`src/function/` zero storage/server deps:** `src/function/builtins/kv.cpp` talks ONLY to `FunctionContext::kv_provider` (`src/function/kv_store_provider.hpp`).
- **`src/plan/kv_plan.hpp` zero binder/parser/execution/server deps:** Pure physical IR, matching `src/plan/point_plan.hpp`.
- **`txn/txn.hpp` fan-in:** Zero new files include `txn/txn.hpp`.

---

## 4. Storage Layout & RocksDB `cf_kv` Design

### 4.1 Column Family Configuration (`cf_kv`)
Opened inside `RocksEngine::Open` alongside existing CFs (`default`, `cf_meta`, `cf_data`, `cf_index`, `cf_sys`, `cf_blob`). Because `db_options.create_missing_column_families = true` is already enabled in [rocks_engine.cpp](file:///Users/by291/devel/cpp/rocksql/src/storage/rocks_engine.cpp), existing RockSQL data directories upgrade transparently on first open with zero migration step.

- **Name:** `kCfKvName = "cf_kv"`
- **Comparator:** Standard `rocksdb::BytewiseComparator()` (**non-UDT**, zero 8-byte timestamp suffix overhead per key/SST entry).
- **Block size:** `4 KiB` (`kCfIndexBlockSizeBytes`) — optimized for random single-key point lookups.
- **Bloom Filter:** `14-bit` Whole-Key Full Bloom Filter (`whole_key_filtering = true`, `optimize_filters_for_hits = false`, matching all existing active CFs in `rocks_engine.cpp`) — eliminates ~99.9% of negative SST reads (`Get` miss, `Exists` miss, `Put(NX)` insert) across every level including the bottommost level.
- **Prefix Extractor:** Custom `KvNamespacePrefixTransform` (inside `rocks_engine.cpp`) that extracts the variable-length `[4B ns_len_be][ns_bytes]` namespace prefix from every `cf_kv` key (`InDomain(key)` iff `key.size() >= 4 && key.size() >= 4 + ReadBe32(key)`), enabling prefix-bloom acceleration for `PrefixScan` and `DeletePrefix` while preserving whole-key bloom for `Get`/`MultiGet`.
- **Compression:** `kLZ4Compression` across all levels (low CPU decompression latency for hot KV payloads).
- **Write Buffer & Cache:** Shares `RocksEngine`'s unified LRU Block Cache (`block_cache`) and `WriteBufferManager`; `write_buffer_size = data_index_wbs`, `max_write_buffer_number = 4`.
- **CompactionFilter:** `KvTtlCompactionFilterFactory` attached to `cf_kv_options.compaction_filter_factory` (see §4.3).
- **Destruction Order:** `cf_kv` handle is destroyed inside `RocksEngine::Impl::~Impl()` before `db_->Close()`, matching all other CFs.
- **Storage Stats & Compaction Integration:**
  - `RocksEngine::GetStorageStats()` aggregates `cf_kv` alongside `{cf_data, cf_index, cf_meta, cf_blob, cf_sys}` so cluster-wide write stalls (`is_write_stopped`), total SST size, memtable usage, and L0 pressure remain accurate across the whole instance (`pg_catalog.rocksql_kv_stats` exposes `cf_kv`-only metrics).
  - SQL `VACUUM;` (`RocksEngine::CompactData()`) intentionally does **not** compact `cf_kv` so relational maintenance never stalls on large KV caches; instead, `KvStore::Compact()` and SQL `rocksql_kv_compact()` explicitly compact `cf_kv` with `BottommostLevelCompaction::kForce` so `KvTtlCompactionFilter` physically reclaims expired bottommost SST entries and `DeletePrefix` tombstones on demand.

### 4.2 Binary Key & Value Encoding (`src/storage/kv_codec.hpp`)

#### Key Encoding
```
+-------------------+--------------------+--------------------+
| ns_len (4B BE)    | namespace (N bytes)| user_key (K bytes) |
+-------------------+--------------------+--------------------+
```
- **Namespace rules:** `ns` MUST be non-empty (`1 .. 255` bytes) and valid UTF-8 / printable or arbitrary non-empty bytes (no NUL restriction needed because `ns_len` is length-prefixed!). Enforcing `1 <= ns.size() <= 255` prevents unbounded prefix-extractor slices.
- **User key rules:** `0 <= key.size() <= kMaxKvKeyBytes` (`64 KiB` default, hard limit).
- **Ordering invariant:** Within a fixed namespace `ns`, all keys share the exact same `(4 + ns.size())`-byte prefix, so RocksDB lexicographical byte order of encoded keys equals exact lexicographical byte order of `user_key`!
- **Prefix upper bound:** For a prefix `(ns, user_prefix)`:
  - `lower = EncodeKvKey(ns, user_prefix)`
  - If `user_prefix.empty()`: `upper = EncodeKvNamespaceEnd(ns)` (increments the last non-`0xFF` byte of `[ns_len_be][ns_bytes]`, or uses `upper = [ns_len_be][ns_bytes]` + byte increment; specifically, since `ns_len` is fixed 4B BE, `[ns_len_be][ns_bytes]` followed by a `0x00` separator byte guarantees every namespace prefix ends at `[ns_len_be][ns_bytes][0x01]` with ZERO `0xFF` overflow corner cases!).
  - **Refined Key Layout (overflow-free prefix upper bound):**
    ```
    +-------------------+--------------------+------+--------------------+
    | ns_len (4B BE)    | namespace (N bytes)| 0x00 | user_key (K bytes) |
    +-------------------+--------------------+------+--------------------+
    ```
    - Prefix for entire namespace `ns`: `[ns_len_be][ns_bytes][0x00]`, exclusive upper bound: `[ns_len_be][ns_bytes][0x01]` — **always exists, O(1), zero overflow!**
    - Prefix for `(ns, user_prefix)`: `lower = [ns_len_be][ns_bytes][0x00][user_prefix]`; `upper` = `IncrementBytePrefix(lower)` clamped strictly to `<= [ns_len_be][ns_bytes][0x01]`. Since `0x00` immediately precedes `user_prefix`, even if `user_prefix` is all `0xFF` bytes, incrementing `lower` carries cleanly into the separator byte `0x00 -> 0x01`, landing **strictly** on the exact namespace end!

#### Value Encoding
```
+--------------+--------------+-----------------------+---------------------+
| version (1B) | flags (1B)   | expire_at_us (8B LE)  | payload (M bytes)   |
+--------------+--------------+-----------------------+---------------------+
```
- `kKvValueHeaderBytes = 10`.
- `version = 0x01`.
- `flags`:
  - Bit 0 (`0x01`): `kKvFlagInt64` — payload is a canonical 8-byte little-endian `int64_t` (written by `IncrBy`, also readable as ASCII decimal by `Get` / `rocksql_kv_get` and raw decimal bytes by `GetBytes`, or wait — see §5.2 for exact `IncrBy` representation!).
  - **Decision on `IncrBy` encoding (avoid dual-representation ambiguity):** Store `IncrBy` values as **standard ASCII base-10 decimal bytes** (e.g., `"42"`, `"-7"`) with `flags = 0`, identically to Redis!
    - Why: `Get("ns", "counter")` returns `"42"` directly with zero special formatting paths; `Put("ns", "counter", "100")` followed by `IncrBy("ns", "counter", 5)` works seamlessly without type mismatch; `CAS("ns", "counter", "105", "200")` works naturally; and parsing/formatting a 64-bit integer in ASCII (`std::from_chars` / `std::to_chars`) takes ~15 nanoseconds!
  - Reserved `flags` bits (`0x00` for v1) remain available for future per-value compression or metadata.
- `expire_at_us`: Signed `int64_t` UTC Unix epoch microseconds (`0` = **no expiration**; `> 0` = key is expired when `now_unix_us >= expire_at_us`).
- `payload`: Raw arbitrary bytes (`0 <= payload.size() <= kMaxKvValueBytes`, default `16 MiB` configurable via `DbConfig::kv_max_value_bytes`).

### 4.3 Native TTL & `KvTtlCompactionFilter`
- **Clock source:** Injectable `std::function<int64_t()>` returning Unix epoch microseconds (defaults to `std::chrono::system_clock`, overridable via `Database::SetKvClockForTest(...)` for deterministic zero-sleep TTL unit/integration tests, mirroring `SetPartitionClockForTest`).
- **Read-path exactness:** Every `KvStore` read (`Get`, `MultiGet`, `Exists`, `TtlMs`, `PrefixScan`, and the read phase of `IncrBy`/`CAS`/`Put(NX|XX)`/`Expire`) checks `expire_at_us > 0 && now_us >= expire_at_us`. An expired entry is treated identically to `NOT_FOUND` (zero stale reads, millisecond precision).
- **Compaction-path reclamation (`KvTtlCompactionFilter`):**
  - Attached via `CompactionFilterFactory` on `cf_kv`. Captures a thread-safe clock callback pointer (owned by `RocksEngine::Impl`, using `std::atomic` / stable `shared_ptr` so background RocksDB compaction threads can safely read it until `db_->Close()` completes!).
  - `CreateCompactionFilter(context)` snapshots `const int64_t compaction_now_us = clock_fn()` once per compaction job (zero per-key syscall overhead!).
  - `FilterV2(..., existing_value, ...)`: If `existing_value.size() >= kKvValueHeaderBytes` and `version == 0x01`, decodes `expire_at_us`. If `expire_at_us > 0 && compaction_now_us >= expire_at_us`, returns `Decision::kRemove` and increments an atomic `ttl_compacted_keys_` counter!
  - **Safety invariant:** Because `compaction_now_us` is captured at compaction start and `system_clock` moves forward (or test clock is monotonically advanced), `FilterV2` NEVER drops a live key. On `Database` restart after a clock jump or crash, expired keys are filtered immediately on read and reclaimed on the next compaction.

### 4.4 Durability (`sync_wal`) & Crash Recovery
- `cf_kv` shares RocksDB's WAL. Every `PutKv` / `DeleteKv` / `WriteKvBatch` / `DeleteRangeKv` writes to WAL (`disableWAL = false`).
- Durability mode:
  - Per-call `KvWriteOptions::sync_wal` (`std::optional<bool>`): if explicitly set, overrides the instance default; if `std::nullopt`, inherits `DbConfig::kv_sync_wal` (which defaults to `DbConfig::sync_wal`, and can also be overridden dynamically via `SET rocksql.kv_sync_wal = on|off`).
  - With `sync_wal = true`, every acknowledged KV write survives `SIGKILL` / power loss immediately (verified via a real `fork()+execve()` `SIGKILL` crash-recovery test!).
  - With `sync_wal = false`, writes hit OS page cache WAL (microsecond commit latency, survives process crash if OS stays up).

---

## 5. `KvStore` Embedded C++ API & Concurrency Semantics (`src/storage/kv_store.{hpp,cpp}`)

### 5.1 Concurrency & Atomicity Model
- **Lock-free point reads & unconditional writes:** `Get`, `MultiGet`, `Exists`, `TtlMs`, `PrefixScan`, unconditional `Put` (`PutCondition::NONE`), `MultiPut`, and `Delete` acquire **zero mutexes** in `KvStore` — they go directly to RocksDB's lock-free concurrent read/write path.
- **Sharded RMW stripe locks (`kNumRmwStripes = 1024` cache-line-aligned `alignas(64) std::mutex`):**
  - Operations performing read-modify-write (`Put` with `IF_NOT_EXISTS` / `IF_EXISTS`, `IncrBy`, `CompareAndSwap`, `Expire`) lock stripe `XXH3_64bits(encoded_key) & (kNumRmwStripes - 1)` for the duration of their read + RocksDB write.
  - **Subtle concurrency invariant (RMW vs unconditional `Put`/`Delete`):** An unconditional `Put` or `Delete` targeting a key currently inside an RMW stripe COULD race with `IncrBy`/`CAS` if it did not coordinate, OR unconditional `Put`/`Delete` can remain lock-free if we accept last-writer-wins against concurrent unconditional writes. Wait — **acquiring the uncontended cache-line-aligned stripe lock takes ~12–15 ns** and guarantees **strict linearizability** across ALL writers (`Put`, `Delete`, `IncrBy`, `CAS`, `Expire`) on the same key with zero lost updates even under mixed `Put` + `CAS` + `IncrBy` workloads!
  - **Multi-key ordering (`MultiPut`, `DeletePrefix`):**
    - `MultiPut` deduplicates/sorts unique stripe indices in ascending order before locking (zero deadlock), builds one atomic `StorageWriteBatch` targeting `cf_kv`, and commits in a single `WriteBatch`.
    - `DeletePrefix` acquires an exclusive `std::shared_mutex` (`prefix_delete_mu_`, while single-key writes take a lightweight `shared_lock`? Even cheaper: `DeletePrefix` is rare admin/TTL cleanup, whereas single-key writes are hot — taking `std::shared_mutex` on every hot write causes cache-line ping-pong across cores! Instead, `DeletePrefix` can execute `RocksEngine::DeleteRangeKv(lower, upper, sync_wal)` directly via RocksDB's atomic `DeleteRange`, which is already linearizable at the RocksDB sequence-number boundary with zero cross-core reader/writer lock contention on hot single-key ops!).
  - **Summary of Lock Discipline:**
    - `Get` / `MultiGet` / `Exists` / `TtlMs` / `PrefixScan`: **100% lock-free** (direct RocksDB read).
    - `Put` / `Delete` / `IncrBy` / `CompareAndSwap` / `Expire`: **1024-way cache-line-padded stripe mutex** (`~15 ns` uncontended, zero cross-core false sharing, full single-key linearizability across all write ops!).
    - `MultiPut`: acquires sorted deduplicated stripe mutexes, commits one atomic `StorageWriteBatch`.
    - `DeletePrefix`: lock-free `RocksEngine::DeleteRangeKv` (RocksDB sequence-number linearizable).

### 5.2 Core C++ Types & Operations
```cpp
enum class KvPutCondition : uint8_t {
  NONE = 0,          // Unconditional upsert
  IF_NOT_EXISTS = 1, // NX: succeed only if key absent or expired
  IF_EXISTS = 2,     // XX: succeed only if key exists and is live
};

struct KvWriteOptions {
  // Relative TTL in milliseconds (`0` = persist / no expiry; `< 0` -> 22023 error).
  int64_t ttl_ms = 0;
  KvPutCondition condition = KvPutCondition::NONE;
  // `std::nullopt` inherits `DbConfig::kv_sync_wal` / session GUC.
  std::optional<bool> sync_wal;
};

struct KvEntry {
  std::string key;
  std::string value;
  // Remaining TTL in milliseconds (`-1` = no expiry; `>= 0` = remaining ms).
  int64_t ttl_ms = -1;
};

struct KvScanOptions {
  uint64_t limit = 1000;            // 0 = unbounded (SQL TVF caps or streams)
  std::string after_key;            // Exclusive cursor for pagination
  bool include_values = true;
};

class KvStore {
 public:
  // Point read. Returns `std::nullopt` if absent or expired.
  Result<std::optional<std::string>> Get(std::string_view ns,
                                         std::string_view key) const;

  // Batched point read via native `RocksDB::MultiGet` (sorted internally,
  // results returned in caller's original key order).
  Result<std::vector<std::optional<std::string>>> MultiGet(
      std::string_view ns, std::span<const std::string_view> keys) const;

  // Put with optional TTL and NX/XX condition.
  // Returns `true` if written, `false` if skipped by NX/XX precondition.
  Result<bool> Put(std::string_view ns, std::string_view key,
                   std::string_view value, const KvWriteOptions& opts = {});

  // Atomic batch upsert (unconditional). Returns count written.
  Result<int64_t> MultiPut(
      std::string_view ns,
      std::span<const std::pair<std::string_view, std::string_view>> entries,
      int64_t ttl_ms = 0, std::optional<bool> sync_wal = std::nullopt);

  // Delete single key. Returns `true` if a live key existed and was deleted,
  // `false` if absent or already expired.
  Result<bool> Delete(std::string_view ns, std::string_view key,
                      std::optional<bool> sync_wal = std::nullopt);

  // Range-delete all keys under `(ns, prefix)` via RocksDB `DeleteRange`.
  // Returns `Status::Ok()` (O(1) tombstone write; does not scan keys).
  Status DeletePrefix(std::string_view ns, std::string_view prefix,
                      std::optional<bool> sync_wal = std::nullopt);

  // Live existence check (respects TTL).
  Result<bool> Exists(std::string_view ns, std::string_view key) const;

  // Remaining TTL in milliseconds:
  //   - `>= 0`: live key with expiration (rounded down, clamped to 0)
  //   - `-1`:   live key with no expiration
  //   - `-2`:   key does not exist or is already expired (Redis PTTL convention)
  Result<int64_t> TtlMs(std::string_view ns, std::string_view key) const;

  // Updates expiration on a live key (`ttl_ms == 0` removes expiration / PERSIST;
  // `ttl_ms > 0` sets new relative deadline; `ttl_ms < 0` -> 22023 error).
  // Returns `true` if live key was updated, `false` if absent/expired.
  Result<bool> Expire(std::string_view ns, std::string_view key, int64_t ttl_ms,
                      std::optional<bool> sync_wal = std::nullopt);

  // Atomic 64-bit signed integer increment on ASCII decimal value.
  // Absent/expired key starts from `0` (preserving existing TTL when live,
  // or no expiry when newly created). Rejects non-integer values with `22P02`
  // (`INVALID_TEXT_REPRESENTATION`) and int64 overflow with `22003`
  // (`NUMERIC_VALUE_OUT_OF_RANGE`).
  Result<int64_t> IncrBy(std::string_view ns, std::string_view key,
                         int64_t delta,
                         std::optional<bool> sync_wal = std::nullopt);

  // Atomic Compare-And-Swap:
  //   - `expected == std::nullopt`: succeeds iff key is absent or expired
  //     (equivalent to Put NX).
  //   - `expected.has_value()`: succeeds iff key is live and payload == *expected.
  // On match, writes `new_value` (or deletes if `new_value == std::nullopt`,
  // enabling Compare-And-Delete for distributed lock release!) with `ttl_ms`.
  // Returns `true` if swapped/deleted, `false` on mismatch.
  Result<bool> CompareAndSwap(std::string_view ns, std::string_view key,
                              std::optional<std::string_view> expected,
                              std::optional<std::string_view> new_value,
                              int64_t ttl_ms = 0,
                              std::optional<bool> sync_wal = std::nullopt);

  // Ordered lexicographical prefix scan skipping expired entries.
  Result<std::vector<KvEntry>> PrefixScan(
      std::string_view ns, std::string_view prefix,
      const KvScanOptions& opts = {}) const;

  // Streaming prefix scan callback (used by `rocksql_kv_scan` TVF to avoid
  // materializing large scans in memory). Returning `false` stops early.
  Status ForEachPrefix(
      std::string_view ns, std::string_view prefix,
      std::string_view after_key,
      const std::function<Result<bool>(std::string_view key,
                                       std::string_view value,
                                       int64_t ttl_ms)>& visitor) const;

  // Manual compaction of `cf_kv` (reclaims expired TTL entries & DeleteRange).
  Status Compact(std::atomic<bool>* canceled = nullptr);

  // Telemetry snapshot for `pg_catalog.rocksql_kv_stats`.
  KvTelemetrySnapshot SnapshotStats() const;
};
```

### 5.3 Input Validation & Error Codes
| Condition | SQLSTATE |
|---|---|
| Empty `ns` or `ns.size() > 255` | `22023` (`INVALID_PARAMETER_VALUE`) |
| `key.size() > kv_max_key_bytes` (default `64 KiB`) | `22023` (`INVALID_PARAMETER_VALUE`) |
| `value.size() > kv_max_value_bytes` (default `16 MiB`) | `22023` (`INVALID_PARAMETER_VALUE`) |
| `ttl_ms < 0` or `now_us + ttl_ms * 1000` overflows `int64_t` | `22023` (`INVALID_PARAMETER_VALUE`) |
| `IncrBy` on non-integer payload | `22P02` (`INVALID_TEXT_REPRESENTATION`) |
| `IncrBy` signed `int64_t` overflow | `22003` (`NUMERIC_VALUE_OUT_OF_RANGE`) |
| Mutating KV SQL function in `READ ONLY` txn (`BEGIN READ ONLY`) | `25006` (`READ_ONLY_SQL_TRANSACTION`) |
| Mutating KV SQL function inside a parallel worker | `0A000` (`FEATURE_NOT_SUPPORTED`) |

---

## 6. Unified PostgreSQL SQL Surface

### 6.1 Scalar Built-in Functions (`src/function/builtins/kv.cpp`)
All scalar functions are registered in `FunctionRegistry` with `FunctionVolatility::VOLATILE` (preventing constant folding / CSE deduplication!) and strict NULL propagation except where optional arguments (`ttl_ms`, `expected`, `new_value`) explicitly accept `NULL`:

| SQL Signature | Return Type | Semantics |
|---|---|---|
| `rocksql_kv_get(ns TEXT, key TEXT)` | `TEXT` | Returns value or `NULL` if absent/expired. |
| `rocksql_kv_get_bytes(ns TEXT, key TEXT)` | `BYTEA` | Binary-safe value read; returns `NULL` if absent/expired. |
| `rocksql_kv_put(ns TEXT, key TEXT, val TEXT [, ttl_ms BIGINT [, mode TEXT]])` | `BOOL` | Upsert (`ttl_ms` default `0` / `NULL` = no expiry; `mode`: `NULL`/`'UPSERT'`/`'NX'`/`'XX'`, case-insensitive). Returns `true` if written, `false` if skipped by `NX`/`XX`. |
| `rocksql_kv_put_bytes(ns TEXT, key TEXT, val BYTEA [, ttl_ms BIGINT [, mode TEXT]])` | `BOOL` | Binary-safe variant of `rocksql_kv_put`. |
| `rocksql_kv_del(ns TEXT, key TEXT)` | `BOOL` | Deletes key; returns `true` if a live key existed. |
| `rocksql_kv_del_prefix(ns TEXT, prefix TEXT)` | `BOOL` | Range-deletes all keys under `(ns, prefix)`; returns `true`. |
| `rocksql_kv_exists(ns TEXT, key TEXT)` | `BOOL` | Returns `true` iff live key exists. |
| `rocksql_kv_ttl(ns TEXT, key TEXT)` | `BIGINT` | Remaining ms (`>= 0`), `-1` (no expiry), or `-2` (missing/expired). |
| `rocksql_kv_expire(ns TEXT, key TEXT, ttl_ms BIGINT)` | `BOOL` | Sets/clears (`0`) TTL on live key; returns `true` if updated. |
| `rocksql_kv_incr(ns TEXT, key TEXT [, delta BIGINT])` | `BIGINT` | Atomic increment (`delta` defaults to `1`); returns new value. |
| `rocksql_kv_cas(ns TEXT, key TEXT, expected TEXT, new_val TEXT [, ttl_ms BIGINT])` | `BOOL` | Atomic CAS (`expected IS NULL` = create-if-absent; `new_val IS NULL` = compare-and-delete!). |
| `rocksql_kv_cas_bytes(ns TEXT, key TEXT, expected BYTEA, new_val BYTEA [, ttl_ms BIGINT])` | `BOOL` | Binary-safe CAS / compare-and-delete. |
| `rocksql_kv_mget(ns TEXT, keys TEXT[])` | `TEXT[]` | Single native `RocksDB::MultiGet` call; returns aligned `TEXT[]` with `NULL` elements for missing/expired keys. |
| `rocksql_kv_mget_bytes(ns TEXT, keys TEXT[])` | `BYTEA[]` | Binary-safe `MultiGet`. |
| `rocksql_kv_mput(ns TEXT, keys TEXT[], vals TEXT[] [, ttl_ms BIGINT])` | `BIGINT` | Atomic batch upsert; validates `array_length(keys) == array_length(vals)` and rejects NULL elements (`22023`); returns count written. |
| `rocksql_kv_mput_bytes(ns TEXT, keys TEXT[], vals BYTEA[] [, ttl_ms BIGINT])` | `BIGINT` | Binary-safe atomic batch upsert. |
| `rocksql_kv_compact()` | `BOOL` | Runs manual `cf_kv` compaction (`BottommostLevelCompaction::kForce`) to physically reclaim expired TTL keys and `DeletePrefix` tombstones; returns `true` (rejected in `READ ONLY` txn / parallel worker). |

> **Exact NULL & `ScalarFunction::is_strict` Contract (100% SQL ↔ `KvDirectPlan` Parity):**
> - **`is_strict = true`** (any `NULL` argument returns `NULL` without touching storage):
>   - `rocksql_kv_get`, `rocksql_kv_get_bytes`, `rocksql_kv_del`, `rocksql_kv_del_prefix`, `rocksql_kv_exists`, `rocksql_kv_ttl`, `rocksql_kv_expire` (pass `0` to clear TTL; `NULL` is a strict no-op), `rocksql_kv_incr` (omit 3rd arg to default to `1`; explicit `NULL` is a strict no-op), `rocksql_kv_mget`, `rocksql_kv_mget_bytes`.
>   - Inside `rocksql_kv_mget` / `rocksql_kv_mget_bytes`, a `NULL` **element** inside a non-NULL `keys` array (e.g., `ARRAY['k1', NULL, 'k2']`) skips storage lookup for that slot and emits `NULL` at the aligned output position (never throws).
> - **`is_strict = false`** (explicit NULL handling for optional/semantic-NULL arguments):
>   - `rocksql_kv_put` / `rocksql_kv_put_bytes`: if `ns`, `key`, or `val` is `NULL`, returns `NULL` (no write; use `rocksql_kv_del` or `rocksql_kv_cas(..., NULL)` to delete). `ttl_ms IS NULL` -> `0` (no expiry); `mode IS NULL` -> `'UPSERT'`.
>   - `rocksql_kv_cas` / `rocksql_kv_cas_bytes`: if `ns` or `key` is `NULL`, returns `NULL` (no-op). `expected IS NULL` -> expect absent/expired; `new_val IS NULL` -> compare-and-delete on match; `ttl_ms IS NULL` -> `0`.
>   - `rocksql_kv_mput` / `rocksql_kv_mput_bytes`: if `ns`, `keys`, or `vals` is `NULL`, returns `NULL` (no-op); `ttl_ms IS NULL` -> `0`; any `NULL` element inside `keys` or `vals` raises `22023`.
>   - `rocksql_kv_compact()`: 0 arguments, `is_strict = false`, returns `true`.

### 6.2 Table-Valued Functions (`rocksql_kv_scan` & `rocksql_kv_scan_bytes`)
Registered in `FunctionRegistry` as standard streaming `TableFunction`s (using `KvStoreProvider::NewPrefixScanCursor`, yielding chunks of up to `2048` rows with **zero full-scan materialization** and honoring `FunctionContext::projected_columns` + `CheckCancelled()`):

```sql
-- Text-valued scan:
SELECT key, value, ttl_ms
FROM rocksql_kv_scan(ns TEXT [, prefix TEXT [, limit_rows BIGINT [, after_key TEXT]]]);

-- Binary-safe scan:
SELECT key, value, ttl_ms
FROM rocksql_kv_scan_bytes(ns TEXT [, prefix TEXT [, limit_rows BIGINT [, after_key TEXT]]]);
```
- Output schema:
  - `key TEXT NOT NULL`
  - `value TEXT` (or `BYTEA` for `rocksql_kv_scan_bytes`)
  - `ttl_ms BIGINT NOT NULL` (`-1` for persistent, `>= 0` for remaining ms)
- Defaults & NULL rules: `ns IS NULL` yields 0 rows (matching PG strict TVFs such as `generate_series(NULL, 5)`); `prefix` defaults to `''` (and `NULL` -> `''`); `limit_rows` defaults to `NULL` (unlimited — naturally bounded by outer SQL `LIMIT` via pipeline early stop; negative `limit_rows` raises `22023`); `after_key` defaults to `''` (and `NULL` -> `''`).
- Projection optimization: if `projected_columns[1] == 0` (caller only selects `key` or `COUNT(*)`), skips copying `value` payload into `DataChunk`.

### 6.3 Observability View (`pg_catalog.rocksql_kv_stats`)
Exposed via `EngineTelemetryProvider::SnapshotKvStats()` in [rocksql_telemetry_views.cpp](file:///Users/by291/devel/cpp/rocksql/src/catalog/pg_catalog/rocksql_telemetry_views.cpp) (1 summary row, zero SST scan I/O — all counters are lock-free `std::atomic<uint64_t>` + O(1) RocksDB `cf_kv` properties):

| Column | Type | Description |
|---|---|---|
| `gets` | `BIGINT` | Cumulative `Get` + `MultiGet` key probes |
| `get_hits` | `BIGINT` | Cumulative live key hits |
| `get_misses` | `BIGINT` | Cumulative absent + expired misses |
| `puts` | `BIGINT` | Cumulative `Put` + `MultiPut` + `CAS` writes committed |
| `deletes` | `BIGINT` | Cumulative `Delete` + `CAS`-delete calls committed |
| `prefix_deletes` | `BIGINT` | Cumulative `DeletePrefix` (`DeleteRange`) calls |
| `incrs` | `BIGINT` | Cumulative `IncrBy` calls |
| `cas_successes` | `BIGINT` | Cumulative successful `CompareAndSwap` calls |
| `cas_failures` | `BIGINT` | Cumulative precondition-mismatch `CompareAndSwap` calls |
| `scans` | `BIGINT` | Cumulative `PrefixScan` / `rocksql_kv_scan` executions |
| `ttl_expired_reads` | `BIGINT` | Expired keys filtered lazily on read |
| `ttl_compacted_keys` | `BIGINT` | Expired keys physically reclaimed by `KvTtlCompactionFilter` |
| `direct_plan_hits` | `BIGINT` | PG queries served via zero-txn/zero-pipeline `KvDirectPlan` |
| `estimated_keys` | `BIGINT` | RocksDB `rocksdb.estimate-num-keys` on `cf_kv` |
| `sst_bytes` | `BIGINT` | RocksDB `rocksdb.total-sst-files-size` on `cf_kv` |
| `memtable_bytes` | `BIGINT` | RocksDB `rocksdb.cur-size-all-mem-tables` on `cf_kv` |

### 6.4 Configuration & GUCs
- `DbConfig`:
  - `bool kv_sync_wal = false` (Wait: to stay crash-safe by default when `DbConfig::sync_wal == true`, use `std::optional<bool> kv_sync_wal;` — when unset, inherits `DbConfig::sync_wal`! That guarantees zero surprise durability mismatch.)
  - `uint64_t kv_max_key_bytes = 64 * 1024;` (64 KiB)
  - `uint64_t kv_max_value_bytes = 16 * 1024 * 1024;` (16 MiB)
- Runtime Session GUC (`guc_registry.cpp`):
  - `rocksql.kv_sync_wal` (`bool`, default inherits `DbConfig` effective value) — allows a session to switch per-connection between `sync_wal = on` (durable locks/leases) and `sync_wal = off` (ultra-low-latency cache) without restarting!

---

## 7. Zero-Txn / Zero-Pipeline `KvDirectPlan` Execution Path

### 7.1 Design Principle (Zero Parser Hacks)
Every SQL string — Simple Query or Extended Query — is parsed strictly by `libpg_query` (`Parser::Parse`). `KvDirectPlan` is compiled strictly from the **typed `ast::SelectStmt` AST** (never from raw SQL string matching).

### 7.2 `KvDirectPlan` IR (`src/plan/kv_plan.hpp`)
```cpp
enum class KvDirectOp : uint8_t {
  GET,
  GET_BYTES,
  PUT,
  PUT_BYTES,
  DEL,
  DEL_PREFIX,
  EXISTS,
  TTL,
  EXPIRE,
  INCR,
  CAS,
  CAS_BYTES,
  MGET,
  MGET_BYTES,
  MPUT,
  MPUT_BYTES,
};

struct KvArgSource {
  // If `param_index > 0`, reads `bound_params[param_index - 1]` (1-based `$N`).
  // Otherwise uses `literal_value` compiled once at Parse time.
  uint32_t param_index = 0;
  Value literal_value;
  LogicalType expected_type;
};

struct KvDirectPlan {
  KvDirectOp op = KvDirectOp::GET;
  bool is_mutating = false;
  std::vector<KvArgSource> args;
  ColumnSchema output_column;  // Exact column name (alias or function name) + type
};
```

### 7.3 AST Eligibility Rules (`TryCompileKvDirectPlan`)
A parsed `ast::Statement` compiles to `KvDirectPlan` **if and only if ALL** of the following hold:
1. Statement is `ast::SelectStmt` with:
   - `from_clause.empty()`
   - `where_clause == nullptr`
   - `group_by.empty()`, `having == nullptr`, `order_by.empty()`
   - `limit == nullptr`, `offset == nullptr`, `!distinct`, `cte_list.empty()`, `set_op == NONE`
   - `target_list.size() == 1`
2. The single target expression is an `ast::FuncCallExpr` (no `OVER` window, no `FILTER`, no `DISTINCT`, no `ORDER BY`, schema either empty or `pg_catalog`) whose lowercased name matches one of the 16 scalar data `rocksql_kv_*` functions (`KvDirectOp`; admin `rocksql_kv_compact()` executes via the normal SQL function path) with a valid arity.
3. Every argument expression is either:
   - An `ast::ParamRefExpr` (`$N`, 1-based), or
   - A simple constant literal (`ast::LiteralExpr`, `ast::NullExpr`, unary `-` on integer literal, or explicit cast of a literal/param whose type matches the parameter's expected `LogicalType`, e.g., `'$1'::bytea` or `60000::bigint`).
4. Any other statement (e.g., `SELECT rocksql_kv_get('ns', k) FROM t`, `SELECT rocksql_kv_get('ns', 'a' || 'b')`, `SELECT rocksql_kv_get(...), 1`) returns `nullptr` cleanly and falls through to normal Binder + Optimizer + Pipeline execution with identical semantics.

### 7.4 Extended Protocol Caching & Execution Flow
1. **`ExtendedQueryRegistry::Parse(stmt_name, sql, param_oids)`**:
   - Parses `sql` once via `libpg_query`.
   - Calls `TryCompileKvDirectPlan(*parsed_ast, param_oids)`.
   - If matched:
     - Validates explicit `param_oids` compatibility (infers untyped `$N` parameter types directly from the function signature!).
     - Stores `std::shared_ptr<const KvDirectPlan> kv_plan` directly on `PreparedStatement` (alongside `param_types`, `param_oids`, `columns = {kv_plan->output_column}`, `returns_rows = true`) — **without even needing a `Catalog` snapshot, `Binder`, or `PlanCacheState`!**
     - Because `kv_plan` depends on ZERO catalog objects, it **never invalidates on table/view/schema DDL** for the entire lifetime of the prepared statement!
2. **`ExtendedQueryRegistry::Bind*`**:
   - Decodes PG binary/text wire parameters directly into `portal.bound_params` using `stmt.param_types` (zero `Catalog` lookup, zero `Binder`).
   - Copies `portal.kv_plan = stmt.kv_plan`.
3. **`ExtendedQueryRegistry::ExecutePortalBatch` (Fast Path)**:
   - Checks session state:
     - If explicit transaction is `ABORTED`: immediately returns `25P02` (`IN_FAILED_SQL_TRANSACTION`).
     - If `kv_plan->is_mutating` and session/txn is read-only (`IsReadOnlyTransaction()`): returns `25006` (`READ_ONLY_SQL_TRANSACTION`).
     - Checks `activity_->CheckCancelled()` (if set).
   - **Skips completely:** `TxnStatementScope` (`TxnManager::Begin` / `Commit`), `Catalog::Snapshot()`, `MetadataLockPlanner`, `PlanCacheManager`, `PipelineBuilder`, `QueryMemoryPool`, `DataChunk`.
   - Calls `ExecuteKvDirectPlan(*portal.kv_plan, portal.bound_params, db->kv(), effective_kv_sync_wal)` -> produces single `Value result` in ~1–5 µs!
   - Emits directly to `ResultBatchSink::ConsumeSingleRow({std::move(result)}, tz)` + `OnCommandComplete("SELECT 1")` (handling PG portal `max_rows` / suspended portal re-execution cleanly: `max_rows == 0 || max_rows >= 1` completes in one step).
   - Increments `KvStore` `direct_plan_hits` atomic counter!

### 7.5 Simple Query Post-Parse Reuse (`SessionStreamRunner` & `Session::Execute`)
- In `SessionStreamRunner::ExecuteSimpleQueryFirstStep` (and `Session::Execute`), right after `Parser::Parse(sql)` produces a single `ast::Statement`:
  - Calls the **exact same** `TryCompileKvDirectPlan(*stmt, {})`!
  - If matched (and session not in `ABORTED` txn state): executes through the **exact same** zero-txn, zero-catalog, zero-pipeline `ExecuteKvDirectPlan` helper!
  - Result: **Zero code duplication, zero pre-parser hacks**, and Simple Query still saves `Binder` + `Optimizer` + `TxnManager::Begin/Commit` + `Catalog` + `PipelineBuilder`!

---

## 8. Edge Cases, Interactions & Failure Modes

1. **Explicit SQL Transaction Blocks (`BEGIN ... SELECT rocksql_kv_put(...) ... ROLLBACK`)**:
   - If the session is inside an active non-aborted SQL transaction (`BEGIN`), `rocksql_kv_*` executes immediately against `cf_kv` without participating in MVCC rollback.
   - If the active SQL transaction is `ABORTED` (previous SQL error), **both** `KvDirectPlan` and standard SQL execution reject with `25P02` (`current transaction is aborted`).
   - If the active SQL transaction is `READ ONLY` (`BEGIN READ ONLY` or `SET default_transaction_read_only = on`), mutating `rocksql_kv_*` calls reject with `25006`, while read-only calls (`get`, `exists`, `ttl`, `mget`, `scan`) succeed.
2. **Prepared Statement Re-execution, `Describe`, & Wire Format Contract**:
   - `DescribeStatement` returns `stmt.param_oids` and `stmt.columns` directly from `PreparedStatement`, which `kv_plan` populates accurately at `Parse` time (including `SELECT rocksql_kv_get($1, $2) AS val` honoring custom column alias!).
   - **Wire format scope (explicit architectural call):** KV stays strictly on RockSQL's existing PG v3 wire contract (`src/server/wire/wire_codec.cpp`): binary **parameter** format (`param_formats = {1}`) is supported for `BYTEA` (so `rocksql_kv_put_bytes($1, $2, $3)` / `rocksql_kv_cas_bytes(...)` accept raw binary `BYTEA` payloads with zero hex escaping), while result frames use text format (`result_format_codes = {0}`). Adding engine-wide PG binary *result* serialization (`result_format_codes = {1}`) is intentionally out of scope for this project.
3. **PG Pipelining (Extended Protocol)**:
   - Multiple `Bind` + `Execute` messages pipelined before a single `Sync` execute sequentially on the same connection, each hitting `KvDirectPlan` with zero transaction/catalog contention and batching all response frames into a single TCP write flush!
4. **Database Shutdown Ordering (`Database::~Database()`)**:
   - `Database` member order: `engine_` -> `kv_store_` (declared strictly AFTER `engine_` and BEFORE `catalog_` / `resource_scheduler_`) so `kv_store_` is destroyed before `engine_` closes RocksDB and strictly after `resource_scheduler_->Stop()` + `catalog_->SetTelemetryProvider(nullptr)` ensure no background thread or telemetry query accesses `kv_store_` during teardown.
   - `KvTtlCompactionFilterFactory` holds a `std::shared_ptr<KvClockHolder>` (with an internal `std::mutex` + `std::function<int64_t()>` or `std::atomic` fast-path) so RocksDB compaction threads never hold a raw pointer to `Database` or `KvStore`!
5. **UTF-8 / Arbitrary Binary Safety**:
   - `rocksql_kv_put_bytes` / `rocksql_kv_get_bytes` / `rocksql_kv_cas_bytes` / `rocksql_kv_mget_bytes` / `rocksql_kv_mput_bytes` / `rocksql_kv_scan_bytes` preserve arbitrary `0x00..0xFF` bytes (including embedded NUL bytes) losslessly.
   - `rocksql_kv_get` on a key containing arbitrary bytes returns the raw byte string as `TEXT` (matching RockSQL's existing `Value::MakeText(std::string)` representation).
6. **Empty / Boundary Keys & Values**:
   - Empty `user_key` (`""`) and empty `value` (`""`) are valid and distinct from `NOT_FOUND` (`std::nullopt` / SQL `NULL`).
   - Empty `namespace` (`""`) is rejected with `22023`.

---

## 9. Verification, Crash Recovery & Benchmark Plan

### Unit & Storage Tests (`rocksql_storage_txn_tests` & `rocksql_engine_unit_tests`)
- **`tests/unit/kv_store_test.cpp`** (in `rocksql_storage_txn_tests`, zero SQL dependency):
  - `KvCodec` round-trip, namespace prefix isolation (including `0xFF`-filled prefixes and embedded NUL bytes), value header encoding/decoding.
  - Full `KvStore` API matrix: `Get`, `MultiGet` (including duplicate keys & mixed hits/misses/expired), `Put` (`NONE`/`NX`/`XX`), `MultiPut`, `Delete`, `DeletePrefix` (verifies neighboring namespaces untouched!), `Exists`, `TtlMs` (`-2`, `-1`, `>= 0`), `Expire` (set TTL & clear TTL via `0`), `IncrBy` (new key, negative delta, preserve TTL, non-int `22P02`, overflow `22003`), `CompareAndSwap` (create-if-absent, swap, compare-and-delete, mismatch), `PrefixScan` (pagination via `after_key`, `limit`, expired skipping).
  - Deterministic injectable clock TTL test + `Compact()` physically invoking `KvTtlCompactionFilter` and verifying `ttl_compacted_keys > 0` and SST reclamation.
  - Multi-threaded linearizability stress test (8 threads concurrently running `IncrBy`, `CompareAndSwap` lock-acquire/release, `Put(NX/XX)`, `Get`, `Delete`, `MultiGet` under TSan + ASan).
- **`tests/unit/kv_sql_unit_test.cpp`** (in `rocksql_engine_unit_tests`):
  - All 16 scalar functions (`TEXT` + `*_bytes`) + `rocksql_kv_scan` / `rocksql_kv_scan_bytes` + `pg_catalog.rocksql_kv_stats`.
  - `KvDirectPlan` eligibility vs fallback: verifies `direct_plan_hits` increments on Extended `PreparedStatement` AND Simple Query, and falls back cleanly on complex expressions / `FROM` / `WHERE` / `JOIN` with identical results.
  - `READ ONLY` transaction (`25006`), `ABORTED` transaction (`25P02`), `ROLLBACK` non-transactional persistence, `rocksql.kv_sync_wal` GUC toggle, and DDL immunity (table `CREATE`/`DROP` does NOT invalidate cached `PreparedStatement` `KvDirectPlan`).

### Integration, Wire & Crash-Recovery Tests
- **`tests/integration/kv_engine_integration_test.cpp`**:
  - End-to-end PG Extended Protocol over live `PgServer` (TCP/UDS) including binary `BYTEA` **parameter** format (`param_formats = {1}`), `Describe`, and pipelined `Bind+Execute` bursts.
  - SQL + KV hybrid analytics (`JOIN` regular SQL table with `rocksql_kv_scan(...)` and scalar `rocksql_kv_get(...)`).
  - Existing-DB upgrade test (open pre-existing DB directory, write/read `cf_kv`, reopen).
- **`tests/integration/sigkill_crash_recovery_test.cpp`**:
  - Real `fork()+execve()` `SIGKILL` crash test with `kv_sync_wal = true`: committed `Put`, `IncrBy`, `CAS`, `DeletePrefix`, and live TTL deadlines survive `SIGKILL` cleanly; expired TTL keys remain invisible after restart.

### Benchmarks & Example
- **`benchmarks/micro/bench_kv.cpp`** (`rocksql_bench_kv`):
  - `BM_Kv_Embedded_Get_Hot` (target: **1–5 µs**)
  - `BM_Kv_Embedded_Put_NoSync` & `BM_Kv_Embedded_Put_SyncWal`
  - `BM_Kv_Embedded_MultiGet_64`
  - `BM_Kv_Embedded_IncrBy` & `BM_Kv_Embedded_Cas`
  - `BM_Kv_PgExtended_DirectGet` (Cached `PreparedStatement` `KvDirectPlan`, target: **< 50 µs** in-process / UDS)
  - `BM_Kv_PgSimple_DirectGet` (Post-parse `KvDirectPlan`)
  - `BM_Kv_PgExtended_SqlPointSelect_Baseline` (Apples-to-apples comparison against existing SQL `ExecutePointSelect`!)
- **`examples/19_low_latency_kv_store.sql`**: End-to-end SQL walkthrough (cache with TTL, atomic rate limiter, CAS distributed lock, batch `mget`/`mput`, `rocksql_kv_scan` + `JOIN`, and `pg_catalog.rocksql_kv_stats`).

### Triple-Sanitizer & Firewall Gate
- `python3 scripts/check_layer_deps.py` exits `0` (zero new `>2500`-LOC warnings, `txn/txn.hpp <= 20.0%`).
- Default + ASan+UBSan (`build-asan`) + TSan (`build-tsan`) all 100% green.

---

## 10. Decisions Left to the Builder
- Exact internal helper decomposition across `rocks_engine_io.cpp`, `rocks_engine_range.cpp`, and `kv_store.cpp` (keeping all TUs well under 1,500 lines).
- Exact `KvDirectPlan` compilation helper file placement (`src/server/kv_direct_planner.{hpp,cpp}` or inside `src/server/session_extended_state.cpp`).
- Exact GTest fixture temp-dir naming and test batch sizes.
