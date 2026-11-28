# Phase 1.2 Design: LSM-Native MVCC Garbage Collection via RocksDB `CompactionFilter`

**Date:** 2026-11-28  
**Status:** Draft (Pending User Approval — Builder-Checked)  
**Scope:** Replace RockSQL's full-keyspace scan + `WriteBatch::Delete` MVCC garbage collector with an LSM-native RocksDB `CompactionFilterFactory` on `cf_data`, backed by a lock-free shared `GcState` watermark, exclusive full-range `VACUUM` (`CompactRange(kForceOptimized)`), and idle-zero-I/O background `GcLoop`.

---

## 1. Intent & Why

RockSQL currently reclaims obsolete MVCC row and secondary-index versions in `src/txn/mvcc_gc.cpp` by opening an iterator across the entire `cf_data` column family every `gc_interval_ms` (default 30s) and issuing batched `WriteBatch::Delete()` calls back into RocksDB.

That scan-and-delete design has three classic LSM anti-patterns:
1. **Read amplification**: Full-keyspace scans touch every live key on every periodic tick, even when the database is idle or only a few keys were updated.
2. **Write amplification**: Deleting obsolete MVCC versions via `WriteBatch::Delete()` writes WAL entries and RocksDB LSM Delete tombstones on top of MVCC tombstones — space is not physically freed until a later RocksDB compaction runs.
3. **Unnecessary background I/O**: `Database::GcLoop()` scans the entire database even when no writes, DDL range-deletes, or watermark advances occurred.

By pushing the per-logical-key MVCC GC state machine directly into a custom RocksDB `CompactionFilterFactory` on `cf_data`:
- Natural RocksDB background compactions reclaim shadowed obsolete MVCC versions in-stream with **zero extra scan I/O and zero WAL/Delete write amplification**.
- Explicit `VACUUM` / `Database::RunVacuum()` triggers an exclusive `CompactRange(kForceOptimized)` so obsolete versions and dead MVCC tombstones are physically dropped from SSTs immediately (best-effort for top tombstones if a concurrent flush or >`max_compaction_bytes` chunking makes `is_full_compaction == false`).
- `Database::GcLoop()` skips idle ticks completely (zero I/O when `global_ts_`, `OldestActiveReadTs()`, and `ddl_delete_gen` have not advanced).

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Single Source of Truth MVCC GC State Machine (`MvccCompactionFilter`)**:
  - Installed on `cf_data` via `RocksEngine::Open` using `rocksdb::CompactionFilterFactory` (one filter instance per compaction job, single-threaded per job).
  - Enforces `db_options.max_subcompactions = 1` (and `CompactRangeOptions::max_subcompactions = 1`) so RocksDB never splits versions of the same logical key `[logical_key][~commit_ts BE]` across parallel subcompaction threads.
  - **Zombie-Resurrection Immunity**:
    - Retains all versions with `commit_ts > safe_gc_ts`.
    - Among versions with `commit_ts <= safe_gc_ts`:
      - If the first (newest) version is **live** (`!RowCodec::IsTombstone`): keep it; drop (`Decision::kRemove`) all strictly older versions at **any** compaction level.
      - If the first (newest) version is a **tombstone** (`RowCodec::IsTombstone`):
        - When `context.is_full_compaction == true` (all SSTs of `cf_data` are inputs to this compaction job, so no older SST exists underneath): drop (`Decision::kRemove`) the tombstone AND all strictly older versions.
        - When `context.is_full_compaction == false` (partial upper-level compaction, concurrent L0 flush, or bottommost chunking above `max_compaction_bytes`; an older live version may still sit in a lower SST): **KEEP** the newest tombstone so deleted rows can never resurrect, while still dropping (`Decision::kRemove`) any strictly older versions visible in this compaction.
- **Lock-Free, Lifetime-Safe Watermark Propagation (`GcState`)**:
  - `GcState` is owned via `std::shared_ptr<GcState>` by `RocksEngine` (passed into `MvccCompactionFilterFactory`) and shared with `TxnManager` / `ActiveTxnRegistry`.
  - Zero raw pointers from `MvccCompactionFilterFactory` or `ActiveTxnRegistry` back to `TxnManager` or `Database`, eliminating any possibility of use-after-free during `RocksEngine::Open()` or `~RocksEngine()` background compactions.
  - `live_safe_gc_ts` starts at `0` (preserving all committed versions `commit_ts >= 1` until `TxnManager` finishes recovery and publishes `OldestActiveReadTs()`).
  - `ActiveTxnRegistry` updates `live_safe_gc_ts` atomically under `registry_->mu` on recovery, `Commit`, `CommitExternalBatch`, `Abort`, `BeginStatement`, `SetTransactionCharacteristics`, and `~Transaction`, guaranteeing `live_safe_gc_ts` never overshoots any concurrently starting `Begin()`.
  - `override_safe_gc_ts` is scoped **strictly to manual compactions (`context.is_manual_compaction == true`)** so background compactions ALWAYS honor `live_safe_gc_ts` and can never overshoot active readers even if `MvccGc::RunOnce()` is called directly with an arbitrary watermark.
- **Unified `VACUUM` / `Database::RunVacuum()` / `MvccGc::RunOnce()`**:
  - Remove the old iterator-scan + `WriteBatch::Delete` loop completely.
  - `MvccGc::RunOnce(RocksEngine* engine, uint64_t safe_gc_ts, bool sync_wal = false)` serializes explicit sweeps via `GcState::compact_mu`, installs a scoped manual-only `override_safe_gc_ts = safe_gc_ts`, executes `engine->CompactData()` (`CompactRange` with `exclusive_manual_compaction = true`, `bottommost_level_compaction = kForceOptimized`, `max_subcompactions = 1` — which flushes memtables internally under the exclusive manual-compaction gate so no auto-compaction can race between flush and compact), and returns exact `GcStats` deltas from manual-compaction counters.
  - `Database::RunVacuum()` always runs unconditionally on explicit `VACUUM`.
- **Idle-Zero-I/O Background `GcLoop()` (including DDL `DeleteRange` awareness)**:
  - Tracks `last_gc_global_ts_`, `last_gc_safe_ts_`, and `last_gc_ddl_gen_` (protected by `gc_run_mu_`).
  - `Catalog::DropTable()` and `Catalog::DropIndex()` increment `GcState::ddl_delete_gen` via `RocksEngine::NotifyDataRangeDeleted()` after committing `WriteBatch::DeleteRange(cf_data, ...)`.
  - Periodic background ticks run `RunVacuumInternal("background")` **only** when `current_global_ts > last_gc_global_ts_ || current_safe_ts > last_gc_safe_ts_ || current_ddl_gen > last_gc_ddl_gen_`, keeping idle databases (and pure `cf_meta` writes) at strictly zero I/O while still reclaiming versions after long snapshots end and compacting away dropped tables/indexes.
- **Observability Counters**:
  - Expose cumulative compaction GC counters (`total_keys_scanned`, `total_versions_deleted`, `total_tombstones_deleted`, `total_compactions`) via `RocksEngine::gc_state()` for diagnostics and tests.

### Non-Goals
- Migrating `KeyCodec` / `cf_data` to RocksDB User-Defined Timestamps (UDT) (incompatible with existing on-disk key layout; out of scope).
- Per-table `VACUUM <table>` range compaction (full `cf_data` `VACUUM` stays the SQL surface in Phase 1.2).
- Filtering during MemTable `Flush` (`ShouldFilterTableFileCreation` stays `reason == TableFileCreationReason::kCompaction` only, ensuring `Flush` is non-blocking and full `CompactRange` sees complete contiguous runs for exact `GcStats`).
- Guaranteeing top-tombstone removal on single-pass `VACUUM` when `cf_data` exceeds RocksDB's default `max_compaction_bytes` (~1.6 GB) or when concurrent writes flush a new L0 SST mid-`CompactRange`: in those cases RocksDB sets `is_full_compaction == false`, so retaining the top tombstone is intentionally best-effort and strictly safe (deferred to a later quiet full compaction; we do not inflate `max_compaction_bytes`).

### Anti-Goals
- Do **not** maintain two parallel GC engines (no fallback scan-and-delete path).
- Do **not** drop a top MVCC tombstone during a partial (`!is_full_compaction`) compaction — correctness (zero zombie resurrection) takes absolute precedence over earlier space reclamation.
- Do **not** apply `override_safe_gc_ts` to automatic background compactions (`!is_manual_compaction`).
- Do **not** let C++ exceptions escape `CompactionFilter::FilterV2()` into RocksDB.

---

## 3. Constraints

- C++20 with `-Wall -Wextra -Wpedantic`; zero compiler warnings across all targets.
- Preserve existing `RocksEngine` column family layout (`default`, `cf_meta`, `cf_data`) and on-disk MVCC key/value format so existing `rocksql_data/` databases open seamlessly.
- Preserve `MvccGc::RunOnce(RocksEngine*, uint64_t, bool)` signature and `GcStats` fields (`keys_scanned`, `versions_deleted`, `tombstones_deleted`, `safe_gc_ts`) so all existing unit, integration, SLT, and E2E tests pass without regression.
- Preserve strict lock hierarchy: `Catalog::schema_lock_` -> `Catalog::cache_mu_` -> `{TxnManager::commit_mutex_, Catalog::seq_mu_}`; `GcState::compact_mu` and `Database::gc_run_mu_` are disjoint from transaction/catalog locks.
- Keep `rocksql_unit_tests`, `rocksql_integration_tests`, and `sqllogictest_suite` 100% sandbox-safe (no TCP `bind()`).

---

## 4. Approaches Considered

| Approach | Mechanism | Trade-offs |
| :--- | :--- | :--- |
| **A. Pure LSM-Native `CompactionFilter` + Full `CompactRange` for `VACUUM` (Selected)** | Register `MvccCompactionFilterFactory` on `cf_data` with lock-free `std::shared_ptr<GcState>`. Automatic RocksDB compactions drop shadowed old versions continuously (keeping top tombstone unless `is_full_compaction == true`). `VACUUM` / `MvccGc::RunOnce` runs exclusive `CompactRange(kForceOptimized, max_subcompactions=1)` and computes `GcStats` from manual-compaction counter deltas. `GcLoop` skips idle ticks. | **Pros:** Single GC state machine; eliminates full-table scans and Delete-tombstone write amplification; `VACUUM` physically shrinks SSTs on disk immediately; zero idle I/O. **Cons:** Explicit `MvccGc::RunOnce` triggers SST compaction (a few ms per call in unit tests). |
| **B. Hybrid (`CompactionFilter` for Background + Scan-Delete for `VACUUM`)** | Add `CompactionFilter` for RocksDB background compactions while leaving `MvccGc::RunOnce` as iterator scan + `batch.Delete`. | **Cons:** Duplicates MVCC GC logic in two places; `VACUUM` still incurs scan read-amp + Delete write-amp and does not shrink SSTs immediately. |
| **C. RocksDB User-Defined Timestamps (UDT)** | Replace `[logical_key][~commit_ts BE]` with RocksDB `ComparatorWithU64Ts` and `full_history_ts_low`. | **Cons:** Breaks on-disk format and requires rewriting `KeyCodec`, `TxnIterator`, `TxnManager`, and `Catalog::CreateIndex`. |

**Decision**: **Approach A** (User selected).

---

## 5. Detailed Design

### 5.1 Shared Watermark & Metrics State (`src/txn/mvcc_gc.hpp`, `src/txn/mvcc_gc.cpp`)

Introduce `GcState` (owned via `std::shared_ptr<GcState>`):

```cpp
struct GcState {
  static constexpr uint64_t kNoOverride = std::numeric_limits<uint64_t>::max();

  // Live safe GC watermark continuously published by `TxnManager` /
  // `ActiveTxnRegistry` under `registry_->mu`. Starts at 0 (deletes nothing).
  std::atomic<uint64_t> live_safe_gc_ts{0};

  // Optional explicit watermark override used ONLY by MANUAL compactions
  // (`context.is_manual_compaction == true`) during `MvccGc::RunOnce()` while
  // holding `compact_mu`, enabling deterministic sweeps at an arbitrary
  // historical `safe_gc_ts` without ever exposing concurrent background
  // compactions to an overridden watermark.
  std::atomic<uint64_t> override_safe_gc_ts{kNoOverride};

  // Monotonically incremented whenever DDL writes `DeleteRange` tombstones
  // directly into `cf_data` (`Catalog::DropTable`, `Catalog::DropIndex`)
  // without advancing `TxnManager::global_ts_`. Observed by `Database::GcLoop()`
  // so dropped tables/indexes are still compacted away on an otherwise idle DB.
  std::atomic<uint64_t> ddl_delete_gen{0};

  // Serializes explicit `MvccGc::RunOnce()` compaction sweeps so
  // `override_safe_gc_ts` and manual-compaction counter deltas never interleave.
  std::mutex compact_mu;

  // Cumulative counters across ALL compactions on `cf_data` (background + manual).
  std::atomic<uint64_t> total_keys_scanned{0};
  std::atomic<uint64_t> total_versions_deleted{0};
  std::atomic<uint64_t> total_tombstones_deleted{0};
  std::atomic<uint64_t> total_compactions{0};

  // Cumulative counters for MANUAL compactions only (`context.is_manual_compaction`),
  // used by `MvccGc::RunOnce()` to report exact deltas even if a background
  // compaction completes concurrently.
  std::atomic<uint64_t> manual_keys_scanned{0};
  std::atomic<uint64_t> manual_versions_deleted{0};
  std::atomic<uint64_t> manual_tombstones_deleted{0};

  [[nodiscard]] uint64_t EffectiveSafeGcTs(
      bool is_manual_compaction) const noexcept {
    if (is_manual_compaction) {
      const uint64_t ov = override_safe_gc_ts.load(std::memory_order_acquire);
      if (ov != kNoOverride) {
        return ov;
      }
    }
    return live_safe_gc_ts.load(std::memory_order_acquire);
  }
};
```

**`GcStats` Contract (`src/txn/mvcc_gc.hpp`):**
- `versions_deleted` / `tombstones_deleted`: exact count of MVCC versions / tombstones physically dropped during this `RunOnce()` manual compaction call. Note: versions already reclaimed earlier by automatic RocksDB background compactions are already gone and are not double-counted here.
- `keys_scanned`: logical-key groups inspected across manual compaction passes during this `RunOnce()` call. Because `CompactData()` uses `BottommostLevelCompaction::kForceOptimized` (preventing double-compaction of files created in the same manual compaction), single-pass manual compactions (all small/medium DBs and unit tests) report the exact distinct logical-key count; on very large multi-level DBs where `CompactRange` runs cascading level jobs (`L0 -> L1`, `L1 -> L2`, ...), this reports the cumulative logical-key groups inspected across passes.

### 5.2 `MvccCompactionFilter` & `MvccCompactionFilterFactory` (`src/txn/mvcc_gc.{hpp,cpp}`)

1. **`MvccCompactionFilterFactory`** (`std::shared_ptr<rocksdb::CompactionFilterFactory>`):
   - Holds `std::shared_ptr<GcState> state_`.
   - `Name()` returns `"rocksql.MvccCompactionFilterFactory"`.
   - `ShouldFilterTableFileCreation(reason)` returns `reason == rocksdb::TableFileCreationReason::kCompaction`.
   - `CreateCompactionFilter(const rocksdb::CompactionFilter::Context& context)`:
     - Snapshots `const uint64_t safe_gc_ts = state_->EffectiveSafeGcTs(context.is_manual_compaction);` once at compaction job start (ensuring consistent visibility across the entire SST scan, and guaranteeing background compactions strictly read `live_safe_gc_ts`).
     - Returns `std::make_unique<MvccCompactionFilter>(state_, safe_gc_ts, context.is_full_compaction, context.is_manual_compaction)`.
2. **`MvccCompactionFilter`** (single-threaded per compaction job; `mutable` per-key tracking state because `FilterV2` is `const` in RocksDB's API):
   - State fields (`mutable`):
     - `std::string current_logical_key_;`
     - `bool has_current_key_ = false;`
     - `bool saw_visible_at_safe_ts_ = false;`
     - `uint64_t keys_scanned_ = 0;`
     - `uint64_t versions_deleted_ = 0;`
     - `uint64_t tombstones_deleted_ = 0;`
   - `FilterV2(int /*level*/, const Slice& key, ValueType value_type, const Slice& existing_value, std::string* /*new_value*/, std::string* /*skip_until*/) const override`:
     - Must never let exceptions escape into RocksDB (wrap `current_logical_key_.assign(...)` or catch defensively and return `Decision::kKeep` on failure).
     - If `value_type != ValueType::kValue`, return `Decision::kKeep`.
     - Decode `key` via `KeyCodec::DecodeMvccKey({key.data(), key.size()}, &logical_key, &commit_ts)`. If malformed (`< 8` bytes), reset `has_current_key_ = false` and return `Decision::kKeep`.
     - On new `logical_key`:
       - `current_logical_key_.assign(logical_key.data(), logical_key.size());`
       - `has_current_key_ = true;`
       - `saw_visible_at_safe_ts_ = false;`
       - `++keys_scanned_;`
     - **Case 1 (`commit_ts > safe_gc_ts_`)**: return `Decision::kKeep`.
     - **Case 2 (`!saw_visible_at_safe_ts_`, first version with `commit_ts <= safe_gc_ts_`)**:
       - `saw_visible_at_safe_ts_ = true;`
       - `const bool is_tombstone = RowCodec::IsTombstone({existing_value.data(), existing_value.size()});`
       - If `!is_tombstone`: return `Decision::kKeep` (retain the single live baseline visible at `safe_gc_ts_`).
       - If `is_tombstone`:
         - If `is_full_compaction_`:
           - `++versions_deleted_;`
           - `++tombstones_deleted_;`
           - return `Decision::kRemove;` (safe: all SSTs of `cf_data` are in this compaction, so no older SST exists underneath!).
         - Else (`!is_full_compaction_`):
           - return `Decision::kKeep;` (CRITICAL: keep the top tombstone in partial compactions so an older live version sitting in a lower SST can never resurrect!).
     - **Case 3 (`saw_visible_at_safe_ts_ == true`, strictly older version shadowed by Case 2)**:
       - If `RowCodec::IsTombstone(...)`, `++tombstones_deleted_;`
       - `++versions_deleted_;`
       - return `Decision::kRemove;` (safe at ANY compaction level because the newer version at Case 2 sits above it and shadows it for every active and future reader!).
   - **`~MvccCompactionFilter()`**:
     - Publishes local `(keys_scanned_, versions_deleted_, tombstones_deleted_)` into `state_->total_*` (and `state_->manual_*` if `is_manual_compaction_`) using `fetch_add(..., std::memory_order_acq_rel)`, plus `state_->total_compactions.fetch_add(1, std::memory_order_acq_rel)`.

### 5.3 `RocksEngine` Integration (`src/storage/rocks_engine.{hpp,cpp}`)

- `RocksEngine::Open(const std::string& data_dir)`:
  - Constructs `auto gc_state = std::make_shared<GcState>();`.
  - Sets `db_options.max_subcompactions = 1;` (with an explicit invariant comment: prevents parallel subcompaction from splitting versions of one `logical_key` across two `MvccCompactionFilter` instances).
  - Creates distinct `cf_data_options` (separate from `cf_meta` / `default`) and installs:
    `cf_data_options.compaction_filter_factory = CreateMvccCompactionFilterFactory(gc_state);`
  - Stores `std::shared_ptr<GcState> gc_state_;` on `RocksEngine` with accessor `std::shared_ptr<GcState> gc_state() const noexcept` and `void NotifyDataRangeDeleted() noexcept` (increments `gc_state_->ddl_delete_gen`).
- Add `Status RocksEngine::CompactData()` (used by `MvccGc::RunOnce`):
  - Constructs `rocksdb::CompactRangeOptions compact_opts;`:
    - `compact_opts.exclusive_manual_compaction = true;` (pauses/drains background compactions and flushes memtables internally under the exclusive manual-compaction gate — eliminating any race where an external `Flush()` triggers an automatic compaction before `CompactRange` acquires the slot).
    - `compact_opts.bottommost_level_compaction = rocksdb::BottommostLevelCompaction::kForceOptimized;` (forces bottommost SSTs from earlier compactions to re-run through `MvccCompactionFilter` when snapshots close, while avoiding double-compacting files newly created in the same manual compaction).
    - `compact_opts.max_subcompactions = 1;`
  - Calls `db_->CompactRange(compact_opts, cf_data_, nullptr, nullptr)`.
  - If pass 1 did not observe any full manual compaction (`manual_full_compactions` unchanged) and multiple SSTs remain within `max_compaction_bytes` (for example, when inverted-timestamp upper `[k||~new]` and lower `[k||~old]` SSTs are key-range-disjoint and pass 1 cascades them adjacent at bottommost), runs at most ONE bounded bottommost consolidation `CompactRange` pass so adjacent bottommost SSTs merge cleanly in a full compaction.
  - Note: If `CompactRange` encounters a DB with only memtable data and 0 prior SSTs, RocksDB flushes the memtable to L0 inside `CompactRange` and compacts L0 -> bottommost in a single `is_manual_compaction == true`, `is_full_compaction == true` job.

### 5.4 `TxnManager`, `ActiveTxnRegistry` & `Catalog` Notifications (`src/txn/txn_manager.cpp`, `src/catalog/catalog.cpp`)

- **`ActiveTxnRegistry` (`src/txn/txn_manager.cpp`)**:
  - Holds `std::mutex mu;`, `std::unordered_map<uint64_t, uint64_t> active_read_ts;`, `uint64_t latest_global_ts = 0;` (mirrored under `mu`), and `std::shared_ptr<GcState> gc_state;` (obtained from `engine_->gc_state()`).
  - Helper `PublishWatermarkLocked()` (called while holding `registry_->mu`):
    - Computes `uint64_t oldest = latest_global_ts;`, takes `min` over `active_read_ts`, and executes `gc_state->live_safe_gc_ts.store(oldest, std::memory_order_release);` **while still holding `mu`**.
  - Call sites:
    1. `TxnManager` constructor (after recovering `global_ts_` from `cf_meta`): sets `latest_global_ts = recovered_ts` and publishes watermark.
    2. `TxnManager::Commit()` & `CommitExternalBatch()`: after publishing `global_ts_`, under `registry_->mu` updates `latest_global_ts = commit_ts`, erases `txn_id` (for `Commit`), and calls `PublishWatermarkLocked()`.
    3. `TxnManager::Abort()` & `Transaction::~Transaction()`: inside `registry_->Unregister(txn_id)`, erases `txn_id` and calls `PublishWatermarkLocked()`.
    4. `TxnManager::BeginStatement()` & `SetTransactionCharacteristics()`: after updating `active_read_ts[txn_id]`, calls `PublishWatermarkLocked()`.
  - **Correctness Proof (No Overshoot)**: Every `Begin()` acquires `registry_->mu`, loads `global_ts_`, and inserts `txn_id -> read_ts`. Because `PublishWatermarkLocked()` runs under the exact same `registry_->mu` and uses `latest_global_ts <= global_ts_`, no active transaction can ever have `read_ts < live_safe_gc_ts`, and every future transaction will receive `read_ts >= global_ts_ >= live_safe_gc_ts`.
- **`Catalog::DropTable()` & `Catalog::DropIndex()` (`src/catalog/catalog.cpp`)**:
  - Immediately after `engine_->WriteBatch(&batch, sync_wal_)` succeeds, call `engine_->NotifyDataRangeDeleted()` so `GcState::ddl_delete_gen` advances and `Database::GcLoop()` compacts away the dropped SST key ranges on its next tick.

### 5.5 `MvccGc::RunOnce` & `Database::GcLoop` (`src/txn/mvcc_gc.cpp`, `src/server/database.{hpp,cpp}`)

- **`MvccGc::RunOnce(RocksEngine* engine, uint64_t safe_gc_ts, bool sync_wal)`**:
  - Rejects `engine == nullptr || engine->gc_state() == nullptr` with `INTERNAL_ERROR`.
  - `(void)sync_wal;` (compaction creates immutable SSTs + MANIFEST atomically without WAL writes; parameter retained for API backward compatibility).
  - Locks `std::lock_guard<std::mutex> lock(state->compact_mu);`.
  - Installs RAII guard setting `state->override_safe_gc_ts.store(safe_gc_ts, release)` and restoring `GcState::kNoOverride` on scope exit.
  - Snapshots `before = {manual_keys_scanned, manual_versions_deleted, manual_tombstones_deleted}`.
  - Calls `engine->CompactData()`; returns error status on failure.
  - Snapshots `after` and returns `GcStats{after.keys - before.keys, after.versions - before.versions, after.tombstones - before.tombstones, safe_gc_ts}`.
- **`Database::GcLoop()` & `Database::RunVacuumInternal()` (`src/server/database.{hpp,cpp}`)**:
  - Add `uint64_t last_gc_global_ts_ = 0;`, `uint64_t last_gc_safe_ts_ = 0;`, and `uint64_t last_gc_ddl_gen_ = 0;` (guarded by `gc_run_mu_`).
  - Inside `RunVacuumInternal(trigger)`:
    - Under `gc_run_mu_`:
      - Read `current_global_ts = txn_manager_->CurrentTimestamp()`, `safe_gc_ts = txn_manager_->OldestActiveReadTs()`, and `current_ddl_gen = engine_->gc_state()->ddl_delete_gen.load(std::memory_order_acquire)`.
      - If `trigger == "background"` and `current_global_ts <= last_gc_global_ts_ && safe_gc_ts <= last_gc_safe_ts_ && current_ddl_gen <= last_gc_ddl_gen_`: return `GcStats{.safe_gc_ts = safe_gc_ts}` immediately (**zero I/O on idle DB!**).
      - Run `MvccGc::RunOnce(engine_.get(), safe_gc_ts, /*sync_wal=*/false)`.
      - On success, update `last_gc_global_ts_ = std::max(last_gc_global_ts_, current_global_ts)`, `last_gc_safe_ts_ = std::max(last_gc_safe_ts_, safe_gc_ts)`, and `last_gc_ddl_gen_ = std::max(last_gc_ddl_gen_, current_ddl_gen)`.

---

## 6. What Is Left to the Builder

- Exact placement of `CreateMvccCompactionFilterFactory` declaration (`mvcc_gc.hpp` vs internal header) and `#include` order (note `rocksql_core` already compiles both `storage` and `txn` into one static library).
- Exact unit-test helper functions for constructing `rocksdb::CompactionFilter::Context` directly to unit-test partial vs full compaction filter decisions and manual vs background override scoping.
- Exact `spdlog` debug log wording for idle-skipped background GC ticks.

---

## 7. Verification Plan

1. **Direct Filter State-Machine Unit Tests (`tests/unit/mvcc_gc_test.cpp`)**:
   - **Partial compaction (`is_full_compaction == false`) zombie-resurrection test**: Feed `(K, ts=10, tombstone)`, `(K, ts=5, live)` with `live_safe_gc_ts = 20` -> verifies `(K, ts=10, tombstone)` returns `Decision::kKeep` while `(K, ts=5, live)` returns `Decision::kRemove`!
   - **Full compaction (`is_full_compaction == true`) complete reclamation test**: Same input -> verifies BOTH `(K, ts=10, tombstone)` and `(K, ts=5, live)` return `Decision::kRemove`!
   - **Manual-only `override_safe_gc_ts` isolation test**: With `live_safe_gc_ts = 5` and `override_safe_gc_ts = 20`, verify `Context{.is_manual_compaction = false}` still uses `5` (protects active readers) while `Context{.is_manual_compaction = true}` uses `20`!
   - Malformed key (`< 8` bytes) safely returns `Decision::kKeep` without throwing or corrupting subsequent logical-key state.
2. **RocksDB End-to-End Compaction & Existing GC Regression Tests (`tests/unit/mvcc_gc_test.cpp`)**:
   - All 7 existing `MvccGcTest` tests pass unchanged (`PreservesPinnedSnapshotAndReclaimsObsoleteVersionsAndTombstones`, `RetainsVersionsAboveSafeTsAndSingleLiveBaseline`, `CountsAndReclaimsMultipleTombstonesInVersionHistory`, `SafeGcTsZeroAndEmptyDbPreserveAllCommittedVersions`, `BatchesDeletesBeyond1024AndResetsStateAcrossTableAndIndexKeys`, `RejectsNullEngine`, `BackgroundGcWorkerReclaimsAndWakesPromptlyOnShutdown`).
   - **Automatic watermark publication & natural compaction test**: Verifies `engine->gc_state()->live_safe_gc_ts` advances automatically on `Commit`/`Abort`/`~Transaction`/`BeginStatement`, stays pinned while a snapshot is active, and a natural `CompactRange` (without `MvccGc::RunOnce` override) reclaims dead versions automatically!
   - **Idle-zero-I/O `GcLoop` + DDL `DROP TABLE` wakeup test**: With `gc_interval_ms = 10` on an idle database (after initial cleanup), verifies `gc_state->total_compactions` does NOT increase over 100ms; verifies a new write, an unpinned snapshot, or `DROP TABLE` wakes the next `GcLoop` tick!
   - **Multi-level SST zombie-resurrection RocksDB test**: Flush `(K, ts=1, live)` to L0->L1, flush `(K, ts=2, tombstone)` to L0, verify readers never see resurrected `ts=1` across partial/full compactions!
3. **Full Regression**:
   - `cmake --build build` (0 warnings under `-Wall -Wextra -Wpedantic`).
   - `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (100% pass).
   - `ctest --test-dir build -L e2e --timeout 60 --output-on-failure` (100% pass).
