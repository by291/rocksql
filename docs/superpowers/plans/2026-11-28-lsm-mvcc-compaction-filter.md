# Phase 1.2 Implementation Plan: LSM-Native MVCC CompactionFilter GC

> **For agentic workers:** REQUIRED SUB-SKILL: Use `subagent-driven-development` to implement this plan task-by-task directly on `main` (do not create a separate git branch). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace RockSQL's full-keyspace iterator scan + `WriteBatch::Delete` MVCC GC with a RocksDB `CompactionFilterFactory` on `cf_data`, lock-free `GcState` watermark publishing from `TxnManager`/`ActiveTxnRegistry`, exclusive `CompactRange(kForceOptimized)` for `VACUUM` / `MvccGc::RunOnce`, DDL `DeleteRange` wakeup tracking, and idle-zero-I/O background `Database::GcLoop()`.

**Architecture:**
- `GcState` (`std::shared_ptr<GcState>`) decouples `RocksEngine` / `MvccCompactionFilterFactory` from `TxnManager` / `Database` with zero raw back-pointers.
- `MvccCompactionFilter` runs per compaction job on `cf_data` with `max_subcompactions = 1`, keeping all versions `commit_ts > safe_gc_ts`, keeping the single live baseline `<= safe_gc_ts`, dropping strictly older versions at all levels, and dropping top MVCC tombstones **only** when `context.is_full_compaction == true` (zombie-resurrection immunity).
- `override_safe_gc_ts` applies strictly to `context.is_manual_compaction == true` so background compactions always respect `live_safe_gc_ts`.
- `RocksEngine::CompactData()` invokes `db_->CompactRange(exclusive_manual_compaction = true, bottommost_level_compaction = kForceOptimized, max_subcompactions = 1)` without a separate preceding `Flush()`.
- `Database::GcLoop()` tracks `(last_gc_global_ts_, last_gc_safe_ts_, last_gc_ddl_gen_)` and skips idle background ticks with zero I/O.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`, zero warnings), RocksDB 11.8.1, GoogleTest, CTest, Ninja/CMake.

**Style Requirement (User Preference):** Maintain clean logical blank lines separating logical blocks/phases AND write detailed, clear educational comments explaining *why* (MVCC/LSM invariants, zombie-resurrection rule, lock ordering, atomics memory ordering).

**Build & Test Environment Rules:**
- `cmake --build build`: run with `BypassSandbox: true`, `NotificationTimeoutSeconds: 120`.
- `git add` / `git commit`: run standalone with `BypassSandbox: true`.
- `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure`: run **sandboxed** (`BypassSandbox: false`), `NotificationTimeoutSeconds: 60`.
- `ctest --test-dir build -L e2e --timeout 60 --output-on-failure`: run **unsandboxed** (`BypassSandbox: true`), `NotificationTimeoutSeconds: 90`.

---

## File Structure

| File | Responsibility |
| :--- | :--- |
| `src/txn/mvcc_gc.hpp` | Define `GcStats`, `GcState`, `CreateMvccCompactionFilterFactory(std::shared_ptr<GcState>)`, and `MvccGc::RunOnce`. |
| `src/txn/mvcc_gc.cpp` | Implement `MvccCompactionFilter`, `MvccCompactionFilterFactory`, and compaction-backed `MvccGc::RunOnce`. |
| `src/storage/rocks_engine.hpp` | Hold `std::shared_ptr<GcState> gc_state_`, expose `gc_state()`, `NotifyDataRangeDeleted()`, and `CompactData()`. |
| `src/storage/rocks_engine.cpp` | Configure `db_options.max_subcompactions = 1`, install `MvccCompactionFilterFactory` on `cf_data`, implement `CompactData()` (`CompactRange` with `exclusive_manual_compaction`, `kForceOptimized`, `max_subcompactions = 1`). |
| `src/txn/txn_manager.cpp` | Share `engine_->gc_state()` in `ActiveTxnRegistry`, maintain `latest_global_ts`, atomically publish `live_safe_gc_ts` under `registry_->mu` on recovery/commit/external-commit/abort/begin-statement/set-characteristics/destructor. |
| `src/catalog/catalog.cpp` | Call `engine_->NotifyDataRangeDeleted()` after `WriteBatch` succeeds in `Catalog::DropTable()` and `Catalog::DropIndex()`. |
| `src/server/database.hpp` | Add `last_gc_global_ts_`, `last_gc_safe_ts_`, `last_gc_ddl_gen_` guarded by `gc_run_mu_`. |
| `src/server/database.cpp` | Implement idle-zero-I/O skip in `Database::RunVacuumInternal("background")` and update tracked watermarks on every successful sweep. |
| `tests/unit/mvcc_gc_test.cpp` | Add direct `MvccCompactionFilter` unit tests (partial vs full zombie-resurrection, manual-only override scoping, malformed key safety) plus RocksDB end-to-end tests (automatic watermark advance + natural compaction, multi-level SST zombie-resurrection safety, idle-zero-I/O `GcLoop` + `DROP TABLE` wakeup). |

---

## Task 1: Implement `GcState`, `MvccCompactionFilter`, `MvccCompactionFilterFactory`, and Direct Filter Unit Tests

**Files:**
- Modify: `src/txn/mvcc_gc.hpp`
- Modify: `src/txn/mvcc_gc.cpp` (add filter + factory alongside existing `MvccGc::RunOnce` — `RunOnce` switches to `CompactData()` in Task 2 so Task 1 compiles and passes all tests independently!)
- Modify: `tests/unit/mvcc_gc_test.cpp`

- [ ] **Step 1: Add `GcState` and `CreateMvccCompactionFilterFactory` to `src/txn/mvcc_gc.hpp`**
  - Include `<atomic>`, `<limits>`, `<memory>`, `<mutex>`, and `<rocksdb/compaction_filter.h>`.
  - Define `struct GcState` with:
    - `static constexpr uint64_t kNoOverride = std::numeric_limits<uint64_t>::max();`
    - `std::atomic<uint64_t> live_safe_gc_ts{0};`
    - `std::atomic<uint64_t> override_safe_gc_ts{kNoOverride};`
    - `std::atomic<uint64_t> ddl_delete_gen{0};`
    - `std::mutex compact_mu;`
    - Cumulative all-compaction counters: `total_keys_scanned`, `total_versions_deleted`, `total_tombstones_deleted`, `total_compactions`.
    - Cumulative manual-compaction counters: `manual_keys_scanned`, `manual_versions_deleted`, `manual_tombstones_deleted`.
    - `[[nodiscard]] uint64_t EffectiveSafeGcTs(bool is_manual_compaction) const noexcept`: returns `override_safe_gc_ts` ONLY when `is_manual_compaction == true && ov != kNoOverride`; otherwise returns `live_safe_gc_ts`.
  - Document `GcStats` clearly (noting `kForceOptimized` single-pass vs multi-level cascading `keys_scanned` semantics and that `versions_deleted` / `tombstones_deleted` are exact for that sweep).
  - Declare `[[nodiscard]] std::shared_ptr<rocksdb::CompactionFilterFactory> CreateMvccCompactionFilterFactory(std::shared_ptr<GcState> state);`.

- [ ] **Step 2: Implement `MvccCompactionFilter` and `MvccCompactionFilterFactory` in `src/txn/mvcc_gc.cpp`**
  - Implement anonymous-namespace `class MvccCompactionFilter final : public rocksdb::CompactionFilter`:
    - Stores `std::shared_ptr<GcState> state_`, `const uint64_t safe_gc_ts_`, `const bool is_full_compaction_`, `const bool is_manual_compaction_`.
    - Stores `mutable` single-job tracking state: `current_logical_key_`, `has_current_key_`, `saw_visible_at_safe_ts_`, `keys_scanned_`, `versions_deleted_`, `tombstones_deleted_`.
    - `Name()` returns `"rocksql.MvccCompactionFilter"`.
    - `FilterV2(...) const override`:
      - Wrap body in `try { ... } catch (...) { has_current_key_ = false; return Decision::kKeep; }` so no C++ exception (`std::bad_alloc` on `current_logical_key_.assign`) can ever unwind into RocksDB C++ internals.
      - If `value_type != ValueType::kValue`, return `Decision::kKeep`.
      - Decode via `KeyCodec::DecodeMvccKey`; if false (`< 8` bytes), reset `has_current_key_ = false`, return `Decision::kKeep`.
      - When `!has_current_key_ || logical_key != current_logical_key_`: assign `current_logical_key_`, set `has_current_key_ = true`, reset `saw_visible_at_safe_ts_ = false`, increment `keys_scanned_`.
      - If `commit_ts > safe_gc_ts_`: return `Decision::kKeep`.
      - Compute `is_tombstone = RowCodec::IsTombstone({existing_value.data(), existing_value.size()})`.
      - If `!saw_visible_at_safe_ts_`:
        - `saw_visible_at_safe_ts_ = true;`
        - If `!is_tombstone`: return `Decision::kKeep` (retain live baseline).
        - If `is_full_compaction_`: increment `versions_deleted_` and `tombstones_deleted_`, return `Decision::kRemove`.
        - Else (`!is_full_compaction_`): return `Decision::kKeep` (preserve top tombstone in partial compaction to prevent zombie resurrection from lower SSTs!).
      - Else (`saw_visible_at_safe_ts_ == true`, strictly older version shadowed by the newest version `<= safe_gc_ts_`):
        - If `is_tombstone`: increment `tombstones_deleted_`.
        - Increment `versions_deleted_`.
        - Return `Decision::kRemove`.
    - `~MvccCompactionFilter() override`:
      - If `state_`: flush local counters into `state_->total_*` and `state_->total_compactions` (`fetch_add(..., std::memory_order_acq_rel)`), and if `is_manual_compaction_`, also flush into `state_->manual_*`.
  - Implement anonymous-namespace `class MvccCompactionFilterFactory final : public rocksdb::CompactionFilterFactory`:
    - `Name()` returns `"rocksql.MvccCompactionFilterFactory"`.
    - `ShouldFilterTableFileCreation(rocksdb::TableFileCreationReason reason) const override` returns `reason == rocksdb::TableFileCreationReason::kCompaction`.
    - `CreateCompactionFilter(const rocksdb::CompactionFilter::Context& context) override`: snapshots `safe_gc_ts = state_ ? state_->EffectiveSafeGcTs(context.is_manual_compaction) : 0` and returns `std::make_unique<MvccCompactionFilter>(state_, safe_gc_ts, context.is_full_compaction, context.is_manual_compaction)`.
  - Implement `CreateMvccCompactionFilterFactory(std::shared_ptr<GcState> state)`.
  - Keep existing `MvccGc::RunOnce` intact for this commit (will be switched to `CompactData()` in Task 2).

- [ ] **Step 3: Add direct `MvccCompactionFilter` unit tests in `tests/unit/mvcc_gc_test.cpp`**
  - Add a helper to construct `rocksdb::CompactionFilter::Context` (`is_full_compaction`, `is_manual_compaction`, `reason = kCompaction`).
  - Add tests:
    1. `CompactionFilterPartialCompactionPreservesTopTombstoneToPreventZombieResurrection`:
       - `live_safe_gc_ts = 20`, `is_full_compaction = false`, `is_manual_compaction = false`.
       - Feed `(k1, ts=25, live)` -> `kKeep`; `(k1, ts=15, tombstone)` -> `kKeep` (CRITICAL!); `(k1, ts=10, tombstone)` -> `kRemove`; `(k1, ts=5, live)` -> `kRemove`.
       - Feed `(k2, ts=12, live)` -> `kKeep`; `(k2, ts=8, live)` -> `kRemove`; `(k2, ts=3, tombstone)` -> `kRemove`.
       - Destroy filter and verify `total_compactions == 1`, `total_keys_scanned == 2`, `total_versions_deleted == 4`, `total_tombstones_deleted == 2`, and `manual_* == 0`.
    2. `CompactionFilterFullCompactionReclaimsTopTombstoneAndOlderHistory`:
       - `live_safe_gc_ts = 20`, `is_full_compaction = true`, `is_manual_compaction = true`.
       - Feed `(k1, ts=25, live)` -> `kKeep`; `(k1, ts=15, tombstone)` -> `kRemove`; `(k1, ts=5, live)` -> `kRemove`.
       - Destroy filter and verify `total_*` AND `manual_*` both record `keys_scanned == 1`, `versions_deleted == 2`, `tombstones_deleted == 1`.
    3. `CompactionFilterOverrideAppliesOnlyToManualCompactions`:
       - `live_safe_gc_ts = 5`, `override_safe_gc_ts = 20`.
       - Create background filter (`is_manual_compaction = false`, `is_full_compaction = true`): feed `(k, ts=10, tombstone)` -> MUST return `kKeep` (uses `5`, NOT `20`!).
       - Create manual filter (`is_manual_compaction = true`, `is_full_compaction = true`): feed `(k, ts=10, tombstone)` -> returns `kRemove` (uses `20`).
    4. `CompactionFilterHandlesMalformedKeysAndNonValueTypesSafely`:
       - Feed `ValueType::kMergeOperand` -> `kKeep`.
       - Feed malformed 4-byte key -> `kKeep` (resets state safely, does not throw).
       - Feed valid `(k1, ts=10, live)`, `(k1, ts=5, live)` immediately after -> `kKeep` then `kRemove`.
       - Verify `ShouldFilterTableFileCreation(kFlush) == false` and `ShouldFilterTableFileCreation(kCompaction) == true`.

- [ ] **Step 4: Build, test, and commit Task 1**
  - Run `cmake --build build` (`BypassSandbox: true`, `NotificationTimeoutSeconds: 120`) — verify 0 warnings.
  - Run `ctest --test-dir build -R MvccGcTest --timeout 30 --output-on-failure` (sandboxed) — verify all tests pass.
  - Commit (`BypassSandbox: true`): `feat(txn): add GcState and MvccCompactionFilterFactory with zombie-resurrection guard`.

---

## Task 2: Wire `MvccCompactionFilterFactory` & `CompactData()` into `RocksEngine` and Refactor `MvccGc::RunOnce()`

**Files:**
- Modify: `src/storage/rocks_engine.hpp`
- Modify: `src/storage/rocks_engine.cpp`
- Modify: `src/txn/mvcc_gc.cpp`

- [ ] **Step 1: Update `src/storage/rocks_engine.hpp` and `src/storage/rocks_engine.cpp`**
  - In `src/storage/rocks_engine.hpp`:
    - Forward-declare `struct GcState;`.
    - Add `[[nodiscard]] std::shared_ptr<GcState> gc_state() const noexcept { return gc_state_; }`.
    - Add `void NotifyDataRangeDeleted() noexcept;` (defined in `.cpp` so `rocks_engine.hpp` stays light and avoids circular include of `mvcc_gc.hpp`).
    - Add `[[nodiscard]] Status CompactData();` with clear doc comment explaining exclusive manual compaction, internal memtable flush, `kForceOptimized`, and `max_subcompactions = 1`.
    - Store `std::shared_ptr<GcState> gc_state_;` (declared BEFORE `db_` so `gc_state_` outlives `db_` as an extra safety net even though the factory also holds a `shared_ptr`).
  - In `src/storage/rocks_engine.cpp`:
    - Include `"txn/mvcc_gc.hpp"`.
    - In `RocksEngine::Open`:
      - Create `auto gc_state = std::make_shared<GcState>();`.
      - Set `db_options.max_subcompactions = 1;` with a detailed invariant comment explaining why subcompaction splitting would break per-logical-key MVCC version ordering across `MvccCompactionFilter` instances.
      - Create separate `rocksdb::ColumnFamilyOptions cf_default_options;` (used for `default` and `cf_meta`) and `rocksdb::ColumnFamilyOptions cf_data_options;` with `cf_data_options.compaction_filter_factory = CreateMvccCompactionFilterFactory(gc_state);`.
      - Pass `std::move(gc_state)` into `RocksEngine` constructor.
    - Implement `RocksEngine::NotifyDataRangeDeleted() noexcept`: if `gc_state_`, `gc_state_->ddl_delete_gen.fetch_add(1, std::memory_order_release)`.
    - Implement `RocksEngine::CompactData()`:
      ```cpp
      rocksdb::CompactRangeOptions compact_opts;
      compact_opts.exclusive_manual_compaction = true;
      compact_opts.bottommost_level_compaction =
          rocksdb::BottommostLevelCompaction::kForceOptimized;
      compact_opts.max_subcompactions = 1;

      const rocksdb::Status status =
          db_->CompactRange(compact_opts, cf_data_, nullptr, nullptr);
      ```
      Return `Status::Ok()` or `INTERNAL_ERROR` wrapping `status.ToString()`.

- [ ] **Step 2: Replace scan-and-delete in `MvccGc::RunOnce` (`src/txn/mvcc_gc.cpp`) with compaction-backed sweep**
  - Remove unused `kDeleteBatchFlushLimit`, `<rocksdb/iterator.h>`, `<rocksdb/write_batch.h>`.
  - Validate `engine != nullptr` and `std::shared_ptr<GcState> state = engine->gc_state();` is non-null.
  - `(void)sync_wal;` with clear comment explaining SST + MANIFEST compaction durability and backward-compatible signature.
  - Acquire `std::lock_guard<std::mutex> lock(state->compact_mu);`.
  - Use a small local RAII struct `ScopedOverrideGuard` that sets `state->override_safe_gc_ts.store(safe_gc_ts, std::memory_order_release)` on construction and restores `GcState::kNoOverride` on destruction (exception- and early-return-safe).
  - Read `before_keys`, `before_versions`, `before_tombstones` from `state->manual_*` (`std::memory_order_acquire`).
  - Call `Status st = engine->CompactData();` — return `st` on error.
  - Read `after_*` from `state->manual_*` (`std::memory_order_acquire`) and return `GcStats{after_keys - before_keys, after_versions - before_versions, after_tombstones - before_tombstones, safe_gc_ts}`.

- [ ] **Step 3: Build, verify ALL existing `MvccGcTest` & non-E2E tests pass, and commit Task 2**
  - Run `cmake --build build` (`BypassSandbox: true`, `NotificationTimeoutSeconds: 120`) — verify 0 warnings.
  - Run `ctest --test-dir build -R MvccGcTest --timeout 30 --output-on-failure` (sandboxed) — verify every single existing `MvccGcTest` (including `SafeGcTsZeroAndEmptyDbPreserveAllCommittedVersions`, `CountsAndReclaimsMultipleTombstonesInVersionHistory`, `BatchesDeletesBeyond1024AndResetsStateAcrossTableAndIndexKeys`) passes!
    - **Note:** Verify empirically whether a memtable-only fresh DB runs `MvccCompactionFilter` inside `CompactRange(kForceOptimized)`. If RocksDB skips `FilterV2` on a trivial L0 move on a fresh memtable-only DB, inspect why and ensure `CompactData()` guarantees the filter runs (e.g., if `Flush` or `change_level` is needed — test empirically!).
  - Run `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (sandboxed) — verify all 214+ tests pass.
  - Commit (`BypassSandbox: true`): `feat(storage): install MvccCompactionFilterFactory on cf_data and back MvccGc with CompactRange`.

---

## Task 3: Wire Lock-Free Watermark Publishing (`TxnManager`), DDL Notifications (`Catalog`), and Idle-Zero-I/O `Database::GcLoop()`

**Files:**
- Modify: `src/txn/txn_manager.cpp`
- Modify: `src/catalog/catalog.cpp`
- Modify: `src/server/database.hpp`
- Modify: `src/server/database.cpp`

- [ ] **Step 1: Publish `GcState::live_safe_gc_ts` from `ActiveTxnRegistry` & `TxnManager` (`src/txn/txn_manager.cpp`)**
  - Include `"txn/mvcc_gc.hpp"`.
  - Extend `detail::ActiveTxnRegistry`:
    - Members: `std::mutex mu;`, `std::unordered_map<uint64_t, uint64_t> active_read_ts;`, `uint64_t latest_global_ts = 0;`, `std::shared_ptr<GcState> gc_state;`.
    - `PublishWatermarkLocked()` (requires `mu` held):
      ```cpp
      if (!gc_state) {
        return;
      }
      uint64_t oldest = latest_global_ts;
      for (const auto& [txn_id, read_ts] : active_read_ts) {
        (void)txn_id;
        oldest = std::min(oldest, read_ts);
      }
      gc_state->live_safe_gc_ts.store(oldest, std::memory_order_release);
      ```
    - Helper methods (all lock `mu`):
      - `Initialize(uint64_t recovered_ts, std::shared_ptr<GcState> state)` -> sets `gc_state`, `latest_global_ts = recovered_ts`, calls `PublishWatermarkLocked()`.
      - `Unregister(uint64_t txn_id)` -> erases `txn_id`, calls `PublishWatermarkLocked()`.
      - `OnCommit(uint64_t txn_id, uint64_t commit_ts)` -> `latest_global_ts = std::max(latest_global_ts, commit_ts)`, erases `txn_id`, calls `PublishWatermarkLocked()`.
      - `OnExternalCommit(uint64_t commit_ts)` -> `latest_global_ts = std::max(latest_global_ts, commit_ts)`, calls `PublishWatermarkLocked()`.
  - Wire every `TxnManager` lifecycle site:
    1. `TxnManager::TxnManager`: after recovering `global_ts_` (including when fresh = 0), call `registry_->Initialize(global_ts_.load(std::memory_order_relaxed), engine_->gc_state());`.
    2. `TxnManager::Begin`: under `registry_->mu`, after loading `read_ts` and emplacing `(txn_id, read_ts)`, update `registry_->latest_global_ts = std::max(registry_->latest_global_ts, read_ts);` (no watermark advance needed when adding a reader, and keeping `latest_global_ts` fresh maintains tight monotonicity).
    3. `TxnManager::SetTransactionCharacteristics`: when `iso.has_value()`, under `registry_->mu`, update `latest_global_ts = std::max(latest_global_ts, refreshed_ts)`, update `active_read_ts[txn_id]`, and call `registry_->PublishWatermarkLocked()`.
    4. `TxnManager::BeginStatement`: under `registry_->mu`, update `latest_global_ts = std::max(latest_global_ts, new_read_ts)`, update `active_read_ts[txn_id]`, and call `registry_->PublishWatermarkLocked()`.
    5. `TxnManager::Commit` (read-write path): after `global_ts_.store(commit_ts, std::memory_order_release)` and setting `txn->state_ = COMMITTED`, call `registry_->OnCommit(txn->txn_id_, commit_ts)`. (Read-only fast path already calls `registry_->Unregister(txn->txn_id_)` which publishes the watermark.)
    6. `TxnManager::CommitExternalBatch`: after `global_ts_.store(commit_ts, std::memory_order_release)`, call `registry_->OnExternalCommit(commit_ts)`.
    7. `TxnManager::Abort` & `Transaction::~Transaction`: already call `registry_->Unregister(txn_id)` which now publishes the watermark!

- [ ] **Step 2: Notify `RocksEngine::NotifyDataRangeDeleted()` in `Catalog::DropTable` & `Catalog::DropIndex` (`src/catalog/catalog.cpp`)**
  - In `Catalog::DropTable`: right after `engine_->WriteBatch(&batch, sync_wal_)` succeeds, call `engine_->NotifyDataRangeDeleted();`.
  - In `Catalog::DropIndex`: right after `engine_->WriteBatch(&batch, sync_wal_)` succeeds, call `engine_->NotifyDataRangeDeleted();`.

- [ ] **Step 3: Make `Database::GcLoop()` idle-zero-I/O (`src/server/database.hpp`, `src/server/database.cpp`)**
  - In `src/server/database.hpp`:
    - Under `gc_run_mu_`, add:
      - `uint64_t last_gc_global_ts_ = 0;`
      - `uint64_t last_gc_safe_ts_ = 0;`
      - `uint64_t last_gc_ddl_gen_ = 0;`
  - In `src/server/database.cpp` (`Database::RunVacuumInternal`):
    - Under `gc_run_mu_`:
      - Read `current_global_ts = txn_manager_->CurrentTimestamp()`, `safe_gc_ts = txn_manager_->OldestActiveReadTs()`, and `current_ddl_gen = engine_->gc_state()->ddl_delete_gen.load(std::memory_order_acquire)`.
      - If `trigger == "background" && current_global_ts <= last_gc_global_ts_ && safe_gc_ts <= last_gc_safe_ts_ && current_ddl_gen <= last_gc_ddl_gen_`:
        - Emit a `spdlog::debug("mvcc_gc_skipped trigger=background ...")` log and return `GcStats{.safe_gc_ts = safe_gc_ts}` immediately (zero I/O!).
      - Otherwise invoke `MvccGc::RunOnce(engine_.get(), safe_gc_ts, /*sync_wal=*/false)`.
      - On success, advance `last_gc_global_ts_ = std::max(last_gc_global_ts_, current_global_ts)`, `last_gc_safe_ts_ = std::max(last_gc_safe_ts_, safe_gc_ts)`, and `last_gc_ddl_gen_ = std::max(last_gc_ddl_gen_, current_ddl_gen)`.

- [ ] **Step 4: Build, test, and commit Task 3**
  - Run `cmake --build build` (`BypassSandbox: true`, `NotificationTimeoutSeconds: 120`) — verify 0 warnings.
  - Run `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (sandboxed) — verify 100% pass.
  - Commit (`BypassSandbox: true`): `feat(txn): publish live_safe_gc_ts lock-free and make Database::GcLoop idle-zero-IO`.

---

## Task 4: Add End-to-End RocksDB Compaction GC Tests & Full Regression Verification

**Files:**
- Modify: `tests/unit/mvcc_gc_test.cpp`

- [ ] **Step 1: Add RocksDB end-to-end compaction GC tests in `tests/unit/mvcc_gc_test.cpp`**
  - Add `#include "server/session.hpp"` if needed for `DROP TABLE` test (or `Catalog` / `Session::Execute`).
  - Add tests:
    1. `LiveWatermarkUpdatesAutomaticallyAndDrivesNaturalCompaction`:
       - Open `Database` (`gc_interval_ms = 0`).
       - Verify `gc_state->live_safe_gc_ts == 0` initially.
       - Commit `k = v1` (`ts=1`) -> `live_safe_gc_ts == 1`.
       - Open `pinned` (`REPEATABLE_READ`, `read_ts == 1`). Commit `k = v2` (`ts=2`) and `k = v3` (`ts=3`) -> `live_safe_gc_ts` stays pinned at `1`!
       - Also test `READ_COMMITTED` `BeginStatement()` advancing `live_safe_gc_ts` when the only active reader advances, and `~Transaction()` RAII destruction advancing `live_safe_gc_ts`.
       - Close `pinned` -> `live_safe_gc_ts` advances immediately to `3`!
       - Trigger a natural RocksDB compaction directly via `eng->db()->CompactRange(opts, eng->cf_data(), nullptr, nullptr)` (WITHOUT calling `MvccGc::RunOnce`, so `override_safe_gc_ts == kNoOverride`!) and verify `v1` and `v2` were reclaimed automatically while `v3` remains intact (`CountRawVersions(eng, k) == 1`).
    2. `MultiLevelSstZombieResurrectionSafety`:
       - Open `Database` (`gc_interval_ms = 0`).
       - Commit `(k, ts=1, v1)`, flush `cf_data` and compact to bottommost SST so `(k, ts=1, v1)` sits in a lower SST.
       - Commit `(k, ts=2, v2)` and `(k, ts=3, tombstone)`, flush `cf_data` into L0 (without full compaction).
       - Verify readers at latest snapshot see `std::nullopt` (deleted).
       - Run a partial L0-only compaction or verify via `CompactFiles` (targeting only the newly flushed L0 SST so `is_full_compaction == false` while the older SST holding `(k, ts=1, v1)` stays untouched!).
       - Verify `(k, ts=3, tombstone)` survived the partial compaction (preventing zombie resurrection!), `(k, ts=2, v2)` was dropped, and a new reader STILL sees `std::nullopt` — NEVER resurrected `v1`!
       - Then run `db->RunVacuum()` (full compaction) and verify all remaining versions including the tombstone and `v1` are physically reclaimed (`CountRawVersions(eng, k) == 0`).
    3. `BackgroundGcLoopIsZeroIoWhenIdleAndWakesOnWriteSnapshotReleaseOrDropTable`:
       - Open `Database` with `gc_interval_ms = 10` (fresh empty DB).
       - Sleep 60ms -> assert `gc_state->total_compactions == 0` (idle empty DB does strictly zero I/O!).
       - Create a table `t(id INT PRIMARY KEY, v INT)` via `Session`, insert & update rows -> wait until `total_compactions >= 1` and old versions reclaimed.
       - Record `compactions_after_dml = gc_state->total_compactions`. Sleep 80ms while idle -> assert `gc_state->total_compactions == compactions_after_dml` (strictly zero idle I/O!).
       - Open a pinned snapshot, update a row, wait for 1 tick (cleans nothing new since pinned), sleep 60ms idle -> assert no extra compactions while idle with pinned snapshot; then release snapshot -> assert `total_compactions` advances and dead version is reclaimed!
       - Record `compactions_before_drop = gc_state->total_compactions`. Execute `DROP TABLE t` via `Session` (no DML commit!) -> assert `ddl_delete_gen` incremented and `total_compactions` advances past `compactions_before_drop` within 2s!

- [ ] **Step 2: Build, run full unit/integration/SLT/E2E test suites, and commit Task 4**
  - Run `cmake --build build` (`BypassSandbox: true`, `NotificationTimeoutSeconds: 120`) — verify 0 warnings.
  - Run `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (sandboxed) — verify 100% pass.
  - Run `ctest --test-dir build -L e2e --timeout 60 --output-on-failure` (`BypassSandbox: true`, `NotificationTimeoutSeconds: 90`) — verify 100% pass.
  - Commit (`BypassSandbox: true`): `test(txn): add LSM compaction GC, multi-level zombie-resurrection, and idle GcLoop tests`.
