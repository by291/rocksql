# Architecture Consolidation Phase 4: Sidecar Lifecycle Unification (`TxnDdlJournal` + `SidecarSyncDriver` + `SidecarCoordinator`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate the 3× duplicated asynchronous sidecar control-plane scaffolding across RockSQL's three sidecar subsystems (`ColumnarManager`, `VectorIndexManager`, `TextIndexManager`), `TxnDdlJournal`, `TxnManager`, `DeferredDropQueue`, `Catalog`, `Database`, `DdlContext`, `ddl_executor.cpp`, and `Session::ExecuteDdl`. Introduce one unified `SidecarDdlOp` / `RetiredSidecarArtifact` journal & drop model, one shared Dekker-fenced `SidecarSyncDriver` + abstract `SidecarEngine` control-plane interface in `src/runtime/`, and one `SidecarCoordinator` in `src/server/` — while preserving 100% `catalog.proto` wire compatibility, zero hot-path virtual dispatch, exact `ChangeStream` capture invariants across multi-DDL transactions, and all 18-module compile firewalls (`0 SCCs`, `0 dynamic_cast`).

**Architecture:** Four incremental, independently green tasks:
1. Add shared sidecar PODs (`SidecarKindName`, `RetiredSidecarArtifact`, `SidecarDdlAction`, `SidecarDdlOp`) in `src/common/base/index_enums.hpp`, plus `src/runtime/sidecar_sync_driver.{hpp,cpp}` and `src/runtime/sidecar_engine.hpp`, with dedicated concurrency unit tests in `tests/unit/sidecar_sync_driver_test.cpp`.
2. Collapse all 3× duplicated DDL journal ops, post-commit callbacks, retired artifact ID vectors, and deferred drop callbacks across `TxnDdlJournal`, `TxnManager`, `txn_commit_barrier.cpp`, `TableOverlayMutationFlags`, `DeferredDropEntry`, `ReclaimedDropResult`, `DeferredDropQueue`, `Catalog`, `CatalogStore`, `CatalogCodec` (wire-compatible with `catalog.proto` fields 4/5/6), `catalog_ddl_*`, and `alter_table_*`.
3. Adopt `SidecarSyncDriver` and `public SidecarEngine` across `ColumnarManager`, `VectorIndexManager`, and `TextIndexManager`, deleting all three duplicated Dekker sync loops, compaction flags, and task-drain barriers, and moving each engine's post-commit DDL coalescing/dispatch into its `OnDdlOpsCommitted(std::span<const SidecarDdlOp>, uint64_t)` override.
4. Add `src/server/sidecar_coordinator.{hpp,cpp}` wired into `Database` and `Session::ExecuteDdl`; embed `EngineServices` directly inside `ddl::DdlContext` (retiring `ddl::SidecarBackfillKind`, `PrebuiltColumnarBackfill`, and `prebuilt_columnar_backfill` → `prebuilt_sidecar_backfill`); collapse duplicated HNSW vs BM25/Trigram prebuild blocks inside `src/ddl/ddl_executor.cpp`; and add permanent Rule 3g enforcement in `scripts/check_layer_deps.py`.

**Tech Stack:** C++20 (`std::span`, `std::atomic` `seq_cst` Dekker handshake, `std::condition_variable`), CMake + Ninja + vcpkg (`build/`), GoogleTest (`ctest`), Python 3 (`scripts/check_layer_deps.py`), `clang-format`.

**Spec:** [2026-12-14-architecture-consolidation-design.md](../specs/2026-12-14-architecture-consolidation-design.md) (§5.4, §6 Phase 4)

## Global Constraints

- C++20 (`CMAKE_CXX_STANDARD 20`, `CMAKE_CXX_EXTENSIONS OFF`), `-Wall -Wextra -Wpedantic`, zero `src/` compiler warnings, strictly zero `dynamic_cast<...>`.
- **Zero per-row virtual dispatch**: `SidecarEngine` is invoked strictly on cold control-plane paths (startup recovery, shutdown, post-commit wakeup/DDL, GC/VACUUM maintenance, deferred drop reclamation). Query execution operators and `Database` typed accessors (`columnar_manager()`, `vector_index_manager()`, `text_index_manager()`) remain unchanged for hot paths and existing tests.
- **Zero heap allocations on coalesced `WakeSync()`**: `SidecarSyncDriver` binds `sync_fn_` and `compact_fn_` once at manager construction, so rapid OLTP commits that observe `sync_scheduled_ == true` execute only atomic operations.
- **100% `catalog.proto` wire compatibility**: `DeferredDropEntryPb` fields `columnar_replica_ids = 4`, `vector_artifact_ids = 5`, and `text_artifact_ids = 6` remain untouched on disk; `CatalogCodec` maps transparently to/from `std::vector<RetiredSidecarArtifact>`.
- **Preserve exact `ChangeStream` capture & multi-DDL coalescing invariants**:
  - `ColumnarManager::OnDdlOpsCommitted` coalesces multi-DDL operations per `table_id` within a single transaction (`CREATE TABLE; TRUNCATE; COMMIT;` or `CREATE TABLE; DROP TABLE; COMMIT;`) identically to the existing `database.cpp` logic, syncing + advancing `visible_ts` for preserved replicas.
  - `txn_commit_barrier.cpp` preserves exact `suppress_change_capture_tids` semantics across `COLUMNAR_REPLICA` (`first_old_id != 0 && first_old_id == final_new_id`) and `VECTOR_INDEX`/`TEXT_INDEX` (`any_preserved && !any_rotated_all`).
- **Strict 18-module compile firewall (`0 SCCs`)**:
  - `src/runtime/sidecar_sync_driver.{hpp,cpp}` and `src/runtime/sidecar_engine.hpp` depend ONLY on `common/base/` and `runtime/cooperative_scheduler.hpp` — ZERO `storage/`, `txn/`, or `catalog/` includes.
- Follow RockSQL code-style conventions (`clang-format` 80-col Google C++20, logical blank lines, detailed comments and file banners).

## Review Focus

1. **Dekker total-order wakeup & shutdown drain safety (`SidecarSyncDriver`)**: `WakeSync()` MUST write `sync_requested_.store(true, seq_cst)` BEFORE `sync_scheduled_.exchange(true, seq_cst)`, and `RunSyncLoop()` MUST clear `sync_scheduled_.store(false, seq_cst)` then re-check `sync_requested_.load(seq_cst)` and re-claim `sync_scheduled_` before exiting; `StopAndDrain()` MUST serialize `stopped_ = true` under `task_mu_` and wait until `in_flight_tasks_ == 0` (covering sync, compaction, AND ad-hoc cold-index reload tasks). *(Pinned by Task 1 unit/stress tests.)*
2. **Exact multi-DDL coalescing & `ChangeStream` suppression parity**: `txn_commit_barrier.cpp`'s `suppress_change_capture_tids` computation and `ColumnarManager::OnDdlOpsCommitted`'s per-table coalescing (`old_artifact_id`s, `final_new_artifact_id`, `prebuilt_already_activated`, `AdvanceVisibleTs`) must remain behaviorally identical across `CREATE`, `ALTER` (instant & rewrite), `TRUNCATE`, `DROP`, and savepoint rollbacks. *(Pinned by Task 2–3 integration tests: `VectorSearchIntegrationTest`, `ColumnarReplicaIntegrationTest`, `Bm25HybridIntegrationTest`, `TrigramIndexIntegrationTest`, `AlterTruncateCtasFkTest`.)*
3. **100% Protobuf `DeferredDropEntry` round-trip fidelity**: `CatalogCodec` must preserve wire tags `4/5/6` when mapping `std::vector<RetiredSidecarArtifact>`, reject empty `DeferredDropEntry` / zero `artifact_id`s, and `DeferredDropQueue::Reclaim` must invoke `SetSidecarDropCallback(kind, artifact_id)` strictly AFTER `DeleteSys("gc_drop:<id>")` commits with zero locks held. *(Pinned by Task 2 unit tests + `SigkillCrashRecoveryTest`.)*
4. **`src/runtime/` & `src/ddl/` compile firewall integrity**: `runtime/sidecar_engine.hpp` and `runtime/sidecar_sync_driver.{hpp,cpp}` must contain ZERO `storage/`, `txn/`, or `catalog/` includes; `ddl/ddl_context.hpp` must embed `EngineServices` cleanly with zero `server/` includes; Rule 3g in `scripts/check_layer_deps.py` must pass alongside all existing firewall rules and `0 SCCs`. *(Pinned by `check_layer_deps.py`.)*
5. **Clean prebuilt sidecar activation & rollback cleanup**: `PrebuiltSidecarBackfill` (using `rocksql::SidecarKind`) must still unlink `staging_dir` on abort/failure via RAII, disarm on commit, and activate (or fall back cleanly to post-commit build on activation error) via `SidecarCoordinator::ActivatePrebuiltBackfill`. *(Pinned by Task 4 online `CREATE INDEX` / `ALTER TABLE SET (columnar_replica = on)` integration tests.)*

---

## File Structure

- **Create:**
  - `src/runtime/sidecar_sync_driver.hpp` — shared cooperative Dekker sync/compaction/ad-hoc task scheduler & shutdown drain barrier
  - `src/runtime/sidecar_sync_driver.cpp` — implementation of `SidecarSyncDriver`
  - `src/runtime/sidecar_engine.hpp` — abstract cold control-plane `SidecarEngine` interface (pure `common/` + `runtime/` deps)
  - `src/server/sidecar_coordinator.hpp` — database-level sidecar registry & lifecycle coordinator
  - `src/server/sidecar_coordinator.cpp` — implementation of `SidecarCoordinator` (startup, shutdown, GC/VACUUM, commit wake, DDL dispatch, deferred drop reclaim, prebuilt backfill activation)
  - `tests/unit/sidecar_sync_driver_test.cpp` — unit & concurrency stress tests for `SidecarSyncDriver` (added to `rocksql_storage_txn_tests`)
- **Modify:**
  - `CMakeLists.txt` (`rocksql_storage`, `rocksql_server`, `rocksql_storage_txn_tests`)
  - `src/common/base/index_enums.hpp` (`SidecarKindName`, `RetiredSidecarArtifact`, `SidecarDdlAction`, `SidecarDdlOp`)
  - `src/txn/txn_ddl_journal.hpp`, `src/txn/txn_manager.hpp`, `src/txn/txn_manager.cpp`, `src/txn/txn_commit_barrier.cpp`
  - `src/catalog/catalog_types.hpp`, `src/catalog/deferred_drop_queue.hpp`, `src/catalog/deferred_drop_queue.cpp`, `src/catalog/catalog.hpp`, `src/catalog/catalog.cpp`, `src/catalog/catalog_store.hpp`, `src/catalog/catalog_store.cpp`, `src/catalog/catalog_codec.cpp`, `src/catalog/catalog_ddl_commit.cpp`, `src/catalog/catalog_ddl_index_seq.cpp`, `src/catalog/catalog_ddl_table.cpp`
  - `src/columnar/columnar_manager.hpp`, `src/columnar/columnar_manager.cpp`
  - `src/vector_index/vector_index_manager.hpp`, `src/vector_index/vector_index_manager.cpp`
  - `src/text_index/text_index_manager.hpp`, `src/text_index/text_index_manager.cpp`
  - `src/ddl/ddl_context.hpp`, `src/ddl/ddl_executor.cpp`, `src/ddl/alter_table_columns.cpp`, `src/ddl/alter_table_rewrite.cpp`, `src/ddl/alter_table_executor.cpp`
  - `src/server/database.hpp`, `src/server/database.cpp`, `src/server/session_utility.cpp`
  - `tests/unit/catalog_test.cpp`
  - `scripts/check_layer_deps.py`

---

### Task 1: Shared Sidecar PODs, `SidecarSyncDriver`, & `SidecarEngine` Interface + Unit Tests

**Files:**
- Modify: `src/common/base/index_enums.hpp`, `CMakeLists.txt`
- Create: `src/runtime/sidecar_sync_driver.hpp`, `src/runtime/sidecar_sync_driver.cpp`, `src/runtime/sidecar_engine.hpp`, `tests/unit/sidecar_sync_driver_test.cpp`

**Interfaces:**
- Produces in `src/common/base/index_enums.hpp`:
  - `constexpr std::string_view SidecarKindName(SidecarKind kind) noexcept` (`"columnar"`, `"vector_index"`, `"text_index"`)
  - `struct RetiredSidecarArtifact { SidecarKind kind; uint64_t artifact_id; bool operator==(...) const = default; };`
  - `enum class SidecarDdlAction : uint8_t { ACTIVATE_OR_REFRESH, DISABLE_OR_DROP_REPLICA, DROP_INDEX, DROP_TABLE };`
  - `struct SidecarDdlOp { SidecarKind kind; SidecarDdlAction action; uint32_t table_id; uint32_t index_id; uint64_t new_artifact_id; uint64_t old_artifact_id; bool prebuilt_already_activated; bool preserves_existing; bool rotates_all; };`
- Produces in `src/runtime/sidecar_sync_driver.{hpp,cpp}`:
  - `class SidecarSyncDriver`:
    - `SidecarSyncDriver(CooperativeScheduler* scheduler, uint64_t sync_fair_key, uint64_t compaction_fair_key, std::function<void()> sync_fn, std::function<void(uint64_t)> compact_fn)`
    - `void WakeSync(bool has_active_work) noexcept` (total-order Dekker `sync_requested_` + `sync_scheduled_` `seq_cst` handshake, `L1_INTERACTIVE`, `bypass_queue_cap = true`)
    - `void ScheduleCompactionIfIdle(uint64_t safe_gc_ts) noexcept` (coalesced `L2_OLAP`, `bypass_queue_cap = true`)
    - `[[nodiscard]] bool TrySubmitBackgroundTask(WorkloadTier tier, std::function<void()> task, uint64_t fair_key, bool bypass_queue_cap = true) noexcept`
    - `void StopAndDrain() noexcept` (idempotent; serializes `stopped_ = true` under `task_mu_`, drains `in_flight_tasks_ == 0`)
    - `[[nodiscard]] bool IsStopped() const noexcept`
    - `[[nodiscard]] const std::atomic<bool>& stopped_flag() const noexcept`
- Produces in `src/runtime/sidecar_engine.hpp`:
  - `class SidecarEngine` with pure virtual control-plane methods: `kind()`, `RecoverOnOpen()`, `Stop()`, `ActiveCount()`, `WakeSync()`, `FlushAll()`, `CompactEligible(uint64_t safe_gc_ts, bool schedule_async)`, `MinDurableAppliedTs()`, `OnDdlOpsCommitted(std::span<const SidecarDdlOp> ops, uint64_t commit_ts)`, `ReclaimRetiredArtifact(uint64_t artifact_id)`.

- [ ] **Step 1: Add `SidecarKindName`, `RetiredSidecarArtifact`, `SidecarDdlAction`, and `SidecarDdlOp` to `src/common/base/index_enums.hpp`**

Keep `index_enums.hpp` strictly Tier 1 (`common/base/`, stdlib headers only). Add clear doc comments explaining that `SidecarDdlOp` and `RetiredSidecarArtifact` unify transactional sidecar DDL delivery and deferred drop reclamation without coupling `txn/` or `runtime/` to `catalog/`.

- [ ] **Step 2: Create `src/runtime/sidecar_sync_driver.{hpp,cpp}` and `src/runtime/sidecar_engine.hpp`**

1. Implement `SidecarSyncDriver` using the exact total-order `seq_cst` Dekker handshake (`sync_requested_.store(true, seq_cst)` → `!sync_scheduled_.exchange(true, seq_cst)` → `RunSyncLoop()` drain + `sync_scheduled_.store(false, seq_cst)` + re-check `sync_requested_` and re-claim `sync_scheduled_` in-loop).
2. Implement `ScheduleCompactionIfIdle` with coalesced `compaction_scheduled_.exchange(true, seq_cst)` and RAII reset + `ExitBackgroundTask()`.
3. Implement `TrySubmitBackgroundTask` wrapping `TryEnterBackgroundTask()` + `scheduler_->TrySubmit(...)` + RAII `ExitBackgroundTask()` for ad-hoc background tasks (cold index reload).
4. Implement `StopAndDrain()` serializing `stopped_.store(true, release)` under `task_mu_` and waiting on `task_cv_` until `in_flight_tasks_ == 0`.
5. Register `src/runtime/sidecar_sync_driver.cpp` in `rocksql_storage` inside `CMakeLists.txt`.

- [ ] **Step 3: Write `tests/unit/sidecar_sync_driver_test.cpp` and register in `rocksql_storage_txn_tests`**

Test:
1. Coalesced `WakeSync()` + Dekker stress test (rapid multi-producer `WakeSync(true)` against slow `sync_fn` verifying every final counter increment is observed — zero lost wakeups).
2. `WakeSync(false)` is a no-op; `WakeSync` after `StopAndDrain()` is a no-op.
3. `ScheduleCompactionIfIdle()` coalesces concurrent compaction requests while one is in-flight, and permits scheduling again after completion.
4. `TrySubmitBackgroundTask()` runs on the requested tier and blocks `StopAndDrain()` until all in-flight tasks finish; submissions after `StopAndDrain()` return `false`.

- [ ] **Step 4: Build & Verify Task 1**

Run:
```bash
clang-format -i src/common/base/index_enums.hpp src/runtime/sidecar_sync_driver.hpp src/runtime/sidecar_sync_driver.cpp src/runtime/sidecar_engine.hpp tests/unit/sidecar_sync_driver_test.cpp
python3 scripts/check_layer_deps.py
cmake --build build --target rocksql_storage_txn_tests format-check -j
./build/rocksql_storage_txn_tests --gtest_filter="SidecarSyncDriverTest.*"
```
Expected: `check_layer_deps.py` PASS (0 SCCs, `src/runtime/` firewall clean), zero warnings, `SidecarSyncDriverTest.*` 100% PASS.

- [ ] **Step 5: Commit Task 1**

```bash
git add CMakeLists.txt src/common/base/index_enums.hpp src/runtime/sidecar_sync_driver.hpp src/runtime/sidecar_sync_driver.cpp src/runtime/sidecar_engine.hpp tests/unit/sidecar_sync_driver_test.cpp
git commit -m "feat(runtime): add SidecarSyncDriver, SidecarEngine interface, and shared sidecar DDL PODs"
```

---

### Task 2: Unify Transactional DDL Journal & Deferred Drop Queue Across `txn/`, `catalog/`, and `ddl/`

**Files:**
- Modify:
  - `src/txn/txn_ddl_journal.hpp`, `src/txn/txn_manager.hpp`, `src/txn/txn_manager.cpp`, `src/txn/txn_commit_barrier.cpp`
  - `src/catalog/catalog_types.hpp`, `src/catalog/deferred_drop_queue.hpp`, `src/catalog/deferred_drop_queue.cpp`
  - `src/catalog/catalog.hpp`, `src/catalog/catalog.cpp`, `src/catalog/catalog_store.hpp`, `src/catalog/catalog_store.cpp`, `src/catalog/catalog_codec.cpp`
  - `src/catalog/catalog_ddl_commit.cpp`, `src/catalog/catalog_ddl_index_seq.cpp`, `src/catalog/catalog_ddl_table.cpp`
  - `src/ddl/alter_table_columns.cpp`, `src/ddl/alter_table_rewrite.cpp`, `src/ddl/alter_table_executor.cpp`
  - `src/server/database.cpp` (interim bridge updating `SetPostCommitSidecarDdlCallback` & `SetSidecarDropCallback` until Task 4 introduces `SidecarCoordinator`)
  - `tests/unit/catalog_test.cpp`

**Interfaces:**
- `TxnDdlJournal`:
  - `DeferredDropOp`: replaces 3 `*_ids` vectors with `std::vector<RetiredSidecarArtifact> retired_sidecars;`.
  - Replaces `ColumnarReplicaDdlOp` / `VectorIndexDdlOp` / `TextIndexDdlOp` + 3 `Record*Op` + 3 getters + 3 savepoint watermarks with `std::vector<SidecarDdlOp> sidecar_ops_`, `RecordSidecarOp(SidecarDdlOp)`, `sidecar_ops()`, and single `sidecar_ops_len` savepoint watermark.
  - Replaces `RecordDeferredColumnarDrop` with `RecordDeferredSidecarDrop(SidecarKind, uint64_t)`.
- `TxnManager`:
  - Replaces 3 `SetPostCommit*DdlCallback` methods with ONE `SetPostCommitSidecarDdlCallback(PostCommitSidecarDdlCallback cb)` (`std::function<void(const std::vector<SidecarDdlOp>&, uint64_t)>`).
- `DeferredDropQueue` & `Catalog`:
  - `TableOverlayMutationFlags`, `DeferredDropEntry`, `ReclaimedDropResult` replace 3 `*_ids` vectors with `std::vector<RetiredSidecarArtifact> retired_sidecars;`.
  - Replaces 3 `Set*DropCallback` methods with ONE `SetSidecarDropCallback(std::function<void(SidecarKind, uint64_t)>)`.
  - Replaces `MaxColumnarReplicaId()` / `MaxVectorArtifactId()` / `MaxTextArtifactId()` with `MaxRetiredArtifactId(std::optional<SidecarKind> kind = std::nullopt)`.

- [ ] **Step 1: Unify `TxnDdlJournal`, `TxnManager`, and `txn_commit_barrier.cpp`**

1. Update `TxnDdlJournal` (`src/txn/txn_ddl_journal.hpp`) to store `std::vector<SidecarDdlOp> sidecar_ops_` and `DeferredDropOp::retired_sidecars`.
2. Update `txn_commit_barrier.cpp` lines 837–913 to compute `replica_transitions`, `vector_preservation`, and `text_preservation` in ONE loop over `journal.sidecar_ops()`, and lines 1283–1315 to invoke the single `post_commit_sidecar_ddl_cb_(journal.sidecar_ops(), commit_ts)`.
3. Update `TxnManager` (`src/txn/txn_manager.{hpp,cpp}`) to hold ONE `post_commit_sidecar_ddl_cb_`.

- [ ] **Step 2: Unify `catalog_types.hpp`, `DeferredDropQueue`, `Catalog`, `CatalogStore`, `CatalogCodec`, and DDL callers**

1. Replace the 3 retired-ID vectors on `TableOverlayMutationFlags`, `DeferredDropEntry`, and `ReclaimedDropResult` with `std::vector<RetiredSidecarArtifact> retired_sidecars;`.
2. Update `CatalogCodec::SerializeDeferredDropProto` / `DeserializeDeferredDropProto` to map `entry.retired_sidecars` ↔ `doc.{columnar_replica_ids,vector_artifact_ids,text_artifact_ids}` (100% `catalog.proto` wire-compatible), rejecting `artifact_id == 0` and empty entries.
3. Update `DeferredDropQueue` (`StageDeferredDrop`, `SetSidecarDropCallback`, `Reclaim`, `MaxRetiredArtifactId`) and pass through `Catalog` / `CatalogStore::LoadFromDisk()`.
4. Update `catalog_ddl_commit.cpp` (deduplicate & sort `merged_retired_sidecars` by `(kind, artifact_id)`), `catalog_ddl_index_seq.cpp`, `catalog_ddl_table.cpp`, `alter_table_columns.cpp`, `alter_table_rewrite.cpp`, `alter_table_executor.cpp`, and `database.cpp` (wiring the single `SetSidecarDropCallback` and `SetPostCommitSidecarDdlCallback`).
5. Update `tests/unit/catalog_test.cpp` and add a test covering `DeferredDropEntry` Protobuf round-trip & `Reclaim` callback dispatch across all three `SidecarKind`s (`COLUMNAR_REPLICA`, `VECTOR_INDEX`, `TEXT_INDEX`) plus `MaxRetiredArtifactId(kind)`.

- [ ] **Step 3: Build & Verify Task 2**

Run:
```bash
clang-format -i <modified files>
python3 scripts/check_layer_deps.py
cmake --build build -j
cmake --build build --target format-check
./build/rocksql_storage_txn_tests --gtest_filter="Catalog*:*Txn*:IndexAmTest.*"
./build/rocksql_engine_unit_tests --gtest_filter="CatalogTest.*"
./build/rocksql_integration_tests --gtest_filter="ColumnarReplicaIntegrationTest.*:VectorSearchIntegrationTest.*:Bm25HybridIntegrationTest.*:TrigramIndexIntegrationTest.*:AlterTruncateCtasFkTest.*"
```
Expected: zero `src/` warnings, `format-check` PASS, 100% test pass.

- [ ] **Step 4: Commit Task 2**

```bash
git add src/txn/ src/catalog/ src/ddl/ src/server/database.cpp tests/unit/catalog_test.cpp
git commit -m "refactor(txn,catalog): unify sidecar DDL ops and deferred drops on SidecarDdlOp and RetiredSidecarArtifact"
```

---

### Task 3: Adopt `SidecarSyncDriver` & `SidecarEngine` in `ColumnarManager`, `VectorIndexManager`, and `TextIndexManager`

**Files:**
- Modify:
  - `src/columnar/columnar_manager.hpp`, `src/columnar/columnar_manager.cpp`
  - `src/vector_index/vector_index_manager.hpp`, `src/vector_index/vector_index_manager.cpp`
  - `src/text_index/text_index_manager.hpp`, `src/text_index/text_index_manager.cpp`
  - `src/server/database.cpp` (delegate post-commit DDL callback directly to each manager's `OnDdlOpsCommitted`)

**Interfaces:**
- `ColumnarManager : public SidecarEngine`
  - Embeds `SidecarSyncDriver sync_driver_` (passing `sync_fair_key_`, `compaction_fair_key_`, `[this]() { RunSyncPass(); }`, `[this](uint64_t ts) { RunCompactionPass(ts); }`).
  - Implements `kind() -> COLUMNAR_REPLICA`, `ActiveCount()`, `FlushAll()`, `CompactEligible()`, `OnDdlOpsCommitted(ops, commit_ts)` (owning the multi-DDL per-table coalescing previously living in `database.cpp`), `ReclaimRetiredArtifact(id)`.
  - Preserves existing typed methods (`ActiveReplicaCount()`, `FlushAllReplicas()`, `CompactEligibleReplicas()`, `ReclaimRetiredReplicaDir()`) as thin inline forwarders or aliases so existing callers/tests keep compiling cleanly.
- `VectorIndexManager : public SidecarEngine`
  - Embeds `SidecarSyncDriver sync_driver_` (also using `sync_driver_.TrySubmitBackgroundTask` for `TriggerReloadIfEvicted`!).
  - Implements `kind() -> VECTOR_INDEX`, `ActiveCount()`, `FlushAll()`, `CompactEligible()`, `OnDdlOpsCommitted(ops, commit_ts)`, `ReclaimRetiredArtifact(id)`.
- `TextIndexManager : public SidecarEngine`
  - Embeds `SidecarSyncDriver sync_driver_` (also using `sync_driver_.TrySubmitBackgroundTask` for `TriggerReloadIfEvicted`!).
  - Implements `kind() -> TEXT_INDEX`, `ActiveCount()`, `FlushAll()`, `CompactEligible()`, `OnDdlOpsCommitted(ops, commit_ts)`, `ReclaimRetiredArtifact(id)`.

- [ ] **Step 1: Migrate `ColumnarManager` to `SidecarEngine` + `SidecarSyncDriver`**

Remove `stopped_`, `sync_scheduled_`, `sync_wake_requested_`, `compaction_scheduled_`, `task_mu_`, `task_cv_`, `in_flight_tasks_`, `TryEnterBackgroundTask`, `ExitBackgroundTask`, and raw Dekker loop from `ColumnarManager`. Replace with `sync_driver_` (passing `&sync_driver_.stopped_flag()` to `ApplyEvents`). Implement `OnDdlOpsCommitted` with the exact multi-DDL per-table coalescing + preserved-replica `SyncTableNow` / `AdvanceVisibleTs(commit_ts)` logic moved out of `database.cpp`.

- [ ] **Step 2: Migrate `VectorIndexManager` and `TextIndexManager` to `SidecarEngine` + `SidecarSyncDriver`**

Remove the duplicated `stopped_`, `sync_scheduled_`, `sync_requested_`, `compaction_scheduled_`, `task_mu_`, `task_cv_`, `in_flight_tasks_`, `TryEnterBackgroundTask`, `ExitBackgroundTask`, and raw Dekker sync/compaction/reload task-guard boilerplate from both managers. Route `TriggerReloadIfEvicted` through `sync_driver_.TrySubmitBackgroundTask(WorkloadTier::L1_INTERACTIVE, ..., reload_fair_key_)`. Implement `OnDdlOpsCommitted` handling `DROP_TABLE`, `DROP_INDEX`, and `ACTIVATE_OR_REFRESH`.

- [ ] **Step 3: Build & Verify Task 3**

Run:
```bash
clang-format -i src/columnar/columnar_manager.* src/vector_index/vector_index_manager.* src/text_index/text_index_manager.* src/server/database.cpp
python3 scripts/check_layer_deps.py
cmake --build build -j
cmake --build build --target format-check
./build/rocksql_engine_unit_tests --gtest_filter="ColumnarManagerTest.*"
./build/rocksql_integration_tests --gtest_filter="ColumnarReplicaIntegrationTest.*:ColumnarDdlTest.*:VectorSearchIntegrationTest.*:Bm25HybridIntegrationTest.*:TrigramIndexIntegrationTest.*:SigkillCrashRecoveryTest.*"
```
Expected: zero `src/` warnings, `check_layer_deps.py` PASS (Rules 3c/3d/3e intact), 100% test pass.

- [ ] **Step 4: Commit Task 3**

```bash
git add src/columnar/ src/vector_index/ src/text_index/ src/server/database.cpp
git commit -m "refactor(sidecars): adopt SidecarSyncDriver and SidecarEngine across columnar, vector, and text managers"
```

---

### Task 4: Introduce `SidecarCoordinator`, Embed `EngineServices` in `DdlContext`, Unify `ddl_executor` Prebuild & Firewall Rule 3g + Full Green Gate

**Files:**
- Create: `src/server/sidecar_coordinator.hpp`, `src/server/sidecar_coordinator.cpp`
- Modify:
  - `CMakeLists.txt` (`rocksql_server`)
  - `src/ddl/ddl_context.hpp`, `src/ddl/ddl_executor.cpp`, `src/ddl/alter_table_executor.cpp`, `src/ddl/alter_table_columns.cpp`, `src/ddl/alter_table_rewrite.cpp`, `src/ddl/alter_table_constraints.cpp` (update `ctx.catalog` etc. → `ctx.services.catalog` or minimal clean accessors)
  - `src/server/database.hpp`, `src/server/database.cpp`, `src/server/session_utility.cpp`
  - `scripts/check_layer_deps.py`

**Interfaces:**
- `SidecarCoordinator` (`src/server/sidecar_coordinator.{hpp,cpp}`):
  - Holds non-owning pointers to registered `SidecarEngine*` in deterministic order (`[COLUMNAR_REPLICA, VECTOR_INDEX, TEXT_INDEX]`) plus typed manager pointers (`ColumnarManager*`, `VectorIndexManager*`, `TextIndexManager*`) and `Catalog*` / `TxnManager*` for prebuilt activation.
  - Exposes:
    - `Status RecoverAllOnOpen()`
    - `void StopAll() noexcept`
    - `void FlushAllBestEffort(std::string_view context) noexcept`
    - `void WakeAllSync() noexcept`
    - `void MaintainForGc(uint64_t oldest_active_read_ts, bool is_explicit_vacuum, std::string_view trigger) noexcept`
    - `uint64_t MinDurableAppliedTs() const noexcept`
    - `void DispatchPostCommitDdl(const std::vector<SidecarDdlOp>& ops, uint64_t commit_ts)`
    - `void ReclaimRetiredArtifact(SidecarKind kind, uint64_t artifact_id) noexcept`
    - `void ActivatePrebuiltBackfill(ddl::PrebuiltSidecarBackfill& pb)`
- `ddl::DdlContext` (`src/ddl/ddl_context.hpp`):
  - Embeds `EngineServices services;` directly instead of re-declaring the 11 raw service pointers (`catalog`, `columnar_manager`, `vector_index_manager`, `text_index_manager`, `memory_pool`, `spill_engine`, `scheduler`, `session_registry`, `activity`, `seq_state`, `notify_state`).
  - Retires `ddl::SidecarBackfillKind` (uses `rocksql::SidecarKind`) and legacy `using PrebuiltColumnarBackfill = PrebuiltSidecarBackfill;`.
  - Renames `DdlResult::prebuilt_columnar_backfill` → `DdlResult::prebuilt_sidecar_backfill`.

- [ ] **Step 1: Create `src/server/sidecar_coordinator.{hpp,cpp}` and wire into `Database` & `Session::ExecuteDdl`**

1. Implement `SidecarCoordinator` and add `src/server/sidecar_coordinator.cpp` to `rocksql_server` in `CMakeLists.txt`.
2. In `Database`: own `std::unique_ptr<SidecarCoordinator> sidecar_coordinator_;`, expose `SidecarCoordinator* sidecar_coordinator() const noexcept`, and replace all 3× loops in `Database::Open`, `~Database`, `RunVacuumBody`, `PostCommitMutationCallback`, `PostCommitSidecarDdlCallback`, and `DeferredDropQueue::SetSidecarDropCallback` with single `sidecar_coordinator_->...` calls (keeping `Database::columnar_manager()`, `vector_index_manager()`, `text_index_manager()`, `FlushColumnarReplicas()`, `FlushVectorIndexes()`, `FlushTextIndexes()` intact).
3. In `Session::ExecuteDdl` (`src/server/session_utility.cpp`): replace the 95-line 3-way `prebuilt_columnar_backfill` activation block with `db_->sidecar_coordinator()->ActivatePrebuiltBackfill(*ddl_res.prebuilt_sidecar_backfill)`.

- [ ] **Step 2: Embed `EngineServices` in `DdlContext` & collapse duplicated prebuild blocks in `ddl_executor.cpp`**

1. Refactor `ddl::DdlContext` and `BuildDdlExecContext` (`src/ddl/ddl_context.hpp`) to embed `EngineServices services;`, retire `ddl::SidecarBackfillKind` and `PrebuiltColumnarBackfill`, and rename `prebuilt_columnar_backfill` → `prebuilt_sidecar_backfill`.
2. Update `src/ddl/*.cpp` and `src/server/session_utility.cpp` (`Session::BuildDdlContext`) to populate/read `ctx.services.*`.
3. In `src/ddl/ddl_executor.cpp`: extract a single internal `ExecuteOnlineSidecarCreateIndex(...)` helper handling both `SidecarKind::VECTOR_INDEX` (`HNSW`) and `SidecarKind::TEXT_INDEX` (`BM25`/`TRIGRAM`) online prebuild (`Subscribe` → `BackfillTxnGuard` → `PrebuildIndexSnapshotToDir` → `PrebuiltSidecarBackfill` → `CreateIndexInTxn`), eliminating ~110 lines of copy-pasted boilerplate while preserving exact audit log events and SQLSTATEs.

- [ ] **Step 3: Add Rule 3g Sidecar Lifecycle Unification Guard to `scripts/check_layer_deps.py`**

Add Rule 3g asserting zero remaining legacy triplicated sidecar symbols across `src/`:
- `RecordColumnarReplicaOp`, `RecordVectorIndexOp`, `RecordTextIndexOp`
- `SetPostCommitColumnarDdlCallback`, `SetPostCommitVectorDdlCallback`, `SetPostCommitTextDdlCallback`
- `SetColumnarDropCallback`, `SetVectorIndexDropCallback`, `SetTextIndexDropCallback`
- `SidecarBackfillKind`, `PrebuiltColumnarBackfill`, `prebuilt_columnar_backfill`

- [ ] **Step 4: Run Full Phase 4 Green Gate**

Run:
```bash
clang-format -i <modified files>
python3 scripts/check_layer_deps.py
cmake --build build -j
cmake --build build --target format-check
ctest --test-dir build --output-on-failure -LE e2e -j 4
```
Expected:
- `check_layer_deps.py` passes with 0 errors, **0 SCCs**, 0 `dynamic_cast`, and Rule 3g `[OK]`.
- Zero `src/` compiler warnings across all targets.
- `format-check` passes with 0 diffs.
- `ctest --test-dir build --output-on-failure -LE e2e -j 4` passes **100%** (all 1,363+ tests including new `SidecarSyncDriverTest.*`).

- [ ] **Step 5: Commit Task 4**

```bash
git add CMakeLists.txt src/ddl/ src/server/ scripts/check_layer_deps.py
git commit -m "refactor(server,ddl): add SidecarCoordinator, embed EngineServices in DdlContext, and unify online index prebuild"
```
