# Phase 8 Stage 8.1: Hierarchical `MemoryPool`, Unified `SpillEngine`, RocksDB I/O Isolation & HTAP Governance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace RockSQL's flat `MemoryManager`, duplicate `TempBlockManager`/`txn/spill_store` spill engines, periodic full-DB exclusive GC compaction, and cache-polluting scans with a unified hierarchical `MemoryPool`, a quota- and rate-limited `SpillEngine`, rate-limited RocksDB I/O + two-mode smart GC, universal `ScanReadOptions` cache isolation, safe out-of-the-box CLI defaults, and live SQL observability views — with zero legacy dual paths surviving.

**Architecture:** Clean-slate replacement across 14 acyclic CMake static libraries (`0` SCCs): `RootMemoryPool` -> `{oltp_pool, olap_pool, non_spillable_pool, txn_write_pool, columnar_cache_pool}` enforces a single atomic global ceiling, thread-safe `QueryMemoryPool::ReparentToOlap()`, RAII `TrackedByteBuffer`/`TrackedReservation`, and throttled elastic `RocksEngine::SetBlockCacheCapacity()`. `SpillEngine` (in `src/common/io/`) unifies Pin/Unpin blocks (O(1) per-pool intrusive LRU + zero-copy move-out eviction), framed `SpillStream`s, and migrated `SortedSpillFile`/`UndoSpillLog` under one live `temp_file_limit` (`53100`) and token-bucket write throttle. `RocksEngine` adds `NewGenericRateLimiter`, high-priority index/filter cache (`0.25`), `WriteBufferManager(allow_stall=true)`, per-CF memtables, `FixedPrefixTransform(6/9)`, and non-exclusive targeted drop compaction.

**Tech Stack:** C++20, CMake + Ninja + vcpkg, RocksDB (4-CF UDT), LZ4, Zstd, XXH3, `ankerl::unordered_dense`, CLI11, GoogleTest, pytest E2E, `ASan+UBSan`, `TSan`.

**Spec:** `docs/superpowers/specs/2026-12-08-p8-1-memory-pool-storage-io-isolation-design.md`

## Global Constraints

- **Zero Dual Paths (`A-G2`):** Delete `src/common/memory_manager.{hpp,cpp}`, `src/common/memory_accounting.hpp`, `src/common/io/temp_block_manager.{hpp,cpp}`, and `src/txn/spill_store.{hpp,cpp}` outright; no compatibility aliases or wrapper headers may remain.
- **Strictly Acyclic 14-Library CMake DAG (`D-G7`):** `0` cross-module SCCs; `RocksDB`, `lz4`, `zstd`, `protobuf`, `libpg-query`, `asio`, `CLI11` remain `PRIVATE` to their owning library; `python3 scripts/check_layer_deps.py` MUST pass including new Rule `3a`.
- **Zero Ambient Session `thread_local` (`A-G4`):** Never override global `operator new` or introduce `thread_local` memory-pool pointers.
- **Zero Compiler Warnings & Sanitizer Discipline (`A-G6`):** `0` warnings under `-Wall -Wextra -Wpedantic` across `default`, `asan-ubsan`, and `tsan` presets.
- **Embedded vs CLI Defaults:** `DbConfig{}` default constructor MUST keep `total_memory_budget_bytes = 0`, `max_query_memory_bytes = 0`, `idle_in_transaction_session_timeout_ms = 0`, `rocksdb_rate_limit_bytes_per_sec = 0`, and `temp_file_limit_bytes = 0` so embedded C++ tests remain deterministic. Standalone `rocksql-server` CLI applies safe defaults (`total_memory_budget = clamp(RAM/2, 512 MiB, 144 GiB)` when no explicit memory sub-knobs are passed, `idle_in_transaction_session_timeout = 300000 ms`, `rocksdb_rate_limit_bytes_per_sec = 100 MiB/s`, `temp_file_limit = 4 GiB`).
- **Budget Math (`total_memory_budget_bytes = B > 0`, clamped `[32 MiB, 144 GiB]`):** `10%` static headroom, `15%` WBM (`[4 MiB, 16 GiB]`), `75%` shared elastic pool (`min_oltp_block_cache = 25% B [1 MiB, 64 GiB]`, `max_block_cache = 50% B`, `max_query_memory = 50% B [4 MiB, 64 GiB]`, `oltp_shield = min(25% max_query_memory, 16 MiB)`). Spillable OLAP soft arbitration ceiling = `85%` of `olap_cap`.

## Review Focus

Five high-risk failure modes implied by the spec that could silently break production workloads if untested — each is pinned by an explicit test in its owning task:

1. **Eviction-vs-Pin Concurrent Race & Failed Disk Write Rollback:** Thread A calls `PinBlock(id)` while Thread B is mid-`EvictBlock(id)` (state `EVICTING`, `raw_data` moved out of `BlockEntry`), AND a spill write fails with `53100 disk_full` mid-eviction -> `PinBlock` must wait cleanly without UAF/empty span, and failed eviction must move `payload` back into `entry->raw_data`, restore `RESIDENT` + LRU, and leave `live_disk_bytes_` unchanged *(pinned in Task 2)*.
2. **Concurrent `QueryMemoryPool::ReparentToOlap()` During Active Parallel Worker Reservations/Releases:** Worker threads concurrently call `TryReserve`/`Release` on child `OperatorMemoryPool`s while an external thread invokes `ReparentToOlap()` -> tier counters (`oltp_bytes_`, `olap_bytes_`, `non_spillable_bytes_`) and `total_tracked_bytes_` must stay exact under TSan with zero underflow *(pinned in Task 1)*.
3. **Spill Trigger at Exact `olap_cap` Exhaustion (Zero Self-OOM):** When `total_tracked_bytes_` sits at `olap_cap`, a spilling operator opens a `SpillStream` (allocating 64 KiB `ForceReserve` write/compress scratch buffers) and `ParallelGatherState` attempts ring-buffer reservation -> spill MUST succeed to free RAM without throwing `53200`, and `ParallelGatherState` MUST degrade cleanly to serial 1-chunk execution rather than failing with `53200` *(pinned in Task 4)*.
4. **`FixedPrefixTransform` on Reverse Scans, `PrefixUpperBound`, and Cross-Prefix Recovery:** Running `ORDER BY pk DESC` (`ScanDirection::BACKWARD`), full-table `SeqScan` (`[0x01][tid][0x00]..[0x01][tid][0x01]`), full-index `IndexScan` (`[0x02][tid][iid]..[0x02][tid][iid+1]`), and `CatalogStore::LoadFromDisk()` on a multi-table/multi-index DB with `FixedPrefixTransform(6/9)` -> MUST return every row in exact forward and reverse order with zero skipped keys *(pinned in Task 5)*.
5. **CLI Sub-Knob Precedence vs Auto `RAM/2` Budget & Unconsumed Env-Var Rejection:** Starting `rocksql-server` with `--max-query-memory=64MiB` (no `--total-memory-budget`) must suppress the implicit `RAM/2` budget rather than rejecting the flag; passing invalid `ROCKSQL_IDLE_IN_TRANSACTION_TIMEOUT_MS=60s` or `ROCKSQL_PORT=99999` must fail startup instead of silently falling back to defaults *(pinned in Task 8)*.

---

## File Structure

- **Create:**
  - `src/common/memory_pool.hpp` / `src/common/memory_pool.cpp` — `RootMemoryPool`, `QueryMemoryPool`, `SpillableStageGroup`, `OperatorMemoryPool`, `TrackedByteBuffer`, `TrackedReservation`.
  - `src/common/io/spill_engine.hpp` / `src/common/io/spill_engine.cpp` — unified `SpillEngine` (disk quota `temp_file_limit`, token-bucket write rate limiter, O(1) per-pool intrusive LRU pin/unpin blocks, zero-copy eviction, `SpillStream`, `CleanupStaleSpillFiles`).
  - `src/common/io/sorted_spill_file.hpp` / `src/common/io/sorted_spill_file.cpp` — migrated `SortedSpillFile`, `SpillMergeCursor`, and `UndoSpillLog` wired into `SpillEngine*`.
  - `src/common/engine_telemetry.hpp` — POD snapshots (`MemoryPoolSnapshotRow`, `StorageStatsSnapshot`, `SpillStatsSnapshot`) and zero-cycle `EngineTelemetryProvider` interface.
  - `tests/unit/memory_pool_test.cpp` — unit tests for `MemoryPool` tree, reparenting, elastic cache hook, and `TrackedByteBuffer`.
  - `tests/unit/spill_engine_test.cpp` — unit tests for `SpillEngine`, O(1) LRU, eviction race/rollback, disk quota, write throttle, and `SortedSpillFile`/`UndoSpillLog`.
- **Delete (Task 3):**
  - `src/common/memory_manager.hpp`, `src/common/memory_manager.cpp`, `src/common/memory_accounting.hpp`
  - `src/common/io/temp_block_manager.hpp`, `src/common/io/temp_block_manager.cpp`
  - `src/txn/spill_store.hpp`, `src/txn/spill_store.cpp`
- **Modify:**
  - `CMakeLists.txt`, `scripts/check_layer_deps.py`
  - `src/common/config.hpp`, `src/storage/rocks_engine.{hpp,cpp}`, `src/txn/{txn,txn_manager,txn_write_buffer,txn_iterator,mvcc_gc}.{hpp,cpp}`
  - `src/catalog/{catalog,catalog_store,deferred_drop_queue,pg_catalog/live_tables}.{hpp,cpp}`
  - `src/runtime/{tuple_data_collection,hash_table}.{hpp,cpp}`, `src/planner/physical_plan.hpp`
  - `src/execution/{exec_context,pipeline,pipeline_builder,dag_scheduler,parallel_gather,runtime_filter,olap_admission_gate,fk_enforcer,spill_partition_set,spill_telemetry,tuple_utils,stats/stats_analyzer}.*`
  - `src/execution/operators/*` (caller migration + 9 blind spots + `ScanReadOptions`)
  - `src/ddl/{ddl_context.hpp,ddl_executor.cpp,alter_table_executor.cpp}`
  - `src/server/{database,cli_config,guc_registry,session,session_extended,session_streaming,resource_scheduler}.{hpp,cpp}`
  - `tests/{unit,integration,e2e}/*` (caller migration + new unit/integration/E2E tests)

---

### Task 1: Hierarchical `MemoryPool` Core (`src/common/memory_pool.{hpp,cpp}`)

**Files:**
- Create: `src/common/memory_pool.hpp`, `src/common/memory_pool.cpp`
- Modify: `CMakeLists.txt` (add `src/common/memory_pool.cpp` to `rocksql_common` and `tests/unit/memory_pool_test.cpp` to `rocksql_server_wire_tests`)
- Test: `tests/unit/memory_pool_test.cpp`

**Interfaces:**
- Consumes: `common/status.hpp` (`Status`, `SqlState::OUT_OF_MEMORY`)
- Produces (`src/common/memory_pool.hpp`):
  - `enum class MemoryClass : uint8_t { STANDARD = 0, OLTP_SHIELDED = 1 };`
  - `enum class MemoryPoolKind : uint8_t { ROOT, OLTP_SHIELDED, OLAP_SPILLABLE, NON_SPILLABLE, TXN_WRITE, COLUMNAR_CACHE, QUERY, OPERATOR };`
  - `struct ElasticCacheConfig { uint64_t min_cache_bytes = 0; uint64_t max_cache_bytes = 0; uint64_t shared_budget_bytes = 0; std::function<void(size_t)> resize_fn; };`
  - `struct MemoryPoolTierStats { MemoryPoolKind kind; const char* name; uint64_t used_bytes; uint64_t peak_bytes; uint64_t limit_bytes; };`
  - `class RootMemoryPool`:
    - `static constexpr uint64_t kMinArbitratedWorkMemBytes = 64ULL << 10;`
    - `static constexpr uint64_t kMaxOltpProtectedFloorBytes = 512ULL << 10;`
    - `static constexpr uint64_t kMaxOltpShieldReserveBytes = 16ULL << 20;`
    - `static constexpr uint64_t kOlapSpillSoftRatioNum = 85; static constexpr uint64_t kOlapSpillSoftRatioDen = 100;`
    - `explicit RootMemoryPool(uint64_t max_query_memory_bytes = 0, uint64_t oltp_shield_bytes = 0) noexcept;`
    - `void SetElasticCacheHook(ElasticCacheConfig cfg);`
    - `void ClearElasticCacheHook() noexcept;`
    - `[[nodiscard]] bool TryReserve(uint64_t bytes, MemoryClass cls, bool is_spillable) noexcept;`
    - `void ForceReserve(uint64_t bytes, MemoryPoolKind tier) noexcept;`
    - `void Release(uint64_t bytes, MemoryPoolKind tier) noexcept;`
    - `[[nodiscard]] uint64_t ComputeArbitratedBudget(uint64_t work_mem_bytes, uint64_t self_used_bytes, MemoryClass cls) const noexcept;`
    - `[[nodiscard]] bool WouldExceedLimit(uint64_t additional_bytes, MemoryClass cls) const noexcept;`
    - `[[nodiscard]] uint64_t TotalTrackedBytes() const noexcept;`
    - `[[nodiscard]] uint64_t QueryCurrentBytes() const noexcept;`
    - `[[nodiscard]] uint64_t OltpShieldedBytes() const noexcept;`
    - `[[nodiscard]] uint64_t OlapSpillableBytes() const noexcept;`
    - `[[nodiscard]] uint64_t NonSpillableBytes() const noexcept;`
    - `[[nodiscard]] uint64_t TxnWriteBytes() const noexcept;`
    - `[[nodiscard]] uint64_t ColumnarCacheBytes() const noexcept;`
    - `[[nodiscard]] uint64_t QueryPeakBytes() const noexcept;`
    - `[[nodiscard]] uint32_t ActiveSpillableGroups() const noexcept;`
    - `[[nodiscard]] uint64_t MaxQueryMemoryBytes() const noexcept;`
    - `[[nodiscard]] uint64_t OltpShieldBytes() const noexcept;`
    - `[[nodiscard]] uint64_t CurrentElasticCacheBytes() const noexcept;`
    - `[[nodiscard]] std::vector<MemoryPoolTierStats> SnapshotTiers() const;`
    - `void RegisterSpillableGroup() noexcept; void UnregisterSpillableGroup() noexcept;`
  - `struct SpillableStageGroup`: `explicit SpillableStageGroup(RootMemoryPool* root) noexcept; uint32_t ActiveMemberCount() const noexcept; void OnMemberActivate() noexcept; void OnMemberDeactivate() noexcept;`
  - `class QueryMemoryPool`:
    - `QueryMemoryPool(RootMemoryPool* root, MemoryClass initial_class) noexcept;`
    - `[[nodiscard]] MemoryClass mem_class() const noexcept;`
    - `void ReparentToOlap() noexcept;` (acquires unique `reparent_mu_`, moves `spillable_used_` + `non_spillable_used_` from `oltp_bytes_` to `olap_bytes_` / `non_spillable_bytes_` with `total_tracked_bytes_` unchanged, flips `mem_class_` to `STANDARD`)
  - `class OperatorMemoryPool`:
    - Constructors accepting either `(std::shared_ptr<QueryMemoryPool> query_pool, uint64_t work_mem_bytes, bool is_spillable = true, std::shared_ptr<SpillableStageGroup> stage_group = nullptr)` OR `(RootMemoryPool* root, uint64_t work_mem_bytes, bool is_spillable = true, MemoryClass cls = MemoryClass::STANDARD, std::shared_ptr<SpillableStageGroup> stage_group = nullptr)`
    - `[[nodiscard]] bool TryReserve(uint64_t bytes) noexcept;`
    - `[[nodiscard]] bool TryReserveNonSpillable(uint64_t bytes) noexcept;`
    - `void Reserve(uint64_t bytes) noexcept;` (unconditional `ForceReserve`)
    - `void Release(uint64_t bytes) noexcept;`
    - `void TransferTo(OperatorMemoryPool& dst, uint64_t bytes) noexcept;`
    - `[[nodiscard]] bool ShouldSpill(uint64_t additional_bytes = 0) const noexcept;`
    - `[[nodiscard]] uint64_t EffectiveWorkMemBytes() const noexcept;`
    - `[[nodiscard]] uint64_t UsedBytes() const noexcept;`
    - `[[nodiscard]] uint64_t PeakBytes() const noexcept;`
    - `void RecordSpill(uint64_t raw_bytes, uint64_t disk_bytes, uint32_t runs = 1) noexcept;`
    - `[[nodiscard]] uint32_t SpillCount() const noexcept;` `SpilledBytesRaw()`, `SpilledBytesDisk()`, `Root()`, `QueryPool()`, `MemClass()`, `IsSpillable()`, `WorkMemBytes()`.
  - `class TrackedByteBuffer`: RAII `uint8_t[]` owned buffer backed by `OperatorMemoryPool*` with `Status Reserve(size_t n, bool force = false)`, `Status Resize(size_t n, bool force = false)`, `void ShrinkToFit(size_t max_keep = 0) noexcept`, `void Reset() noexcept`, `uint8_t* data()`, `size_t size()`, `size_t capacity()`.
  - `class TrackedReservation`: RAII move-only reservation guard (`Status TryAdd(uint64_t bytes)`, `void ForceAdd(uint64_t bytes)`, `void Release(uint64_t bytes)`, `void Reset() noexcept`, releases residual on destruction).

- [ ] **Step 1: Write failing unit tests in `tests/unit/memory_pool_test.cpp`**

Tests to include:
- `MemoryPoolTest.UnifiedCeilingPreventsNonSpillableOvershoot`: `RootMemoryPool(4 MiB, 1 MiB)` -> `olap_cap = 3 MiB`. Reserve `2 MiB` OLAP spillable; OLAP non-spillable `TryReserveNonSpillable(1.5 MiB)` MUST return `false` (`TotalTrackedBytes() <= 3 MiB`); `TryReserveNonSpillable(512 KiB)` succeeds.
- `MemoryPoolTest.OltpShieldedGetsFullShieldReserve`: Fill OLAP to `3 MiB` (`olap_cap`); two concurrent `OLTP_SHIELDED` non-spillable pools reserve `400 KiB` + `400 KiB` (total `800 KiB <= 1 MiB` shield) -> BOTH MUST succeed (unlike prior 64 KiB bug); a third `400 KiB` OLTP reservation fails cleanly.
- `MemoryPoolTest.OlapSpillSoftCushion85Percent`: With `olap_cap = 2 MiB`, `ComputeArbitratedBudget(4 MiB, 0, STANDARD)` returns `<= 85%` of `olap_cap` (`1740 KiB`), leaving `15%` cushion for small non-spillable OLAP buffers.
- `MemoryPoolTest.ConcurrentReparentToOlapZeroDrift`: Spawn 4 worker threads rapidly doing `TryReserve`/`Release` on child `OperatorMemoryPool`s (both spillable and non-spillable) attached to one `QueryMemoryPool(root, OLTP_SHIELDED)` while main thread calls `ReparentToOlap()`. After all workers exit and destroy pools, assert `root.TotalTrackedBytes() == 0`, `root.OltpShieldedBytes() == 0`, `root.OlapSpillableBytes() == 0`, `root.NonSpillableBytes() == 0`.
- `MemoryPoolTest.ElasticCacheHookHysteresisAndBounds`: Configure `ElasticCacheConfig{min = 16 MiB, max = 32 MiB, shared = 48 MiB}`; verify small `< 4 MiB` reservation does not thrash callback; large `20 MiB` reservation after throttle interval shrinks target to `28 MiB`, `32 MiB` shrinks to `min = 16 MiB`, release expands back to `32 MiB`.
- `MemoryPoolTest.TrackedByteBufferAndReservationRaii`: Verify `Resize` bills exact capacity, returns `53200` on cap overflow without leaking prior bytes, `ShrinkToFit` releases delta, and destructor releases remaining bytes to `0`.

- [ ] **Step 2: Register `tests/unit/memory_pool_test.cpp` in `CMakeLists.txt` and verify compilation fails**

Run: `cmake --build --preset default --target rocksql_server_wire_tests`
Expected: FAIL because `common/memory_pool.hpp` does not exist yet.

- [ ] **Step 3: Implement `src/common/memory_pool.hpp` and `src/common/memory_pool.cpp`**

Implement `RootMemoryPool`, `SpillableStageGroup`, `QueryMemoryPool`, `OperatorMemoryPool`, `TrackedByteBuffer`, and `TrackedReservation` matching the Interfaces block and Spec §3.1. Use a single `alignas(64) std::atomic<uint64_t> total_tracked_bytes_` CAS loop for cap enforcement, `std::shared_mutex reparent_mu_` inside `QueryMemoryPool`, and `std::atomic_flag adjust_lock_` + `100ms` monotonic throttle (`>= max(4 MiB, max_cache / 32)` hysteresis) for `MaybeAdjustElasticCache()`. Add `src/common/memory_pool.cpp` to `rocksql_common` in `CMakeLists.txt`.

- [ ] **Step 4: Build and run `MemoryPoolTest` under default and TSan presets**

Run:
```bash
cmake --build --preset default --target rocksql_server_wire_tests && ./build/rocksql_server_wire_tests --gtest_filter="MemoryPoolTest.*"
cmake --build --preset tsan --target rocksql_server_wire_tests && ./build-tsan/rocksql_server_wire_tests --gtest_filter="MemoryPoolTest.*"
```
Expected: All 6 tests PASS with 0 warnings and 0 TSan findings.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/common/memory_pool.hpp src/common/memory_pool.cpp tests/unit/memory_pool_test.cpp
git commit -m "feat(common): add hierarchical RootMemoryPool, QueryMemoryPool, and TrackedByteBuffer"
```

---

### Task 2: Unified `SpillEngine`, `SpillStream`, `SortedSpillFile` & `UndoSpillLog` (`src/common/io/`)

**Files:**
- Create: `src/common/io/spill_engine.hpp`, `src/common/io/spill_engine.cpp`, `src/common/io/sorted_spill_file.hpp`, `src/common/io/sorted_spill_file.cpp`
- Modify: `CMakeLists.txt` (add `spill_engine.cpp` & `sorted_spill_file.cpp` to `rocksql_common`; add `tests/unit/spill_engine_test.cpp` to `rocksql_storage_txn_tests`)
- Test: `tests/unit/spill_engine_test.cpp`

**Interfaces:**
- Consumes: `common/memory_pool.hpp` (`OperatorMemoryPool`, `TrackedByteBuffer`), `common/status.hpp` (`SqlState::DISK_FULL`), `storage/scan_options.hpp` (`ScanDirection`)
- Produces (`src/common/io/spill_engine.hpp`):
  - `enum class SpillCompressionCodec : uint8_t { NONE = 0, LZ4 = 1, ZSTD = 2 };`
  - `SpillCompressionCodecName(...)`, `ParseSpillCompressionCodec(...)`, `CleanupStaleSpillFiles(const std::string& spill_dir)`
  - `struct SpillEngineConfig { std::string spill_dir; uint64_t max_disk_bytes = 0; uint64_t max_write_bytes_per_sec = 0; };`
  - `struct SpillEngineStats { uint64_t active_blocks; uint64_t resident_blocks; uint64_t pinned_blocks; uint64_t resident_bytes; uint64_t live_disk_bytes; uint64_t max_disk_bytes; uint64_t total_spilled_bytes_disk; uint64_t total_spilled_bytes_raw; uint64_t eviction_count; uint64_t reload_count; uint64_t active_stream_files; uint64_t active_sorted_files; uint64_t write_rate_limit_bps; };`
  - `using SpillBlockId = uint64_t; inline constexpr SpillBlockId kInvalidSpillBlockId = 0;`
  - `class PinnedBlockGuard`, `class SpillBlockHandle`
  - `class SpillEngine`:
    - `explicit SpillEngine(SpillEngineConfig cfg);` / `explicit SpillEngine(std::string spill_dir);`
    - `[[nodiscard]] Result<SpillBlockId> CreateBlock(std::vector<uint8_t> raw_bytes, OperatorMemoryPool* pool = nullptr, SpillCompressionCodec codec = SpillCompressionCodec::LZ4);`
    - `[[nodiscard]] Result<PinnedBlockGuard> PinBlock(SpillBlockId id);`
    - `[[nodiscard]] Status EvictBlock(SpillBlockId id);`
    - `void DestroyBlock(SpillBlockId id) noexcept;`
    - `[[nodiscard]] Status TryReserveDiskBytes(uint64_t bytes) noexcept;` (returns `SqlState::DISK_FULL` / `53100` on cap overflow)
    - `void ReleaseDiskBytes(uint64_t bytes) noexcept;`
    - `void ThrottleWrite(uint64_t bytes, const std::atomic<bool>* cancel_flag = nullptr) noexcept;`
    - `void OnStreamFileOpened() noexcept; void OnStreamFileClosed() noexcept; void OnSortedFileOpened() noexcept; void OnSortedFileClosed() noexcept; void RecordSpillWrite(uint64_t disk_bytes, uint64_t raw_bytes) noexcept;`
    - `[[nodiscard]] SpillEngineStats GetStats() const noexcept;`
  - `class SpillStream` (9-byte framed `NONE`/`LZ4`/`ZSTD`, `NewReader()`, `NewRangeReader()`, `CurrentWriteOffset()`, `RecordCount()`, `SpilledBytesDisk()`, `SpilledBytesRaw()`, `Reset()`): accepts `SpillEngine* engine`, `OperatorMemoryPool* mem_pool`, `SpillCompressionCodec codec`; backs 64 KiB write/compress/read scratch buffers with `TrackedByteBuffer` (`force = true`), and calls `TryReserveDiskBytes`/`ReleaseDiskBytes`/`ThrottleWrite` on `engine`.
- Produces (`src/common/io/sorted_spill_file.hpp`):
  - `class SortedSpillFile` (migrated from `txn/spill_store.hpp`'s `SortedSpillStore`, constructor accepts `SpillEngine* engine = nullptr` in addition to `spill_dir`, calling `TryReserveDiskBytes`/`ReleaseDiskBytes`/`ThrottleWrite`/`OnSortedFileOpened`/`Closed` on every `AppendSortedRun`, `CompactRuns`, `Reset`, and destructor)
  - `class SpillMergeCursor`
  - `class UndoSpillLog` (accepts `SpillEngine* engine = nullptr`, updates `TryReserveDiskBytes` on `PushChunk` and `ReleaseDiskBytes` on `PopChunk`/`ftruncate`/`Reset`).

- [ ] **Step 1: Write failing unit tests in `tests/unit/spill_engine_test.cpp`**

Tests to include:
- `SpillEngineTest.PerPoolO1LruEvictsOldestUnpinnedAndTracksLiveDisk`: Create 5 blocks on `OperatorMemoryPool` with tight budget; verify oldest unpinned block evicts first, `GetStats().live_disk_bytes > 0`, and after `DestroyBlock` on all blocks `live_disk_bytes == 0` and `pool.UsedBytes() == 0`.
- `SpillEngineTest.ConcurrentPinVsZeroCopyEvictAndDiskFullRollback` *(Review Focus #1)*:
  - Subtest A (concurrency under TSan): Thread 1 repeatedly calls `EvictBlock(id)` while Thread 2 calls `PinBlock(id)` verifying exact byte payload and zero data races.
  - Subtest B (disk-full rollback): Configure `max_disk_bytes = 128 B`; create a 4 KiB resident block; call `EvictBlock(id)` -> MUST return `SqlState::DISK_FULL` (`53100`), leave `live_disk_bytes == 0`, and subsequent `PinBlock(id)` MUST still return the exact intact 4 KiB payload (proving `payload` was moved back on failure).
- `SpillEngineTest.UnifiedDiskQuotaAcrossBlocksStreamsAndSortedFiles`: Set `max_disk_bytes = 64 KiB`; write `SpillStream` + `SortedSpillFile` + `UndoSpillLog` until `53100` fires; `Reset()` all three and assert `GetStats().live_disk_bytes == 0` and `active_stream_files == 0 && active_sorted_files == 0`.
- `SpillEngineTest.SpillStreamScratchUsesForceReserveAndReleasesOnReset`: Fill `RootMemoryPool` to `olap_cap`; open `SpillStream` bound to an `OperatorMemoryPool` and append 256 KiB of records -> MUST succeed without `53200`, report non-zero scratch RAM while open, and return `pool.UsedBytes() == 0` after `Reset()`.
- `SpillEngineTest.WriteRateLimiterPacesBurst`: Set `max_write_bytes_per_sec = 512 KiB/s`; write `256 KiB` through `SpillStream` and assert elapsed wall time is `>= 100 ms` (confirming token-bucket throttling without stalling forever).
- `SpillEngineTest.SortedSpillFileAndUndoLogRoundTrip`: Verify 64 KiB sparse index `FindNewest`/`Contains`, K-way `SpillMergeCursor` (`FORWARD`/`BACKWARD`), `CompactRuns` releasing old file `live_disk_bytes`, and `UndoSpillLog::PopChunk` decrementing `live_disk_bytes`.

- [ ] **Step 2: Register `tests/unit/spill_engine_test.cpp` in `CMakeLists.txt` and verify compilation fails**

Run: `cmake --build --preset default --target rocksql_storage_txn_tests`
Expected: FAIL because `common/io/spill_engine.hpp` does not exist yet.

- [ ] **Step 3: Implement `spill_engine.{hpp,cpp}` and `sorted_spill_file.{hpp,cpp}`**

Implement per-pool `IntrusiveLruList`, `BlockState::{RESIDENT, EVICTING, EVICTED, LOADING}` + `state_cv_` zero-copy `std::move` eviction, `live_disk_bytes_` CAS quota, `rate_mu_` token-bucket throttle (`<= 10ms` slices), `SpillStream`, and migrated `SortedSpillFile`/`SpillMergeCursor`/`UndoSpillLog`. Register both `.cpp` files in `rocksql_common` (`CMakeLists.txt`).

- [ ] **Step 4: Build and run `SpillEngineTest` under default, ASan+UBSan, and TSan**

Run:
```bash
cmake --build --preset default --target rocksql_storage_txn_tests && ./build/rocksql_storage_txn_tests --gtest_filter="SpillEngineTest.*"
cmake --build --preset asan-ubsan --target rocksql_storage_txn_tests && ./build-asan/rocksql_storage_txn_tests --gtest_filter="SpillEngineTest.*"
cmake --build --preset tsan --target rocksql_storage_txn_tests && ./build-tsan/rocksql_storage_txn_tests --gtest_filter="SpillEngineTest.*"
```
Expected: All 6 tests PASS with 0 warnings and 0 sanitizer issues.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/common/io/spill_engine.hpp src/common/io/spill_engine.cpp src/common/io/sorted_spill_file.hpp src/common/io/sorted_spill_file.cpp tests/unit/spill_engine_test.cpp
git commit -m "feat(common): add unified SpillEngine and migrate SortedSpillFile/UndoSpillLog"
```

---

### Task 3: Clean-Slate Migration Off Legacy `MemoryManager`, `TempBlockManager` & `txn/spill_store` + Hard Deletions

**Files:**
- Delete: `src/common/memory_manager.{hpp,cpp}`, `src/common/memory_accounting.hpp`, `src/common/io/temp_block_manager.{hpp,cpp}`, `src/txn/spill_store.{hpp,cpp}`
- Modify: `CMakeLists.txt` (remove deleted `.cpp` files; replace `temp_block_manager_test.cpp`/`spill_store_test.cpp` references as needed)
- Modify: All callers across `src/txn/`, `src/runtime/`, `src/catalog/`, `src/planner/`, `src/execution/`, `src/ddl/`, `src/server/`, and `tests/{unit,integration}/` (the exact ~45 files inventoried in `common/memory_manager.hpp`, `common/io/temp_block_manager.hpp`, and `txn/spill_store.hpp`)

**Interfaces:**
- Consumes: Task 1 (`RootMemoryPool`, `QueryMemoryPool`, `OperatorMemoryPool`, `SpillableStageGroup`), Task 2 (`SpillEngine`, `SpillStream`, `SortedSpillFile`, `SpillMergeCursor`, `UndoSpillLog`)
- Produces:
  - `Database::memory_pool()` (`RootMemoryPool*`) and `Database::spill_engine()` (`SpillEngine*`)
  - `EngineServices::memory_pool` (`RootMemoryPool*`), `EngineServices::spill_engine` (`SpillEngine*`), `QueryState::query_memory_pool` (`std::shared_ptr<QueryMemoryPool>`)
  - `TxnManager` and `TxnWriteBuffer` bound directly to `RootMemoryPool*` (`MemoryPoolKind::TXN_WRITE`) and `SpillEngine*`, with `TxnWriteBuffer::EffectiveSpillThresholdBytes()` tightening when `root->TotalTrackedBytes() >= root->MaxQueryMemoryBytes() / 2` (using unified query + txn pressure).
  - `Portal` holding `std::shared_ptr<QueryMemoryPool>` + `OperatorMemoryPool` for `TakeChunks` ownership transfer.

- [ ] **Step 1: Migrate `src/txn/` (`txn_write_buffer`, `txn`, `txn_manager`, `txn_types.hpp`) onto `RootMemoryPool*` & `SpillEngine*` / `SortedSpillFile`**

Update `TxnWriteBuffer` to call `root_pool_->ForceReserve(delta, MemoryPoolKind::TXN_WRITE)` / `Release(delta, MemoryPoolKind::TXN_WRITE)` and `EffectiveSpillThresholdBytes()` to check `root_pool_->TotalTrackedBytes() >= cap / 2`. Pass `SpillEngine*` into `SortedSpillFile` and `UndoSpillLog`.

- [ ] **Step 2: Migrate `src/runtime/` (`tuple_data_collection`, `hash_table`), `src/catalog/catalog_store.cpp`, `src/planner/physical_plan.hpp`, `src/function/aggregate_function.hpp`, `src/ddl/`, and `src/execution/` onto `OperatorMemoryPool` / `SpillEngine` / `SpillStream` / `SortedSpillFile`**

In `PipelineBuilder::BuildExecutor()`, construct `exec_ctx->state.query_memory_pool = std::make_shared<QueryMemoryPool>(root, is_oltp_shielded ? MemoryClass::OLTP_SHIELDED : MemoryClass::STANDARD)` and pass it into operator `OperatorMemoryPool` constructors. Migrate `UpdatePlanBuffer` and `DmlTargetPkSet` includes from `txn/spill_store.hpp` to `common/io/sorted_spill_file.hpp`.

- [ ] **Step 3: Migrate `src/server/` (`database`, `session*`) and `tests/{unit,integration}/` (updating `memory_governance_test.cpp`, `temp_block_manager_test.cpp`, `spill_store_test.cpp`, `memory_governance_integration_test.cpp`, etc.)**

Replace `memory_manager_` / `temp_block_manager_` on `Database` with `memory_pool_` (`std::unique_ptr<RootMemoryPool>`) and `spill_engine_` (`std::unique_ptr<SpillEngine>`). Note: update tests expecting OLTP non-spillable bytes in `non_spillable_bytes` to assert `OltpShieldedBytes()` per Spec §3.1.

- [ ] **Step 4: Hard-delete the 7 legacy files and update `CMakeLists.txt`**

Delete `src/common/memory_manager.{hpp,cpp}`, `src/common/memory_accounting.hpp`, `src/common/io/temp_block_manager.{hpp,cpp}`, `src/txn/spill_store.{hpp,cpp}`. Verify `grep -rn "memory_manager\|memory_accounting\|temp_block_manager\|txn/spill_store" src/ tests/` returns 0 matches.

- [ ] **Step 5: Build all targets and run the full non-E2E test suite**

Run: `cmake --build --preset default && ctest --preset default --output-on-failure`
Expected: `0` warnings and `100%` of non-E2E tests PASS.

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "refactor: migrate engine to hierarchical MemoryPool and unified SpillEngine, deleting legacy managers"
```

---

### Task 4: Close All 9 Untracked Memory Blind Spots

**Files:**
- Modify: `src/execution/operators/nested_loop_join.cpp`, `src/execution/operators/join_operators.hpp`
- Modify: `src/execution/fk_enforcer.{hpp,cpp}`
- Modify: `src/execution/parallel_gather.cpp`, `src/execution/pipeline.hpp`
- Modify: `src/execution/operators/seq_scan.cpp`, `src/execution/operators/scan_operators.hpp`
- Modify: `src/execution/stats/stats_analyzer.cpp`
- Modify: `src/execution/operators/multi_index_scan.cpp`
- Modify: `src/execution/operators/hash_join_spill.cpp`, `src/execution/operators/hash_join_internal.hpp`
- Modify: `src/execution/operators/index_scan.cpp`
- Test: `tests/unit/memory_governance_test.cpp`, `tests/integration/memory_governance_integration_test.cpp`

**Interfaces:**
- Consumes: Task 1 (`OperatorMemoryPool`, `TrackedByteBuffer`, `TrackedReservation`), Task 2 (`SpillEngine`, `SpillStream`, `SortedSpillFile`), Task 3 (`ExecContext` pools)
- Produces: Zero untracked growth across all 9 operators/subsystems listed in Spec §3.1 table.

- [ ] **Step 1: Write failing unit/integration tests covering all 9 blind spots and Review Focus #3**

Tests to add in `tests/integration/memory_governance_integration_test.cpp` and `tests/unit/memory_governance_test.cpp`:
- `MemoryBlindSpots.NestedLoopJoinRightFullSpillsAndBuildEnforcesCap`: `RIGHT`/`FULL` NLJ with tight `work_mem` spills output chunks cleanly via `TupleDataCollection`/`SpillStream` without blowing `max_query_memory`; oversized NLJ build returns `53200`.
- `MemoryBlindSpots.FkEnforcerCascadeEnforcesNonSpillableCap`: Large cascaded `DELETE`/`UPDATE` under tiny `max_query_memory` returns `53200` cleanly with `QueryCurrentBytes() == 0` on unwind.
- `MemoryBlindSpots.ParallelGatherFallsBackToSerialWhenCapExhausted` *(Review Focus #3)*: Fill `olap_cap` to 95%, run a parallel streaming query -> `ParallelGatherState` reservation fails cleanly and falls back to serial 1-chunk execution (succeeding without `53200`), and `QueryCurrentBytes() == 0` afterward.
- `MemoryBlindSpots.SeqScanRawRowArenaAndIndexScanKeysTrackedAndShrink`: Verify `RawRowArena` bills wide rows to `OperatorMemoryPool` and shrinks back to `<= 256 KiB` after oversized rows; verify `IndexScan` `point_keys_` > `64 KiB` bills `TrackedReservation`.
- `MemoryBlindSpots.StatsAnalyzerWideVarlenDistinctKeysBounded`: `ANALYZE` a table with 10 KB `TEXT` values across 5,000 rows under `max_query_memory = 8 MiB` -> succeeds using 8-byte `XXH3_64bits` hashes in `distinct_keys`, clears `distinct_keys` on cap, and tracks reservoirs (`QueryCurrentBytes() == 0` after `ANALYZE`).
- `MemoryBlindSpots.MultiIndexScanWithoutFallbackSpillsOrFailsCleanly`: Force `fallback_predicate_ == nullptr` under tight `work_mem` -> spills PK bitmap via `SortedSpillFile` (no silent `Reserve()` bypass) and produces exact rows.
- `MemoryBlindSpots.HashJoinSingleKeySkewBoundedByCap`: 100% duplicate single-key join (`50,000 × 20`) under tight `max_query_memory` -> never exceeds `global_limit_` via unconditional `Reserve()` (either slices skew build partition in bounded `work_mem` BNL batches or fails cleanly with `53200` and zero leak).

- [ ] **Step 2: Run new tests to verify they fail against current code**

Run: `cmake --build --preset default --target rocksql_integration_tests && ./build/rocksql_integration_tests --gtest_filter="MemoryBlindSpots.*"`
Expected: FAIL (untracked buffers bypass cap / no serial fallback / OOM leak).

- [ ] **Step 3: Implement all 9 closures**

1. `NestedLoopJoin`: switch `NestedLoopBuildSink` to `TryReserveNonSpillable()` returning `53200`; replace `std::vector<DataChunk> probe_output_chunks` on `RIGHT`/`FULL` with `TupleDataCollection` + `SpillStream`.
2. `FkEnforcer`: add `OperatorMemoryPool` (`NON_SPILLABLE`) and `TrackedReservation` billing `child_checks_`, `parent_events_`, `deferred_no_action_`, `deleted_row_tokens_`, and `matches`.
3. `ParallelGatherState`: add `OperatorMemoryPool` (`NON_SPILLABLE`); reserve ring `DataChunk` slots via `TryReserveNonSpillable()`, returning `false` from `TryStartParallelGather()` so caller falls back to serial 1-chunk streaming on failure.
4. `PhysicalSeqScan::RawRowArena`: back byte storage with `TrackedByteBuffer`, shrinking back to `<= 256 KiB` when oversized rows finish.
5. `StatsAnalyzer`: replace full-string `acc.distinct_keys` (`std::unordered_set<std::string>`) with `ankerl::unordered_dense::set<uint64_t>` hashed via `XXH3_64bits` (zero unbounded varlen storage), immediately clear & shrink on `distinct_capped = true`, and track reservoir vectors via `OperatorMemoryPool`.
6. `MultiIndexScan`: replace silent `tracker_.Reserve()` fallback when `fallback_predicate_ == nullptr` with `SortedSpillFile` PK-bitmap spill (or `53200` if no `SpillEngine`).
7. `HashJoin` skew (`hash_join_spill.cpp:235`): replace unconditional `Reserve()` with bounded `work_mem` BNL chunked build-slice streaming (re-reading probe partition per bounded build slice when `build_ht.Size() == 1` or depth hits `kMaxPartitionDepth`).
8. `PhysicalIndexScan`: bill `point_keys_` and `batch_pk_keys_` above `64 KiB` via `TrackedReservation`.
9. Verify `SpillStream` scratch buffers (already wired in Task 2) account cleanly in `MemoryBlindSpots`.

- [ ] **Step 4: Build and run `MemoryBlindSpots.*` + `MemoryGovernance*` under default and ASan+UBSan**

Run:
```bash
cmake --build --preset default --target rocksql_server_wire_tests rocksql_integration_tests && ./build/rocksql_integration_tests --gtest_filter="MemoryBlindSpots.*:*MemoryGovernance*"
cmake --build --preset asan-ubsan --target rocksql_integration_tests && ./build-asan/rocksql_integration_tests --gtest_filter="MemoryBlindSpots.*"
```
Expected: All tests PASS with `QueryCurrentBytes() == 0` at exit and 0 ASan/UBSan errors.

- [ ] **Step 5: Commit**

```bash
git add src/execution/ tests/
git commit -m "fix(execution): close all 9 untracked memory blind spots under MemoryPool"
```

---

### Task 5: RocksDB HTAP Tuning, Rate Limiter, High-Pri Cache Pool, Prefix Bloom & Live Stats (`src/storage/rocks_engine.*`)

**Files:**
- Modify: `src/common/config.hpp` (add `rocksdb_rate_limit_bytes_per_sec` to `DbConfig` + `RocksEngineOptions`)
- Modify: `src/storage/rocks_engine.hpp`, `src/storage/rocks_engine.cpp`
- Modify: `src/txn/txn_iterator.cpp` (pass `ScanDirection` to `RocksEngine::NewStorageIterator`)
- Test: `tests/unit/storage_codec_test.cpp` (or dedicated `RocksEngineHtapTuningTest` in `tests/unit/htap_isolation_test.cpp` / `rocksql_storage_txn_tests`)

**Interfaces:**
- Consumes: `storage/scan_options.hpp` (`ScanDirection`, `ScanReadOptions`), `storage/key_codec.hpp` (`PrefixUpperBound`)
- Produces (`src/storage/rocks_engine.hpp`):
  - `struct RocksEngineOptions`: adds `uint64_t rate_limit_bytes_per_sec = 0;`
  - `struct RocksStorageStats { uint64_t block_cache_capacity_bytes; uint64_t block_cache_usage_bytes; uint64_t block_cache_hits; uint64_t block_cache_misses; uint64_t write_buffer_capacity_bytes; uint64_t write_buffer_usage_bytes; uint64_t l0_file_count; uint64_t pending_compaction_bytes; bool is_write_stopped; uint64_t delayed_write_rate_bps; uint64_t total_sst_bytes; uint64_t cur_size_all_mem_tables; };`
  - `void RocksEngine::SetBlockCacheCapacity(size_t new_capacity_bytes) noexcept;`
  - `[[nodiscard]] RocksStorageStats RocksEngine::GetStorageStats() const noexcept;`
  - `RocksEngine::NewStorageIterator(..., ScanDirection direction = ScanDirection::FORWARD)` enforcing Spec §3.3 item 4 prefix-bloom rules.

- [ ] **Step 1: Write failing storage tests covering prefix bloom, `PrefixUpperBound`, `BACKWARD` scans, `SetBlockCacheCapacity`, and `GetStorageStats` *(Review Focus #4)***

Add `RocksEngineHtapTuningTest` in `tests/unit/mvcc_gc_test.cpp` (part of `rocksql_storage_txn_tests`):
- `PrefixExtractorForwardBackwardAndUpperBoundExactness`: Populate 3 tables (`cf_data`) and 3 secondary indexes (`cf_index`) flushed across multiple SSTs; verify:
  1. Forward full-table scan (`[0x01][tid][0x00]` to `PrefixUpperBound`) returns 100% of rows;
  2. Backward full-table scan (`ScanDirection::BACKWARD` / `SeekToLast`) returns 100% of rows in exact reverse order;
  3. Forward & backward full-index scan (`[0x02][tid][iid]` to `PrefixUpperBound`) and point `GetAtTimestamp`/`MultiGetAtTimestamp` return exact rows;
  4. Unbounded/cross-prefix scan across all tables returns all keys from all 3 tables.
- `ElasticBlockCacheResizeAndStorageStatsReporting`: Open with `rate_limit_bytes_per_sec = 50 MiB/s`, `block_cache_bytes = 16 MiB`; write & flush SSTs, read rows, assert `GetStorageStats().block_cache_hits + block_cache_misses > 0`, `total_sst_bytes > 0`; call `SetBlockCacheCapacity(8 MiB)` and verify `BlockCacheCapacityBytes() == 8 MiB`.

- [ ] **Step 2: Run test to verify failure**

Run: `cmake --build --preset default --target rocksql_storage_txn_tests`
Expected: FAIL (`GetStorageStats`, `SetBlockCacheCapacity`, `rate_limit_bytes_per_sec` not defined).

- [ ] **Step 3: Implement RocksDB HTAP tuning in `src/storage/rocks_engine.{hpp,cpp}` and pass `ScanDirection` from `src/txn/txn_iterator.cpp`**

Configure in `RocksEngine::Open`:
- `NewGenericRateLimiter(rate_limit_bytes_per_sec, 100'000, 10, kWritesOnly, /*auto_tuned=*/true)` when `> 0`.
- `db_options.bytes_per_sync = 1ULL << 20`, `db_options.wal_bytes_per_sync = 1ULL << 20`.
- `LRUCacheOptions{capacity = eff_block_cache_bytes, high_pri_pool_ratio = 0.25}` + `cache_index_and_filter_blocks_with_high_priority = true` on all 4 active CFs.
- `WriteBufferManager(eff_write_buffer_bytes, /*cache=*/nullptr, /*allow_stall=*/true)` + per-CF `write_buffer_size` (`default`: `1 MiB`, `cf_sys`/`cf_meta`: `clamp(wbm/16, 1 MiB, 4 MiB)` / `max_write_buffer_number = 2`, `cf_data`/`cf_index`: `clamp(wbm/4, 4 MiB, 64 MiB)` / `max_write_buffer_number = 4`).
- `eff_bg_jobs = clamp(hw, 4u, 8u)`, `max_subcompactions = clamp(eff_bg_jobs / 2u, 1u, 4u)`.
- `cf_data` `NewFixedPrefixTransform(6)`, `cf_index` `NewFixedPrefixTransform(9)`, keeping `whole_key_filtering = true`; enforce exact `ShouldUsePrefixSeek(cf, direction, lower, upper)` helper (`direction == FORWARD && lower.size() >= plen && !upper.empty() && (upper.starts_with(lower_prefix) || upper == KeyCodec::PrefixUpperBound(lower_prefix))`).
- `db_options.statistics = rocksdb::CreateDBStatistics()` (`kExceptDetailedTimers`), `GetStorageStats()`, `SetBlockCacheCapacity()`.

- [ ] **Step 4: Build and run `rocksql_storage_txn_tests` + `reverse_scan_test` under default and TSan**

Run:
```bash
cmake --build --preset default --target rocksql_storage_txn_tests rocksql_engine_unit_tests && ./build/rocksql_storage_txn_tests && ./build/rocksql_engine_unit_tests --gtest_filter="*Reverse*"
cmake --build --preset tsan --target rocksql_storage_txn_tests && ./build-tsan/rocksql_storage_txn_tests --gtest_filter="RocksEngineHtapTuningTest.*"
```
Expected: All PASS with 0 warnings.

- [ ] **Step 5: Commit**

```bash
git add src/common/config.hpp src/storage/rocks_engine.hpp src/storage/rocks_engine.cpp src/txn/txn_iterator.cpp tests/unit/mvcc_gc_test.cpp
git commit -m "feat(storage): tune RocksDB rate limiter, high-pri cache, WBM stall, prefix bloom, and live stats"
```

---

### Task 6: Two-Mode Smart GC & Targeted Non-Exclusive Deferred-Drop Compaction

**Files:**
- Modify: `src/catalog/deferred_drop_queue.{hpp,cpp}`, `src/catalog/catalog.{hpp,cpp}`
- Modify: `src/storage/rocks_engine.{hpp,cpp}`
- Modify: `src/txn/mvcc_gc.{hpp,cpp}`
- Modify: `src/server/database.cpp`
- Test: `tests/unit/mvcc_gc_test.cpp`, `tests/unit/htap_isolation_test.cpp`

**Interfaces:**
- Consumes: Task 5 (`RocksEngine`)
- Produces:
  - `struct ReclaimedDropResult { size_t reclaimed_entries = 0; std::vector<std::pair<std::string, std::string>> ranges; };`
  - `Result<ReclaimedDropResult> DeferredDropQueue::Reclaim(uint64_t safe_gc_ts);` (and `Catalog::ReclaimDeferredDrops`)
  - `Status RocksEngine::CompactKeyRanges(std::span<const std::pair<std::string, std::string>> ranges, std::atomic<bool>* canceled = nullptr);` (uses `exclusive_manual_compaction = false`, routes `0x01 -> cf_data`, `0x02 -> cf_index`, `0x03 -> cf_meta`)
  - `RocksEngine::CompactData` switched to `exclusive_manual_compaction = false`; counters `manual_full_compactions()` and `targeted_range_compactions()` exposed on `RocksEngine` for telemetry/testing.
  - `Result<GcStats> MvccGc::AdvanceWatermark(RocksEngine* engine, uint64_t safe_gc_ts);` (UDT `AdvanceFullHistoryTsLow` only — zero `CompactData()`).

- [ ] **Step 1: Write failing GC tests in `tests/unit/htap_isolation_test.cpp`**

Tests to add:
- `SmartTwoModeGc.BackgroundTickAdvancesWatermarkWithoutFullDbCompaction`: Commit 500 OLTP updates, run `Database::RunGcNow()` (background path) -> assert `engine->FullHistoryTsLow()` advanced AND `engine->manual_full_compactions() == 0` AND `engine->targeted_range_compactions() == 0`.
- `SmartTwoModeGc.DeferredDropTriggersTargetedRangeCompactionOnly`: Create & drop a table, run background GC -> assert `engine->manual_full_compactions() == 0`, `engine->targeted_range_compactions() >= 1`, and dropped table SST bytes are reclaimed.
- `SmartTwoModeGc.ExplicitVacuumRunsNonExclusiveFullCompaction`: Run explicit SQL `VACUUM` -> assert `engine->manual_full_compactions() == 1` and obsolete MVCC versions are purged.

- [ ] **Step 2: Run test to verify failure**

Run: `cmake --build --preset default --target rocksql_engine_unit_tests`
Expected: FAIL (`manual_full_compactions` / `targeted_range_compactions` not defined, background GC currently runs full `CompactData`).

- [ ] **Step 3: Implement `ReclaimedDropResult`, `RocksEngine::CompactKeyRanges`, `MvccGc::AdvanceWatermark`, and two-mode `Database::RunVacuumBody`**

In `Database::RunVacuumBody(trigger)`:
- When `trigger == "background"`: reclaim deferred drops -> `MvccGc::AdvanceWatermark(engine_.get(), gc_ts_low)` -> if `!reclaim.ranges.empty()`, call `engine_->CompactKeyRanges(reclaim.ranges, cancel_flag)`. Never call `CompactData()`.
- When `trigger == "vacuum"`: reclaim deferred drops -> `MvccGc::RunOnce(engine_.get(), gc_ts_low, nullptr)` (which uses `exclusive_manual_compaction = false`).

- [ ] **Step 4: Build and run GC + HTAP isolation tests**

Run: `cmake --build --preset default --target rocksql_storage_txn_tests rocksql_engine_unit_tests && ./build/rocksql_storage_txn_tests --gtest_filter="*Gc*:*Mvcc*" && ./build/rocksql_engine_unit_tests --gtest_filter="*Htap*:*SmartTwoModeGc*"`
Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add src/catalog/ src/storage/rocks_engine.* src/txn/mvcc_gc.* src/server/database.cpp tests/unit/
git commit -m "feat(storage): decouple background GC watermark advancement from exclusive full-DB compaction"
```

---

### Task 7: Universal `ScanReadOptions` Cache-Isolation Closure

**Files:**
- Modify: `src/storage/rocks_engine.{hpp,cpp}` (`GetAtTimestamp`, `MultiGetAtTimestamp`)
- Modify: `src/txn/txn.{hpp,cpp}` (`Get`, `MultiGet`, `ForEachPrefixIncludingLatest`)
- Modify: `src/execution/operators/index_scan.cpp`, `src/execution/operators/multi_index_scan.cpp`, `src/execution/operators/seq_scan.cpp`, `src/execution/operators/scan_operators.hpp`, `src/execution/operators/adaptive_join.cpp`
- Modify: `src/execution/fk_enforcer.cpp`, `src/ddl/ddl_executor.cpp`, `src/ddl/alter_table_executor.cpp`
- Test: `tests/unit/htap_isolation_test.cpp`

**Interfaces:**
- Consumes: `storage/scan_options.hpp` (`ScanReadOptions`, `kOltpScanReadOptions`, `kOlapScanReadOptions`), Task 5 (`RocksEngine::GetStorageStats`)
- Produces:
  - `RocksEngine::GetAtTimestamp(..., ScanReadOptions read_opts = kOltpScanReadOptions)`
  - `RocksEngine::MultiGetAtTimestamp(..., ScanReadOptions read_opts = kOltpScanReadOptions)`
  - `Transaction::Get(..., ScanReadOptions read_opts = kOltpScanReadOptions)`
  - `Transaction::MultiGet(..., ScanReadOptions read_opts = kOltpScanReadOptions)`
  - `Transaction::ForEachPrefixIncludingLatest(..., ScanReadOptions read_opts = kOltpScanReadOptions)`
  - `PhysicalSeqScan` optional `std::optional<ScanReadOptions> read_opts_override = std::nullopt` constructor arg (honored unconditionally when set).

- [ ] **Step 1: Write failing cache-isolation tests in `tests/unit/htap_isolation_test.cpp`**

Tests to add:
- `CacheIsolationClosure.WideAndParallelIndexScanBypassBlockCache`: Flush a 5,000-row table + secondary index with tiny 1 MiB BlockCache; run a wide range `IndexScan` (both covering and non-covering `MultiGet`) -> assert `block_cache_usage_bytes` does NOT grow by the cold scan's data blocks (`fill_cache = false` counter / cache usage stays bounded while hot OLTP PK rows remain cache-resident).
- `CacheIsolationClosure.MultiIndexScanDdlFkAndAqe2BypassBlockCache`: Exercise `MultiIndexScan`, `ALTER TABLE ADD UNIQUE` / `TRUNCATE` scan, unindexed child `FkEnforcer` delete scan, and AQE-2 fallback inner scan (with underestimated `inlj_plan_node_` `< 1000` rows) -> assert all invoke storage reads with `fill_cache = false`.

- [ ] **Step 2: Run test to verify failure**

Run: `cmake --build --preset default --target rocksql_engine_unit_tests && ./build/rocksql_engine_unit_tests --gtest_filter="CacheIsolationClosure.*"`
Expected: FAIL (`IndexScan`/`MultiGet`/DDL/AQE-2 currently fill BlockCache).

- [ ] **Step 3: Plumb `ScanReadOptions` through `RocksEngine`/`Transaction` and all 5 operator/DDL sites**

Wire `rocks_opts.fill_cache = read_opts.fill_cache` in `GetAtTimestamp`/`MultiGetAtTimestamp`. Update:
1. `PhysicalIndexScan` (`index_scan.cpp:451,546,680,1825,2130`): use `kOlapScanReadOptions` whenever `is_parallel || estimated_rows >= kColdScanCacheBypassRows` on both `ScanRange*` and `MultiGet`.
2. `PhysicalMultiIndexScan` (`multi_index_scan.cpp:257,553`): pass `kOlapScanReadOptions` when `estimated_rows >= kColdScanCacheBypassRows`.
3. `AdaptiveInljProbeOp` (`adaptive_join.cpp:295`): pass `kOlapScanReadOptions` via `read_opts_override` on `PhysicalSeqScan`.
4. All 9 DDL scan sites in `ddl_executor.cpp` (`1082, 1109`) and `alter_table_executor.cpp` (`660, 830, 854, 1129, 1251, 1795, 2637`): pass `kOlapScanReadOptions`.
5. `FkEnforcer` (`fk_enforcer.cpp:457, 598, 664`): pass `kOlapScanReadOptions` on unindexed child full-table scans, keeping `kOltpScanReadOptions` on indexed FK prefix probes.

- [ ] **Step 4: Build and run `CacheIsolationClosure.*` and full `rocksql_engine_unit_tests`**

Run: `cmake --build --preset default --target rocksql_engine_unit_tests && ./build/rocksql_engine_unit_tests --gtest_filter="CacheIsolationClosure.*:*Htap*"`
Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add src/storage/ src/txn/ src/execution/ src/ddl/ tests/unit/htap_isolation_test.cpp
git commit -m "feat(storage,execution): propagate ScanReadOptions across MultiGet, IndexScan, DDL, FK, and AQE-2"
```

---

### Task 8: Unified Budget Partitioning, Elastic BlockCache, CLI Governance, GUCs & SQL Telemetry Views

**Files:**
- Create: `src/common/engine_telemetry.hpp`
- Modify: `src/common/config.hpp` (`kMaxTotalMemoryBudgetBytes = 144 GiB`, `temp_file_limit_bytes`, `spill_io_limit_bytes_per_sec`, `default_spill_compression`)
- Modify: `src/execution/olap_admission_gate.hpp` (add `waiting_count() const noexcept`)
- Modify: `src/server/resource_scheduler.{hpp,cpp}` (add `olap_waiting_count` to `ResourceSchedulerSnapshot`)
- Modify: `src/server/database.{hpp,cpp}` (10%/15%/75% elastic budget derivation, `SetElasticCacheHook`, `normalized.*` startup log, implement `EngineTelemetryProvider` and register on `Catalog`)
- Modify: `src/server/cli_config.{hpp,cpp}` (`DetectHostPhysicalMemoryBytes()`, safe CLI defaults with manual sub-knob suppression, 7 new flags, all 5 missing + new options added to `ValidateUnconsumedEnvVars`)
- Modify: `src/server/guc_registry.cpp` (add 8 `POSTMASTER_RO` `SHOW` parameters)
- Modify: `src/catalog/catalog.{hpp,cpp}`, `src/catalog/pg_catalog/live_tables.cpp` (register `rocksql_memory_pools`, `rocksql_storage_stats`, `rocksql_spill_stats`)
- Test: `tests/unit/logging_cli_test.cpp`, `tests/unit/virtual_catalog_test.cpp`, `tests/e2e/test_htap_isolation.py`

**Interfaces:**
- Consumes: Task 1 (`RootMemoryPool::SetElasticCacheHook`, `SnapshotTiers`), Task 2 (`SpillEngine::GetStats`), Task 5 (`RocksEngine::GetStorageStats`, `SetBlockCacheCapacity`)
- Produces (`src/common/engine_telemetry.hpp`):
  - `struct MemoryPoolSnapshotRow`, `struct StorageStatsSnapshot`, `struct SpillStatsSnapshot`
  - `class EngineTelemetryProvider`: pure virtual `SnapshotMemoryPools()`, `SnapshotStorageStats()`, `SnapshotSpillStats()`
  - `Catalog::SetTelemetryProvider(EngineTelemetryProvider* provider)` / `CatalogView::telemetry_provider()`
  - Three live `pg_catalog` tables: `rocksql_memory_pools`, `rocksql_storage_stats`, `rocksql_spill_stats` with exact column schemas from Spec §3.5.

- [ ] **Step 1: Write failing unit & E2E tests covering CLI defaults/precedence, env-var validation *(Review Focus #5)*, `SHOW` GUCs, and the 3 SQL views**

Tests to add:
- In `tests/unit/logging_cli_test.cpp`:
  - `CliConfigHtapDefaults.BareCliEnablesSafeMemoryTimeoutRateAndSpillDefaults`: `ParseCliArgs({"rocksql-server"})` produces `total_memory_budget_bytes >= 512 MiB && <= 144 GiB`, `idle_in_transaction_session_timeout_ms == 300000`, `rocksdb_rate_limit_bytes_per_sec == 100 MiB/s`, `temp_file_limit_bytes == 4 GiB`.
  - `CliConfigHtapDefaults.ExplicitSubKnobWithoutTotalBudgetSuppressesAutoBudget` *(Review Focus #5)*: `ParseCliArgs({"rocksql-server", "--max-query-memory=64MiB"})` succeeds with `total_memory_budget_bytes == 0` and `max_query_memory_bytes == 64 MiB`.
  - `CliConfigHtapDefaults.ExplicitZeroDisablesAutoDefaults`: `--total-memory-budget=0 --idle-in-transaction-timeout-ms=0 --rocksdb-rate-limit-bytes-per-sec=0 --temp-file-limit=0` all resolve to `0`.
  - `CliConfigHtapDefaults.InvalidCheckedEnvVarsFailStartup` *(Review Focus #5)*: Invalid `ROCKSQL_PORT=99999`, `ROCKSQL_LOG_LEVEL=bogus`, `ROCKSQL_STATEMENT_TIMEOUT_MS=-1`, `ROCKSQL_IDLE_IN_TRANSACTION_TIMEOUT_MS=60s`, `ROCKSQL_LOCK_TIMEOUT_MS=abc`, `ROCKSQL_TEMP_FILE_LIMIT=bad`, `ROCKSQL_ROCKSDB_RATE_LIMIT_BYTES_PER_SEC=bad` ALL return `CliParseStatus::ERROR`.
  - `CliConfigHtapDefaults.NewParallelAndSpillFlagsParseCleanly`: Verify `--parallel-query-threads`, `--max-parallel-workers-per-gather`, `--enable-runtime-filter`, `--spill-compression=zstd`, `--temp-file-limit`, `--spill-io-limit-bytes-per-sec`, `--rocksdb-rate-limit-bytes-per-sec`.
- In `tests/unit/virtual_catalog_test.cpp` (or `memory_governance_test.cpp`):
  - `SqlTelemetryViews.MemoryStorageAndSpillViewsReturnLiveRows`: Open `Database` with `total_memory_budget_bytes = 64 MiB`; run SQL `SELECT * FROM pg_catalog.rocksql_memory_pools`, `SELECT * FROM pg_catalog.rocksql_storage_stats`, `SELECT * FROM pg_catalog.rocksql_spill_stats`, and `SHOW block_cache_bytes` / `SHOW temp_file_limit` / `SHOW rocksdb_rate_limit_bytes_per_sec` -> assert exact schemas, 6 tier rows (`root`, `oltp_shielded`, `olap_spillable`, `non_spillable`, `txn_write`, `columnar_cache`), initial `block_cache_capacity_bytes == max_block_cache (32 MiB)`, `block_cache_min_bytes == 16 MiB`, `block_cache_max_bytes == 32 MiB`, and non-null live counters.

- [ ] **Step 2: Run tests to verify failure**

Run: `cmake --build --preset default --target rocksql_server_wire_tests && ./build/rocksql_server_wire_tests --gtest_filter="CliConfigHtapDefaults.*:SqlTelemetryViews.*"`
Expected: FAIL.

- [ ] **Step 3: Implement `engine_telemetry.hpp`, budget/elastic wiring in `Database::Open()`, CLI fixes, `POSTMASTER_RO` GUCs, and the 3 `pg_catalog` virtual views**

Ensure `Database::~Database()` calls `memory_pool_->ClearElasticCacheHook()` and `catalog_->SetTelemetryProvider(nullptr)` strictly BEFORE tearing down `engine_` and `spill_engine_` (TSan/lifetime safety).

- [ ] **Step 4: Build and run CLI, telemetry, and live E2E tests**

Run:
```bash
cmake --build --preset default --target rocksql_server_wire_tests rocksql_engine_unit_tests rocksql-server
./build/rocksql_server_wire_tests --gtest_filter="CliConfig*:*MemoryGovernance*:*SqlTelemetry*"
./build/rocksql_engine_unit_tests --gtest_filter="*VirtualCatalog*"
```
Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add src/common/ src/catalog/ src/execution/olap_admission_gate.hpp src/server/ tests/
git commit -m "feat(server,catalog): wire elastic memory budget, safe CLI defaults, env validators, and SQL telemetry views"
```

---

### Task 9: Compile Firewall Rule `3a`, `Rule 2w` Hardening & Full Sanitizer / E2E Gate

**Files:**
- Modify: `scripts/check_layer_deps.py` (add Rule `3a` banning retired Stage 8.1 headers; remove the 2 legacy `txn/spill_store.hpp` allowlist entries; extend `Rule 2w` to include `rocksql_engine_unit_tests`)
- Modify: `docs/superpowers/specs/2026-12-08-phase8-htap-dual-engine-roadmap.md` (check off Stage `8.1` items and Progress Ledger row)
- Modify: `docs/superpowers/specs/2026-12-08-p8-1-memory-pool-storage-io-isolation-design.md` (mark `Status: Completed`)

**Interfaces:**
- Consumes: Tasks 1–8 complete.
- Produces: Permanently enforced Rule `3a` in `scripts/check_layer_deps.py`, updated Phase 8 roadmap ledger, and verified green default + ASan/UBSan + TSan + E2E gate.

- [ ] **Step 1: Add Rule `3a`, remove `txn/spill_store.hpp` allowlist, and extend `Rule 2w` in `scripts/check_layer_deps.py`**

Rule `3a` checks:
1. Zero `#include` of `common/memory_manager.hpp`, `common/memory_accounting.hpp`, `common/io/temp_block_manager.hpp`, or `txn/spill_store.hpp` across `src/` and `tests/`.
2. Zero files matching those 7 deleted paths exist in `src/`.
3. `rocksql_engine_unit_tests` included in `Rule 2w` header-isolation check.

- [ ] **Step 2: Run `python3 scripts/check_layer_deps.py`**

Run: `python3 scripts/check_layer_deps.py`
Expected: PASS (`0` SCCs, Rule `2w` and Rule `3a` clean).

- [ ] **Step 3: Run full `default`, `asan-ubsan`, `tsan`, and live wire `e2e_pytest` gates**

Run:
```bash
cmake --build --preset default && ctest --preset default --output-on-failure
cmake --build --preset asan-ubsan && ctest --preset asan-ubsan --output-on-failure -R "storage_txn|execution|server_wire|memory_governance|htap"
cmake --build --preset tsan && ctest --preset tsan --output-on-failure -R "storage_txn|execution|server_wire|memory_governance|htap"
.venv/bin/pytest tests/e2e/ -v
```
Expected: `0` compiler warnings, `100%` non-E2E PASS, `100%` ASan+UBSan PASS, `100%` TSan PASS, `100%` live wire E2E PASS.

- [ ] **Step 4: Update Stage 8.1 status in Phase 8 Master Roadmap and Design Spec, then commit**

```bash
git add scripts/check_layer_deps.py docs/superpowers/specs/2026-12-08-phase8-htap-dual-engine-roadmap.md docs/superpowers/specs/2026-12-08-p8-1-memory-pool-storage-io-isolation-design.md
git commit -m "chore(scripts,docs): enforce Stage 8.1 Rule 3a firewall and record Stage 8.1 completion"
```
