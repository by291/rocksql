# Native Graph CSR Sidecar — Stage 0 (Shared Infrastructure Extensions) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver the general-purpose, zero-graph-business-logic infrastructure extensions required before building `src/graph_index/`: unified sidecar index memory tiers (`RootMemoryPool` + `GRAPH_INDEX`), crash-safe artifact directory sweeps (`atomic_file`), a shared sidecar residency/eviction/anti-thrash state machine (`src/runtime/sidecar_residency`), catalog-aware memory-governed `TableFunction` binding & execution, and generalized static qualified-name MDL parsing.

**Architecture:** Every extension strengthens an existing RockSQL subsystem without introducing parallel mechanisms or graph-specific special cases. `RootMemoryPool` consolidates duplicated `VECTOR_INDEX`/`TEXT_INDEX` fields into an indexed `SidecarIndexTier` table and adds `GRAPH_INDEX`; `src/common/base/atomic_file` gains orphan/temp sweep helpers; `src/runtime/sidecar_residency` provides a single lock-safe `READY/EVICTED/RELOADING/RESYNCING/FAILED` state machine with LRU victim selection; `FunctionBindInput`/`TableFunction`/`PhysicalTableFuncSource` gain catalog-aware binding, generic `referenced_table_ids` propagation (feeding `PlanCacheManager` and `BindCreateView`), `OperatorMemoryPool` tracking, column-pruning masks, and `EXPLAIN ANALYZE` custom telemetry notes; and `MdlExtractor` exposes generalized `ParseStaticQualifiedName`.

**Tech Stack:** C++20 (Apple Clang / Clang / GCC, `-Wall -Wextra -Wpedantic`), CMake + Ninja (`default` preset in `build/`), GoogleTest (`rocksql_storage_txn_tests`, `rocksql_execution_tests`, `rocksql_frontend_opt_tests`, `rocksql_server_wire_tests`, `rocksql_integration_tests`), Python 3 (`scripts/check_layer_deps.py`, `tests/e2e/`).

**Spec:** `docs/superpowers/specs/2026-12-15-native-graph-csr-index-design.md`

## Global Constraints

- **Compile Firewalls (`python3 scripts/check_layer_deps.py`)**: Must report `0` SCCs across all 18 logical modules, `0` firewall violations, and `0` translation units exceeding 2,500 lines. `src/common/base/` remains pure C++20 stdlib (Tier 1); `src/runtime/` depends only on `common/{base,types,obs,vector}`; `src/function/` (`rocksql_core`) remains strictly free of `parser/`, `binder/`, `optimizer/`, `execution/`, and domain sidecar headers.
- **`OperatorMemoryPool` Member Declaration Order**: In every operator/state class (including `PhysicalTableFuncSource`), declare `OperatorMemoryPool` **before** any container or `TableFuncState` that holds a raw pointer to it.
- **Zero Exceptions, RTTI, or Session TLS**: All fallible APIs return `[[nodiscard]] Status` or `[[nodiscard]] Result<T>`; zero `dynamic_cast<...>`; zero `thread_local` outside the 6-file mechanical allowlist.
- **Formatting & Code Style**: Google C++20 style via `cmake --build build --target format-check`, logical blank lines between sections, descriptive comments on public contracts and concurrency invariants, and descriptive conventional commits (never `phaseX`/`stageX` in commit messages).
- **Backward Compatibility**: All existing 1,369 CTest (`-LE e2e`) and 111 E2E (`-L e2e`) tests must remain green after every task; `vector_index` and `text_index` managers are NOT refactored onto `sidecar_residency` in this plan.

## Review Focus

1. **Unbounded embedded `RootMemoryPool` (`global_limit == 0`) with explicit `SetGraphIndexMemoryBudget(N)`**: Setting an explicit per-tier budget when `global_limit_ == 0` must enforce `N` rather than treating the tier as unlimited, whereas leaving budget `0` when `global_limit_ == 0` must remain unlimited (`0`) so embedded unit tests never spuriously fail. (Pinned in Task 1.)
2. **Symlink / non-numeric / unrelated sibling entries during `SweepOrphanPrefixDirs`**: A directory named `g_backup`, `g_`, `g_12abc`, or a regular file matching `g_99` under a sidecar root must NEVER be misparsed as numeric ID `0` or crash `std::from_chars`; only strict `<prefix><uint64>` directories absent from `is_live_id` (plus `*.tmp*` artifacts) may be removed. (Pinned in Task 2.)
3. **Concurrent `TryMarkEvicted` vs. `TryBeginReload` / `CompleteReload` race in `SidecarResidencyGate`**: An eviction triggered concurrently with an in-flight reload must NEVER clobber a freshly completed `READY` state or leave waiters stuck indefinitely in `WaitUntilNotReloading`. (Pinned in Task 3.)
4. **Early `PhysicalTableFuncSource` destruction / error before EOF (`LIMIT 1` or `init` failure)**: `OperatorMemoryPool` peak bytes and `TableFuncState::FormatTelemetry()` must still flush cleanly on early close/destructor, and `state_` must be destroyed strictly before `tracker_` (`~OperatorMemoryPool()`). (Pinned in Task 4.)
5. **Malformed or multi-dot / escaped-quote inputs to `ParseStaticQualifiedName`**: Inputs like `""`, `"a.b.c"`, `"\"my\"\"schema\".\"idx.1\""`, and trailing dots `"public."` must return `false` when malformed and unescape `"" -> "` accurately when valid. (Pinned in Task 5.)

---

### Task 1: Unify `RootMemoryPool` Sidecar Index Tiers & Add `GRAPH_INDEX`

**Files:**
- Modify: `src/runtime/memory_pool.hpp:66-415`
- Modify: `src/runtime/memory_pool.cpp:40-540,890-940`
- Modify: `src/common/base/config.hpp:395-410`
- Modify: `src/server/database.cpp:475-495`
- Modify: `tests/unit/memory_pool_test.cpp`
- Modify: `tests/unit/virtual_catalog_test.cpp:525-555`

**Interfaces:**
- Consumes: Existing `RootMemoryPool::OlapCapBytes()`, `EffectiveStandardTotalCapBytes()`, `ForceReserve()`, `Release()`, `RecordTierAddition()`, `UpdatePeak()`.
- Produces:
  - `MemoryPoolKind::GRAPH_INDEX = 10` (`MemoryPoolKindName` -> `"graph_index"`).
  - Generic `RootMemoryPool` sidecar index API (covering `VECTOR_INDEX`, `TEXT_INDEX`, `GRAPH_INDEX`):
    - `void SetSidecarIndexMemoryBudget(MemoryPoolKind kind, uint64_t budget_bytes) noexcept;`
    - `[[nodiscard]] uint64_t SidecarIndexLimitBytes(MemoryPoolKind kind) const noexcept;`
    - `[[nodiscard]] bool ReserveSidecarIndex(MemoryPoolKind kind, uint64_t bytes) noexcept;`
    - `void ReleaseSidecarIndex(MemoryPoolKind kind, uint64_t bytes) noexcept;`
    - `[[nodiscard]] uint64_t SidecarIndexBytes(MemoryPoolKind kind) const noexcept;`
  - Preserved thin inline wrappers for `VectorIndex*`, `TextIndex*`, and new `GraphIndex*` (`SetGraphIndexMemoryBudget`, `GraphIndexLimitBytes`, `ReserveGraphIndex`, `ReleaseGraphIndex`, `GraphIndexBytes`).
  - `DbConfig::graph_index_memory_budget_bytes = 0` wired in `Database::Open()`.
  - `RootMemoryPool::SnapshotTiers()` returns 9 entries (`root`, `oltp_shielded`, `olap_spillable`, `non_spillable`, `txn_write`, `columnar_cache`, `vector_index`, `text_index`, `graph_index`).

- [ ] **Step 1: Write failing unit tests for unified sidecar index tiers and `GRAPH_INDEX`**

Add tests in `tests/unit/memory_pool_test.cpp` verifying:
```cpp
TEST(MemoryPoolTest, GraphIndexTierBudgetClampingAndReserveRelease) {
  // Global 100 MiB, OLTP shield 20 MiB => OlapCap = 80 MiB.
  // Default auto cap for GRAPH_INDEX = 25% of OlapCap = 20 MiB.
  RootMemoryPool root(/*max_query_memory_bytes=*/100ULL * 1024 * 1024,
                      /*oltp_shield_bytes=*/20ULL * 1024 * 1024);
  EXPECT_EQ(root.GraphIndexLimitBytes(), 20ULL * 1024 * 1024);
  EXPECT_TRUE(root.ReserveGraphIndex(12ULL * 1024 * 1024));
  EXPECT_EQ(root.GraphIndexBytes(), 12ULL * 1024 * 1024);
  EXPECT_FALSE(root.ReserveGraphIndex(10ULL * 1024 * 1024));  // exceeds 20 MiB cap

  // Explicit budget larger than OlapCap clamps to OlapCap (80 MiB).
  root.SetGraphIndexMemoryBudget(200ULL * 1024 * 1024);
  EXPECT_EQ(root.GraphIndexLimitBytes(), 80ULL * 1024 * 1024);

  // Generic SidecarIndex API matches GraphIndex wrappers identically.
  EXPECT_TRUE(root.ReserveSidecarIndex(MemoryPoolKind::GRAPH_INDEX, 8ULL * 1024 * 1024));
  EXPECT_EQ(root.SidecarIndexBytes(MemoryPoolKind::GRAPH_INDEX), 20ULL * 1024 * 1024);
  root.ReleaseGraphIndex(20ULL * 1024 * 1024);
  EXPECT_EQ(root.GraphIndexBytes(), 0u);
  EXPECT_EQ(root.TotalTrackedBytes(), 0u);

  // SnapshotTiers exposes graph_index alongside vector_index and text_index.
  bool saw_graph = false;
  for (const auto& t : root.SnapshotTiers()) {
    if (t.kind == MemoryPoolKind::GRAPH_INDEX) {
      saw_graph = true;
      EXPECT_STREQ(t.name, "graph_index");
      EXPECT_EQ(t.peak_bytes, 20ULL * 1024 * 1024);
    }
  }
  EXPECT_TRUE(saw_graph);
}

TEST(MemoryPoolTest, GraphIndexTierUnboundedGlobalAndExplicitCap) {
  // Review Focus #1: global_limit == 0 defaults to unlimited (0), while an
  // explicit SetGraphIndexMemoryBudget(N) enforces N.
  RootMemoryPool root(/*max_query_memory_bytes=*/0);
  EXPECT_EQ(root.GraphIndexLimitBytes(), 0u);
  EXPECT_TRUE(root.ReserveGraphIndex(64ULL * 1024 * 1024));
  root.ReleaseGraphIndex(64ULL * 1024 * 1024);

  root.SetGraphIndexMemoryBudget(16ULL * 1024 * 1024);
  EXPECT_EQ(root.GraphIndexLimitBytes(), 16ULL * 1024 * 1024);
  EXPECT_TRUE(root.ReserveGraphIndex(16ULL * 1024 * 1024));
  EXPECT_FALSE(root.ReserveGraphIndex(1u));
  root.ReleaseGraphIndex(16ULL * 1024 * 1024);
}
```
Also update `tests/unit/virtual_catalog_test.cpp` around line 537 so the expected `rocksql_memory_pools` pool-name list includes `"graph_index"`.

- [ ] **Step 2: Build and run `rocksql_storage_txn_tests` to confirm failure**

Run: `cmake --build build --target rocksql_storage_txn_tests -j`
Expected: FAIL to compile (`GRAPH_INDEX` / `GraphIndexLimitBytes` / `ReserveSidecarIndex` not declared).

- [ ] **Step 3: Refactor `RootMemoryPool` sidecar index tiers into a unified `SidecarIndexTier` table and wire `DbConfig::graph_index_memory_budget_bytes`**

1. In `src/runtime/memory_pool.hpp`:
   - Add `GRAPH_INDEX = 10` to `MemoryPoolKind`.
   - Replace the duplicated `vector_index_bytes_`/`vector_index_limit_`/`vector_index_peak_bytes_`/`vector_reserve_mu_` and `text_index_*` fields with a cache-line-aligned `struct alignas(64) SidecarIndexTier` array of size 3 (`kSidecarIndexTierCount = 3`, indexed via a private helper `SidecarTierSlot(MemoryPoolKind) -> std::optional<size_t>` mapping `VECTOR_INDEX -> 0`, `TEXT_INDEX -> 1`, `GRAPH_INDEX -> 2`), each holding `bytes`, `limit`, `peak_bytes`, and `reserve_mu`.
   - Declare the generic `SetSidecarIndexMemoryBudget`, `SidecarIndexLimitBytes`, `ReserveSidecarIndex`, `ReleaseSidecarIndex`, `SidecarIndexBytes` methods and keep `VectorIndex*`, `TextIndex*`, and new `GraphIndex*` as thin inline wrappers.
2. In `src/runtime/memory_pool.cpp`:
   - Implement `SidecarIndexLimitBytes` (if configured > 0: clamp to `OlapCapBytes()` when `global_limit_ > 0`, else return configured; if configured == 0: `OlapCapBytes() / 4` when `global_limit_ > 0`, else `0`), `ReserveSidecarIndex` (identical serialized CAS logic currently duplicated in `ReserveVectorIndex`/`ReserveTextIndex`), `MemoryPoolKindName` (`"graph_index"`), `RecordTierAddition`/`Release` switch cases, and `SnapshotTiers()` emitting the `graph_index` entry.
   - Ensure `QueryCurrentBytes()` excludes `GRAPH_INDEX` (just like `VECTOR_INDEX`, `TEXT_INDEX`, `COLUMNAR_CACHE`, and `TXN_WRITE`).
3. In `src/common/base/config.hpp` and `src/server/database.cpp`:
   - Add `uint64_t graph_index_memory_budget_bytes = 0;` right after `text_index_memory_budget_bytes`.
   - In `Database::Open()`, call `memory_pool->SetGraphIndexMemoryBudget(normalized.graph_index_memory_budget_bytes)` when `> 0`.

- [ ] **Step 4: Build and run memory pool & virtual catalog tests**

Run:
```bash
cmake --build build --target rocksql_storage_txn_tests rocksql_server_wire_tests -j
./build/rocksql_storage_txn_tests --gtest_filter='MemoryPoolTest.*'
./build/rocksql_server_wire_tests --gtest_filter='VirtualCatalogTest.*'
```
Expected: PASS (0 failures).

- [ ] **Step 5: Commit**

```bash
git add src/runtime/memory_pool.hpp src/runtime/memory_pool.cpp src/common/base/config.hpp src/server/database.cpp tests/unit/memory_pool_test.cpp tests/unit/virtual_catalog_test.cpp
git commit -m "refactor(runtime): unify sidecar index memory tiers and add GRAPH_INDEX pool"
```

---

### Task 2: Extend `atomic_file` with Directory Sweep Helpers (`SweepTempFiles`, `SweepOrphanPrefixDirs`)

**Files:**
- Modify: `src/common/base/atomic_file.hpp`
- Modify: `src/common/base/atomic_file.cpp`
- Create: `tests/unit/atomic_file_test.cpp`
- Modify: `CMakeLists.txt` (register `tests/unit/atomic_file_test.cpp` in `rocksql_storage_txn_tests`)

**Interfaces:**
- Consumes: Pure C++20 stdlib (`<filesystem>`, `<functional>`, `<charconv>`, `<string_view>`) + `common/base/status.hpp`.
- Produces (in `namespace rocksql::atomic_file`):
  - `[[nodiscard]] size_t SweepTempFiles(const std::filesystem::path& dir_path) noexcept;` — removes non-recursively any regular file in `dir_path` whose filename contains `".tmp"`. Tolerates missing `dir_path` (returns `0`).
  - `[[nodiscard]] size_t SweepOrphanPrefixDirs(const std::filesystem::path& root_dir, std::string_view prefix, const std::function<bool(uint64_t)>& is_live_id) noexcept;` — scans `root_dir`:
    - Removes any entry whose filename contains `".tmp"` (regular file or directory).
    - For directory entries (NOT symlinks: check `!entry.is_symlink() && entry.is_directory()`) whose filename starts with `prefix` and whose entire remaining suffix parses strictly via `std::from_chars` as a base-10 `uint64_t id` (no leading `+`/`-`/whitespace, no trailing junk): removes the directory recursively iff `!is_live_id(id)`.
    - Ignores unrelated files, symlinks, non-numeric directories (`g_backup`, `g_`, `g_12abc`), and regular files named `g_99`. Returns total entries removed.

- [ ] **Step 1: Write failing unit tests in `tests/unit/atomic_file_test.cpp`**

Create `tests/unit/atomic_file_test.cpp` and add it to `rocksql_storage_txn_tests` in `CMakeLists.txt`. Test cases:
- `AtomicFileTest.WriteReadAndSweepTempFiles`: writes valid `manifest.bin` + stale `manifest.bin.tmp.123.1` + `seg_1.graph.tmp`, calls `SweepTempFiles(dir)`, asserts return count `== 2`, `manifest.bin` intact, both `.tmp` files gone; calling on a non-existent dir returns `0`.
- `AtomicFileTest.SweepOrphanPrefixDirsStrictParsingAndSafety` (covers Review Focus #2): creates `g_10` (live), `g_20` (orphan dir with nested file), `g_30.tmp` (temp dir), `g_backup` (non-numeric dir), `g_` (empty suffix dir), `g_12abc` (trailing chars dir), `g_99` (regular file, NOT a dir), `other_5` (wrong prefix dir), and a symlink `g_40 -> g_10`. Calls `SweepOrphanPrefixDirs(root, "g_", [](uint64_t id) { return id == 10; })`. Asserts removed count `== 2` (`g_20` and `g_30.tmp`), and asserts `g_10` (plus contents), `g_backup`, `g_`, `g_12abc`, `g_99`, `other_5`, and symlink `g_40` all remain untouched.

- [ ] **Step 2: Build to confirm compilation failure**

Run: `cmake --build build --target rocksql_storage_txn_tests -j`
Expected: FAIL (`SweepTempFiles` / `SweepOrphanPrefixDirs` not declared).

- [ ] **Step 3: Implement `SweepTempFiles` and `SweepOrphanPrefixDirs` in `src/common/base/atomic_file.{hpp,cpp}`**

Use `std::error_code` overloads on `std::filesystem::exists`, `directory_iterator`, `remove`, and `remove_all` so both helpers are strictly `noexcept` and never throw across module boundaries. Call `FsyncDirectory(root_dir)` when `removed > 0`.

- [ ] **Step 4: Build and run `AtomicFileTest.*` + firewall check**

Run:
```bash
cmake --build build --target rocksql_storage_txn_tests -j
./build/rocksql_storage_txn_tests --gtest_filter='AtomicFileTest.*'
python3 scripts/check_layer_deps.py
```
Expected: PASS (`AtomicFileTest` green, `check_layer_deps.py` confirms Tier 1 `common/base/` remains pure stdlib).

- [ ] **Step 5: Commit**

```bash
git add src/common/base/atomic_file.hpp src/common/base/atomic_file.cpp tests/unit/atomic_file_test.cpp CMakeLists.txt
git commit -m "feat(common): add SweepTempFiles and SweepOrphanPrefixDirs to atomic_file"
```

---

### Task 3: Add Shared `SidecarResidencyGate` & LRU Victim Selection in `src/runtime/`

**Files:**
- Create: `src/runtime/sidecar_residency.hpp`
- Create: `src/runtime/sidecar_residency.cpp`
- Modify: `CMakeLists.txt` (add `src/runtime/sidecar_residency.cpp` to `rocksql_common` and `tests/unit/sidecar_residency_test.cpp` to `rocksql_storage_txn_tests`)
- Create: `tests/unit/sidecar_residency_test.cpp`

**Interfaces:**
- Consumes: `common/base/status.hpp`, `common/obs/blocking_wait_scope.hpp` (in `.cpp`), C++20 stdlib.
- Produces (in `namespace rocksql`):
  - `enum class SidecarResidencyState : uint8_t { READY = 0, EVICTED = 1, RELOADING = 2, RESYNCING = 3, FAILED = 4 };`
  - `[[nodiscard]] constexpr std::string_view SidecarResidencyStateName(SidecarResidencyState s) noexcept;`
  - `class SidecarResidencyGate`:
    - `[[nodiscard]] SidecarResidencyState state() const noexcept;`
    - `[[nodiscard]] uint64_t evict_count() const noexcept;`
    - `[[nodiscard]] uint64_t reload_count() const noexcept;`
    - `[[nodiscard]] uint64_t last_access_ns() const noexcept;`
    - `[[nodiscard]] std::string last_error() const;`
    - `void TouchLru(uint64_t now_ns) noexcept;`
    - `[[nodiscard]] bool TryMarkEvicted(uint64_t expected_epoch, uint64_t* new_epoch = nullptr) noexcept;` — transitions `READY -> EVICTED` ONLY when `epoch_ == expected_epoch` (incrementing `epoch_` and `evict_count_`); returns `false` if already evicted, reloading, resyncing, or epoch changed.
    - `[[nodiscard]] bool TryBeginReload(uint64_t now_ns, uint64_t* reload_epoch_out = nullptr) noexcept;` — single-flight `EVICTED -> RELOADING` only when `now_ns >= reload_backoff_until_ns_`; increments `epoch_` and notifies nothing.
    - `[[nodiscard]] bool CompleteReload(uint64_t reload_epoch) noexcept;` — transitions `RELOADING -> READY` iff `epoch_ == reload_epoch`, increments `reload_count_`, clears `reload_backoff_until_ns_` and `last_error_`, notifies `cv_.notify_all()`.
    - `void AbortReloadToEvicted(uint64_t reload_epoch, uint64_t now_ns, uint64_t backoff_ns, std::string err = {}) noexcept;` — transitions `RELOADING -> EVICTED` iff `epoch_ == reload_epoch`, sets `reload_backoff_until_ns_ = now_ns + backoff_ns`, records `last_error_`, notifies `cv_.notify_all()`.
    - `[[nodiscard]] bool TryBeginResync(uint64_t* resync_epoch_out = nullptr) noexcept;` / `void CompleteResync(uint64_t resync_epoch) noexcept;` / `void AbortResyncToEvicted(uint64_t resync_epoch) noexcept;`
    - `void MarkFailed(std::string err) noexcept;` — transitions to `FAILED`, stores `last_error_`, notifies `cv_.notify_all()`.
    - `[[nodiscard]] uint64_t current_epoch() const noexcept;`
    - `[[nodiscard]] Status WaitWhileReloading(uint64_t timeout_ms, const std::function<Status()>& cancel_check) const;` — uses `ScopedBlockingWait` around `cv_.wait_for` polling in <=10 ms slices for cancellation while `state_ == RELOADING`; returns `Status::Ok()` once state leaves `RELOADING`, `QUERY_CANCELED` on timeout or cancellation.
  - `struct LruEvictionCandidate { uint64_t id = 0; uint64_t resident_bytes = 0; uint64_t last_access_ns = 0; bool evictable = false; };`
  - `[[nodiscard]] std::vector<uint64_t> SelectLruEvictionVictims(std::span<const LruEvictionCandidate> candidates, uint64_t bytes_needed, uint64_t exclude_id = 0);` — filters `evictable && id != exclude_id && resident_bytes > 0`, sorts deterministically by `(last_access_ns asc, id asc)`, returns prefix of IDs whose cumulative `resident_bytes >= bytes_needed` (or all eligible victims if total `< bytes_needed`).

- [ ] **Step 1: Write failing unit tests in `tests/unit/sidecar_residency_test.cpp`**

Register in `CMakeLists.txt` (`rocksql_storage_txn_tests`) and test:
- `SidecarResidencyTest.SingleFlightReloadAndAntiThrashBackoff`: `READY -> TryMarkEvicted` -> `EVICTED`; first `TryBeginReload(1000)` succeeds (`RELOADING`), second concurrent `TryBeginReload(1000)` returns `false`; `AbortReloadToEvicted(epoch, 1000, 500, "oom")` transitions back to `EVICTED`; `TryBeginReload(1200)` returns `false` (backoff active); `TryBeginReload(1500)` succeeds; `CompleteReload(epoch)` transitions to `READY` with `evict_count == 1`, `reload_count == 1`, `last_error == ""`.
- `SidecarResidencyTest.ConcurrentEvictCannotClobberFreshReload` (covers Review Focus #3): captures stale `epoch` before reload; after `EVICTED -> RELOADING -> READY` completes, `TryMarkEvicted(stale_epoch)` returns `false` and state stays `READY`. Also spawns 4 waiter threads blocked in `WaitWhileReloading(2000, ...)` while another thread calls `CompleteReload(epoch)` and verifies all 4 wake cleanly with `Status::Ok()`.
- `SidecarResidencyTest.WaitWhileReloadingHonorsTimeoutAndCancel`: verifies both timeout (`57014`) and early cancel callback return error promptly.
- `SidecarResidencyTest.SelectLruEvictionVictimsOrderingAndExclusion`: verifies non-evictable and `exclude_id` entries are skipped, oldest `last_access_ns` (tie-broken by `id`) are chosen until `bytes_needed` is met, and no excess victims are picked.

- [ ] **Step 2: Build to confirm compilation failure**

Run: `cmake --build build --target rocksql_storage_txn_tests -j`
Expected: FAIL (`runtime/sidecar_residency.hpp` not found).

- [ ] **Step 3: Implement `src/runtime/sidecar_residency.{hpp,cpp}` and add to `rocksql_common` in `CMakeLists.txt`**

Keep `mu_` strictly a leaf mutex (never invoke `cancel_check` while holding `mu_`; release `mu_` before `cv_.notify_all()`). Use `ScopedBlockingWait` around `cv_.wait_for` in `WaitWhileReloading` so `CooperativeScheduler` compensates blocked threads.

- [ ] **Step 4: Build and run `SidecarResidencyTest.*` + firewall check**

Run:
```bash
cmake --build build --target rocksql_storage_txn_tests -j
./build/rocksql_storage_txn_tests --gtest_filter='SidecarResidencyTest.*'
python3 scripts/check_layer_deps.py
```
Expected: PASS (0 failures, `src/runtime/` firewall green).

- [ ] **Step 5: Commit**

```bash
git add src/runtime/sidecar_residency.hpp src/runtime/sidecar_residency.cpp tests/unit/sidecar_residency_test.cpp CMakeLists.txt
git commit -m "feat(runtime): add shared SidecarResidencyGate and LRU eviction selector"
```

---

### Task 4: Extend `TableFunction`, `FunctionBindInput` & `PhysicalTableFuncSource` General Contracts

**Files:**
- Modify: `src/function/function_bind.hpp:60-140`
- Modify: `src/function/table_function.hpp:36-121`
- Modify: `src/function/function_context.hpp:35-90`
- Modify: `src/binder/bound_expr.hpp:419-455` (`BoundScalarFuncExpr::referenced_table_ids`)
- Modify: `src/binder/bound_stmt.hpp:428-460` (`BoundTableFuncRef::referenced_table_ids`)
- Modify: `src/binder/bind_from_join.cpp:545-735`
- Modify: `src/binder/bind_functions.cpp:225-285`
- Modify: `src/binder/bound_expr_utils.cpp` (preserve `referenced_table_ids` in clone/equals helpers for `BoundTableFuncRef` and `BoundScalarFuncExpr`)
- Modify: `src/optimizer/optimizer.hpp:188-196` + `src/optimizer/rewrites/param_substitution.cpp:540-565` (add `CollectBoundFunctionTableIds(const BoundStatement&)` walking `BoundTableFuncRef::referenced_table_ids` and `BoundScalarFuncExpr::referenced_table_ids`)
- Modify: `src/server/plan_cache_manager.cpp:1015-1025` (call `CollectBoundFunctionTableIds(*bound)` and `collector.AddTableId(tid)`)
- Modify: `src/optimizer/logical_plan.hpp:206-235` + `src/optimizer/physical/physical_optimizer.cpp:234-255` + `src/plan/physical_plan.hpp:48-100,494-515` (`OperatorTelemetry::custom_note`, `PhysicalTableFuncNode::projected_columns`)
- Modify: `src/plan/explain.cpp:1440-1460` and telemetry formatter (append `custom_note` to `EXPLAIN (ANALYZE, BUFFERS)` output when non-empty)
- Modify: `src/execution/pipeline.hpp:75-110` + `src/execution/pipeline.cpp` (`PipelineTelemetryTable::SetCustomNote`)
- Modify: `src/execution/operators/scan_operators.hpp:875-910` + `src/execution/operators/union_table_func.cpp:70-175` + `src/execution/pipeline_builder_scans.cpp:238-250`
- Modify: `tests/unit/function_registry_test.cpp`
- Create: `tests/unit/table_func_ext_test.cpp` (add to `rocksql_execution_tests` in `CMakeLists.txt`)

**Interfaces:**
- Consumes: `CatalogView` (already included via `catalog/catalog.hpp` in `function_context.hpp`), `OperatorMemoryPool` (`runtime/memory_pool.hpp`), `PipelineTelemetryTable`.
- Produces:
  - `FunctionBindInput`: adds `const CatalogView* catalog = nullptr;` (forward-declared `class CatalogView;` in `function_bind.hpp`).
  - `FunctionBindResult` & `TableFuncResolveResult`: both add `std::vector<uint32_t> referenced_table_ids;` (table IDs resolved during `resolve` that must participate in `CREATE VIEW` `dep_table_ids` and `PlanCacheManager` invalidation).
  - `FunctionContext`: adds `OperatorMemoryPool* operator_pool = nullptr;` and `std::span<const bool> projected_columns;` (empty span means all columns projected).
  - `TableFuncState`: adds `[[nodiscard]] virtual std::string FormatTelemetry() const { return {}; }` (optional structured `EXPLAIN ANALYZE` note).
  - `OperatorTelemetry`: adds `std::string custom_note;` and `PipelineTelemetryTable::SetCustomNote(const PhysicalPlanNode* node, std::string note)`.
  - `PhysicalTableFuncSource`: declares `OperatorMemoryPool tracker_` **first** (strictly before `state_`), wires `&tracker_` and `projected_columns_` into `FunctionContext` during `init`, and flushes `tracker_.PeakBytes()` + `state_->FormatTelemetry()` to `PipelineTelemetryTable` on EOF and in `~PhysicalTableFuncSource()` (even on early `LIMIT` or error close).

- [ ] **Step 1: Write failing unit tests for extended `TableFunction` / `FunctionBindInput` / `PhysicalTableFuncSource`**

1. In `tests/unit/function_registry_test.cpp`: add a test verifying `FunctionBindInput::catalog`, `TableFuncResolveResult::referenced_table_ids`, and `FunctionBindResult::referenced_table_ids` default-initialize cleanly and preserve populated IDs.
2. In `tests/unit/table_func_ext_test.cpp` (registered in `rocksql_execution_tests`): register a local test `TableFunction` descriptor whose `init` reserves bytes on `ctx->operator_pool`, inspects `ctx->projected_columns`, and whose `TableFuncState::FormatTelemetry()` returns `"custom_key=42"`. Test:
   - `TableFuncExtTest.OperatorMemoryPoolTrackingAndOomEnforcement`: verifies `tracker_` tracks bytes through `RootMemoryPool`, reports `peak_memory_bytes` into `PipelineTelemetryTable`, returns `0` resident bytes after `PhysicalTableFuncSource` destruction, and returns `SqlState::OUT_OF_MEMORY` (`53200`) when `init` exceeds `work_mem`.
   - `TableFuncExtTest.EarlyDestructionAndExplainTelemetryFlush` (covers Review Focus #4): stops pulling after 1 batch (simulating `LIMIT 1`), destroys `PhysicalTableFuncSource`, verifies `PipelineTelemetryTable` recorded `custom_note == "custom_key=42"` and `peak_memory_bytes > 0`, and verifies `state_` destructor runs strictly before `~OperatorMemoryPool()` (asserting `RootMemoryPool::QueryCurrentBytes() == 0` with zero ASan/use-after-free).
   - `TableFuncExtTest.ProjectedColumnsMaskThreadedToInit`: verifies `projected_columns = {true, false, true}` reaches `ctx->projected_columns` intact.

- [ ] **Step 2: Build to confirm compilation failure**

Run: `cmake --build build --target rocksql_frontend_opt_tests rocksql_execution_tests -j`
Expected: FAIL (`referenced_table_ids`, `operator_pool`, `FormatTelemetry`, `SetCustomNote` not declared).

- [ ] **Step 3: Implement the general `TableFunction` / `Binder` / `PlanCache` / `PhysicalTableFuncSource` extensions**

1. **Function contract (`src/function/`)**:
   - Add `class CatalogView;` forward decl + `const CatalogView* catalog = nullptr;` to `FunctionBindInput`, and `std::vector<uint32_t> referenced_table_ids;` to `FunctionBindResult` (`src/function/function_bind.hpp`).
   - Add `std::vector<uint32_t> referenced_table_ids;` to `TableFuncResolveResult` and `virtual std::string FormatTelemetry() const { return {}; }` to `TableFuncState` (`src/function/table_function.hpp`).
   - Add `class OperatorMemoryPool;` forward decl + `OperatorMemoryPool* operator_pool = nullptr;` + `std::span<const bool> projected_columns;` to `FunctionContext` (`src/function/function_context.hpp`).
2. **Binder & Dependency Propagation (`src/binder/`, `src/optimizer/`, `src/server/plan_cache_manager.cpp`)**:
   - Add `std::vector<uint32_t> referenced_table_ids;` to `BoundTableFuncRef` (`bound_stmt.hpp`) and `BoundScalarFuncExpr` (`bound_expr.hpp`), preserving them in `bound_expr_utils.cpp`.
   - In `BindTableFuncExpr` (`bind_from_join.cpp`) and `BindAndResolveScalar` (`bind_functions.cpp`): set `input.catalog = &catalog;` (or `&ctx.catalog`), copy `resolved.referenced_table_ids` onto the bound node, and whenever `view_state != nullptr && view_state->collect_deps && view_state->depth == 0` (using `ctx.view_expand_state` in `BindAndResolveScalar`), append `resolved.referenced_table_ids` to `direct_dep_table_ids` so `CREATE VIEW` captures direct function-referenced tables automatically.
   - Add `[[nodiscard]] std::vector<uint32_t> CollectBoundFunctionTableIds(const BoundStatement& stmt);` in `src/optimizer/optimizer.hpp` and `src/optimizer/rewrites/param_substitution.cpp` (walking `BoundTableFuncRef::referenced_table_ids` and `BoundScalarFuncExpr::referenced_table_ids` via `VisitBoundTableRefs` / `VisitBoundExprs`, returning sorted deduplicated IDs), and call it in `PlanCacheManager::BuildPlanDependencySet` (`src/server/plan_cache_manager.cpp`) so DDL on any function-referenced table invalidates cached plans automatically.
3. **Plan, Telemetry & `PhysicalTableFuncSource` (`src/plan/`, `src/execution/`)**:
   - Add `std::string custom_note;` to `OperatorTelemetry` (`src/plan/physical_plan.hpp`), `std::vector<bool> projected_columns;` to `PhysicalTableFuncNode` (threaded from `LogicalTableFunc`), `PipelineTelemetryTable::SetCustomNote` (`pipeline.{hpp,cpp}`), and render `custom_note` in `src/plan/explain.cpp` when non-empty.
   - In `PhysicalTableFuncSource` (`scan_operators.hpp`, `union_table_func.cpp`, `pipeline_builder_scans.cpp`):
     - Declare `OperatorMemoryPool tracker_;` **first** among private members (strictly before `state_`).
     - Accept optional `projected_columns`, `detail::PipelineTelemetryTable* telemetry`, and `const PhysicalPlanNode* plan_node`.
     - Populate `fctx.operator_pool = &tracker_;` and `fctx.projected_columns = projected_columns_;` before calling `func_->init(...)`.
     - Implement `FlushTelemetryOnce() noexcept` invoked on EOF (`!has_more`) and in `~PhysicalTableFuncSource()` (recording `tracker_.PeakBytes()` and `state_->FormatTelemetry()` before `state_.reset()`).

- [ ] **Step 4: Build and run tests + compile-firewall check**

Run:
```bash
cmake --build build --target rocksql_frontend_opt_tests rocksql_execution_tests rocksql_server_wire_tests -j
./build/rocksql_frontend_opt_tests --gtest_filter='FunctionRegistryTest.*'
./build/rocksql_execution_tests --gtest_filter='TableFuncExtTest.*'
python3 scripts/check_layer_deps.py
```
Expected: PASS (0 failures, 0 firewall violations).

- [ ] **Step 5: Commit**

```bash
git add src/function/ src/binder/ src/optimizer/ src/plan/ src/execution/ src/server/plan_cache_manager.cpp tests/unit/function_registry_test.cpp tests/unit/table_func_ext_test.cpp CMakeLists.txt
git commit -m "feat(function): add catalog-aware bind, table deps, memory pool, and telemetry to TableFunction"
```

---

### Task 5: Generalize `MdlExtractor::ParseStaticQualifiedName` & Full Stage 0 Verification

**Files:**
- Modify: `src/server/mdl_extractor.hpp`
- Modify: `src/server/mdl_extractor.cpp:25-130`
- Modify: `tests/unit/mdl_extractor_test.cpp`

**Interfaces:**
- Consumes: Existing `MdlExtractor` AST visitor and `TryExtractStaticSeqLiteral`.
- Produces:
  - `[[nodiscard]] bool ParseStaticQualifiedName(std::string_view raw, std::string* schema_out, std::string* name_out);` declared in `namespace rocksql` in `src/server/mdl_extractor.hpp` (replacing file-local `ParseStaticSequenceName` in `mdl_extractor.cpp`).

- [ ] **Step 1: Write failing unit tests in `tests/unit/mdl_extractor_test.cpp`**

Add tests exercising `ParseStaticQualifiedName` (covers Review Focus #5):
- Unqualified ASCII folding: `"  My_Idx "` -> `("", "my_idx")`
- Schema-qualified: `" Analytics . IDX_KG "` -> `("analytics", "idx_kg")`
- Quoted case preservation & embedded dot & escaped double quotes: `"\"My\"\"Schema\".\"idx.1\""` -> `("My\"Schema", "idx.1")`
- Malformed rejections returning `false`: `""`, `"   "`, `"a.b.c"`, `"public."`, `".idx"`, `"\"unterminated"` (plus null output pointer guard).

- [ ] **Step 2: Build to confirm compilation failure**

Run: `cmake --build build --target rocksql_server_wire_tests -j`
Expected: FAIL (`ParseStaticQualifiedName` not declared in `mdl_extractor.hpp`).

- [ ] **Step 3: Expose `ParseStaticQualifiedName` in `src/server/mdl_extractor.{hpp,cpp}`**

Move `ParseStaticSequenceName` to `rocksql::ParseStaticQualifiedName`, guard against null `schema_out`/`name_out`, reject unbalanced quotes (where `in_quotes == true` at end of input) and empty schema before `.` (`".idx"`), and update `TryExtractStaticSeqLiteral` to call `ParseStaticQualifiedName`.

- [ ] **Step 4: Run targeted test, then full regression verification suite**

Run:
```bash
cmake --build build -j
./build/rocksql_server_wire_tests --gtest_filter='*Mdl*'
ctest --test-dir build --output-on-failure -LE e2e -j
python3 scripts/check_layer_deps.py
cmake --build build --target format-check
```
Expected: ALL tests pass (100% green), `check_layer_deps.py` passes (`0` SCCs, `0` TU warnings), `format-check` passes.

- [ ] **Step 5: Commit**

```bash
git add src/server/mdl_extractor.hpp src/server/mdl_extractor.cpp tests/unit/mdl_extractor_test.cpp
git commit -m "refactor(server): generalize ParseStaticQualifiedName in MdlExtractor"
```
