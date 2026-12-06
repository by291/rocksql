# Phase 6.3 Design Specification — Unified Memory Governance & OLTP-Shielded Cooperative Arbitration (H7)

- **Date**: 2026-12-06
- **Status**: Approved
- **Parent Roadmap**: [HTAP Architecture Hardening Roadmap](2026-12-06-htap-architecture-hardening-roadmap.md) (Phase 6.3 / Target **H7**)
- **Baseline**: Phases 1–6.2 complete (`HEAD = 3837a69`, 834 non-E2E + 95 live wire E2E tests passing, 0 compiler warnings, 0 `dynamic_cast` in `src/execution/pipeline.cpp`).

---

## 1. Problem Statement & Goals

RockSQL already implements per-operator spilling (`Sort`, `TopN`, `Distinct`, `HashAgg`, `HashJoin`, `Window`, `CTE`, `MergeJoin`, `RangeJoin`, `SetOp`) and a lock-free `MemoryManager` with cooperative `ComputeArbitratedBudget()`. However, whole-repository inspection reveals **five structural HTAP memory governance gaps** (H7) that degrade mixed OLTP+OLAP workloads and leave unbounded memory blind spots:

1. **Cache-line false sharing & parallel worker slot inflation (`H7.1`)**:
   - `MemoryManager`'s four hot atomics (`spillable_bytes_`, `non_spillable_bytes_`, `active_spillable_trackers_`, `peak_bytes_`) share a single 64-byte cache line (`src/execution/memory_manager.hpp:134-138`), causing cross-core contention during parallel scans/aggregations.
   - Every parallel worker sink (`CreateWorkerSink()`), cloned operator (`CloneForWorker()`), parallel radix partition, and parallel spill worker creates an independent spillable `MemoryTracker`. A single 8-worker parallel OLAP operator increments `active_spillable_trackers_` by **8**, shrinking every concurrent OLTP session's `pool / active_n` fair share by 8x.
   - Additionally, `NestedLoopJoinState::tracker` registers as spillable despite never spilling, `HashJoinState::BuildPartition::part_tracker` uses `work_mem_bytes = 0` (charging in-memory build hash tables to `non_spillable_bytes_`), `RangeJoinState` ignores `MemoryManager` arbitration, and `TopNSink::CombineWorkerSinks` uses `Reserve` + `Release` instead of zero-spike `TransferBytesTo`.
2. **Unshielded OLTP small operators forced to spill at 64 KiB (`H7.2`)**:
   - Under OLAP saturation of `max_query_memory_bytes`, `ComputeArbitratedBudget()` pushes every spillable tracker down to `kMinArbitratedWorkMemBytes` (`64 KiB`), and `MemoryTracker::ShouldSpill()` triggers above `64 KiB` whenever `manager_->WouldExceedLimit()` is true.
   - Worse, `MemoryTracker::TryReserve()` (used by `MultiIndexScan` and `RuntimeFilter`) checks `manager_->TryReserve()` directly with zero floor bypass, failing at **0 bytes** under global saturation and forcing OLTP `MultiIndexScan` to fall back to `SeqScan` and OLTP `TopN LIMIT 100` to irreversibly fall back to external `SortSink`.
3. **Untracked / unbounded non-spillable buffers & `Portal` handoff gaps (`H7.3`)**:
   - Non-streaming `Portal` results (`SHOW`/`EXPLAIN` rows in `ExecutePortal` / `FetchPortalWireBatch`, `session_extended.cpp:799, 1219`) are stored in `portal.materialized_result` without `portal.materialized_tracker`; `QueryResultSink::TakeChunks()` releases `tracker_` immediately instead of supporting zero-gap transfer; and `ExecutePortal`'s `rows` EOF branch (`session_extended.cpp:1054`) resets `materialized_tracker` without calling `ReleaseMaterializedPayload()`.
   - `QueryResultSink::Consume()` and `Session::MaterializePortalStream()` call unconditional `Reserve()` with no non-spillable OOM cap (`53200`). Meanwhile `EXPLAIN ANALYZE` buffers all output rows in `QueryResultSink` only to discard them immediately.
   - `SubqueryExecCache::uncorrelated_results` (`exec_context.hpp:76`, `subquery_executor.cpp:437`) has no mutex, no `MemoryTracker`, and no byte cap.
   - `PhysicalUpdate::seen_target_pks_` and `PhysicalDelete::seen_target_pks_` (`dml_operators.hpp:237, 298`) grow unbounded `std::unordered_set<std::string>` on large `UPDATE ... FROM` / `DELETE ... USING` statements with neither memory tracking nor spill fallback.
4. **Disconnected `TxnWriteBuffer` resident memory (`H7.4`)**:
   - `TxnWriteBuffer` tracks per-transaction resident bytes (`stmt_mem_bytes_ + stmt_override_mem_bytes_ + committed_mem_bytes_ + undo_mem_bytes_`), but concurrent write transactions' resident RAM is invisible to `MemoryManager` and does not tighten execution arbitration or global pressure checks.
   - **Strict Layering Constraint**: `src/txn/` MUST NEVER `#include` anything from `src/execution/`.
5. **Fragmented instance memory configuration (`H7.5`)**:
   - `DbConfig` exposes independent knobs (`block_cache_bytes`, `rocksdb_write_buffer_bytes`, `max_query_memory_bytes`, `txn_buffer_spill_bytes`) with no optional top-level `total_memory_budget_bytes` to partition RocksDB + execution budgets cohesively, and no read-only `SHOW` observability for `max_query_memory` / `total_memory_budget`.

---

## 2. Hard Invariants & Backward-Compatibility Guardrails

1. **Zero Layering Violations**: `src/txn/` and `src/storage/` MUST NOT include any header from `src/execution/`. Shared lock-free transaction-memory accounting lives exclusively in `src/common/memory_accounting.hpp`.
2. **Zero `dynamic_cast` in `src/execution/pipeline.cpp`**: All operator/sink specializations remain statically typed.
3. **`MemoryManager::CurrentBytes()` Semantics Preserved**: `CurrentBytes()` MUST remain strictly `SpillableBytes() + NonSpillableBytes()` (query execution + materialized portals), NEVER including open transactions' `TxnWriteBytes()`. Existing tests (`phase5_5a_test.cpp:640, 652`, `phase5_5a_integration_test.cpp:306`) explicitly assert `CurrentBytes() == 0` while an open `BEGIN` transaction still holds `INSERT` writes. Unified visibility is exposed via `TxnWriteBytes()` and `TotalTrackedBytes() = CurrentBytes() + TxnWriteBytes()`.
4. **Embedded `QueryResult` Compatibility**: `Session::Execute()` continues to release `QueryResultSink::tracker_` upon returning embedded `QueryResult` (existing tests assert `CurrentBytes() == 0` while holding `QueryResult` in scope). Continuous ownership transfer applies strictly to `Portal::materialized_tracker`.
5. **Zero-Regression Defaults, GUC SQLSTATEs & Existing Arbitration Math**:
   - `DbConfig::total_memory_budget_bytes` defaults to `0` (preserving exact defaults: `max_query_memory_bytes = 0`, `block_cache_bytes = 128 MiB`, `rocksdb_write_buffer_bytes = 64 MiB`, `txn_buffer_spill_bytes = 16 MiB`).
   - 1-argument `MemoryManager(max_query_memory_bytes)` defaults `oltp_shield_bytes = 0`, preserving exact `ComputeArbitratedBudget()` outputs asserted by `phase5_5a_test.cpp` (`512 KiB` solo, `128 KiB` across 4 `STANDARD` trackers, `64 KiB` floor under non-spillable overflow).
   - Existing 7 read-only GUCs in `IsReadOnlyGuc()` (`session_guc.cpp:389-395`) keep returning `SqlState::FEATURE_NOT_SUPPORTED` (`0A000`) to preserve `session_timeouts_activity_test` & SLT parity; new startup-only memory GUCs (`max_query_memory`, `total_memory_budget`) use a separate `IsStartupReadOnlyGuc()` check returning `SqlState::CANT_CHANGE_RUNTIME_PARAM` (`55P02`).
6. **Zero Memory / Handle / Spill-File Leaks**: On query completion, error, `53200` OOM, cancellation, or session teardown: `CurrentBytes() == 0`, `ActiveSpillableTrackers() == 0`, `TxnWriteBytes() == 0` (after commit/rollback), and 0 orphaned `.spill` files.

---

## 3. Detailed Architecture & Component Design

### 3.1 H7.1 — Disjoint Cache-Line Aligned `MemoryManager` & Stage-Level Parallel Slot Grouping

#### A. Three Disjoint Cache-Line-Padded Buckets (`src/execution/memory_manager.hpp`)
To eliminate BOTH cache-line false sharing AND any two-counter TOCTOU / torn-subset races between OLAP and OLTP trackers, partition `MemoryManager`'s resident byte accounting into **three disjoint `alignas(64)` atomic buckets**:

```cpp
enum class MemoryClass : uint8_t {
  STANDARD = 0,       // Heavy OLAP / general spillable operators (default)
  OLTP_SHIELDED = 1,  // Non-OLAP light queries shielded from OLAP pressure
};

enum class MemoryBucket : uint8_t {
  OLAP_SPILLABLE = 0,  // Spillable trackers with MemoryClass::STANDARD
  OLTP_SHIELDED = 1,   // Spillable trackers with MemoryClass::OLTP_SHIELDED
  NON_SPILLABLE = 2,   // Non-spillable buffers (work_mem_bytes == 0)
};
```

- Read-mostly header fields (before the first padded atomic):
  - `uint64_t max_query_memory_bytes_ = 0;`
  - `uint64_t oltp_shield_bytes_ = 0;`
  - `std::shared_ptr<TxnWriteMemoryCounter> txn_write_counter_;`
- Independently padded hot atomics:
  - `alignas(64) std::atomic<uint64_t> olap_spillable_bytes_{0};`
  - `alignas(64) std::atomic<uint64_t> oltp_shielded_bytes_{0};`
  - `alignas(64) std::atomic<uint64_t> non_spillable_bytes_{0};`
  - `alignas(64) std::atomic<uint32_t> active_spillable_trackers_{0};`
  - `alignas(64) std::atomic<uint64_t> peak_bytes_{0};`
- Derived accessors:
  - `SpillableBytes() = olap_spillable_bytes_ + oltp_shielded_bytes_`
  - `OlapSpillableBytes() = olap_spillable_bytes_`
  - `OltpShieldedBytes() = oltp_shielded_bytes_`
  - `NonSpillableBytes() = non_spillable_bytes_`
  - `CurrentBytes() = olap_spillable_bytes_ + oltp_shielded_bytes_ + non_spillable_bytes_`
  - `TxnWriteBytes() = txn_write_counter_ ? txn_write_counter_->Load() : 0`
  - `TotalTrackedBytes() = CurrentBytes() + TxnWriteBytes()`
- Every `TryReserve`, `ForceReserve`, `Release`, and `TryReserveNonSpillable` updates **one single disjoint atomic** via CAS/fetch-add, making overshoot and torn subset subtraction structurally impossible.
- `TransferCategoryBytes(uint64_t bytes, MemoryBucket from, MemoryBucket to)` subtracts from `from` BEFORE adding to `to` whenever `from != to`, preserving exact `CurrentBytes()` across ALL 3×3 bucket transitions (`OLTP_SHIELDED <-> OLAP_SPILLABLE`, `OLTP_SHIELDED <-> NON_SPILLABLE`, `OLAP_SPILLABLE <-> NON_SPILLABLE`).

#### B. Race-Free Stage-Level Parallel Slot Grouping (`SpillableStageGroup`)
To ensure one parallel operator stage (with `W` worker sinks/clones or `16` radix partitions) counts as **1** arbitration slot in `active_spillable_trackers_` rather than `W` slots — AND divides the stage's fair share across its `W` active members so parallel workers never overshoot `W * pool` — introduce `SpillableStageGroup` in `src/execution/memory_manager.hpp`:

```cpp
// Shared stage-level token binding a coordinator `MemoryTracker` and all of
// its parallel worker/partition child trackers to a single arbitration slot in
// `MemoryManager::active_spillable_trackers_`.
//
// Concurrency invariant: steady-state transitions (`>= 1` -> `>= 2` and
// `>= 2` -> `>= 1`) run lock-free via CAS; only `0 <-> 1` boundary transitions
// acquire `edge_mu` so `RegisterSpillableTracker()` / `UnregisterSpillableTracker()`
// strictly match `active_members` with zero lost decrements or transient 0-dips.
struct SpillableStageGroup {
  explicit SpillableStageGroup(MemoryManager* mgr) noexcept : manager(mgr) {}

  MemoryManager* manager = nullptr;
  mutable std::mutex edge_mu;
  alignas(64) std::atomic<uint32_t> active_members{0};

  [[nodiscard]] uint32_t ActiveMemberCount() const noexcept {
    return active_members.load(std::memory_order_relaxed);
  }

  void OnMemberActivate() noexcept {
    // Lock-free fast path when stage is already registered (`cur >= 1`).
    uint32_t cur = active_members.load(std::memory_order_relaxed);
    while (cur >= 1u) {
      if (active_members.compare_exchange_weak(
              cur, cur + 1u, std::memory_order_acq_rel,
              std::memory_order_relaxed)) {
        return;
      }
    }
    // Boundary `0 -> 1` (or concurrent race near 0): serialize with `edge_mu`.
    std::lock_guard<std::mutex> lk(edge_mu);
    const uint32_t prev =
        active_members.fetch_add(1u, std::memory_order_acq_rel);
    if (prev == 0u && manager != nullptr) {
      manager->RegisterSpillableTracker();
    }
  }

  void OnMemberDeactivate() noexcept {
    // Lock-free fast path when another member keeps the stage registered (`cur >= 2`).
    uint32_t cur = active_members.load(std::memory_order_relaxed);
    while (cur >= 2u) {
      if (active_members.compare_exchange_weak(
              cur, cur - 1u, std::memory_order_acq_rel,
              std::memory_order_relaxed)) {
        return;
      }
    }
    // Boundary `1 -> 0` (or concurrent race near 1): serialize with `edge_mu`.
    std::lock_guard<std::mutex> lk(edge_mu);
    uint32_t latest = active_members.load(std::memory_order_relaxed);
    while (latest > 0u) {
      if (active_members.compare_exchange_weak(
              latest, latest - 1u, std::memory_order_acq_rel,
              std::memory_order_relaxed)) {
        if (latest == 1u && manager != nullptr) {
          manager->UnregisterSpillableTracker();
        }
        return;
      }
    }
  }
};
```

- **Preventing `W * pool` overshoot inside a parallel stage**:
  - `MemoryTracker::EffectiveWorkMemBytes()` computes the stage's arbitrated budget `stage_budget = manager_->ComputeArbitratedBudget(work_mem_bytes_, used_bytes_, mem_class_)`, and when `stage_group_ != nullptr`:
    ```cpp
    const uint32_t members =
        std::max<uint32_t>(1u, stage_group_->ActiveMemberCount());
    if (members > 1u) {
      const uint64_t member_floor = MinProtectedFloorBytes();
      return std::clamp<uint64_t>(stage_budget / members, member_floor,
                                  work_mem_bytes_);
    }
    ```
  - Result:
    - Across **different sessions**, an 8-worker parallel OLAP stage consumes **1** slot in `active_spillable_trackers_` (never shrinking concurrent OLTP sessions' share by 8x).
    - Within **that parallel stage**, its `W` active worker trackers divide `stage_budget` by `W`, so the stage's aggregate resident memory stays bounded to `1 * stage_budget` instead of `W * pool`!
- **`MemoryTracker::AttachStageGroup(std::shared_ptr<SpillableStageGroup> group)`**:
  - If the tracker is already registered standalone (`registered_spillable_ == true` and `stage_group_ == nullptr`), activates `group->OnMemberActivate()` FIRST and then calls `manager_->UnregisterSpillableTracker()` so `active_spillable_trackers_` never dips to 0.
- **All parallel operator wiring**:
  1. `SortState` / `SortSink::CreateWorkerSink()` (`sort.cpp`)
  2. `TopNState` / `TopNSink::CreateWorkerSink()` (`topn.cpp`) — attach `TopNState`'s `SpillableStageGroup` to `fallback_sort` on BOTH eager (`FALLBACK_SORT`) and lazy (`TransitionToSpillFallback` / `CombineWorkerSinks`) creation; in `CombineWorkerSinks` (`topn.cpp:745-746, 763-786`), on eviction release `old_bytes` FIRST (safe while `w->state_->tracker` still holds `need_bytes > 0` in the shared `SpillableStageGroup`), then call `w->state_->tracker.TransferBytesTo(&state_->tracker, need_bytes)` for zero peak spike!
  3. `HashAggState` / `HashAggSink::CreateWorkerSink()`, `CombineAndFinalizeParallel()` (16 radix partitions), and `HashAggWorkerSource` (`hash_agg.cpp`)
  4. `DistinctState` / `DistinctSink::CreateWorkerSink()` and `DistinctWorkerSource` (`distinct.cpp`)
  5. `HashJoinState` / `HashJoinBuildSink::CreateWorkerSink()`, `HashJoinSpillDrainWorkerOp`, AND `HashJoinState::BuildPartition::part_tracker` (`hash_join.cpp`, `join_operators.hpp:143` — change `part_tracker` from `work_mem_bytes = 0` to inherit parent `work_mem_bytes`, `mem_class`, and `stage_group`, so in-memory build partition tables are properly accounted in the spillable bucket instead of inflating `non_spillable_bytes_`!)
  6. `PhysicalWindowOperator` / `CloneForWorker()` (`window.cpp`)
  7. `CteMaterializeState` / `CteMaterializeSink::CreateWorkerSink()` (`cte.cpp`)
- **Additional operator accuracy cleanups**:
  - `NestedLoopJoinState::tracker` (`nested_loop_join.cpp:57-58`): change `work_mem_bytes` to `0` (non-spillable) because `NestedLoopBuildSink` never spills, eliminating false `active_spillable_trackers_` registration while preserving `EXPLAIN ANALYZE` `memory=` telemetry.
  - `RangeJoinState` (`range_join.cpp:170-178, 585, 606-620`): replace static `work_mem`-only spill checks with `tracker.EffectiveWorkMemBytes()` and `tracker.ShouldSpill(...)` so `RangeJoin` cooperates under global `MemoryManager` pressure.

---

### 3.2 H7.2 — OLTP-Shielded Small-Operator Protected Floor & Fairness

#### A. Monotonic Early Workload Classification (`ExecContext` + `PipelineBuilder`)
- Add two flags to `ExecContext` (`src/execution/exec_context.hpp`):
  - `bool inside_olap_query = false;` — monotonic flag propagated into all nested subqueries / `DependentJoin` / `RecursiveUnionSource` / `Build()` / `BuildExecutor()` child contexts even when `olap_gate == nullptr` (e.g., unit tests).
  - `bool is_oltp_shielded = false;` — true iff `!inside_olap_query && !olap_slot_acquired`.
- Add `PhysicalPlanKind::DISTINCT` and `PhysicalPlanKind::SET_OP` to `InspectPlanForOlap()` (`src/execution/olap_admission_gate.hpp:409-424`) so heavy full-table `DISTINCT` / `UNION` / `EXCEPT` / `INTERSECT` are classified consistently as analytical.
- **CRITICAL Construction Ordering**: Compute `const bool heavy_olap = IsHeavyOlapPlan(plan, min_parallel_rows);` inside `MakeEffectiveExecContext(txn, catalog, caller_ctx, &plan)` — strictly **BEFORE** `BuildRootComponents(...)` constructs ANY operator or `MemoryTracker`, in BOTH `PipelineBuilder::Build()` and `PipelineBuilder::BuildExecutor()`!
  - Set:
    ```cpp
    effective->inside_olap_query =
        (caller_ctx != nullptr && caller_ctx->inside_olap_query) || heavy_olap;
    effective->is_oltp_shielded =
        !effective->inside_olap_query && !effective->olap_slot_acquired;
    ```
  - Reuse `heavy_olap` directly for `PipelineExecutor::is_heavy_olap_` (eliminating duplicate tree walk too).
- Add helper `inline MemoryClass ExecMemoryClass(const ExecContext* ctx) noexcept` returning `(ctx != nullptr && ctx->is_oltp_shielded) ? MemoryClass::OLTP_SHIELDED : MemoryClass::STANDARD`, and pass it to ALL spillable operator trackers:
  - `TopNState`, `PartitionedTopNState`, `HashAggState`, `DistinctState`, `SortState`, `PhysicalMultiIndexScan`, `HashJoinState` (and `BuildPartition::part_tracker`), `PhysicalStreamAgg`, `SetOpState`, `PhysicalWindowOperator`, `MergeJoinSource`, `RangeJoinState`, `CteMaterializeState`, `WorkingTableState`, `RecursiveUnionSource`, `RuntimeFilterState`, `DmlTargetPkSet`, `UpdatePlanBuffer`.

#### B. Reserved OLTP Shield Headroom & Arbitration Rules (`MemoryManager`)
- Constructor:
  ```cpp
  explicit MemoryManager(uint64_t max_query_memory_bytes = 0,
                         uint64_t oltp_shield_bytes = 0) noexcept;
  ```
  - `Database::Open` computes `oltp_shield_bytes = std::min<uint64_t>(max_query_memory_bytes / 4u, 16ULL * 1024ULL * 1024ULL)` whenever `max_query_memory_bytes > 0`.
  - Raw 1-arg `MemoryManager(cap)` keeps `oltp_shield_bytes_ = 0`, preserving exact `phase5_5a_test.cpp` arithmetic.
- Per-operator OLTP protected floor:
  ```cpp
  static constexpr uint64_t kMaxOltpProtectedFloorBytes = 512ULL * 1024ULL;
  ```
  For `OLTP_SHIELDED` with `work_mem_bytes > 0` and `oltp_shield_bytes_ > 0`:
  ```cpp
  const uint64_t raw_oltp_floor = std::min<uint64_t>(
      work_mem_bytes,
      std::min<uint64_t>(kMaxOltpProtectedFloorBytes,
                         std::max<uint64_t>(kMinArbitratedWorkMemBytes,
                                            oltp_shield_bytes_)));
  ```
  *(For tight test caps like `128 KiB` -> `oltp_shield = 32 KiB`, `raw_oltp_floor = 64 KiB`, so tight-cap spill tests still spill at 64 KiB. For `2 MiB`+ production caps -> `oltp_shield >= 512 KiB`, `raw_oltp_floor = 512 KiB`, shielding OLTP `TopN LIMIT 100`, small `HashAgg`, and `MultiIndexScan` completely!)*
  When `stage_group_ != nullptr` and `active_members > 1`, `oltp_floor` divides by `active_members` (clamped `>= min(work_mem_bytes, kMinArbitratedWorkMemBytes)`).
- Exact arbitration & reservation methods:
  1. **`ComputeArbitratedBudget(work_mem_bytes, self_used_bytes = 0, mem_class = MemoryClass::STANDARD)`**:
     - `non_query_pressure = non_spillable_bytes_ + TxnWriteBytes()`.
     - **`STANDARD` (OLAP)**:
       - `olap_cap = (global_cap > oltp_shield_bytes_) ? (global_cap - oltp_shield_bytes_) : 0`.
       - `pool = (olap_cap > non_query_pressure) ? (olap_cap - non_query_pressure) : 0`.
       - Applies existing fair-share / `< 50%` elastic rule with floor `min_floor = min(work_mem_bytes, kMinArbitratedWorkMemBytes)`.
       - OLAP operators proactively spill **before** consuming the reserved `oltp_shield_bytes_` slice.
     - **`OLTP_SHIELDED`**:
       - Computes fair share over full `pool = (global_cap > non_query_pressure) ? (global_cap - non_query_pressure) : 0`.
       - When `oltp_shield_bytes_ > 0` and `oltp_shielded_bytes_ <= oltp_shield_bytes_`, clamps lower bound to `std::max(min_floor, raw_oltp_floor)`; once `oltp_shielded_bytes_ > oltp_shield_bytes_` (flood of concurrent OLTP queries), degrades cleanly to `min_floor`.
       - Above `raw_oltp_floor` (`512 KiB`), any unexpectedly large non-OLAP query obeys normal cooperative spilling and spills cleanly to disk.
  2. **`WouldExceedLimit(uint64_t additional_bytes = 0, MemoryClass mem_class = MemoryClass::STANDARD)`**:
     - Returns `false` when `max_query_memory_bytes_ == 0`.
     - Computes `eff_cap = (mem_class == MemoryClass::STANDARD && oltp_shield_bytes_ > 0) ? (max_query_memory_bytes_ - oltp_shield_bytes_) : max_query_memory_bytes_`.
     - Compares `TotalTrackedBytes() + additional_bytes > eff_cap` (overflow-safe).
  3. **`MemoryTracker::ShouldSpill(additional_bytes)`**:
     - Checks `used_bytes_ + additional_bytes > EffectiveWorkMemBytes()`.
     - Computes `protected_floor`:
       - `STANDARD`: `min(work_mem_bytes_, kMinArbitratedWorkMemBytes)`.
       - `OLTP_SHIELDED`: `oltp_floor` (when `oltp_shield_bytes_ > 0` and `manager_->OltpShieldedBytes() + additional_bytes <= manager_->OltpShieldBytes()`), else `min(work_mem_bytes_, kMinArbitratedWorkMemBytes)`.
     - If `used_bytes_ + additional_bytes <= protected_floor`, returns `false`.
     - Otherwise returns `manager_->WouldExceedLimit(additional_bytes, mem_class_)`.
  4. **`MemoryTracker::TryReserve(bytes)`** (eliminates `MultiIndexScan` / `RuntimeFilter` 0-byte failure under OLAP saturation):
     - Checks `EffectiveWorkMemBytes()` as today.
     - Calls `manager_->TryReserve(bytes, bucket, allow_oltp_shield_bypass)`:
       - For `MemoryBucket::OLAP_SPILLABLE`: atomic CAS on `olap_spillable_bytes_` enforcing `TotalTrackedBytes() + bytes <= olap_cap`.
       - For `MemoryBucket::OLTP_SHIELDED`: atomic CAS on `oltp_shielded_bytes_`:
         - Normal check: `TotalTrackedBytes() + bytes <= max_query_memory_bytes_`.
         - Shield bypass (when `allow_oltp_shield_bypass == true`, i.e., `used_bytes_ + bytes <= oltp_floor` and `oltp_shield_bytes_ > 0`): succeeds as long as `cur_oltp + bytes <= oltp_shield_bytes_` (guaranteed strictly bounded by `oltp_shield_bytes_` via single-atomic CAS, even if OLAP transiently overshot `olap_cap` before its next spill check!).

---

### 3.3 H7.3 — Seamless `Portal` Ownership Transfer & Non-Spillable Backpressure

#### A. Zero-Gap `Portal` Tracking & `EXPLAIN ANALYZE` Zero-Buffer Discard
- **`QueryResultSink` (`src/execution/operator_base.hpp`, `src/execution/pipeline.cpp`)**:
  - Add `bool discard_results_ = false;` constructor flag (`explicit QueryResultSink(const ExecContext* exec_ctx = nullptr, bool discard_results = false)`). When `discard_results_ == true`, `Consume()` increments `total_rows_ += row_count` and discards chunks with **0 bytes** allocated/reserved.
  - Plumb optional `bool discard_results = false` through `PipelineBuilder::BuildExecutor(...)` and `session_detail::ExecutePhysicalPlanInTxn(...)`, passing `discard_results = true` strictly in `Session::ExecuteExplain()` (`src/server/session_ddl.cpp:1776`) for `EXPLAIN ANALYZE`.
  - Keep small-batch `QueryResultSink::Consume()` initial allocation compact (`new_cap = row_count` when `chunks_.empty() && row_count < 512u`, scaling to `kStandardVectorSize = 1024` for larger batches or 2nd+ chunks) so 256–511-row results don't waste 2x–4x vector capacity.
  - Extend `QueryResultSink::TakeChunks(MemoryTracker* dst_tracker = nullptr) noexcept` and `PipelineExecutor::TakeResultChunks(MemoryTracker* dst_tracker = nullptr)` to transfer tracked bytes zero-spike via `tracker_.TransferBytesTo(dst_tracker, tracker_.used_bytes())` when `dst_tracker != nullptr`, while preserving existing `Release()` semantics when `dst_tracker == nullptr` (Guardrail #4).
- **Non-streaming `Portal` tracking (`src/server/session_extended.cpp`)**:
  - In `Session::ExecutePortal()` (`:798-800`) and `Session::FetchPortalWireBatch()` (`:1218-1220`), on the `!is_streamable` branch returned by `OpenStreamingQuery()`:
    - When `!non_streaming.chunks.empty()` or `!non_streaming.rows.empty()`, construct `portal_tracker = std::make_unique<MemoryTracker>(db_->memory_manager(), /*work_mem_bytes=*/0, MemoryClass::STANDARD)`, compute exact byte size (`EstimateChunkMemoryBytes` for chunks + `EstimateRowsMemoryBytes` for rows), call `portal_tracker->TryReserveNonSpillable(bytes)` (failing cleanly with `53200 OUT_OF_MEMORY` if exceeded), and attach `portal.materialized_tracker = std::move(portal_tracker)`.
  - Fix `Session::ExecutePortal()` `rows` EOF branch (`:1054`) to call `portal.ReleaseMaterializedPayload()` consistently (freeing both `materialized_result.rows` and `materialized_tracker` while retaining `columns` & `command_tag`, matching `:1032` and `FetchPortalWireBatch` `:1519`).

#### B. Non-Spillable Backpressure (`SqlState::OUT_OF_MEMORY` `53200`)
- Add `SqlState::OUT_OF_MEMORY` (`"53200"`) and `SqlState::CANT_CHANGE_RUNTIME_PARAM` (`"55P02"`) to `src/common/status.hpp` and `src/common/status.cpp`.
- Add `[[nodiscard]] bool MemoryManager::TryReserveNonSpillable(uint64_t bytes, bool oltp_tiny_grace = false) noexcept`:
  - When `max_query_memory_bytes_ == 0`: accounts via `ForceReserve(bytes, MemoryBucket::NON_SPILLABLE)` and returns `true`.
  - When `max_query_memory_bytes_ > 0`:
    - `hard_cap = oltp_tiny_grace ? SaturatingAddVal(max_query_memory_bytes_, kMinArbitratedWorkMemBytes) : max_query_memory_bytes_;` *(bounded to at most +64 KiB grace strictly for tiny OLTP results, never compounding with `oltp_shield_bytes_`!)*.
    - Atomically CAS-increments `non_spillable_bytes_` iff `cur_non_spill + bytes <= hard_cap` (checking ONLY `non_spillable_bytes_`, so concurrent spillable OLAP usage never causes a spurious `53200` on normal non-spillable buffers while tightening the spillable pool immediately!), and updates `peak_bytes_`.
- Add `[[nodiscard]] bool MemoryTracker::TryReserveNonSpillable(uint64_t bytes) noexcept` calling `manager_->TryReserveNonSpillable(bytes, mem_class_ == MemoryClass::OLTP_SHIELDED && used_bytes_ + bytes <= kMinArbitratedWorkMemBytes)`.
- Wire `TryReserveNonSpillable` across ALL non-spillable growth sites (returning `Status::Error(SqlState::OUT_OF_MEMORY, ...)` cleanly on failure with zero leaked bytes):
  1. **`QueryResultSink::Consume()` (`pipeline.cpp:185-235`)**:
     - New-chunk path: compute `chunk_bytes = EstimateChunkMemoryBytes(owned)` before pushing; call `tracker_.TryReserveNonSpillable(chunk_bytes)` — on failure, discard `owned` and return `53200`.
     - Coalescing path: record `prev_size = chunks_.back().size()` and estimate exact incoming string/row delta (or append and if `new_bytes > last_chunk_tracked_bytes_` call `TryReserveNonSpillable(delta)`; on failure, truncate `chunks_.back().SetSize(prev_size)` / roll back cleanly and return `53200` — never falling back to unconditional `Reserve()`!).
  2. **`Session::MaterializePortalStream()` (`session_streaming.cpp:539-634`)**:
     - Change `append_slice` lambda to return `Status`, calling `local_tracker->TryReserveNonSpillable(...)` instead of unconditional `Reserve(...)`.
     - On `53200` failure in EITHER the residual `current_chunk` splice (`:580`) OR the drain loop (`:631`): call `olap_burst_guard.Release()`, `AbortStreamingState(st, !st->is_idle_autocommit)`, `stream.reset()`, set `portal.failed_status = err`, and return `err`.
  3. **`SubqueryExecCache` (`subquery_executor.cpp:430-445`)** and **non-streaming `Portal` rows (`session_extended.cpp:799, 1219`)**.

#### C. Thread-Safe, Tracked `SubqueryExecCache`
- Add `EstimateValueMemoryBytes(const Value& v) noexcept` and `EstimateRowsMemoryBytes(const std::vector<std::vector<Value>>& rows) noexcept` in `src/execution/tuple_utils.{hpp,cpp}` (recursively accounting `TEXT`/`BYTEA`/`NUMERIC`/`JSONB`/`ARRAY`/`STRUCT` heap allocations), plus `EstimateCachedSubqueryResultBytes(const CachedSubqueryResult&)` accounting `scalar_value`, `rhs_values`, and `encoded_keys` (string bytes + hash-node overhead).
- Upgrade `SubqueryExecCache` (`src/execution/exec_context.hpp`, `src/execution/pipeline.cpp`):
  - Constructor `explicit SubqueryExecCache(MemoryManager* mgr = nullptr, MemoryClass mem_class = MemoryClass::STANDARD)` initializes `MemoryTracker tracker(mgr, /*work_mem_bytes=*/0, mem_class)` (constructed in `MakeEffectiveExecContext` AFTER `is_oltp_shielded` is computed).
  - Add `mutable std::mutex mu;` and store `std::unordered_map<uint64_t, std::shared_ptr<const CachedSubqueryResult>> uncorrelated_results;` so lookups return a safe owning `std::shared_ptr<const CachedSubqueryResult>` outside `mu` (immune to concurrent rehash invalidation).
  - Double-checked insertion in `subquery_executor.cpp:435-443`: acquire `mu`, **re-check `uncorrelated_results.find(sub.subquery_id)` BEFORE calling `tracker.TryReserveNonSpillable(est_bytes)`** (preventing duplicate reservations if two threads miss concurrently), return `53200` on cap failure, and insert only on success. Preserve local uncached evaluation when `subquery_cache == nullptr || sub.subquery_id == 0`.

#### D. Tracked & Spillable `seen_target_pks_` (`DmlTargetPkSet`) + `UpdatePlanBuffer` Tracking
- Introduce a PIMPL helper `DmlTargetPkSet` (`src/execution/operators/dml_target_pk_set.{hpp,cpp}`) — keeping `dml_operators.hpp` decoupled from `txn/spill_store.hpp`:
  - `MemoryTracker tracker_` initialized with `(exec_ctx->memory_manager, eff_budget, ExecMemoryClass(exec_ctx))`, where `eff_budget = (exec_ctx->work_mem_bytes > 0) ? exec_ctx->work_mem_bytes : txn_->spill_config().spill_bytes`.
  - Spill directory resolution: `(!exec_ctx->spill_dir.empty() ? exec_ctx->spill_dir : txn_->spill_config().spill_dir)`.
  - `std::unordered_set<std::string> mem_set_;` (O(1) hot path when unspilled).
  - `std::unique_ptr<SortedSpillStore> spill_store_;` (lazily created ONLY on first spill, prefix `dml_seen_pk_<txn_id>`, auto-compacting via `CompactRuns(nullptr)` when `RunCount() >= kDmlPkMaxRunsBeforeCompaction` (`8`) and syncing `total_disk_bytes_ = spill_store_->TotalDiskBytes()`).
  - `Result<bool> MarkAndCheckFirstSeen(std::string_view pk_key)`:
    1. Fast path: `if (mem_set_.find(pk_key) != mem_set_.end()) return false;`
    2. If `spill_store_ != nullptr`: `auto hit = spill_store_->Contains(pk_key);` (exact `SortedSpillStore::Contains` API at `spill_store.hpp:207`). If `hit.value()` -> `return false;`.
    3. `entry_bytes = sizeof(std::string) + pk_key.size() + 48u`.
    4. If `can_spill && tracker_.ShouldSpill(entry_bytes) && !mem_set_.empty()`:
       - Sort `mem_set_` keys ascending, append one sorted run of `(key, "")` to `spill_store_`, record `tracker_.RecordSpill(...)`, swap-clear `std::unordered_set<std::string>().swap(mem_set_)` (releasing hash bucket heap RAM, not just `.clear()`!), and `tracker_.Release(tracker_.used_bytes())`.
       - Compact if `RunCount() >= 8`; update `total_disk_bytes_ = spill_store_->TotalDiskBytes()`; enforce `max_write_bytes_` (`53400 configuration_limit_exceeded`).
    5. Insert `pk_key` into `mem_set_` and `tracker_.Reserve(entry_bytes)`. Return `true`.
- Replace `std::unordered_set<std::string> seen_target_pks_` in `PhysicalUpdate` and `PhysicalDelete` (`dml_operators.hpp:237, 298`) with `std::unique_ptr<DmlTargetPkSet> seen_target_pks_` (lazily allocated ONLY when `has_from_clause_ == true`).
- Wire `UpdatePlanBuffer` (`update_plan_buffer.{hpp,cpp}`, single caller at `update.cpp:317`) to accept optional `(MemoryManager*, MemoryClass)` and maintain an internal `MemoryTracker tracker_` (`work_mem_bytes = spill_bytes_`, so `spill_bytes_ == 0` stays disabled), syncing `tracker_` cleanly with `ResidentMemBytes()` delta and triggering `MaybeSpill()` whenever `ResidentMemBytes() >= spill_bytes_ || tracker_.ShouldSpill()`.

---

### 3.4 H7.4 — Global `TxnWriteBuffer` Resident Accounting (Zero Layer Violation)

#### A. Shared Lock-Free Counter in `src/common/memory_accounting.hpp`
Create a header-only `src/common/memory_accounting.hpp` (depends only on `<atomic>`, `<cstdint>`, `<limits>` — zero `txn/ -> execution/` dependency):

```cpp
namespace rocksql {

struct TxnWriteMemoryCounter {
  alignas(64) std::atomic<uint64_t> resident_bytes{0};
  alignas(64) std::atomic<uint64_t> peak_bytes{0};
  uint64_t global_memory_cap_bytes = 0;

  void Add(uint64_t bytes) noexcept;
  void Sub(uint64_t bytes) noexcept;
  [[nodiscard]] uint64_t Load() const noexcept;
  [[nodiscard]] uint64_t Peak() const noexcept;
};

}  // namespace rocksql
```

#### B. Drift-Proof `TxnWriteBuffer` Integration (`src/txn/txn_write_buffer.{hpp,cpp}`)
- Add `std::shared_ptr<TxnWriteMemoryCounter> global_mem_counter_;` and `size_t tracked_resident_bytes_ = 0;` to `TxnWriteBuffer` (default `nullptr` for standalone unit tests).
- Append optional `std::shared_ptr<TxnWriteMemoryCounter> mem_counter = nullptr` to `TxnManager` constructor (`txn_manager.hpp:83-85`) so all existing unit-test callers compile unchanged.
- Single private helper `TxnWriteBuffer::SyncGlobalMemoryAccounting() noexcept` computes `cur = stmt_mem_bytes_ + stmt_override_mem_bytes_ + committed_mem_bytes_ + undo_mem_bytes_` and applies exact delta `(cur - tracked_resident_bytes_)` to `global_mem_counter_`, called on every mutating exit path (`BufferPut`, `BufferDelete`, `RecordReadCommittedConflictTs`, `FlushStmt`, `FlushStmtOverrides`, `FlushCommitted`, `FlushUndo`, `PopUndoChunk`, `PromoteStatementEntry`, `CommitStatement`, `RollbackStatement`, `UnwindUndoTo`, `RollbackToSavepoint`, `ReleaseSavepoint`, `Clear`), with self-assignment guard (`if (this == &other) return *this;`) + `Clear()` before move in move-assign and transfer of `(global_mem_counter_, tracked_resident_bytes_)` in move ctor/assign.
- Cooperative write-buffer tightening in `MaybeSpillStatement()` / `MaybeSpillBoundary()`:
  - When `config_.spill_bytes > 0` AND `global_mem_counter_ != nullptr` AND `global_mem_counter_->global_memory_cap_bytes > 0` AND `global_mem_counter_->Load() >= global_mem_counter_->global_memory_cap_bytes / 2u`:
    - Tighten effective spill threshold to **`std::min<uint64_t>(config_.spill_bytes, std::max<uint64_t>(256ULL * 1024ULL, config_.spill_bytes / 4u))`** (strictly `<= config_.spill_bytes`, never inflating tiny test `spill_bytes`!).

---

### 3.5 H7.5 — Unified Instance Memory Budget Coordination (`DbConfig`, `CliConfig`, `Database`, `SHOW`)

- **`DbConfig` (`src/common/config.hpp`)**:
  - Constants: `kMinTotalMemoryBudgetBytes = 32 MiB`, `kMaxTotalMemoryBudgetBytes = 256 GiB`.
  - Add:
    - `uint64_t total_memory_budget_bytes = 0;` (`0` = independent-knob mode, 100% backward compatible).
    - Optional explicitness flags (default `false`, set by `CliConfig` via `CLI::Option*` presence or programmatically if a caller wants an explicit budget equal to the default): `bool block_cache_bytes_explicit = false;`, `bool rocksdb_write_buffer_bytes_explicit = false;`.
- **`Database::Open()` (`src/server/database.cpp`) Ordering & Derivation**:
  1. **BEFORE `RocksEngine::Open` (`:129`)**: If `normalized.total_memory_budget_bytes > 0`:
     - Clamp `total = std::clamp(normalized.total_memory_budget_bytes, kMinTotalMemoryBudgetBytes, kMaxTotalMemoryBudgetBytes)`.
     - `normalized.total_memory_budget_bytes = total`.
     - Derive `block_cache_bytes` (`35%` of `total`, clamped `[1 MiB, 64 GiB]`) iff `!cfg.block_cache_bytes_explicit && (cfg.block_cache_bytes == kDefaultBlockCacheBytes || cfg.block_cache_bytes == 0)`.
     - Derive `rocksdb_write_buffer_bytes` (`15%` of `total`, clamped `[4 MiB, 16 GiB]`) iff `!cfg.rocksdb_write_buffer_bytes_explicit && (cfg.rocksdb_write_buffer_bytes == kDefaultRocksDbWriteBufferBytes || cfg.rocksdb_write_buffer_bytes == 0)`.
     - Derive `max_query_memory_bytes` (iff `cfg.max_query_memory_bytes == 0`):
       - `const uint64_t storage_sum = normalized.block_cache_bytes + normalized.rocksdb_write_buffer_bytes;`
       - If `storage_sum >= total`, return `Status::Error(SqlState::INVALID_PARAMETER_VALUE, "block_cache_bytes + rocksdb_write_buffer_bytes must be smaller than total_memory_budget_bytes")` (never silently overshooting `total_memory_budget_bytes`!).
       - `normalized.max_query_memory_bytes = std::max<uint64_t>(MemoryManager::kMinArbitratedWorkMemBytes, total - storage_sum);`
  2. **BEFORE `TxnManager` (`:154`)**: Construct `memory_manager = std::make_unique<MemoryManager>(normalized.max_query_memory_bytes, eff_oltp_shield)` where `eff_oltp_shield = (normalized.max_query_memory_bytes > 0) ? std::min<uint64_t>(normalized.max_query_memory_bytes / 4u, 16ULL * 1024ULL * 1024ULL) : 0u`. Pass `memory_manager->txn_write_counter()` into `TxnManager`.
  3. Store post-derivation `normalized` in `Database::config_` so `SHOW max_query_memory` and `SHOW total_memory_budget` reflect effective budgets.
  4. Expose `Database::GetMemorySnapshot()` returning `DatabaseMemorySnapshot` (configured caps + live `MemoryManager` `olap_spillable_bytes`, `oltp_shielded_bytes`, `non_spillable_bytes`, `txn_write_bytes`, `active_spillable_trackers`, `peak_bytes` + live RocksDB `block_cache_usage_bytes` & `rocksdb_write_buffer_usage_bytes`).
- **`CliConfig` (`src/server/cli_config.cpp`)**:
  - Add `--total-memory-budget` (env `ROCKSQL_TOTAL_MEMORY_BUDGET`, range `[0, 256 GiB]`, rejecting `(0, 32 MiB)` with a clear error).
  - Track `CLI::Option*` presence on `--block-cache-bytes` and `--rocksdb-write-buffer-bytes` (setting `block_cache_bytes_explicit` / `rocksdb_write_buffer_bytes_explicit` only when user actually passed a non-zero value, preserving `--block-cache-bytes=0` behavior in `phase6_1_test.cpp:177-187`).
  - Register `ROCKSQL_TOTAL_MEMORY_BUDGET` in `ValidateUnconsumedEnvVars(...)`.
- **Read-Only `SHOW` Observability (`src/server/session_guc.cpp`)**:
  - Add `IsStartupReadOnlyGuc(std::string_view name)` matching `max_query_memory` and `total_memory_budget`, returning `SqlState::CANT_CHANGE_RUNTIME_PARAM` (`55P02`) on `SET` / `RESET` (leaving existing `IsReadOnlyGuc()` untouched at `0A000`!).
  - In `ExecuteShowGuc()`, format `db_->config().max_query_memory_bytes` and `db_->config().total_memory_budget_bytes` using existing `FormatWorkMemBytes(...)` (`"0B"` when `0`, handling `db_ == nullptr` cleanly).

---

## 4. Verification Plan

1. **Unit Tests (`tests/unit/phase6_3_test.cpp` + `logging_cli_test.cpp`)**:
   - `H7MemoryManagerAlignmentDisjointBucketsAndStageGroup`: `static_assert` `alignas(64)` separation; 8 concurrent worker trackers in one `SpillableStageGroup` register as `1` active slot, divide `stage_budget / 8` (no `W * pool` overshoot), preserve `ActiveSpillableTrackers() == 1` across `0 <-> 1` stress races and `TransferBytesTo`, and return to `0` on cleanup; all 3×3 `TransferCategoryBytes` transitions preserve exact `CurrentBytes()`.
   - `H7OltpShieldedFloorAndMultiIndexTryReserve`: under heavy OLAP (`STANDARD`) saturation of `max_query_memory_bytes`, `OLTP_SHIELDED` `TopN LIMIT 50` and `MultiIndexScan::TryReserve` stay 100% in RAM with `0` spills and `0` SeqScan fallbacks, nested subqueries inside OLAP inherit `inside_olap_query = true` (`STANDARD`), and an unexpectedly large `OLTP_SHIELDED` query exceeding `512 KiB` still spills cleanly.
   - `H7PortalTransferNonSpillableCapAndExplainDiscard`: non-streaming `Portal` handoff tracks resident bytes in `NonSpillableBytes()` until EOF/`ClosePortal`; runaway `QueryResultSink` / `MaterializePortalStream` / `SubqueryExecCache` fail cleanly with `53200 out_of_memory` and leave `CurrentBytes() == 0`; `EXPLAIN ANALYZE` discards rows with `0` result-buffer bytes.
   - `H7DmlTargetPkSetSpillAndExactParity`: `UPDATE ... FROM` and `DELETE ... USING` with large multi-match joins under tight `work_mem` spill `DmlTargetPkSet` via `SortedSpillStore::Contains`, compact runs, preserve exact PostgreSQL "at-most-once target row" semantics, and unlink all `.spill` files.
   - `H7TxnWriteBufferGlobalAccountingZeroDrift`: stress puts, overwrites, savepoint rollbacks, spills, move-ctor/assign (including self-assign), commits, and aborts — asserting `TxnWriteBytes()` tracks exact resident bytes and returns to `0`, while `CurrentBytes()` remains `0` during an open transaction.
   - `H7UnifiedTotalMemoryBudgetAndCli`: `total_memory_budget_bytes` proportional derivation (35%/15%/50%), explicit sub-knob preservation + overflow rejection, `Database::GetMemorySnapshot()`, `SHOW max_query_memory` / `SHOW total_memory_budget` + `55P02` `SET` rejection, and `CliConfig` flag/env parsing.
2. **Integration Tests (`tests/integration/phase6_3_integration_test.cpp`)**:
   - Mixed HTAP memory storm: concurrent parallel OLAP `HashAgg` / `Sort` / `HashJoin` saturating a tight `total_memory_budget_bytes` alongside concurrent OLTP `ORDER BY ... LIMIT 20` (`TopN`), `MultiIndexScan`, and bulk `UPDATE ... FROM` — verifying OLTP `TopN` records **0 spills**, `ActiveSpillableTrackers()` stays bounded by stage count (not worker count), and post-storm `CurrentBytes() == 0`, `TxnWriteBytes() == 0`, `ActiveSpillableTrackers() == 0`, and `0` leaked `.spill` files.
3. **Live Wire E2E Tests (`tests/e2e/test_phase6_3_memory_governance.py`)**:
   - Start `rocksql-server` with `--total-memory-budget=64MB` (and tight `--max-query-memory`), verify `SHOW total_memory_budget` / `SHOW max_query_memory`, `SET` rejection (`55P02`), suspended portal memory tracking + `53200` OOM recovery without corrupting the connection, and mixed OLTP `TopN LIMIT 20` (`0` spills in `EXPLAIN ANALYZE`) under concurrent OLAP pressure.
4. **Mandatory Final 4-Step Gate**:
   - `rg -n 'dynamic_cast' src/execution/pipeline.cpp` -> 0 matches
   - `cmake --build build -j` -> 0 errors, 0 warnings
   - `ctest --test-dir build --output-on-failure -LE e2e -j 4` -> 100% PASS
   - `ctest --test-dir build --output-on-failure -L e2e` -> 100% PASS
