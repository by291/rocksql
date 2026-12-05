# Phase 5.5a Design: Chunk-Backed Zero-Copy `QueryResultSink`, Dynamic `MemoryManager` Arbitration & Out-of-Core Block-Paged Sliding Window

**Date**: 2026-12-06
**Roadmap Milestone**: Phase 5.5a (Bottleneck **E5-b** in [Executor v2 Roadmap](2026-12-05-executor-v2-roadmap-and-refactoring.md))
**Predecessors**: Phase 5.1a (`Streaming LEFT/FULL HJ + LZ4 Spill + Local Telemetry`), Phase 5.4a (`Native Parallel Interfaces`), Phase 5.4b (`Radix Parallel Finalize + DAG Scheduler + Yield-on-Full Gather`)
**Status**: Approved (Builder-Checked)

---

## 1. Intent & Why Now

After Phases 5.1–5.4b eliminated per-row expression boxing, vectorized hash/agg/sort kernels, and unlocked full native parallelism + DAG concurrency, three remaining memory-governance and data-movement hazards (**Bottleneck E5-b**) remain on the critical path (while keeping RockSQL's row-oriented RocksDB KV storage intact for HTAP OLTP workloads):

1. **Unmonitored `Value`-Boxed Result Materialization (`QueryResultSink` & Suspended Portals)**:
   - `QueryResultSink::Consume()` (`src/execution/pipeline.cpp:154-196`) boxes every output row into `std::vector<std::vector<Value>>` via `ExtractChunkRow()` with **zero `MemoryManager` accounting**, and `CombineWorkerSinks()` copies boxed rows across workers.
   - `Session::MaterializeSuspendedPortal()` (`src/server/session_streaming.cpp:574-605`) likewise boxes every row of a suspended in-transaction portal into `std::vector<std::vector<Value>>`, forcing `Session::FetchPortalWireBatch()` (`src/server/session_extended.cpp:1302-1342`) and `PgWire::SendQueryResult()` / `wire_async::SendQueryResult()` (`src/server/wire/pg_wire.cpp:851, 1193`) to re-encode from boxed `Value` tuples even though columnar `wire_detail::AppendDataChunkRows()` (`src/server/wire/wire_codec.hpp:149`) already exists.
2. **Static Per-Operator `work_mem` Without Cooperative Arbitration (`MemoryManager`)**:
   - `MemoryManager` (`src/execution/memory_manager.{hpp,cpp}`) is currently a flat global atomic counter (`current_bytes_`, `max_query_memory_bytes_`) paired with static per-operator `work_mem_bytes_`.
   - Under concurrent blocking operators (parallel workers, concurrent DAG branches, or concurrent sessions sharing a finite `max_query_memory_bytes`), first-come operators consume the entire global ceiling while newly arriving operators observe `WouldExceedLimit() == true` immediately and thrash to disk at 0 bytes.
3. **Full-Partition RAM Reload on Spilled Sliding/Navigation Windows (`PhysicalWindowOperator`)**:
   - `PhysicalWindowOperator::PreparePartitionForEmit()` (`src/execution/operators/window.cpp:2343-2376`) handles streaming-eligible windows in 2-pass $O(1)$-RAM mode, but for any spilled partition containing sliding frames (`ROWS`/`GROUPS`/`RANGE` with offsets), `EXCLUDE`, `LAG`, `LEAD`, `NTH_VALUE`, or general `FIRST_VALUE`/`LAST_VALUE`, it **reloads the entire spilled partition back into `emit_tuples_` in RAM**, violating `work_mem` and risking OOM on large partitions.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **Chunk-Backed, Memory-Tracked `QueryResultSink` & Zero-Copy Wire Encoding**:
   - Replace `QueryResultSink`'s internal `std::vector<std::vector<Value>>` buffer with memory-tracked, coalesced columnar `DataChunk`s (`MemoryTracker` bound to `exec_ctx->memory_manager`), O(W) pointer-move `CombineWorkerSinks()` with zero peak-RAM doubling (`MemoryTracker::TransferBytesTo`), and O(1) `TakeChunks()` / lazy `TakeRows()`.
   - Add columnar `std::vector<DataChunk> chunks` to `QueryResult`, stream directly via `wire_detail::AppendDataChunkRows()` in `PgWire::SendQueryResult()`, `wire_async::SendQueryResult()`, and `Session::FetchPortalWireBatch()`, and convert `Session::MaterializeSuspendedPortal()` to store memory-tracked `DataChunk`s instead of boxed `Value` rows.
   - Preserve 100% backward compatibility with existing embedded C++ APIs (`Session::Execute()` returning populated `QueryResult::rows`, `PipelineExecutor::TakeResultRows()` / `result_rows()`, and `Session::ExecutePortal()`).
2. **DuckDB-Style Cooperative Dynamic Memory Arbitration in `MemoryManager`**:
   - Introduce wait-free cooperative spillable-tracker arbitration inside `MemoryManager` + `MemoryTracker` (splitting `spillable_bytes_` vs `non_spillable_bytes_` atomics and registering on `0 -> >0` transitions) so `MemoryManager` dynamically computes each active spillable operator's fair effective budget `EffectiveWorkMemBytes()` under a configured `max_query_memory_bytes` ceiling without ever returning `0` (`UNLIMITED`) or causing 1-row spill thrash.
   - Preserve exact PostgreSQL `work_mem` semantics (an operator never exceeds its configured `work_mem_bytes` when `work_mem_bytes > 0`) and **zero-overhead fast paths** when `max_query_memory_bytes == 0` or only 1 operator is active.
3. **True Out-of-Core Block-Paged Sliding Window (`PhysicalWindowOperator`)**:
   - Eliminate the full-partition RAM reload at `window.cpp:2343-2376` with a **byte-and-row-bounded paged `SequentialSpillFile` + single-representation bounded LRU `WindowPageCache` + shared-budget Page-Level Summary Segment Tree** supporting **every** PostgreSQL window feature (`ROWS`, `GROUPS`, `RANGE` numeric & temporal with `NaN > +Inf` and mixed-NULL pages, all 4 `EXCLUDE` modes, `LAG`/`LEAD`/`FIRST_VALUE`/`LAST_VALUE`/`NTH_VALUE`, `RANK`/`DENSE_RANK`/`PERCENT_RANK`/`CUME_DIST`/`NTILE`/`ROW_NUMBER`, dynamic per-row offsets, and arbitrary aggregates including `MIN`/`MAX` dynamic-byte tracking, `STRING_AGG`/`ARRAY_AGG`, and `FILTER (WHERE ...)`), strictly keeping resident RAM bounded by `work_mem` and leaking 0 bytes / 0 `.spill` files.

### Non-Goals
- Removing `QueryResult::rows` from the embedded C++ test/API surface (would churn hundreds of existing tests with no wire benefit).
- Allowing a single operator to exceed an explicitly configured `work_mem` (e.g. `SET work_mem = '64KB'`) by borrowing global RAM (would violate PG semantics and break deterministic spill tests).
- Specialized `PhysicalRangeJoin` / `PhysicalAsOfJoin`, advanced Runtime Filters, or CPU/IO/Wait profiling (deferred to Phase 5.5b).

### Anti-Goals
- **No `CurrentBytes() > 0` leaks after query or portal completion**: Embedded tests assert `db->memory_manager()->CurrentBytes() == 0` while holding a returned `QueryResult` in scope and after an exhausted portal reaches EOF (`!suspended`); execution-scoped `QueryResultSink` reservations release upon `TakeChunks()` / `TakeRows()` / destruction, and materialized `Portal` chunks + `materialized_tracker` release immediately upon reaching EOF (`!suspended`), `ClosePortal()`, re-bind, abort, or teardown.
- **No OLTP regression (Guardrails G1/G2)**: Small queries, `max_query_memory_bytes == 0`, and in-memory window partitions (`!was_spilled`) incur zero extra mutex locks, zero spill file creation, and zero page-cache overhead.
- **No `dynamic_cast` in `src/execution/pipeline.cpp`**.

---

## 3. Approaches Considered

### Approach 1 (Selected): Native Dual-Track Chunked `QueryResult`, Cooperative `MemoryManager` Arbitration & Block-Paged Sliding Window
- **Pillar 1**: `QueryResultSink` stores coalesced, memory-tracked `DataChunk`s (with O(1) `TakeChunks()`, zero-spike `TransferBytesTo`, and on-demand `TakeRows()`); `QueryResult` gains `chunks` + `TotalRowCount()` so all PG Wire paths (`SendQueryResult`, `wire_async::SendQueryResult`, `MaterializeSuspendedPortal` -> `FetchPortalWireBatch`) encode directly from `DataChunk` via `AppendDataChunkRows()` with zero `Value` boxing, while embedded `Session::Execute()` preserves `QueryResult::rows` compatibility.
- **Pillar 2**: `MemoryTracker` transparently registers/unregisters on `0 -> >0` / `>0 -> 0` transitions when `max_query_memory_bytes > 0 && work_mem_bytes > 0`, dynamically tightening each active operator's `EffectiveWorkMemBytes()` fairly (strictly clamped to `[min(W, 64 KiB), W]`) under global pressure while remaining lock-free when `max_query_memory_bytes == 0`.
- **Pillar 3**: Replace `window.cpp:2343-2376` full-partition reload with byte-and-row-bounded paged blocks in `SequentialSpillFile` (`NewRangeReader`), a single-representation (`DataChunk`) bounded LRU `WindowPageCache`, an $O(P)$ Pass-1 page-crossing peer-group & mixed-NULL/`NaN` fence table, and a shared-budget Page-Level Summary Segment Tree so every sliding/navigation/`EXCLUDE` window evaluates out-of-core in bounded RAM.

### Approach 2 (Rejected): Remove `QueryResult::rows` Repository-Wide + Global `work_mem` Override
- Deleting `QueryResult::rows` would require modifying hundreds of unit/integration tests without improving wire performance beyond Approach 1, and overriding explicit `work_mem` would break PostgreSQL `work_mem` expectations and deterministic `work_mem = '64KB'` spill tests.

---

## 4. Detailed Architecture & Contracts

### 4.1 Pillar 1: Chunk-Backed, Memory-Tracked `QueryResultSink` & Zero-Copy Wire Encoding

#### 4.1.1 Chunk Memory Estimation & Detached Coalescing (`src/execution/tuple_utils.{hpp,cpp}`)
Add two reusable helpers:
- `[[nodiscard]] uint64_t EstimateChunkMemoryBytes(const DataChunk& chunk) noexcept`:
  - Computes a deterministic byte estimate of `chunk`'s owned storage across all columns: fixed storage (`capacity * elem_size` + validity bitset bytes), plus actual string bytes for `TEXT`/`BYTEA`/`JSONB` (summing `GetStringView(r).size()` across valid rows), plus recursive element/field estimates for `ARRAY`/`STRUCT`.
- `void AppendChunkRows(DataChunk* dst, const DataChunk& src, size_t start_row, size_t count)`:
  - Copies `count` rows `[start_row, start_row + count)` from `src` (handling `FLAT`, `CONSTANT`, `DICTIONARY` layouts cleanly via `CopySlotFrom`) into `dst` starting at `dst->size()`, advancing `dst->SetCardinality(dst->size() + count)`.
  - Guarantees `dst` owns 100% unshared `VectorBuffer`s (zero cross-chunk buffer pinning with upstream pipeline `source_chunk`/`op_chunks`).

#### 4.1.2 `QueryResultSink` (`src/execution/operator_base.hpp`, `src/execution/pipeline.cpp`, `src/execution/pipeline_builder.cpp`)
- Constructor: `explicit QueryResultSink(const ExecContext* exec_ctx = nullptr)`
  - Initializes `MemoryTracker tracker_(exec_ctx ? exec_ctx->memory_manager : nullptr, /*work_mem_bytes=*/0)` (execution-scoped non-spillable accounting so resident result RAM is visible in `MemoryManager::CurrentBytes()` & `PeakBytes()` during query execution without rejecting tight-`max_query_memory_bytes` spill tests).
  - Stores `const ExecContext* exec_ctx_` so `CreateWorkerSink()` propagates `exec_ctx_` cleanly.
- Storage:
  - `std::vector<DataChunk> chunks_;`
  - `std::vector<LogicalType> column_types_;`
  - `uint64_t total_rows_ = 0;`
  - `uint64_t last_chunk_tracked_bytes_ = 0;` (exact tracked byte count of `chunks_.back()` so coalescing updates apply exact signed deltas via `Reserve`/`Release` with zero drift!)
  - `mutable std::vector<std::vector<Value>> cached_rows_;` (populated lazily ONLY if `rows()` const-view is called; cleared and `cached_rows_built_ = false` on any `Consume()`, `CombineWorkerSinks()`, or `TakeChunks()`!)
  - `mutable bool cached_rows_built_ = false;`
- `Consume(const DataChunk& chunk)`:
  - Ignores `chunk.size() == 0`; invalidates `cached_rows_`.
  - Captures `column_types_ = chunk.types()` on first non-empty batch (supporting 0-column chunks too!).
  - **Coalescing**:
    - If `!chunks_.empty()` and `chunks_.back().size() + chunk.size() <= chunks_.back().capacity()`: append via `AppendChunkRows`, compute `new_bytes = EstimateChunkMemoryBytes(chunks_.back())`, apply signed delta (`new_bytes >= last_chunk_tracked_bytes_` -> `tracker_.Reserve(diff)`, else `tracker_.Release(diff)`), update `last_chunk_tracked_bytes_ = new_bytes`.
    - Otherwise allocate a new owned `DataChunk` initialized with `(column_types_, std::max<size_t>(chunk.size(), std::min<size_t>(kStandardVectorSize, std::max<size_t>(chunk.size(), 64))))` — wait: using exact `chunk.size()` on the very first small chunk (e.g., 1-row OLTP `SELECT`) avoids pre-allocating 1024-row buffers on point queries, while allocating `kStandardVectorSize` (`1024`) once a second chunk arrives or `chunk.size() >= 256`! Append via `AppendChunkRows`, reserve `last_chunk_tracked_bytes_ = EstimateChunkMemoryBytes(chunks_.back())`.
  - Update `total_rows_ += chunk.size()`.
- `CreateWorkerSink()` & `CombineWorkerSinks(worker_sinks)`:
  - `CreateWorkerSink()` returns `std::make_unique<QueryResultSink>(exec_ctx_)`.
  - `CombineWorkerSinks()` invalidates `cached_rows_`, moves worker `chunks_` into `chunks_` in deterministic `worker_id` order (`0 .. W-1`) in **O(chunks)** pointer moves, and transfers each worker's tracked bytes via **`w->tracker_.TransferBytesTo(&tracker_, w_bytes)`** (zero `PeakBytes()` doubling and zero false global-limit spikes!).
- Accessors:
  - `[[nodiscard]] uint64_t total_rows() const noexcept { return total_rows_; }`
  - `[[nodiscard]] std::vector<DataChunk> TakeChunks() noexcept`: releases `tracker_.Release(tracker_.used_bytes())`, resets `total_rows_ = 0`, `last_chunk_tracked_bytes_ = 0`, clears `cached_rows_`, and moves `chunks_` out in O(1).
  - `[[nodiscard]] std::vector<std::vector<Value>> TakeRows()`: extracts `std::vector<std::vector<Value>>` from `chunks_`, clears `chunks_`, releases `tracker_`, and returns rows.
  - `[[nodiscard]] const std::vector<std::vector<Value>>& rows() const`: lazily materializes `cached_rows_` once from `chunks_` when called (preserving `PipelineExecutor::result_rows()`).
- `PipelineBuilder::BuildRootComponents` (`src/execution/pipeline_builder.cpp:2232`): pass `exec_ctx` to `std::make_unique<QueryResultSink>(exec_ctx)`.
- `PipelineExecutor` (`src/execution/pipeline.{hpp,cpp}`):
  - Expose `[[nodiscard]] std::vector<DataChunk> TakeResultChunks();` and `[[nodiscard]] uint64_t result_row_count() const noexcept;`.

#### 4.1.3 Zero-Copy Wire Encoding & Chunk-Backed Suspended Portals (`src/server/`)
- `QueryResult` (`src/server/session.hpp:115`):
  ```cpp
  struct QueryResult {
    std::string command_tag;
    std::vector<ColumnSchema> columns;
    std::vector<std::vector<Value>> rows;
    // Columnar chunks populated on zero-copy wire/portal materialization paths.
    // When non-empty, PG Wire encoders emit directly from `chunks` via
    // `AppendDataChunkRows()` with zero `Value` boxing.
    std::vector<DataChunk> chunks;
    uint64_t rows_affected = 0;

    [[nodiscard]] uint64_t TotalRowCount() const noexcept {
      if (!chunks.empty()) {
        uint64_t n = 0;
        for (const DataChunk& c : chunks) {
          n += c.size();
        }
        return n;
      }
      return static_cast<uint64_t>(rows.size());
    }
  };
  ```
- **Command Tag & Logging Parity**:
  - Update `Session::ExecutePlanInTxn()` (`src/server/session.cpp:2062`) to format `fmt::format("SELECT {}", result.TotalRowCount())`, and update all 4 query-logging sites (`session.cpp:1222`, `session_extended.cpp:755, 1097`, `session_streaming.cpp:799`) to report `const uint64_t n = res.TotalRowCount(); n > 0 ? n : res.rows_affected`.
- **PG Wire Direct Chunk Encoders** (`src/server/wire/pg_wire.hpp`, `src/server/wire/pg_wire.cpp:851, 1193`):
  - `PgWire::SendQueryResult(int fd, const QueryResult& res, const TimeZoneSpec* tz = nullptr)` and `wire_async::SendQueryResult(AsyncStream& stream, const QueryResult& res, const TimeZoneSpec* tz)`:
    - If `!res.chunks.empty()`: iterate each `DataChunk` in `res.chunks`, calling `wire_detail::AppendDataChunkRows(&buf, chunk, 0, chunk.size(), tz)` and flushing whenever `buf.size() >= kFlushThresholdBytes` (**0 `Value` allocations**).
    - Otherwise iterate `res.rows` as before (preserving `EXPLAIN`, `SHOW`, and synthetic `QueryResult` callers).
- **Chunk-Backed Suspended Portals (`Session::Portal`, `session_streaming.cpp`, `session_extended.cpp`)**:
  - Add to `Session::Portal`:
    - `size_t chunk_cursor = 0;`
    - `size_t row_in_chunk_cursor = 0;`
    - `std::unique_ptr<MemoryTracker> materialized_tracker;` (bound to `db_->memory_manager()`, `work_mem = 0`)
    - Helper `ResetMaterializedState()` that clears `materialized_result.chunks`, `materialized_result.rows`, resets `row_cursor = chunk_cursor = row_in_chunk_cursor = 0`, and resets `materialized_tracker.reset()` (releasing tracked RAM cleanly across Bind/Re-bind, Error, `AbortActivePortalExecute`, `RollbackToSavepoint`, `ClosePortal`, and `~Session`).
  - `Session::MaterializePortalStream()` (`src/server/session_streaming.cpp:515-605`):
    - Allocates a local `auto local_tracker = std::make_unique<MemoryTracker>(db_ ? db_->memory_manager() : nullptr, 0);` and coalesces pulled `DataChunk`s into a local `std::vector<DataChunk> drained_chunks` (tracking exact bytes in `local_tracker`, **zero `ExtractChunkRow` boxing**!).
    - After `FinishStreamingState()` succeeds, moves `drained_chunks` into `live->second.materialized_result.chunks` and moves `local_tracker` into `live->second.materialized_tracker` (if `live` was evicted by `AbortForTermination()`, `local_tracker` destructs immediately and releases 100% of bytes!).
  - `Session::FetchPortalWireBatch()` (`src/server/session_extended.cpp:1302-1343`):
    - When `!portal.materialized_result.chunks.empty()`: slice `[row_in_chunk_cursor, row_in_chunk_cursor + take)` across chunks directly into `wire_detail::AppendDataChunkRows(&pkt, chunk, start, end, tz)` with **zero `Value` boxing**.
    - **Exhausted Portal Cleanup (No `CurrentBytes() > 0` Leak)**: As soon as a materialized portal reaches EOF (`!suspended`), clear `portal.materialized_result.chunks` and reset `portal.materialized_tracker.reset()` (retaining `columns` and `command_tag` so PostgreSQL re-execution still returns 0 rows + `command_tag`, while `MemoryManager::CurrentBytes()` immediately returns to `0`!).
  - `Session::ExecutePortal()` (`src/server/session_extended.cpp:935-965`):
    - When `!portal.materialized_result.chunks.empty()`: extract only the requested `take` rows into `PortalExecuteResult::rows`, advancing `(chunk_cursor, row_in_chunk_cursor)`, and release `chunks` + `materialized_tracker` upon reaching EOF (`!suspended`).
  - `Session::ExecutePlanInTxn()`: add optional `bool prefer_chunks = false` parameter (`Session::Execute()` keeps `prefer_chunks = false` returning `result.rows` for 100% embedded C++ test compatibility; non-streaming PG Wire `SELECT` callers pass `prefer_chunks = true` to avoid `Value` boxing end-to-end).

---

### 4.2 Pillar 2: Cooperative Dynamic `MemoryManager` Temporary Memory Arbitration

#### 4.2.1 Wait-Free Split-Counter Accounting & Safe Transfer (`src/execution/memory_manager.{hpp,cpp}`)
- **Split Atomic Counters on `MemoryManager`** (eliminating torn cross-counter subtraction):
  - `uint64_t max_query_memory_bytes_ = 0;`
  - `std::atomic<uint64_t> spillable_bytes_{0};` (bytes held by spillable `MemoryTracker`s with `work_mem_bytes_ > 0`)
  - `std::atomic<uint64_t> non_spillable_bytes_{0};` (bytes held by non-spillable trackers such as `QueryResultSink` / `Portal` / untagged allocations)
  - `std::atomic<uint32_t> active_spillable_trackers_{0};` (count of currently active spillable trackers with `used_bytes_ > 0`)
  - `std::atomic<uint64_t> peak_bytes_{0};`
  - `CurrentBytes()` returns `spillable_bytes_.load(relaxed) + non_spillable_bytes_.load(relaxed)` (and internal `UpdatePeak` tracks the observed sum).
  - Add internal/public typed accounting methods (`TryReserve(bytes, bool is_spillable = false)`, `ForceReserve(bytes, bool is_spillable = false)`, `Release(bytes, bool is_spillable = false)`), plus `RegisterSpillableTracker()` / `UnregisterSpillableTracker()`.
- **Zero-Spike Byte Transfer (`MemoryTracker::TransferBytesTo(MemoryTracker* dst, uint64_t bytes)`)**:
  - When `dst != nullptr && dst->manager_ == manager_` (same `MemoryManager`): transfers `delta = std::min(bytes, used_bytes_)` directly between `this->used_bytes_` and `dst->used_bytes_` (updating `dst->peak_bytes_` and adjusting `spillable_bytes_`/`non_spillable_bytes_` + tracker registration only if spillability or `0 <-> >0` state changes), **without incrementing `current_bytes_` or inflating `peak_bytes_`**.
  - Used by `QueryResultSink::CombineWorkerSinks()` and `TupleDataCollection::RebindTracker()`!
- **Exact Registration Lifecycle on `MemoryTracker`** (zero leak on failed `TryReserve()`):
  - `ShouldSpill()` remains strictly `const` and NEVER registers or mutates state.
  - A tracker is eligible for arbitration iff `manager_ != nullptr && manager_->MaxQueryMemoryBytes() > 0 && work_mem_bytes_ > 0`.
  - Register (`++active_spillable_trackers_`, `registered_spillable_ = true`) strictly on the **`0 -> >0` transition AFTER reservation succeeds** inside `Reserve()` / `TryReserve()` / `TransferBytesTo()`.
  - Unregister (`--active_spillable_trackers_`, `registered_spillable_ = false`) strictly on the **`>0 -> 0` transition** inside `Release()` / `TransferBytesTo()` / `~MemoryTracker()`.

#### 4.2.2 Cooperative Fair-Share Arbitration Formula (Guaranteed `>= min_floor`, Never `0`)
- Constant: `static constexpr uint64_t kMinArbitratedWorkMemBytes = 64ULL * 1024ULL;` (`64 KiB`, safely above 1 minimum `TupleDataCollection` data+heap block pair).
- `uint64_t MemoryManager::ComputeArbitratedBudget(uint64_t work_mem_bytes, uint64_t self_used_bytes) const noexcept`:
  1. **Unlimited Fast Path (G1)**: If `work_mem_bytes == 0 || max_query_memory_bytes_ == 0`, return `work_mem_bytes` immediately (zero extra atomic loads!).
  2. Compute `min_floor = std::min(work_mem_bytes, kMinArbitratedWorkMemBytes)`.
  3. Read `M = max_query_memory_bytes_`, `non_spill = non_spillable_bytes_.load(relaxed)`, `spill = spillable_bytes_.load(relaxed)`, `N = std::max<uint32_t>(1u, active_spillable_trackers_.load(relaxed))`.
  4. Available spillable pool: `pool = (M > non_spill) ? (M - non_spill) : 0`.
  5. **Base Fair Share**: `fair_share = std::clamp<uint64_t>(pool / N, min_floor, work_mem_bytes)`.
  6. **Cooperative Elastic Borrowing (Low Global Pressure)**:
     - If `N == 1`: `effective = std::clamp<uint64_t>(pool, min_floor, work_mem_bytes)`.
     - Else (`N >= 2`):
       - Let `total_used = non_spill + spill`.
       - If `total_used < M / 2`: allow elastic borrowing up to `std::clamp<uint64_t>(std::max(fair_share, pool / 2), min_floor, work_mem_bytes)` so an active heavy operator isn't throttled while >50% of global RAM sits idle.
       - Else (`total_used >= M / 2`): tighten smoothly to strict `fair_share` (`std::clamp<uint64_t>(pool / N, min_floor, work_mem_bytes)`), so any incumbent operator holding `> fair_share` immediately observes `ShouldSpill() == true`, spills cleanly, and hands RAM back to newly arrived peers!
  7. **Guaranteed Non-Zero Postcondition**: `effective` is **ALWAYS** in `[min_floor, work_mem_bytes]` (`> 0` whenever `work_mem_bytes > 0`) — never `0` (`UNLIMITED`) and never `< 64 KiB` (unless user explicitly set `work_mem < 64 KiB`)!
- **`MemoryTracker::EffectiveWorkMemBytes()` & `ShouldSpill()` / `TryReserve()`**:
  - `EffectiveWorkMemBytes()`: returns `work_mem_bytes_` if `manager_ == nullptr || manager_->MaxQueryMemoryBytes() == 0 || work_mem_bytes_ == 0`, else `manager_->ComputeArbitratedBudget(work_mem_bytes_, used_bytes_)`.
  - `ShouldSpill(additional_bytes)`:
    - If `work_mem_bytes_ > 0`:
      - Compute `eff = EffectiveWorkMemBytes()` and `min_floor = std::min(work_mem_bytes_, kMinArbitratedWorkMemBytes)`.
      - If `used_bytes_ > eff || additional_bytes > eff - used_bytes_`: return `true`.
      - If `used_bytes_ <= min_floor && additional_bytes <= min_floor - used_bytes_`: return `false` (prevents 1-row spill thrash even when `non_spillable` or a peer temporarily exceeded `M`!).
      - Otherwise check `manager_->WouldExceedLimit(additional_bytes)`.
    - Else (`work_mem_bytes_ == 0`): check `manager_->WouldExceedLimit(additional_bytes)`.
  - `TryReserve(bytes)`: checks `EffectiveWorkMemBytes()` (when `work_mem_bytes_ > 0`) and `manager_->TryReserve(bytes, /*is_spillable=*/work_mem_bytes_ > 0)` (respecting `min_floor` progress guarantee when `used_bytes_ + bytes <= min_floor` only via `ShouldSpill`, keeping `TryReserve`'s strict global ceiling enforcement intact for `RuntimeFilter` / `MultiIndexScan` graceful degradation!).
- **Consistent Adoption Across Direct `work_mem_bytes()` Readers**:
  - Update `sort.cpp:1054`, `hash_join.cpp:2257..3256`, and `tuple_data_collection.cpp:2267` to read `EffectiveWorkMemBytes()` instead of static `work_mem_bytes()`.
  - For parallel partition-drain workers (`hash_agg.cpp:2821, 4105`, `distinct.cpp:1024`, `hash_join.cpp:4185`): when `max_query_memory_bytes > 0`, avoid double-dividing `(work_mem / eff_w) / N` by passing `work_mem` and letting `MemoryManager`'s dynamic `active_spillable_trackers_` divide `pool / N` cleanly (when `max_query_memory_bytes == 0`, keep existing `work_mem / eff_w` division unchanged!).

---

### 4.3 Pillar 3: Out-of-Core Block-Paged Sliding Window (`PhysicalWindowOperator`)

#### 4.3.1 Byte-and-Row-Bounded Paged Spill Format (`window.cpp` + `SequentialSpillFile`)
When `PhysicalWindowOperator` spills an oversized partition (`SpillActivePartition()` and subsequent ingestion into `active_spill_file_`):
- Compute per-partition page limits on first spill:
  - `eff_wm = std::max<uint64_t>(kMinArbitratedWorkMemBytes, tracker_.EffectiveWorkMemBytes())` (if `0`, fallback `64 KiB`).
  - `target_page_bytes = std::max<uint64_t>(8ULL * 1024ULL, eff_wm / 8u)`.
  - `paged_page_rows_ = 1024u` (upper row cap; **NO 64-row minimum floor**, `min = 1` row!).
- Maintain `active_page_start_row_`, `active_page_rows_`, `active_page_bytes_`, `active_page_start_offset_` (`= 0` before Page 0!), and `std::vector<WindowPageMeta> active_pages_`:
  ```cpp
  struct WindowPageMeta {
    uint64_t start_row = 0;      // inclusive global partition row index
    uint32_t row_count = 0;      // rows in this page (`1 .. 1024`)
    uint64_t start_offset = 0;   // frame-aligned start offset in `SequentialSpillFile`
    uint64_t end_offset = 0;     // frame-aligned end offset in `SequentialSpillFile`
    uint64_t first_peer_group = 0;
    uint64_t last_peer_group = 0;
    // Non-NULL row span & fence values for single-column `RANGE` binary search
    // (valid iff `non_null_end > non_null_begin`).
    uint64_t non_null_begin = 0;
    uint64_t non_null_end = 0;
    Value first_non_null_range_val;
    Value last_non_null_range_val;
  };
  ```
- **Unified Page-Cutting Helper `FlushActiveSpillPage()`**:
  - Called whenever `active_page_rows_ > 0` AND (`active_page_rows_ >= paged_page_rows_` OR `active_page_bytes_ >= target_page_bytes` OR end-of-partition).
  - Flushes `active_spill_file_.Flush()`, pushes `WindowPageMeta{active_page_start_row_, active_page_rows_, active_page_start_offset_, active_spill_file_.CurrentWriteOffset()}`, advances `active_page_start_row_ += active_page_rows_`, resets `active_page_rows_ = 0`, `active_page_bytes_ = 0`, and sets `active_page_start_offset_ = active_spill_file_.CurrentWriteOffset()`.
- **`SpillActivePartition()` Slicing**:
  - Loops over ALL accumulated resident rows `0 .. active_tuples_->RowCount() - 1`, serializing each row via `AppendRecord` and calling `FlushActiveSpillPage()` whenever `active_page_rows_ >= paged_page_rows_` OR `active_page_bytes_ >= target_page_bytes`! Guarantees Page 0 NEVER exceeds `target_page_bytes` even if `active_tuples_` grew large before `ShouldSpill()` fired (including dynamic Pillar 2 budget tightening!).
  - Ongoing spilled ingestion uses the exact same `FlushActiveSpillPage()` rule, and `PreparePartitionForEmit()` flushes any trailing partial page before moving `active_pages_` to `emit_pages_`.
  - Parallel `PhysicalWindowOperator::CloneForWorker()` uses a process-wide atomic spill-file prefix counter (`window_part_w<worker_seq>_`) so concurrent workers spilling simultaneously never collide on filenames.
- Existing `AllWindowsSpillStreamEligible()` 2-pass $O(1)$-RAM fast path (`PrepareSpilledStreamingPartition()`) stays **100% intact** (reading `emit_spill_file_.NewReader()` across all frames seamlessly).
- Whenever `!AllWindowsSpillStreamEligible()`, `PreparePartitionForEmit()` enters **`PreparePagedSpilledPartition()` + `EmitNextPagedSpilledBatch()`**, **completely removing the full-partition RAM reload at `window.cpp:2343-2376`**!

#### 4.3.2 Single-Representation Bounded LRU `WindowPageCache` & Unified Memory Budget
- **Unified Budget Split (Strictly `<= eff_wm`)**:
  - `total_summary_budget = eff_wm / 4u` shared across **ALL `K` aggregate windows combined** (never `K * 32 KiB`!).
  - `page_cache_budget = eff_wm - total_summary_budget` (`75%` of `eff_wm`, always allowing at least 2 active pinned pages for frame boundaries).
- **Single-Representation `CachedWindowPage`** (no dual `TupleDataCollection + DataChunk` overhead!):
  ```cpp
  struct CachedWindowPage {
    uint32_t page_idx = 0;
    uint64_t start_row = 0;
    uint32_t row_count = 0;
    uint64_t lru_tick = 0;
    uint32_t pin_count = 0;
    uint64_t tracked_bytes = 0;
    DataChunk chunk;  // deserialized ONCE on `PinPage()`, tracked in `tracker_`!
  };
  ```
  - Every `PinPage(page_idx)` miss evicts lowest-`lru_tick` unpinned (`pin_count == 0`) pages (releasing their `tracked_bytes` from `tracker_`) until `cached_bytes + est_page_bytes <= page_cache_budget` (or no unpinned pages remain), then reads `[meta.start_offset, meta.end_offset)` via `emit_spill_file_.NewRangeReader(...)` directly into `page.chunk` (`row_count` rows, `capacity = row_count`), reserves `page.tracked_bytes = EstimateChunkMemoryBytes(page.chunk)` in `tracker_`, and sets `pin_count = 1`.
  - **Max-2 Pinned Pages Discipline**: Every caller pins pages strictly through RAII `PinnedPageGuard` and NEVER holds more than 2 pages pinned simultaneously (copying scalar `Value` / frame offset out before releasing a guard and pinning another page).

#### 4.3.3 Pass-1 Page Metadata, `O(P)` Page-Crossing Peer Table & Shared-Budget `PageSegmentTree`
In `PreparePagedSpilledPartition()`, perform **one sequential streaming pass** over `emit_pages_[0 .. P-1]` (holding only 1 page `DataChunk` in RAM at a time!):
1. **Order/Peer & Mixed-NULL/`NaN` Fence Metadata (`O(P)` RAM)**:
   - Maintain only a single transient `prev_order_key` buffer across pages (never storing `first_order_row`/`last_order_row` per page!).
   - Track global `[global_non_null_begin_, global_non_null_end_)` for single-column `RANGE` queries (handling both `NULLS FIRST` and `NULLS LAST` identically to `BuildPartitionPeerMeta`).
   - For each page `p`, record `first_peer_group`, `last_peer_group`, and (when single-column `RANGE` is present) `non_null_begin`, `non_null_end`, `first_non_null_range_val`, and `last_non_null_range_val` using RockSQL's exact `FLOAT8 NaN > +Inf` comparator (so mixed-NULL boundary pages and `NaN` peer groups binary-search accurately in $O(\log P)$!).
   - **Page-Crossing Peer-Group Table (`O(P)` entries max)**: Whenever a peer group spans across a page boundary (`start_page != end_page`), record `{peer_group_id -> RowInterval{peer_lo, peer_hi}}` in `crossing_peer_bounds_` (at most `P` entries ever exist!). Result: during emission, Row 0 knows `cur_peer_hi` in **$O(1)$** even for a 500-page constant peer group, with **zero** forward lookahead page thrashing!
2. **Shared-Budget Page-Level Aggregate Summary Segment Tree (`PageSegmentTree`)**:
   - First, implement `.dynamic_bytes` on `MinMaxState` in `src/function/aggregate_functions.cpp` (so `MIN`/`MAX` over varlen `TEXT`/`BYTEA`/`JSONB`/`ARRAY`/`STRUCT` accurately report heap memory alongside `STRING_AGG`/`ARRAY_AGG`/`ANY_VALUE`!).
   - For each `WindowFuncKind::AGGREGATE` window `wi` with `w.agg_func->combine != nullptr`:
     - Fold page `p`'s rows (honoring `FILTER (WHERE ...)`) into leaf aggregate state `leaf[p]`, tracking fixed + dynamic bytes (`tracker_.Reserve`) against the single shared `total_summary_budget`.
     - If adding leaf/tree states would exceed `total_summary_budget`, immediately destroy and release `page_seg_trees_[wi]` (`enabled = false`, freeing all its bytes from `tracker_`) so remaining RAM stays strictly within `work_mem` and `wi` evaluates via direct LRU page scan!
     - When enabled, build the power-of-2 iterative bottom-up **strict left-to-right Segment Tree** over the `P` page leaves (reusing the exact left-to-right `left_nodes` ascending + `right_nodes` descending combine order!).

#### 4.3.4 Complete Paged Evaluation for All Window Functions & Frame Modes (`EmitNextPagedSpilledBatch`)
`EmitNextPagedSpilledBatch(DataChunk* output)` emits one page (or up to `kStandardVectorSize` rows) per call from the current output page `p_cur` (pinned as Pin #1):
- **Output base columns `[0 .. child_cols)`**: copied directly from `p_cur->chunk`.
- **Current-page peer bounds `[p_lo, p_hi)`**: computed in one linear pass over `p_cur->chunk` (`O(row_count)`), replacing any boundary-touching group's `[lo, hi)` with the exact `O(1)` lookup in `crossing_peer_bounds_`.
- **Frame bounds `[lo, hi)` & `ApplyFrameExclude`**:
  - `ROWS`: arithmetic `row_idx +/- offset` (validating dynamic per-row offsets for `NULL`/`< 0` -> SQLSTATE `22013`).
  - `GROUPS`: compute `target_group = cur_peer_group +/- offset` (validating `22013`), binary-search `emit_pages_` by `[first_peer_group, last_peer_group]` in $O(\log P)$ to locate the single boundary page `p_bound`, pin `p_bound` (Pin #2, reusing `p_cur` if `p_bound == p_cur`), and find exact group start/end row (consulting `crossing_peer_bounds_` if the group crosses a page boundary)!
  - `RANGE`: isolate `NULL` rows to `[p_lo, p_hi)` and `FLOAT8 NaN` rows to their exact peer group identically to `FindRangeOffsetBound` (`window.cpp:594-620`); validate numeric/temporal offsets (`22013` on `NULL`/`< 0`/`NaN`); binary-search `emit_pages_` by `(first_non_null_range_val, last_non_null_range_val)` using RockSQL's exact `NaN > +Inf` comparator in $O(\log P)$ to locate the single boundary page `p_bound`, pin `p_bound` (Pin #2), and binary-search within `p_bound->chunk`!
  - Apply `ApplyFrameExclude(lo, hi, row_idx, p_lo, p_hi, w.frame.exclude)` -> `0..3` disjoint intervals `[a_k, b_k)`.
- **Evaluating Each Window Kind `wi`**:
  - `ROW_NUMBER`, `RANK`, `DENSE_RANK`, `NTILE` (`2201G`), `PERCENT_RANK`, `CUME_DIST`: direct $O(1)$ formula from `(row_idx, p_lo, p_hi, cur_peer_group, emit_total_rows_)`.
  - `LAG` / `LEAD`: evaluate per-row `offset` (default 1) and `default_val` on `p_cur->chunk`; compute `target_row = row_idx +/- off`; if out of `[0, emit_total_rows_)`, emit `default_val`; else pin `PageIndexForRow(target_row)` (Pin #2), evaluate arg expression at `local_row`, copy `Value`, unpin!
  - `FIRST_VALUE` / `LAST_VALUE` / `NTH_VALUE`: validate `nth <= 0` -> `22014`; map target ordinal inside `FrameIntervals` `ivs` to a single global row index `target_row` (or `NULL` if empty/out-of-range); pin `PageIndexForRow(target_row)` (Pin #2), evaluate arg expression at `local_row`, copy `Value`, unpin!
  - `AGGREGATE`: for each interval `[a, b)` in `ivs`:
    - If `page_seg_trees_[wi].enabled` and `p_b >= p_a + 2`: scan left partial page `[a, page_end(p_a))` (Pin #2), combine interior full pages `[full_lo, full_hi)` in $O(\log P)$ via `page_seg_trees_[wi].QueryInto(...)` (strict left-to-right!), then scan right partial page `[page_start(p_b), b)` (Pin #2).
    - Otherwise scan each touched page `p ∈ [p_a, p_b]` sequentially via Pin #2 (evicting cleanly via LRU, never holding >2 pages pinned!).
    - Finalize accumulator -> `dst_vec.SetValue(r, val)`.
- **Deterministic Cleanup**: `ResetEmitState()` and `Close()` destroy `paged_cache_` and `page_seg_trees_` strictly BEFORE `emit_spill_file_.Reset()`, guaranteeing `MemoryManager::CurrentBytes() == 0` and 0 leftover `.spill` files even on early `LIMIT`, runtime error (`22013`/`2201G`/`22014`), or cancellation (`57014`).

---

## 5. Verification & Testing Strategy

1. **Unit Tests (`tests/unit/phase5_5a_test.cpp`)**:
   - **Pillar 1**: `QueryResultSink` chunk coalescing, signed delta tracking, 0-column & all-type fidelity, parallel `CombineWorkerSinks` using `TransferBytesTo` (asserting `PeakBytes()` does NOT double!), `CurrentBytes() == 0` after `TakeChunks()`/`TakeRows()`, and byte-for-byte PG Wire parity (`PgWire::SendQueryResult` & `wire_async::SendQueryResult`) between `chunks`-backed and `rows`-backed `QueryResult` (including timezone-aware `TIMESTAMPTZ`).
   - **Pillar 2**: `MemoryManager` zero-overhead fast path (`max_query_memory_bytes == 0`), `ComputeArbitratedBudget` never returning `0` or `< min_floor` even when `non_spillable >= M`, multi-tracker dynamic tightening (`N = 1 -> 2 -> 4 -> 8 -> 1`), failed `TryReserve()` leaving `ActiveSpillableTrackers()` clean, `TransferBytesTo` zero peak inflation, and multi-threaded stress verifying `CurrentBytes() == 0` & `ActiveSpillableTrackers() == 0`.
   - **Pillar 3**: Direct `PhysicalWindowOperator` parity (`work_mem = 64 KiB` paged disk mode vs `work_mem = 64 MiB` in-memory mode) across narrow & multi-page wide `ROWS`, `GROUPS` (cross-page peer groups), `RANGE` (numeric, temporal `DATE`/`TIMESTAMP`, `ASC`/`DESC`, `NULLS FIRST`/`LAST`, mixed-NULL boundary pages, `FLOAT8 NaN` & `Inf`), all 4 `EXCLUDE` modes, `LAG`/`LEAD`/`FIRST_VALUE`/`LAST_VALUE`/`NTH_VALUE`, `MIN`/`MAX(wide_text)` dynamic byte tracking, wide single rows (`> 16 KiB`), constant 500-page peer group, error SQLSTATEs (`22013`/`2201G`/`22014`), early `LIMIT`, and strict proof that `tracker_.peak_bytes()` stays strictly bounded (`<<` full-partition RAM) with `CurrentBytes() == 0` and 0 `.spill` files.
2. **Integration Tests (`tests/integration/phase5_5a_integration_test.cpp`)**:
   - Concurrent multi-session blocking operators (`Sort`, `HashAgg`, `HashJoin`) under tight `DbConfig::max_query_memory_bytes` exercising cooperative dynamic arbitration with zero starvation and `CurrentBytes() == 0`.
   - Suspended in-txn portals materialized by interleaved DML / `SET` / second portal (`MaterializeSuspendedInTxnPortals()`), verifying chunk-backed `FetchPortalWireBatch`, re-execution after EOF, and `CurrentBytes() == 0` upon EOF & `ClosePortal()`.
   - Full SQL spilled sliding/navigation/`RANGE`/`GROUPS`/`EXCLUDE` window queries under `work_mem = '64KB'` (`DOP=1` and `DOP=4` parallel `CloneForWorker`) matching in-memory results verbatim with `EXPLAIN ANALYZE` `spill=` telemetry and `CurrentBytes() == 0`.
3. **Live Wire E2E Tests (`tests/e2e/test_phase5_5a_zero_copy_mem_disk_window.py`)**:
   - Live `rocksql-server` (`--max-query-memory`) via `psycopg`: large result set zero-copy wire delivery, suspended portal + interleaved DML materialization & resume, concurrent heavy analytical sessions under tight `--max-query-memory`, and spilled sliding/navigation/`RANGE`/`GROUPS`/`EXCLUDE` SQL window queries under `work_mem = '64KB'`.
4. **Regression Gate**:
   - `rg -n "dynamic_cast" src/execution/pipeline.cpp` -> **0 matches**.
   - `cmake --build build -j 4` -> **0 warnings / 0 errors**.
   - `ctest --test-dir build -LE e2e -j 4 --output-on-failure` -> **100% PASS**.
   - `ctest --test-dir build -L e2e --output-on-failure` -> **100% PASS**.

---

## 6. Left to the Builder

- Exact internal helper layout for `WindowPageCache` and `PageSegmentTree` inside `src/execution/operators/window.cpp` (or a private helper file if cleaner), provided all invariants in Section 4.3 hold.
- Exact chunk growth threshold (`64` -> `1024` rows) inside `QueryResultSink::Consume` for minimizing OLTP small-result memory overhead.
