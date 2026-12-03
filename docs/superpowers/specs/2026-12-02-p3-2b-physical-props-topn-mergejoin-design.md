# Phase 3.2b Design Spec: MVCC Reverse Scan, Physical Properties (Interesting Orders), PhysicalTopN & Streaming PhysicalMergeJoin

- **Date**: 2026-12-02 (Revised after independent `pro` Builder Design Review — all 7 P0, 5 P1, and 3 P2 findings incorporated)
- **Milestone**: Roadmap Phase 3, Item 2 — `CBO 与物理属性` (Stage 2 of 2; follows Phase 3.2a commits `ea3be62..f077193`)
- **Scope**:
  1. MVCC Reverse Iteration (`SortedSpillStore`, `SpillMergeCursor`, `TxnWriteBuffer::Iterator`, `TxnIterator`, `Transaction::ScanRange`) & `Backward Index Scan` (including full-index scans and unique-index `0x00`/`0x01` NULL-partition alignment).
  2. `PhysicalProperties` (`OrderSpec` / Interesting Orders) propagation, EC-aware & constant-aware order satisfaction, `Sort` elimination, and order-driven index scan selection inside physical planning.
  3. `PhysicalTopN` bounded heap-sort operator fusing `Limit + [StripProjection] + Sort` with `work_mem`-bounded `O(K)` memory and seamless spill fallback to external `Sort`.
  4. Streaming `PhysicalMergeJoin` (`MergeJoinSource` pulling two child `Pipeline`s via `Pipeline::PullNextChunk()`) supporting all 6 join types (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`), residual predicates, duplicate-key group spilling, and CBO costing alongside `HashJoin`.

---

## 0. Non-Negotiable Constraints & Architectural Invariants

1. **Zero new external dependencies** (`vcpkg.json` untouched).
2. **Zero compiler warnings** under `-Wall -Wextra -Wpedantic` (C++20).
3. **Code style**: Clean logical blank lines and detailed explanatory comments in every C++ file.
4. **MVCC & SSI Soundness**:
   - Reverse `TxnIterator` MUST yield the EXACT reverse sequence of live `(LogicalKey, Value)` pairs as forward `TxnIterator` on the identical `[start_key, end_key)` range, including Read-Your-Own-Writes, in-transaction deletes, RocksDB tombstones, multi-version visibility (`commit_ts <= read_ts`), and spilled `TxnWriteBuffer` runs.
   - `Transaction::ScanRange(start_key, end_key, ScanDirection::BACKWARD)` MUST register the exact same half-open `[start_key, end_key)` `SIRead` range predicate lock in `SsiManager` as forward `ScanRange`.
5. **SQL Ordering & NULL Semantics**:
   - Never eliminate a `Sort` unless the provided `OrderSpec` strictly satisfies the required `OrderSpec` (direction + `NULLS FIRST`/`NULLS LAST`, taking catalog `NOT NULL` / known-non-NULL predicates, non-volatile constant-pinned columns, and `EquivalenceClass`es into account).
   - Multi-column nullable unique indexes (`0x00`/`0x01` partitioned) MUST NOT falsely claim global sort order when trailing nullable columns can place rows into `0x00`.
6. **Memory Governance (Phase 3.1 Continuity)**:
   - `PhysicalTopN` and `PhysicalMergeJoin` duplicate-key groups MUST track resident memory via `ExecContext::memory_manager` / `MemoryTracker`, honor `work_mem`, spill cleanly on overflow without `2× work_mem` spikes, clean up `.spill` files deterministically on early `LIMIT`/cancel/error, and emit `EXPLAIN ANALYZE` `(memory=...)` / `(spilled=...)` telemetry.
7. **Feature-Grouped Commits**:
   - Each functional pillar is implemented, verified, and committed as its own clean atomic local commit (never `git push`):
     1. Spec commit (`docs/superpowers/specs/2026-12-02-p3-2b-physical-props-topn-mergejoin-design.md`)
     2. MVCC Reverse Iteration & Backward Index Scan (+ unit/integration tests)
     3. `PhysicalProperties` / Interesting Orders, Order-Driven Index Selection & Sort Elimination (+ tests)
     4. `PhysicalTopN` Bounded Heap Sort & Spill Fallback (+ tests)
     5. Streaming `PhysicalMergeJoin` (all 6 types + duplicate-key spill + CBO costing + tests + E2E)

---

## 1. Pillar 1: MVCC Reverse Iteration & Backward Index Scan

### 1.1 `ScanDirection` Enum
Add `enum class ScanDirection : uint8_t { FORWARD = 0, BACKWARD = 1 };` in `src/txn/spill_store.hpp` (propagated through `txn_write_buffer.hpp`, `txn_iterator.hpp`, `txn.hpp`, and `logical_plan.hpp`).

### 1.2 Reverse Spilled Runs (`SortedSpillStore::RunCursor` & `SpillMergeCursor`)
- **Zero on-disk format change**: `SortedSpillStore` writes `[key_len: u32][val_len: u32][key][val]` ascending within each immutable run and keeps `SparseIndexEntry { first_key, file_offset }` anchors every `>= 64 KiB` (`kSparseIndexStrideBytes`).
- **Backward `RunCursor`** (`OpenRunCursor(run_idx, start_key, end_key, ScanDirection dir = ScanDirection::FORWARD)`):
  - Guard at entry: `if (!end_key.empty() && start_key >= end_key) return cur;` (matching forward mode).
  - Skip the run immediately if `run.max_key < start_key` or (`!end_key.empty() && run.min_key >= end_key`).
  - Locate the last sparse anchor block `block_idx` whose `first_key < end_key` (or `run.index.size() - 1` when `end_key.empty()`).
  - Helper `LoadBackwardBlock(block_idx)`:
    - Reads the contiguous byte span `[anchor[block_idx].offset, block_end_offset)` via positional `pread()` into a reusable `block_buf_` (`O(max(64 KiB, max_record_size))`, released/shrunk on cursor exhaustion or close).
    - Parses every record `(key_view, val_view)` inside that block satisfying `(start_key_.empty() || key >= start_key_)` and `(end_key_.empty() || key < end_key_)` into `std::vector<RecordSlice> block_records_`.
  - **Safe Block-Stepping Loop** (avoids both skipping records `>= start_key` inside a block whose `first_key < start_key` AND `size_t` underflow):
    - Loop: load `block_idx` FIRST. If `block_records_` is non-empty, set `block_record_idx_ = block_records_.size() - 1` and yield.
    - When `block_records_` is empty OR after `block_record_idx_ == 0` is consumed on `Next()`:
      - Stop immediately if `block_idx == 0` OR `(!start_key_.empty() && run.index[block_idx].first_key < start_key_)` (since `run.index[block_idx].first_key < start_key_` guarantees every record in earlier blocks `0 .. block_idx - 1` is strictly `< start_key_`!).
      - Otherwise decrement `--block_idx` and continue looping until a non-empty matching block is found or the stop condition fires.
- **Backward `SpillMergeCursor`** (`src/txn/spill_store.{hpp,cpp}`):
  - Store BOTH `start_key_`, `end_key_`, and `dir_` on `SpillMergeCursor`.
  - In `BACKWARD` mode:
    - `HeapLess` flips key comparison from `lk > rk` to `lk < rk` (max-heap: largest key at `heap.front()`), while preserving `(order_ == NEWEST_FIRST) ? (lhs.rank < rhs.rank)` so newer runs shadow older runs identically to forward mode.
    - Constructor skips any initial `mem_source_` entries with `!end_key_.empty() && mem_source_->Key() >= end_key_`, and checks `(start_key_.empty() || mem_source_->Key() >= start_key_)` on entry and on every `Next()`.

### 1.3 `TxnWriteBuffer::Iterator` Reverse Mode (`src/txn/txn_write_buffer.{hpp,cpp}`)
- Extend `NewCommittedIterator(start_key, end_key, ScanDirection dir = ScanDirection::FORWARD)`.
- **In-memory fast path (`!committed_spill_.HasRuns()`)**:
  - For `BACKWARD`, store `CommittedMap::const_reverse_iterator rcur_` and `rend_` built cleanly via:
    - `end_it = end_key.empty() ? committed_mem_.end() : committed_mem_.lower_bound(end_key)`
    - `begin_it = start_key.empty() ? committed_mem_.begin() : committed_mem_.lower_bound(start_key)`
    - `rcur_ = std::make_reverse_iterator(end_it)`, `rend_ = std::make_reverse_iterator(begin_it)`
  - Advance `rcur_` past any `CommittedEntryKind::ERASED` entries while `rcur_ != rend_`; `Next()` simply increments `++rcur_` and skips `ERASED` (zero off-by-one hazard at `begin_it`!).
- **Spilled path (`committed_spill_.HasRuns()`)**:
  - Extend `TxnWriteBuffer::Iterator::MergeState::CommittedMemSource` to support `ScanDirection::BACKWARD` using the exact same `(rcur_, rend_)` reverse iterators over `committed_mem_`, feeding `SpillMergeCursor` in `BACKWARD` + `NEWEST_FIRST` mode!

### 1.4 `TxnIterator` Reverse MVCC Two-Way Merge (`src/txn/txn_iterator.{hpp,cpp}`)
- Extend `TxnIterator` constructor with `ScanDirection dir = ScanDirection::FORWARD`.
- **Member Declaration / Destruction Order Invariant** (ASan-safe):
  - Declare `start_key_`, `end_key_`, `lower_bound_slice_`, `upper_bound_slice_` strictly **BEFORE** `std::unique_ptr<rocksdb::Iterator> db_iter_` so `~TxnIterator()` destroys `db_iter_` before its bound slices and backing strings!
- **RocksDB Reverse Positioning (`dir_ == ScanDirection::BACKWARD`)**:
  - Set `read_opts.iterate_lower_bound = &lower_bound_slice_` (when `!start_key_.empty()`) and `read_opts.iterate_upper_bound = &upper_bound_slice_` (when `!end_key_.empty()`).
  - Initial seek: `db_iter_->SeekToLast()` (guaranteed by RocksDB to respect `iterate_upper_bound` and `iterate_lower_bound`).
  - `mem_iter_` ctor guard: in `BACKWARD` mode, advance `mem_iter_` while `!end_key_.empty() && mem_iter_.Key() >= end_key_` (mirroring forward's `< start_key_`).
  - `PositionToNextLiveEntry()` `has_mem` check: in `BACKWARD` mode, `has_mem = mem_iter_.Valid() && (start_key_.empty() || mem_iter_.Key() >= start_key_)`.
  - **MVCC Version-Ordering Invariant (`FindPrevVisibleDbEntry()`)**:
    - Because physical keys are `[logical_key][~commit_ts: uint64 BE]`, `db_iter_->Prev()` visits versions of a single `logical_key` **OLDEST-FIRST** (`commit_ts` ascending).
    - `FindPrevVisibleDbEntry()` scans ALL contiguous versions sharing `candidate_lk`:
      1. Skip any entry with `!end_key_.empty() && lk >= end_key_`; stop immediately when `!start_key_.empty() && lk < start_key_`.
      2. Walk `db_iter_->Prev()` across all contiguous entries where `decoded_lk == candidate_lk`: whenever `commit_ts <= read_ts_`, overwrite `db_value_` with `db_iter_->value()` and set `found_visible = true`. Stop inner loop when `!db_iter_->Valid()` or `decoded_lk != candidate_lk` (`db_iter_` is now parked on the oldest version of the next smaller logical key!).
      3. If `!found_visible` OR `RowCodec::IsTombstone(db_value_)`: continue outer loop for the next smaller logical key! (Tombstones suppress the key completely even if older live versions existed; RYOW live puts in `mem_iter_` are still emitted by Branch 1 regardless!)
      4. Otherwise set `db_logical_key_ = candidate_lk`, `db_has_entry_ = true`, and return (`Value()` returns `std::string_view(db_value_)` in backward mode).
    - `AdvancePastCurrentDbKey()` in backward mode simply invokes `FindPrevVisibleDbEntry()` directly (zero extra `Seek()` calls, `O(V)` total work!).
  - **Two-Way Merge Comparison**:
    - `FORWARD`: emit smaller key (`mem < db`); `BACKWARD`: emit **larger** key (`mem > db`). On equality, `mem_iter_` overrides RocksDB identically in both directions.

### 1.5 `Transaction::ScanRange` & `PhysicalIndexScan` Backward Mode
- `Transaction::ScanRange(start_key, end_key, ScanDirection dir = ScanDirection::FORWARD) const`:
  - Registers the exact same half-open `[start_key, end_key)` `SIRead` predicate lock via `ssi_manager_->OnReadRange(...)` regardless of `dir`.
  - Forwards `dir` to `write_buffer_.NewCommittedIterator(..., dir)` and `TxnIterator(..., dir)`.
- `IndexScanSpec` (`src/planner/logical_plan.hpp`):
  - Add `ScanDirection scan_direction = ScanDirection::FORWARD;` and `std::optional<bool> unique_nulls_first;` (both copied in `Clone()`).
  - **Full-index scan**: represented by `ranges.size() == 1` with empty `eq_prefix_exprs`, `!range_low`, `!range_high`.
    - PK (`!spec_.index.has_value()`): `[EncodeTablePrefix(tid), PrefixUpperBound(EncodeTablePrefix(tid)))`.
    - Secondary non-unique index: `[EncodeIndexPrefix(tid, iid), PrefixUpperBound(EncodeIndexPrefix(tid, iid)))`.
    - Secondary unique index: emits `0x00` (NULL partition) and `0x01` (non-NULL partition) into **separate** vectors `null_ranges` and `non_null_ranges` (skipping `0x00` when all key columns are catalog `NOT NULL`!).
  - **Unique Index `0x00`/`0x01` Partition Alignment (Fixes Coalescing & `DESC` Unique Indexes)**:
    - Because `PrefixUpperBound(prefix + 0x00) == prefix + 0x01`, `InitRangeScans()` MUST keep `null_ranges` (`0x00`) and `non_null_ranges` (`0x01`) **separate** when `idx.is_unique && idx.key_columns.size() == 1`:
      1. Sort and coalesce `null_ranges` and `non_null_ranges` independently.
      2. If `spec_.scan_direction == ScanDirection::BACKWARD`, reverse `null_ranges` and reverse `non_null_ranges`.
      3. Compute `bool nulls_first = spec_.unique_nulls_first.value_or(idx.key_columns[0].is_desc ^ (spec_.scan_direction == ScanDirection::BACKWARD));`.
      4. Concatenate `[null_ranges, non_null_ranges]` if `nulls_first`, else `[non_null_ranges, null_ranges]`!
    - **Bonus benefit**: Single-column nullable unique indexes can satisfy **ANY** of `ASC NULLS LAST`, `ASC NULLS FIRST`, `DESC NULLS FIRST`, or `DESC NULLS LAST` without sorting by setting `(scan_direction, unique_nulls_first)`!
    - For multi-column unique indexes (`idx.is_unique && idx.key_columns.size() > 1`) with any nullable key column, `0x00` and `0x01` interleave on the leading key -> `PhysicalProperties` conservatively reports **NO global ordering** unless every key column is catalog `NOT NULL` (or constrained non-NULL by single-range predicates so `0x00` is empty).
  - **Non-unique / PK Backward Execution**:
    - `InitPointLookups()`: reverse `point_keys_` after sorting & deduplicating when `BACKWARD`.
    - `InitRangeScans()`: reverse coalesced `scan_ranges_` when `BACKWARD`.
    - `AdvanceToNextValidRange()`: open `txn_->ScanRange(rng.start_key, rng.end_key, spec_.scan_direction)`.
- **`EXPLAIN` Format (`src/planner/explain.cpp`)**:
  - When `spec.ranges.size() == 1 && eq_prefix_exprs.empty() && !range_low && !range_high`: print `full` instead of `range`.
  - When `spec.scan_direction == ScanDirection::BACKWARD`: append `, backward` inside `IndexScan on ... (...)`. Forward plans keep their exact existing format!

---

## 2. Pillar 2: `PhysicalProperties` (`OrderSpec` / Interesting Orders) & Sort Elimination

### 2.1 Core Data Structures (`src/optimizer/physical_properties.hpp`, `.cpp`)
```cpp
struct OrderKey {
  ColumnBinding binding;
  bool is_desc = false;
  bool nulls_first = false;
};

struct OrderSpec {
  std::vector<OrderKey> keys;
  [[nodiscard]] bool Empty() const noexcept { return keys.empty(); }
};

struct PhysicalProperties {
  OrderSpec order;

  // Bindings known to be pinned to a single non-NULL compile-time constant or
  // single-eval parameter (`BoundConstantExpr` / `BoundParamExpr`, NEVER
  // volatile functions like `random()`/`nextval()`).
  std::unordered_set<ColumnBinding> constant_bindings;

  // Bindings guaranteed non-NULL (catalog `NOT NULL` or null-rejecting filter),
  // making `NULLS FIRST` vs `NULLS LAST` equivalent.
  std::unordered_set<ColumnBinding> non_null_bindings;

  // Scope-local equivalence classes active at this node (propagated ONLY across
  // `Filter` and `INNER` joins — NEVER cross-side across `LEFT`/`RIGHT`/`FULL`).
  EquivalenceClassSet eq_classes;
};
```

### 2.2 Sound Order Satisfaction (`OrderSatisfies`)
1. If `required.Empty()`, return `true`.
2. Walk `req` in `required.keys` with cursor `prov_idx` into `provided.order.keys`:
   - Skip `req` if `req.binding` (or any EC-equivalent binding) is in `provided.constant_bindings`.
   - Advance `prov_idx` past any `provided.order.keys[prov_idx]` whose binding is in `provided.constant_bindings`.
   - If `prov_idx >= provided.order.keys.size()`, return `false`.
   - Check binding match (`prov.binding == req.binding || provided.eq_classes.AreEquivalent(prov.binding, req.binding)`), exact `prov.is_desc == req.is_desc`, and NULL order match (`prov.nulls_first == req.nulls_first || provided.non_null_bindings.contains(req.binding) || provided.non_null_bindings.contains(prov.binding)`).
   - Advance `prov_idx++` on match, else return `false`.
3. Return `true`.

### 2.3 Order Derivation & Propagation Rules Across Every Operator
- **`LogicalIndexScan` / `PhysicalIndexScanNode`**:
  - Single-partition scans (PK, non-unique secondary index, all-`NOT NULL` unique index, or single-column unique index with `unique_nulls_first`):
    - Emit `OrderKey`s for all index key columns with `eff_is_desc = kc.is_desc ^ (scan_direction == BACKWARD)` and `eff_nulls_first` matching `KeyCodec` (or `unique_nulls_first`), plus trailing PK columns as tie-breakers on non-unique secondary indexes.
    - When `ranges.size() == 1`, add all `eq_prefix_exprs` columns to `constant_bindings` + `non_null_bindings` (and any bounded range column to `non_null_bindings`).
    - Multi-range scans (`ranges.size() > 1`) on a single partition still preserve global key order (without pinning multi-valued columns to `constant_bindings`).
  - Multi-column nullable unique index with unconstrained nullable columns: empty `order`.
- **`LogicalGet` (`PhysicalSeqScanNode`)**:
  - When `!table->has_hidden_rowid && !table->pk_col_indices.empty()`: reports `pk_col_indices` `ASC NULLS LAST` (all `non_null_bindings`), because `PhysicalSeqScan` scans `[0x01][table_id]` in ascending MemComparable PK byte order across both RocksDB and `TxnWriteBuffer`.
- **`LogicalFilter`**: preserves child `order`, adds `col = const/param` (strictly non-volatile `BoundConstantExpr` or `BoundParamExpr`, non-NULL) to `constant_bindings`, adds null-rejected columns to `non_null_bindings`, adds same-type `col_a = col_b` to `eq_classes`.
- **`LogicalProjection`**: maps `OrderKey`s, `constant_bindings`, `non_null_bindings`, and `eq_classes` through direct `BoundColumnRefExpr` outputs (and maps parent `required_order` backward through `expressions`).
- **`LogicalSubquery`**: remaps properties **positionally** (`child->bindings[i] <-> sub.bindings[i]`, since `LogicalSubquery` allocates a fresh `table_index` without an `.expressions` vector).
- **`LogicalLimit` / `LogicalLockRows`**: preserves child `order` and properties transparently; propagates `required_order` down to child. (Note: under single-table `READ COMMITTED` EPQ, `LockRows` may refresh a concurrently updated row in-place, identical to RockSQL's existing `Sort -> LockRows` placement.)
- **`LogicalIndexNestedLoopJoin`**:
  - Preserves **outer** child's `order` (`INNER`/`LEFT`/`SEMI`/`ANTI`) and propagates outer-only prefix of `required_order` down to outer child.
  - For `LEFT` INLJ: **clears `non_null_bindings` and `constant_bindings` on the inner/nullable side**, and does NOT merge cross-side `eq_classes`!
- **`PhysicalMergeJoinNode`**:
  - Preserves `key_order_specs` order on left keys (`INNER`/`LEFT`/`SEMI`/`ANTI`, when `left_keys[i]` is a direct `BoundColumnRefExpr`) and right keys (`INNER`/`RIGHT`, when `right_keys[i]` is a direct `BoundColumnRefExpr`).
  - For `INNER`: merges `left_keys[i] == right_keys[i]` into `eq_classes` (same exact type).
  - For `LEFT` / `RIGHT`: clears `non_null_bindings` and `constant_bindings` on the nullable side and omits cross-side `eq_classes`.
  - For `FULL`: conservatively reports empty `order` (unmatched right rows with NULL left keys interleave with matched rows).
- **Unordered / Order-Destroying Operators**: `PhysicalHashJoinNode`, `PhysicalHashAggNode`, `PhysicalDistinctNode`, `PhysicalUnionNode`, `PhysicalNestedLoopJoinNode`, `PhysicalValuesNode`, `PhysicalVirtualScanNode`, `PhysicalTableFuncNode` -> empty `order`.

### 2.4 Order-Driven Index Access Selection & `CostModel` Full-Index Fix
- **`CostModel::EstimateSingleRangeSelectivity` Fix (P0-4)**:
  - At the very top of `EstimateSingleRangeSelectivity`: when `!rng.is_point_lookup && rng.eq_prefix_exprs.empty() && !rng.range_low.has_value() && !rng.range_high.has_value()` (full-index scan), return **`1.0`** immediately (even when `!tbl_stats.has_value()`, preventing 3.3× under-costing!).
- **Order-Driven Leaf Lowering inside `PhysicalPlanner`**:
  - Handles ALL 4 leaf shapes: `LogicalGet`, `LogicalFilter(LogicalGet)`, `LogicalIndexScan`, and `LogicalFilter(LogicalIndexScan)`!
  - Tracks `enclosing_limit_rows` top-down (scaled by `1 / max(filter_sel, 1e-4)` when crossing a `LogicalFilter`, or costed directly via `EstimateLimitCost` around `Filter -> Scan`!).
  - Strategy comparison:
    1. Build baseline physical leaf. If baseline already satisfies `required_order` -> keep baseline (0 sort cost!).
    2. If baseline is `LogicalIndexScan` (or `LogicalFilter(LogicalIndexScan)`) and flipping `scan_direction = BACKWARD` (and/or `unique_nulls_first` for single-column unique index) satisfies `required_order` -> flip direction directly (same scan cost, 0 sort cost!).
    3. When leaf is `LogicalGet` or `LogicalFilter(LogicalGet)` (full predicate intact — never silently dropping absorbed bounds on an existing `LogicalIndexScan`!), enumerate PK + all snapshot-visible secondary indexes (`idx.created_commit_ts <= lctx.snapshot_read_ts`) in `FORWARD` / `BACKWARD` (and `unique_nulls_first` for single-column unique indexes):
       - Re-extract index bounds cleanly from local filter predicates (reusing `index_selection` helpers & `MayRaiseRuntimeError` rules) or fall back to full-index scan `ranges = {IndexScanRange{}}` with local filter kept as a `PhysicalFilterNode` above.
       - **Always** call `optimizer_detail::ComputeIsCovering(*table, spec, projected_col_indices)` so newly synthesized covering index scans are properly priced (`1.2` vs `4.0`) and execute covering!
       - Compare effective cost of `(IndexScan [+ Filter])` against `(baseline + Sort/TopN)` (applying `EstimateLimitCost` when under an enclosing `LIMIT`). Pick the strictly cheaper plan!

---

## 3. Pillar 3: `PhysicalTopN` (Bounded Heap Sort)

### 3.1 Plan Node, Exhaustive Wiring & Fusion Rules
- Add `PhysicalPlanKind::TOP_N` and `PhysicalTopNNode(order_by, limit, offset, child)` in `src/planner/physical_plan.hpp`.
- Wire `TOP_N` into EVERY exhaustive `PhysicalPlanKind` switch: `ForEachPhysicalNodeExpr` (`physical_plan.hpp`), `CostModel::EstimatePhysicalNode` & `ResolvePhysicalColumnSources` (`cost_model.cpp`), `Planner::FormatExplain` (`explain.cpp`), `PipelineBuilder::BuildPipelineChain` & `BuildRootComponents` (`pipeline.cpp`), plus test visitors (`p1_4_planner_subquery_plan_test.cpp`, `column_binding_test.cpp`).
- **Fusion Patterns in `LowerLogicalNode(LogicalLimit)`**:
  - **Pattern 1**: `LogicalLimit(limit != nullptr, LogicalSort(order_by, child))`
  - **Pattern 2**: `LogicalLimit(limit != nullptr, LogicalProjection[strip-only](LogicalSort(order_by, child)))`
    - `strip-only`: every expression is a direct `BoundColumnRefExpr` referencing `sort->bindings`. Pull `StripProjection` ABOVE `PhysicalTopN` (evaluating it on `<= limit` rows instead of `N`!).
  - **Precedence**: First lower `child` with `required_order = order_by` and `enclosing_limit_rows = limit + offset`. If `child` satisfies `order_by` (e.g., via Forward/Backward `IndexScan` or PK `SeqScan`), emit `PhysicalLimitNode` directly over the ordered child (Sort eliminated completely!). Otherwise fuse into `PhysicalTopNNode`!
  - **Do NOT fuse** when `limit == nullptr` (pure `OFFSET`) or when `LogicalLockRows` sits between `Limit` and `Sort`.
- **Cost Formula (`CostModel::EstimateTopNCost`)**:
  - If constant `L >= 0`, `O >= 0`, `K = max(1, L + O) < ch.rows`: `heap_cost = ch.rows * log2(max(2.0, K)) * 0.35`, `total_cost = startup_cost = ch.cost + heap_cost`, `out_rows = min(L, max(0, ch.rows - O))`.
  - Otherwise falls back to `Sort` cost + clamped `out_rows`.
- **`EXPLAIN` Format**: `TopN (keys=[...], limit=10[, offset=5]) (cost=... rows=...)` (with `(memory=...)` / `(spilled=...)` in `EXPLAIN ANALYZE`).

### 3.2 Execution (`TopNState`, `TopNSink`, `TopNSource` in `src/execution/operators/topn.cpp`)
- **Startup Evaluation & Overflow Safety (Fixes P0-7)**:
  - Evaluates `limit` and `offset` once in `PipelineBuilder` via existing `EvaluateLimitOrOffsetExpr` (returning `SqlState::NUMERIC_OUT_OF_RANGE` `22003` on negative bounds, matching `PhysicalLimit` and PostgreSQL tests!).
  - Check `const bool use_heap = limit_opt.has_value() && *limit_opt > 0 && offset_val <= kMaxTopNHeapRows && *limit_opt <= kMaxTopNHeapRows - offset_val;` **before** computing `k = static_cast<size_t>(offset_val + *limit_opt)` (zero signed `int64_t` overflow UB!).
- **Three Execution Modes**:
  1. **Zero-limit (`limit_opt == 0`)**: `TopNSink::Consume` returns `SinkResult::FINISHED` immediately; `TopNSource` returns `FINISHED` with 0 rows.
  2. **Bounded in-memory max-heap (`use_heap`)**:
     - Compact `RowLayout` over `[sort_keys..., payload_cols...]`, slot pool `std::vector<HeapEntry> slots` (`{ RowBuffer row; uint64_t seq; }`) governed by `MemoryTracker`, max-heap `std::vector<size_t> heap` ordered by `(CompareRows, lhs.seq < rhs.seq)` so `heap.front()` is ALWAYS the worst (largest key / latest arrival seq on tie).
     - **Single-Tracker Spill Handoff on `work_mem` Exceeded (Zero 2× Memory Spike, Exact Stability!)**:
       - If `MemoryTracker::TryReserve` fails while inserting a new slot or replacing `slots[worst_idx]`:
         1. Instantiate fallback `SortState` with `telemetry = nullptr` (so `TopNState::ReportTelemetry()` owns all telemetry without conflict).
         2. Sort current `slots` ascending by `(key, seq)` and flush them directly into `fallback_sort->spill_file` as `SortRun 0` (`run_id = 0`)!
         3. Clear `slots` & `heap` and release `topn` memory **BEFORE** creating `fallback_sort_sink` (`next_run_id = 1`)!
         4. Consume the triggering incoming row (and all remaining rows of the current + future chunks) through `fallback_sort_sink` -> `run_id >= 1`, guaranteeing `(run_id, seq_in_run)` preserves 100% exact arrival-order stability across the handoff!
     - In `Finalize()`: sort `heap` ascending by `(key, seq)` and stream `[min(offset, size) .. min(size, offset + limit))` out of `TopNSource::GetData()`.
  3. **Unbounded / Large-K Fallback (`!use_heap` and `limit != 0`)**:
     - Routes directly through internal `SortState` + `SortSink` + `SortSource` (`telemetry = nullptr`), with `TopNSource` applying overflow-safe `(offset, limit)` slicing and `TopNState::ReportTelemetry()` reporting combined `peak_memory_bytes` / `spilled_bytes` / `spill_runs`.

---

## 4. Pillar 4: Streaming `PhysicalMergeJoin`

### 4.1 Plan Node, Exhaustive Wiring & CBO Selection
- Add `PhysicalPlanKind::MERGE_JOIN` and `PhysicalMergeJoinNode(join_type, left_keys, right_keys, key_order_specs, residual_condition, out_schema, left_child, right_child)`.
- Wire `MERGE_JOIN` into `ForEachPhysicalNodeExpr`, `CostModel`, `Explain`, `PipelineBuilder` (including `!allow_m3` -> `FEATURE_NOT_SUPPORTED` `0A000`), and test visitors.
- **CBO Selection inside `LowerJoinNode` (`src/planner/physical_planner.cpp`)**:
  - Eligible for ALL 6 join types (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`) whenever equi-join keys are non-empty and pairwise exact-type-identical.
  - **Per-Key Order Alignment & `BoundCastExpr` Safety (Fixes P0-6 & P1-4)**:
    - Support per-key `{is_desc, nulls_first}` matching parent `required_order` (including mixed `ORDER BY a ASC, b DESC` and reordered key prefixes `[b, a]` when keys are `{a, b}`!).
    - Only construct child `OrderSpec` `OrderKey`s for keys that are direct `BoundColumnRefExpr`s (or strictly order-preserving widening casts like `INT4 -> INT8`); arbitrary expression keys (`a.x + 1`) are supported via an explicit `PhysicalSortNode` on that expression!
  - Lower left & right children with their required key `OrderSpec`s; wrap any child that does not satisfy its key order in an explicit `PhysicalSortNode`.
  - Compare effective CBO cost of `HashJoin` (+ downstream `Sort` if parent needs order) vs `MergeJoin` (+ any needed input `Sort`s, with `EstimateLimitCost` discounting when under `LIMIT`). Tie-break toward `HashJoin` to preserve existing non-MergeJoin plan stability.
  - **`EXPLAIN` Format**: `MergeJoin [INNER|LEFT|RIGHT|FULL|SEMI|ANTI] (keys=[l1 = r1, ...][, residual=...]) (cost=... rows=...)` (with `(memory=...)` / `(spilled=...)` in `EXPLAIN ANALYZE` when right-group buffering/spilling occurs).

### 4.2 Streaming Execution (`MergeJoinSource` in `src/execution/operators/merge_join.cpp`)
- **Pipeline Wiring**: `PipelineBuilder::BuildPipelineChain` builds left & right child pipelines (`left_pipe_`, `right_pipe_`, with all prerequisite breakers appended to `pipelines` first!) and constructs `MergeJoinSource` as a streaming `PhysicalSource` pulling lazily via `Pipeline::PullNextChunk()`.
- **Zero-Copy Vector Key Comparison (`StreamCursor`)**:
  - Evaluates `key_exprs` once per pulled chunk into `key_chunk` (vectorized).
  - Compares two non-NULL key tuples directly via `Vector` typed / `string_view` accessors (zero `std::string` allocations per comparison!) matching `RowLayout::CompareColumn` / `CompareNonNullPgValues` across all 13 types (including PG `FLOAT8` `-0.0 == +0.0`, `NaN == NaN`, `NUMERIC`, `INTERVAL`, `UUID`, `JSONB`) and `key_order_specs[k]`.
- **Duplicate-Key `RightGroupBuffer` with `work_mem` Spill Handoff**:
  - Buffers right rows sharing `group_key` in a `TupleDataCollection` tracked by `MemoryTracker`.
  - When `TupleDataCollection::AppendRow` exceeds `work_mem`: serializes all buffered rows via `right_layout.SerializeRow` into `group_spill_file_` (`SequentialSpillFile`), resets `TupleDataCollection` (reclaiming memory immediately!), streams remaining group rows directly to `group_spill_file_`, and flushes before scanning with `SequentialSpillFile::Reader` per left row in the group!
  - Tracks `matched_flags` (`RIGHT`/`FULL`) inside `MemoryTracker`.
  - Clears buffer & unlinks spill file immediately once `group_key` completes (and on `Close()`).
- **Exact State Machine (Composite NULLs, All 6 Join Types, & Non-Empty Chunk Invariant)**:
  - States: `MERGE_ADVANCE`, `EMIT_GROUP_MATCHES`, `EMIT_UNMATCHED_RIGHT_GROUP`, `DRAIN_LEFT_TAIL`, `DRAIN_RIGHT_TAIL`, `DONE`.
  - **Composite NULL Key Safety**:
    - Suppose `left` is `(1, NULL)` and `right` is `(1, 5)` (under `ASC NULLS LAST`, `(1, NULL) > (1, 5)`!).
    - **CRITICAL RULE**: Checking `CurrentKeyHasNull()` unconditionally BEFORE comparing `key[0]` is STILL 100% SOUND because `(1, NULL)` can NEVER match ANY right row (not `(0, 5)`, not `(1, 5)`, not `(2, 5)`!) — emitting/skipping `(1, NULL)` immediately and advancing `left` leaves `right` untouched at `(1, 5)` so `(1, 5)` will still meet any subsequent `(1, 5)` on `left` (wait: under `ASC NULLS LAST`, `(1, 5)` comes BEFORE `(1, NULL)`, so `left` already processed `(1, 5)` before reaching `(1, NULL)`; under `DESC NULLS FIRST`, `(1, NULL)` comes BEFORE `(1, 5)`, so advancing `left` past `(1, NULL)` STILL leaves `right` at `(1, 5)` ready to meet `(1, 5)`!).
    - Verify: Can advancing `left` past a NULL-containing row EVER skip a matching row or lose ordering of emitted rows?
      - NEVER loses a match (a NULL-key row can match nothing!).
      - For `LEFT` / `FULL` output order: emitting unmatched `(1, NULL)` when encountered emits it in the exact `left` stream order!
      - And the exact symmetric argument holds for `right.CurrentKeyHasNull()`!
  - **Non-Empty `GetData()` Loop**: loops state transitions until `out_row > 0` or `state_ == DONE` (so a `residual_condition` rejecting 100% of a candidate batch NEVER returns an empty `HAVE_MORE_OUTPUT` chunk!).
  - **Telemetry**: `MergeJoinSource::GetData()` tracks inclusive streaming wall time (matching `Pipeline::PullNextChunk` semantics) and flushes `peak_memory_bytes` / `spilled_bytes` / `spill_runs` via `ReportTelemetry()` on completion or `Close()`.

---

## 5. Verification Plan

1. **Unit Tests (`tests/unit/p3_2b_reverse_props_topn_merge_test.cpp`)**:
   - `SortedSpillStore`, `SpillMergeCursor`, `TxnWriteBuffer::Iterator`, and `TxnIterator` `BACKWARD` vs `FORWARD` exact mirror equivalence across: empty/inverted/single-key ranges, multi-version MVCC snapshots, RocksDB tombstones, RYOW updates/deletes, savepoint rollbacks, multi-run spilled buffers (`txn_buffer_spill_bytes = 4 KiB`), and oversized `> 64 KiB` records.
   - `SSI` `SIRead` range lock conflict detection (`40001`) under `ScanDirection::BACKWARD`.
   - `PhysicalProperties` / `OrderSatisfies` truth table: constant skipping, EC equivalence (`a = b`), `NOT NULL` ignoring `NULLS FIRST`/`NULLS LAST`, nullable `NULLS FIRST` vs `NULLS LAST` rejection, multi-column nullable unique index non-ordered safety, `LEFT` INLJ nullable clearing, and `LogicalSubquery` positional remapping.
   - `CostModel`: full-index scan selectivity `== 1.0` without stats, `EstimateTopNCost`, and `EstimateMergeJoinCost` (with `startup_cost` + `Limit` discounting).
2. **Integration Tests (`tests/integration/p3_2b_execution_test.cpp`)**:
   - **Backward Index Scan & Sort Elimination**: `ORDER BY pk DESC LIMIT 10`, `ORDER BY score DESC NULLS FIRST LIMIT 5`, nullable `ORDER BY score ASC NULLS FIRST` (keeps `TopN`/`Sort`), single-column nullable `UNIQUE(u)` (`ASC`/`DESC` + `NULLS FIRST`/`NULLS LAST`), multi-column nullable `UNIQUE(a, b)` safety, covering backward scan, multi-range `IN` backward scan, RYOW + MVCC + SSI backward scan.
   - **`PhysicalTopN`**: `ORDER BY ... LIMIT 10 OFFSET 5`, tie stability, `LIMIT 0`, dynamic `$1`/`$2` params (`LIMIT NULL`, negative `22003`, `INT64_MAX` + `OFFSET 1` overflow safety), hidden `__sort_k` `StripProjection -> TopN`, and `work_mem = 64kB` mid-stream spill handoff to external `Sort` preserving exact stability!
   - **Streaming `PhysicalMergeJoin`**: ALL 6 join types (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`) with pre-sorted PK / secondary index inputs -> `MergeJoin` with ZERO input `Sort`s; composite NULL keys `(1, NULL)` under both `NULLS LAST` and `NULLS FIRST`; `residual_condition` rejecting 100% of a batch; duplicate-key M×N cross-products + skewed group spilling under `work_mem = 64kB` with zero leftover `.spill` files; early `LIMIT` short-circuiting; and `MergeJoin` eliminating a downstream `ORDER BY` `Sort`!
3. **E2E Tests (`tests/e2e/test_p3_2b_props_topn_merge.py`)**:
   - Live `rocksql-server` over `psycopg`: Backward Index Scan Sort elimination, `TopN` (`EXPLAIN ANALYZE` memory telemetry + hidden sort column + dynamic params), and streaming `MergeJoin` (`INNER`, `LEFT`, `FULL`, `LIMIT` early stop).
4. **Existing Test Updates (Expected Plan Upgrades)**:
   - Update `tests/unit/m3_optimizer_test.cpp:706-718, 768-769` (`Limit(Sort)` -> `TopN`) and `tests/sqllogictest/suites/row_locks_for_update.test:549-556` (`Sort` eliminated over PK-ordered `SeqScan` on `jobs`).
5. **Final Gate**: 0 compiler warnings, 100% non-E2E + E2E passing, independent `pro` Whole-Branch Code Review, fix all findings, check off Phase 3 Item 2 (`[x]`) in `docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md`.
