# Phase 5.5b Design: Specialized Range & As-Of Joins, Enhanced Runtime Filters & Fine-Grained EXPLAIN ANALYZE Profiling

**Date:** 2026-12-06  
**Milestone:** Phase 5.5b (Executor v2 Roadmap Final Sub-Phase)  
**Status:** Approved (All 10 Independent `pro` Builder Check Findings Resolved)  
**Roadmap Reference:** [2026-12-05-executor-v2-roadmap-and-refactoring.md](2026-12-05-executor-v2-roadmap-and-refactoring.md)

---

## 1. Problem Statement & Goals

Phase 5.5b delivers the final three analytical & observability capabilities of the RockSQL Executor v2 roadmap:

1. **Specialized `PhysicalRangeJoin` & `PhysicalAsOfJoin` Operators** (replacing $O(N \times M)$ `NestedLoopJoin` and quadratic Neumann-Kemper `LATERAL ... LIMIT 1` unnesting):
   - Today, pure inequality and temporal band joins (e.g., `a.ts >= b.start_ts AND a.ts <= b.end_ts`, `a.x < b.y`) fall back to $O(N \times M)$ `PhysicalNestedLoopJoinNode` (`src/optimizer/physical_join_lowering.cpp:261-280`), while PostgreSQL-standard As-Of queries (`LEFT/INNER JOIN LATERAL (SELECT ... FROM quotes q WHERE q.sym = t.sym AND q.ts <= t.ts ORDER BY q.ts DESC LIMIT 1) r ON true`) trigger Neumann-Kemper domain unnesting (`src/optimizer/subquery_decorrelate.cpp:1677-1681`), materializing the full $O(N \times M)$ intermediate cross-product before `ROW_NUMBER() = 1` filtering.
   - **Goal**:
     - Introduce **`PhysicalRangeJoin`** (sorted / equi-partitioned build side + flat array-backed max-hi augmented interval tree with `work_mem` block-spill fallback, parallel probe when in-memory, and streaming `RIGHT`/`FULL` `Drain()`) reducing inequality and band joins from $O(N \times M)$ to $O((N + M) \log M + K)$.
     - Introduce **`PhysicalAsOfJoin`** recognizing standard PostgreSQL `INNER`/`LEFT JOIN LATERAL (... WHERE [equi] AND r.ts <=|<|>=|> l.ts ORDER BY r.ts DESC|ASC [, tie_breakers...] LIMIT 1)` patterns with zero non-standard SQL syntax extensions, executing as a single-pass $O(1)$-RAM streaming two-pointer merge over externally spill-safe sorted inputs (`PhysicalSortNode` or pre-ordered scans).

2. **Enhanced Runtime Filters (Exact `IN`-List / Bitset, Multi-Column Composite, and Transitive Pushdown)**:
   - Today, `RuntimeFilterState` (`src/execution/runtime_filter.hpp`) supports only single-column `BlockedBloomFilter + Min/Max`, and `runtime_filter_pushdown.cpp` traces probe keys solely through `Filter`, `Projection`, and `HashJoin`.
   - **Goal**:
     - **Small-Cardinality Exact `IN`-List / Dense Bitset Mode** (`distinct_keys <= 128`): 0% false positives, dense `uint64_t` bitset fast path for compact integer spans (`max - min <= 4096`), and direct PK / `UNIQUE`-index point-lookup tightening in `PhysicalIndexScan`.
     - **Multi-Column Composite Runtime Filters**: when `>= 2` non-null-safe equi-keys of a `HashJoin` trace to the **same** probe scan leaf, attach an additional composite Exact/Bloom filter over the combined canonical tuple key.
     - **Transitive Pushdown Across Joins, Aggregates & Pass-Through Breakers**: safely push Runtime Filters through `HashAgg`/`StreamAgg` (`group_by` keys), `Sort`, `Distinct`/`SortedDistinct`, `Window` (`partition_by` keys), `MergeJoin`, and transitively downward across `INNER` / `SEMI` equi-join chains, with guaranteed DAG producer-before-consumer ordering (`aqe3_eligible` guarded by `hj.rf_builds.empty()`).

3. **Fine-Grained `EXPLAIN ANALYZE` Execution Profiling & `EXPLAIN (ANALYZE, BUFFERS)`**:
   - Extend `OperatorTelemetry` and `PipelineTelemetryTable` with `io_wait_ms`, `lock_wait_ms`, `multiget_calls`, `multiget_keys`, `block_cache_hits`, `block_cache_misses`, and `storage_bytes_read`.
   - Capture RocksDB metrics via thread-local `rocksdb::SetPerfLevel(PerfLevel::kEnableTime)` (`ScopedRocksPerfGuard`) **strictly when `collect_telemetry == true`** (zero overhead on normal OLTP/OLAP execution, Guardrail G1).
   - Support PostgreSQL `EXPLAIN (ANALYZE, BUFFERS)` (rejecting `BUFFERS` without `ANALYZE`) and emit backward-compatible profiling annotations (` (ratio=X.Xx)` outside the `(memory=... spill=... raw=...)` block, plus trailing `(cpu=...ms io=...ms lock=...ms)` and `(storage: ...)` blocks).

---

## 2. Non-Goals & Invariants

- **100% PostgreSQL 18 SQL Compatibility**: No custom `ASOF JOIN` lexer/parser hacks; `PhysicalAsOfJoin` activates automatically on idiomatic PG `LATERAL (... LIMIT 1)` queries.
- **Exact PostgreSQL / RockSQL `FLOAT8 NaN` Total Ordering**: In RockSQL, `<, <=, >, >=, =` follow PostgreSQL total order (`-Inf < finite < +Inf < NaN`, `-0.0 == +0.0`, `NaN == NaN`). Neither `PhysicalRangeJoin` nor `PhysicalAsOfJoin` ever drops `NaN`; all non-`NULL` values are compared uniformly via `CompareNonNullPgValues` / `CompareSortValues`.
- **No HTAP Storage Regression**: RocksDB remains row-oriented KV (`cf_data`); all new operators and RF structures operate purely on vectorized `DataChunk`s and `TupleDataCollection`.
- **OLTP Protection Guardrails (G1 / G2)**: Normal queries (`collect_telemetry == false`) NEVER call `rocksdb::SetPerfLevel`; small-cardinality exact RFs cap at `128` keys / `4096` bitset span and reserve via `MemoryTracker::TryReserve`.
- **Zero `dynamic_cast` in `src/execution/pipeline.cpp`**, **0 compiler warnings (`-Wall -Wextra -Wpedantic`, C++20)**, `MemoryManager::CurrentBytes() == 0`, `ActiveSpillableTrackers() == 0`, and 0 orphaned `.spill` files on every exit path.

---

## 3. Detailed Architecture & Contracts

### Pillar 1A: `PhysicalRangeJoin` (`src/execution/operators/range_join.cpp`)

#### Plan Representation (`src/planner/physical_plan.hpp`)
Add `PhysicalPlanKind::RANGE_JOIN` and `struct PhysicalRangeJoinNode : PhysicalPlanNode`:
- `JoinType join_type` (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`; reflects physical `(build, probe)` orientation, mirroring `PhysicalHashJoinNode`).
- `bool output_build_first = true` (preserves exact logical `left || right` output column order regardless of Build/Probe orientation; `false` for `SEMI`/`ANTI` where Build is logical right).
- Optional non-null-safe equi-partition keys:
  - `std::vector<std::unique_ptr<BoundExpr>> build_equi_keys;` (resolved against `children[0]` = Build)
  - `std::vector<std::unique_ptr<BoundExpr>> probe_equi_keys;` (resolved against `children[1]` = Probe)
- Range comparison descriptor (1 or 2 bounds on a single ordered probe expression `probe_range_key` against build expression(s)):
  ```cpp
  enum class RangeJoinMode : uint8_t {
    SINGLE_INEQ = 0,  // probe_key <op> build_lo_key  (op in {<, <=, >, >=})
    INTERVAL = 1,     // probe_key {>=|>} build_lo_key AND probe_key {<=|<} build_hi_key
  };
  ```
  - `RangeJoinMode mode = RangeJoinMode::SINGLE_INEQ;`
  - `std::unique_ptr<BoundExpr> probe_range_key;` (resolved against Probe `children[1]`)
  - `std::unique_ptr<BoundExpr> build_lo_key;` (resolved against Build `children[0]`; sole key for `SINGLE_INEQ`, lower bound for `INTERVAL`)
  - `std::unique_ptr<BoundExpr> build_hi_key;` (non-null strictly for `INTERVAL`: upper bound on Build `children[0]`)
  - `BinaryOp lo_op = BinaryOp::LT;` (`SINGLE_INEQ`: `<, <=, >, >=`; `INTERVAL`: `GTE` or `GT`)
  - `BinaryOp hi_op = BinaryOp::LTE;` (`INTERVAL`: `LTE` or `LT`)
- `std::unique_ptr<BoundExpr> residual_condition;` (optional remaining `ON` conjuncts evaluated over logical `left || right` on candidate matches).
- Children: `children[0]` = Build, `children[1]` = Probe.

#### Mandatory Physical Plan Integration Points
Wire `PhysicalPlanKind::RANGE_JOIN` (and `ASOF_JOIN`) across ALL exhaustive physical switches:
- `ForEachPhysicalNodeExpr` (`src/planner/physical_plan.hpp:873-1140`)
- `AnnotateNodeCost` (`src/planner/physical_planner.cpp:351-389`, setting `semi_uses_right = true` for `RANGE_JOIN`, `false` for `ASOF_JOIN`)
- `FormatNodeLine` (`src/planner/explain.cpp:653`, formatting `residual_condition` via `CombineSchemasForExplain` in `[logical_left || logical_right]` order)
- `IsSubtreeSafeForEmptyBuildSkip` (`src/execution/aqe_safety_gates.cpp:165-360`)
- `ResolvePhysicalColumnSourcesImpl` / `EstimatePhysicalNode` / `PhysicalSubtreeHasParallelSource` (`src/optimizer/cost_model_physical.cpp`)
- `BuildPipelineChain` & `BuildRootComponents` (`src/execution/pipeline_builder.cpp`)

#### Optimizer Recognition & Cost Competition (`src/optimizer/physical_join_lowering.cpp`, `cost_model_physical.cpp`)
1. **Pure Non-Equi Joins (`logical_left_keys.empty()`)**:
   - Eligible when `join.join_type ∈ {INNER, LEFT, RIGHT, FULL, SEMI, ANTI}` and `join.condition != nullptr`.
   - Scan `ON` conjuncts (excluding `ExprHasVolatileOrSubquery`) for ordered scalar types (`INT4`, `INT8`, `FLOAT8`, `NUMERIC`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `INTERVAL`, `TEXT`, `UUID`) with identical `left->return_type == right->return_type`:
     - **Priority 1 (`INTERVAL` / Point-in-Interval)**: Find two conjuncts where the **same** expression `P` on one side (`A`) satisfies `P >=/> B_lo` AND `P <=/< B_hi` where `B_lo`, `B_hi` reference only side `B`. Orient `B` as Build and `A` as Probe (for `SEMI`/`ANTI`, logical right is pinned as Build, so require `A = left, B = right`).
     - **Priority 2 (`SINGLE_INEQ`)**: Find any single inequality conjunct `L <op> R` (`<, <=, >, >=`), choosing the smaller-estimated side as Build (pinning logical right as Build for `SEMI`/`ANTI`), flipping `<op>` cleanly when swapping sides (`a < b` <=> `b > a`, `a <= b` <=> `b >= a`).
   - Compete `RangeJoin` cost $O(M \log M + N \log M + \text{out})$ vs `NestedLoopJoin` cost $O(N \times M)$.
2. **Equi + Range / Band Joins (`!logical_left_keys.empty()` and `!logical_residual.empty()`)**:
   - Guarded by `!has_null_safe_key` (no `IS NOT DISTINCT FROM` equi-keys, consistent with `MergeJoin`) and `SEMI`/`ANTI` build=right pinning.
   - Competes as Candidate 4 alongside `HashJoin`, `MergeJoin`, and `NLJ`, winning when `HashJoin`'s expected bucket-collision scan cost exceeds `RangeJoin`'s $O(M \log M + N \log(M / \text{ndv}))$ cost.

#### Execution Engine (`RangeJoinState`, `RangeJoinBuildSink`, `RangeJoinProbeOp`)
- **Build Side (`RangeJoinBuildSink`)**:
  - Materializes build rows into `TupleDataCollection` (`build_tuples`) + compact key columns (`equi_keys`, `build_lo_key`, optional `build_hi_key`), tracked in `MemoryTracker`.
  - **In-Memory Path** (resident tuples + index estimate fits within `eff_wm / 2`):
    - Rows with any `NULL` equi key, `NULL` `build_lo_key` (or `NULL` `build_hi_key` in `INTERVAL` mode), or empty `INTERVAL` (`build_lo > build_hi`, or `build_lo == build_hi && (lo_op == GT || hi_op == LT)`) are excluded from the searchable index while retained in `build_tuples` for `RIGHT`/`FULL` unmatched `Drain()`.
    - **`FLOAT8 NaN` is NEVER dropped** — sorted and searched uniformly under PostgreSQL total order (`CompareNonNullPgValues` / `CompareSortValues`).
    - Sorts valid searchable row IDs `sorted_ids[0 .. V-1]` by `(equi_keys... ASC, build_lo_key ASC)` and computes equi-key group slices `equi_groups`.
    - For `INTERVAL` mode: builds a flat array-backed **Max-Hi Segment Tree** (`std::vector<uint32_t>` storing the row ID with maximum `build_hi_key` in each node, tracked in `MemoryTracker`), guaranteeing **$O(\log M + K)$** point-in-interval queries even with wide spanning intervals.
  - **Out-of-Core Block-Spill Path** (when build side exceeds `eff_wm / 4`):
    - Flushes bounded build blocks (`<= eff_wm / 4` each) into `SequentialSpillFile` with frame-aligned `(start_offset, end_offset, row_count)` descriptors (`build_blocks`).
    - During probe (`spilled == true`, parallel probe disabled): buffers probe batches up to `probe_buf <= eff_wm / 4` (with per-probe-row `probe_matched` bitset for `LEFT`/`FULL`/`SEMI`/`ANTI`), iterates `b = 0 .. B - 1` loading Block `b` + building its in-memory sorted index & Max-Hi tree, probing all buffered probe rows against Block `b`, and OR-ing into Block `b`'s persistent `build_matched[b]` bitset (tracked in `MemoryTracker`). After the final probe chunk finishes, `Drain()` scans each block `b` to emit unmatched build rows (`RIGHT`/`FULL`) cleanly. All memory (blocks, index, tree, `build_matched`, `probe_buf`) is accounted in `MemoryTracker`.
- **Probe Side (`RangeJoinProbeOp`)**:
  - Supports **native parallel probe** (`SupportsParallel() == true` strictly when `!spilled`) using immutable sorted index + `std::atomic<uint8_t>` `build_matched` flags for `RIGHT`/`FULL` streaming `Drain()`.
  - Streams candidate matches in `kStandardVectorSize` chunks via `HAVE_MORE_OUTPUT`, evaluating optional `residual_condition` over `[logical_left || logical_right]` and preserving exact `output_build_first` column order.

---

### Pillar 1B: `PhysicalAsOfJoin` (`src/execution/operators/asof_join.cpp`)

#### Standard PostgreSQL Pattern Recognition (Zero Custom Syntax!)
1. **Exact `BuildSelectPlan` AST Shape & Decorrelation Guard (`src/optimizer/subquery_decorrelate.cpp`)**:
   - In RockSQL, `SELECT q.price FROM quotes q WHERE q.sym = l.sym AND q.ts <= l.ts ORDER BY q.ts DESC LIMIT 1` builds (`src/planner/logical_planner.cpp:552,1818-1861`):
     `LogicalSubquery -> LogicalLimit(const 1, offset == null) -> [optional StripProjection] -> LogicalSort(order_by) -> [optional InnerProjection] -> LogicalFilter(pred) -> <uncorrelated RHS>`
     Notice `StripProjection` sits **between** `LogicalLimit` and `LogicalSort` when `ORDER BY` columns are not in `SELECT`, and `LogicalSort::order_by` references `InnerProjection`'s `proj_table_index` bindings while `LogicalFilter::predicate` references base RHS bindings.
   - `IsCanonicalAsOfLateral(const LogicalDependentJoin& dj)` matches:
     - `dj.join_type == JoinType::INNER || dj.join_type == JoinType::LEFT`
     - `dj.condition == nullptr` (or constant `true`)
     - Unwraps `LogicalSubquery` -> `LogicalLimit(const == 1, offset == null)` -> `[optional outer-ref-free StripProjection]` -> `LogicalSort(order_by[0..])` -> `[optional outer-ref-free InnerProjection]` -> stacked `LogicalFilter`s -> `<uncorrelated RHS>` (no `outer_depth == 1` refs below the filters; no `VOLATILE` or `SUBQUERY` expressions in filters/projections/order_by).
     - Resolves `order_by[i].expr` backward through `InnerProjection` (`proj.bindings[k] -> proj.expressions[k]`) to base RHS expressions.
     - Partitions filter conjuncts (normalizing swapped operands `outer_eq = r_eq` and `outer_asof <flipped_op> r_asof`):
       - `0+` strict equi predicates `r_eq = outer_eq` (`BinaryOp::EQ`, matching types),
       - **Exactly 1** strict inequality predicate `r_asof <op> outer_asof` (`op ∈ {LTE, LT, GTE, GT}`, ordered scalar type, matching types),
       - `0+` purely RHS-only filter predicates (zero outer refs — retained on RHS below the As-Of sort!),
       - **Zero** other correlated residual predicates.
     - Monotonicity check:
       - `r_asof <= outer_asof` or `r_asof < outer_asof` (`preceding = true`) MUST pair with `order_by[0].is_desc == true`.
       - `r_asof >= outer_asof` or `r_asof > outer_asof` (`preceding = false`) MUST pair with `order_by[0].is_desc == false`.
   - Inside `UnnestDependentJoin()` (`src/optimizer/subquery_decorrelate.cpp:1671`), BEFORE Case 2 Neumann-Kemper Domain Unnesting: if `IsCanonicalAsOfLateral(*dj)` holds, **return `dj` intact** so `PredicatePushdown`, `ColumnPruning`, and `IndexSelection` optimize both sides cleanly without quadratic unnesting.

2. **Physical Lowering (`src/optimizer/physical_optimizer.cpp:850`)**:
   - Inside `LowerLogicalNode(LogicalPlanKind::DEPENDENT_JOIN)`: call `TryLowerAsOfJoin(dj, required_order, enclosing_limit_rows, lctx)`.
   - Re-extracts the exact As-Of components from `dj` (handling any stacked `LogicalFilter`s created by `PredicatePushdown` and retaining pure RHS filters onto the RHS subtree!).
   - Wraps `left_phys` and `right_phys` in `PhysicalSortNode` ONLY when `PhysicalProperties` does not already satisfy the required sort order (automatic Sort Elimination on PK/index scans!):
     - Let `preceding = (asof_op == LTE || asof_op == LT)`.
     - **Sort NULL placement matches RocksDB index direction** (`nulls_first = !preceding`, i.e., `ASC NULLS LAST` for `<=`/`<` and `DESC NULLS FIRST` for `>=`/`>`, so `BACKWARD` / `DESC` index scans on nullable `left_asof_key` eliminate `Sort` cleanly!).
     - **Left sort**: `(left_equi_keys ASC NULLS LAST, left_asof_key (preceding ? ASC : DESC) (preceding ? NULLS LAST : NULLS FIRST))`.
     - **Right sort**: `(right_equi_keys ASC NULLS LAST, right_asof_key (preceding ? ASC : DESC) (preceding ? NULLS LAST : NULLS FIRST), right_tie_breakers... [preserving original ORDER BY direction & NULLS FIRST/LAST])`.
   - Emits `PhysicalAsOfJoinNode` (`PhysicalPlanKind::ASOF_JOIN`), optionally wrapped in a thin `PhysicalProjectionNode` (`[left_cols || final RHS projected exprs]`) whenever `StripProjection` or `InnerProjection` was present on the `LATERAL` RHS so output schema/columns match `dj.schema` verbatim!

3. **Streaming $O(1)$-RAM Two-Pointer Execution (`PhysicalAsOfJoinSource` in `src/execution/operators/asof_join.cpp`)**:
   - Wired in `pipeline_builder.cpp` mirroring `PhysicalMergeJoinSource` (with both `left_guards` and `right_guards` forwarded cleanly to `left_pipe` and `right_pipe`).
   - Holds ONLY one `best_right_row` + `best_asof` scalar in RAM (**$O(1)$ operator memory**, 100% out-of-core spill safe via `PhysicalSortNode`!).
   - Skips leading or trailing `NULL` equi/asof rows on both cursors (`LEFT` emits NULL-padded right columns for NULL left rows; `INNER` skips them).
   - **Exact PG `FLOAT8 NaN` Total Order & Tie-Breaker Semantics**:
     - Compares all non-`NULL` values (including `NaN`) via `CompareNonNullPgValues`.
     - Within any equal `(r_equi, r_asof)` group, the **first** right row encountered is the exact `ORDER BY r_asof DESC|ASC, tie_breakers... LIMIT 1` winner. Update `best_right_row` ONLY when `r_asof` strictly advances (`!has_best || CompareNonNullPgValues(r_asof, best_asof) != 0`), never overwriting on duplicate `r_asof`!
     - Resets `has_best = false` whenever `l_equi` advances to a new equi group.

---

### Pillar 2: Enhanced Runtime Filters (`src/execution/runtime_filter.{hpp,cpp}`, `src/optimizer/runtime_filter_pushdown.cpp`)

#### 2.1 Small-Cardinality Exact `IN`-List & Dense Integer Bitset (`RuntimeFilterState`)
- Constants: `kMaxExactRfKeys = 128`, `kMaxDenseBitsetSpan = 4096`.
- Representation:
  - `bool exact_in_list_enabled = false;`
  - `bool exact_overflowed = false;`
  - `std::vector<Value> exact_values;` (sorted, deduplicated via `CompareNonNullPgValues`; tracked in `tracker`!)
  - `std::vector<int64_t> exact_int64_values;` (flat sorted copy for unboxed binary search on `INT4`/`INT8`/`DATE`/`TIMESTAMP`/`TIMESTAMPTZ`)
  - `bool dense_bitset_enabled = false;`
  - `int64_t bitset_min_val = 0;`
  - `std::vector<uint64_t> bitset_words;` (when `exact_in_list_enabled` on `INT4`/`INT8`/`DATE` and `0 <= max - min <= 4096`, giving single-instruction branchless O(1) exact bit test!)
- **Safe `MergeFrom()` Fallback (Zero Bloom Hole)**:
  - During parallel Radix finalize (`HashJoinBuildSink::CombineAndFinalizeParallel`) or spilled builds: if both sides have `exact_in_list_enabled` and their deduplicated union fits `<= kMaxExactRfKeys`, keep `exact_in_list_enabled` (rebuilding `dense_bitset` if span `<= 4096`).
  - If the merged union overflows `kMaxExactRfKeys` while `bloom` was not yet initialized, **materialize `BlockedBloomFilter` directly from the union of both sides' `exact_values`** (plus any existing `bloom`), ensuring Bloom filtering is NEVER lost on parallel overflow!
- **`PhysicalIndexScan` Exact `IN`-List Point-Lookup Tightening (`src/execution/operators/index_scan.cpp`)**:
  - Extract ONE shared RF range tightening/expansion helper invoked by BOTH `ApplyRuntimeFiltersToResolvedRanges()` (sequential) AND `ApplyRuntimeFiltersToRangesCopy()` (parallel).
  - Convert an exact `IN`-list RF (`rf->exact_in_list_enabled && !rf->exact_values.empty()`) into sorted `ResolvedRange{is_point_lookup = true}` lookups **strictly when**:
    1. `spec_.ranges.size() == 1` and `!rng.is_point_lookup`,
    2. Target index is full PK or full `UNIQUE` (`!spec_.index.has_value() || spec_.index->is_unique`),
    3. RF targets the final key column (`rng.eq_prefix.size() + 1 == key_cols.size()`, e.g., single-col PK/unique with empty `eq_prefix`, or composite PK/unique with all leading columns fixed in `eq_prefix`).
  - Intersect each `v ∈ rf->exact_values` against `[rng.range_low, rng.range_high]` (if 0 survive -> 0 RocksDB seeks!), sort in `spec_.scan_direction` order, and emit `ResolvedRange{eq_prefix || v, is_point_lookup = true}` -> executes via ONE batched `Transaction::MultiGet`!
  - For non-unique secondary indexes or partial composite prefixes: tighten `[min_val, max_val]` + exact `FilterChunk` (never triggering `InitPointLookups`'s `is_unique` assertion!).

#### 2.2 Multi-Column Composite Runtime Filters
- Extend `RuntimeFilterBuildSpec` and `RuntimeFilterProbeSpec` (`src/planner/physical_plan.hpp:123-135`):
  ```cpp
  struct RuntimeFilterBuildSpec {
    uint32_t filter_id = 0;
    size_t build_key_idx = 0;               // single-column key index
    std::vector<size_t> build_key_indices;  // non-empty iff composite (>= 2 keys, may be non-contiguous)
  };

  struct RuntimeFilterProbeSpec {
    uint32_t filter_id = 0;
    uint32_t probe_col_idx = 0;                  // single-column output slot
    uint32_t table_col_idx = 0;                  // single-column table slot
    std::vector<uint32_t> probe_col_indices;     // non-empty iff composite (>= 2 output slots)
    std::vector<uint32_t> table_col_indices;     // non-empty iff composite (>= 2 table slots)
  };
  ```
- `RuntimeFilterState` composite mode (`is_composite = true`):
  - Uses `RowLayout composite_layout` + canonical tuple hashing/key encoding (`EncodeTupleKey` for `<= 128` exact composite keys, `BlockedBloomFilter` over `composite_layout` canonical hash for `> 128` keys).
  - In `HashJoinBuildSink` (`src/execution/operators/hash_join.cpp`): gathers values/hashes across potentially **non-contiguous** `build_key_indices[0..k-1]` (handling in-memory, parallel Radix, and spilled builds uniformly).
  - In `PhysicalSeqScan` (`src/execution/operators/seq_scan.cpp:81-86`): `ComputeLateMatPlan` registers every `pcol ∈ rf.probe_col_indices` into `is_early[pcol]` (projected output slot, NOT `table_col_idx`!).
  - In `PhysicalMultiIndexScan::GetData` (`src/execution/operators/multi_index_scan.cpp`): evaluate both single-column and composite `rf_probes` on fetched chunks alongside `IsAlwaysFalse()`.

#### 2.3 Transitive Pushdown & DAG Safety (`src/optimizer/runtime_filter_pushdown.cpp`, `src/execution/pipeline_builder.cpp`)
- Replace single-target `TraceProbeColumnToScan` with multi-target `TraceProbeColumnToScans` returning deduplicated `std::vector<RfTargetScan>`:
  - `SEQ_SCAN`, `INDEX_SCAN`, `MULTI_INDEX_SCAN`: emit target leaf.
  - `FILTER`, `PROJECTION`: existing volatility/subquery guards preserved.
  - `SORT`, `DISTINCT`, `SORTED_DISTINCT`: 1:1 column pass-through.
  - `WINDOW`: pass-through **strictly when** `col_idx < win.children[0]->schema.size()`, `col_idx` matches a pure `BoundColumnRefExpr` in `win.partition_by`, and no `VOLATILE`/`SUBQUERY` expression exists in `partition_by`, `order_by`, or `windows`.
  - `HASH_AGG`, `STREAM_AGG`: pass-through **strictly when** `agg.grouping_sets.empty()`, `!agg.group_by.empty()`, `col_idx < agg.group_by.size()`, `agg.group_by[col_idx]` is a pure `BoundColumnRefExpr`, and no `VOLATILE`/`SUBQUERY` expression exists in `group_by` or `aggregates`.
  - `HASH_JOIN` & `MERGE_JOIN`:
    - Enforce existing strict C6 nullability & `MARK`/`SINGLE`/`FULL` safety guards (`MergeJoin` uses `[left || right]` schema without `output_build_first`).
    - **Downward-Only Transitive Cross-Side Propagation**: When tracing `col_idx` into a child `INNER` `HashJoin`/`MergeJoin`, OR tracing from Probe into Build on a child `SEMI` join, if `col_idx` matches one side of a non-null-safe equi-join key `(k_L = k_R)` (pure `BoundColumnRefExpr`s of identical type), propagate downward into **BOTH** sides (`k_L` and `k_R`), strictly respecting C6 (NEVER push into `ANTI` build, `LEFT` probe, `FULL`, `MARK`, or `SINGLE`). Strictly downward traversal guarantees termination with zero cycles!
- **Composite RF Grouping**: After tracing all non-null-safe equi keys of a `HashJoin`, group targets by `PhysicalPlanNode* scan_node`; whenever `>= 2` distinct keys trace to the same `scan_node`, emit one composite `RuntimeFilterBuildSpec` + `RuntimeFilterProbeSpec` (alongside single-column filters for individual index-bound tightening).
- **AQE-3 DAG Ordering Guard (`src/execution/pipeline_builder.cpp`)**:
  - Keep `&& hj.rf_builds.empty()` on the pre-lowered `right_side` branch so an RF-producing `AdaptiveHashJoinSource` never pre-lowers `hj.children[1]` into the outer DAG (preserving AQE-3 build/probe swap eligibility while executing `hj.children[1]` lazily inside `EnsureInitialized()` strictly AFTER `build_pipe` publishes `hj.rf_builds`, or suppressing `rf_builds` on `do_swap`).
  - Whenever `!right_side.has_value()`, call `CollectSubtreeLazyDeps(*hj.children[1], dag, out_direct_deps)` to wire outer-DAG dependencies for every ancestor `rf_producer_stage` and materialized `cte_producer_stage` referenced inside the lazily-lowered probe subtree.

---

### Pillar 3: Fine-Grained `EXPLAIN ANALYZE` Execution Profiling & `EXPLAIN (ANALYZE, BUFFERS)`

#### 3.1 Parser & Binder (`src/parser/ast.hpp`, `src/parser/parse_stmt.cpp`, `src/binder/bound_stmt.hpp`, `src/binder/binder.cpp`, `src/server/session_ddl.cpp`)
- Add `bool buffers = false;` to `ast::ExplainStmt` and `BoundExplainStmt`.
- In `ParseExplainStmt` (`src/parser/parse_stmt.cpp:1505`): accept `"buffers"` (boolean option, rejecting duplicates with `SYNTAX_ERROR`, and rejecting `buffers == true && !analyze` with `FEATURE_NOT_SUPPORTED` / `"EXPLAIN option BUFFERS requires ANALYZE"`).

#### 3.2 `OperatorTelemetry`, `PipelineTelemetryTable` & Zero-Overhead `ScopedRocksPerfGuard`
- Extend `OperatorTelemetry` (`src/planner/physical_plan.hpp:46-58`):
  ```cpp
  double io_wait_ms = 0.0;            // RocksDB block read I/O time (ms)
  double lock_wait_ms = 0.0;          // Row-lock wait time (ms)
  uint64_t multiget_calls = 0;        // Transaction::MultiGet batch calls
  uint64_t multiget_keys = 0;         // Total keys fetched via MultiGet
  uint64_t block_cache_hits = 0;      // RocksDB PerfContext block_cache_hit_count
  uint64_t block_cache_misses = 0;    // RocksDB PerfContext block_read_count
  uint64_t storage_bytes_read = 0;    // Logical KV bytes read (get + multiget + iter)
  ```
- Add `PipelineTelemetryTable::AddProfileStats(...)` (`src/execution/pipeline.{hpp,cpp}`).
- Add header-only `ScopedRocksPerfGuard` (`src/execution/perf_profiler.hpp`):
  - Single-branch no-op when `active == false` (`collect_telemetry == false`, zero RocksDB TLS overhead, Guardrail G1!).
  - When `active == true`: saves previous `rocksdb::GetPerfLevel()`, sets `PerfLevel::kEnableTime`, snapshots `(block_read_time, block_cache_hit_count, block_read_count, get_read_bytes + multiget_read_bytes + iter_read_bytes)` (single consistent logical-KV byte metric — never mixing compressed `block_read_byte`!), and restores previous perf level on destruction.
- Wire profiling into:
  - `PhysicalSeqScan` (sequential & parallel workers, flushing on normal EOF AND early `Close()`!)
  - `PhysicalIndexScan` (sequential & parallel workers, + `multiget_calls` / `multiget_keys`, flushing on EOF & `Close()`)
  - `PhysicalMultiIndexScan` (+ `multiget_calls` / `multiget_keys`, flushing on EOF & `Close()`)
  - `IndexNestedLoopProbeOp` (forward `telemetry_, inner_plan_node_` + BKA `MultiGet` + `ScopedRocksPerfGuard`, flushing on EOF & `Close()`)
  - `PhysicalLockRows` (add `telemetry_, plan_node_`, measure `lock_wait_ms` strictly around `txn_->AcquireRowLock(...)` inside the operator's timed execution!)

#### 3.3 Backward-Compatible `EXPLAIN ANALYZE` Formatting (`src/planner/explain.cpp`)
- Add `bool show_buffers = false` parameter to `Planner::FormatExplain(...)` / `FormatExplainTree(...)` (default `false`).
- Keep ALL existing substrings 100% intact (preserving `Phase51aTest.SpillCompressionTelemetryFormatting` at `tests/unit/phase5_1a_exec_hardening_test.cpp:139`!):
  - Existing: `(memory=64kB spill=4kB runs=2 raw=32kB)` -> append separate ` (ratio=8.00x)` immediately after `)` strictly when `spilled_uncompressed_bytes > spilled_bytes && spilled_bytes > 0`!
  - Trailing after `(aqe=[...])` (strictly when `!never_executed`):
    - **Time Breakdown** (emitted when `show_buffers || io_wait_ms > 0.0 || lock_wait_ms > 0.0`):
      ` (cpu={:.2f}ms io={:.2f}ms lock={:.2f}ms)` where `cpu_ms = std::max(0.0, tel->elapsed_ms - tel->io_wait_ms - tel->lock_wait_ms)`.
    - **Storage / BlockCache / `MultiGet`** (emitted when `show_buffers && is_storage_op`, or when `multiget_calls > 0 || block_cache_hits > 0 || block_cache_misses > 0 || storage_bytes_read > 0`):
      - With `multiget_calls > 0`: ` (storage: cache_hit={} cache_miss={} read={} multiget={}/{})`
      - Without `multiget_calls`: ` (storage: cache_hit={} cache_miss={} read={})`

---

## 4. Verification & Testing Strategy

1. **Unit Tests (`tests/unit/phase5_5b_test.cpp`)**:
   - `PhysicalRangeJoin` (`SINGLE_INEQ`, `INTERVAL`, equi+range, wide spanning interval, all 6 join types, `NULL` + PG `FLOAT8 NaN` total order, residual filters, `work_mem` spill parity, parallel probe `DOP=4`, `CurrentBytes() == 0`).
   - `PhysicalAsOfJoin` (PG `LATERAL ... LIMIT 1` across `<=`, `<`, `>=`, `>`, 0 & multi equi keys, secondary tie-breakers, `StripProjection`/`InnerProjection` shapes, `NULL` + `NaN`, sort elimination on pre-ordered scans, `work_mem = '64KB'` spilled parity).
   - Enhanced RFs (small-cardinality exact `IN`-list `<= 128` + dense integer bitset `span <= 4096` 0% FP, parallel `MergeFrom` overflow Bloom synthesis, non-contiguous multi-column composite RF, `PhysicalIndexScan` exact `IN`-list point-lookup tightening on PK/unique vs safe range tightening on non-unique, transitive pushdown across `HashAgg`/`StreamAgg`/`Sort`/`Distinct`/`Window`/`MergeJoin`/`HashJoin` with DAG safety).
   - Fine-grained `EXPLAIN ANALYZE` & `EXPLAIN (ANALYZE, BUFFERS)` (`ScopedRocksPerfGuard` zero-overhead when inactive, `cpu`/`io`/`lock`, `storage: cache_hit/cache_miss/read/multiget`, `ratio=X.Xx`, `EXPLAIN (BUFFERS)` without `ANALYZE` rejection, early `LIMIT` flush).
2. **Integration Tests (`tests/integration/phase5_5b_integration_test.cpp`)** & **Live Wire E2E (`tests/e2e/test_phase5_5b_range_asof_rf_profiling.py`)**.
3. **Final Regression Gate**: 0 `dynamic_cast` in `pipeline.cpp`, 0 warnings build, 100% non-E2E PASS, 100% E2E PASS.
