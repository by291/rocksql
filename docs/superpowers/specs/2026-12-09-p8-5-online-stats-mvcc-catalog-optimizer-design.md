# Stage 8.5: Zero-Copy Online Statistics, SST Random Sampling, True MVCC Catalog & Optimizer/AQE Cleanup

**Status:** Completed  
**Date:** 2026-12-09  
**Roadmap Reference:** [Phase 8 HTAP Dual-Engine Roadmap](2026-12-08-phase8-htap-dual-engine-roadmap.md) (Stage 8.5)  
**Design Selection:** Approach `1A` (Single-Path Incremental Versioned `CatalogSnapshot` History Ring + Incremental Derived Index Maintenance) + Unified Zero-Copy `StatsManager` with Online Incremental Row Deltas / Live Column Bounds & Single-Path SST Range-Sampling `StatsAnalyzer` + Approach `3A` (Retire Parallelism-Blocking AQE-3 `AdaptiveHashJoinSource`, Harden Zero-Copy AQE-2, and Reconcile All Optimizer/Parallel-Scan/Cancellation Defects).

---

## 1. Context, Codebase Audit & Guiding Principles

### 1.1 Verified Codebase Reality

Codebase inspection confirmed the exact root causes targeted by Stage 8.5:

1. **Statistics & `ANALYZE` (`src/catalog/stats_manager.{hpp,cpp}`, `src/execution/stats/stats_analyzer.{hpp,cpp}`, `src/optimizer/selectivity_scalar.cpp`, `src/optimizer/psp_dispatcher.cpp`)**:
   - `StatsManager` stores by-value `TableStats` in `stats_by_table_id_` / `versioned_stats_by_table_id_`, deep-copying every column's MCV and histogram vectors on every `GetTableStats()` call (causing $O(C^2)$ copy storms during compilation and defeating zero-allocation `PspDispatcher::ClassifyPspBucket()`).
   - `mutation_counters_` sits behind a single `mutation_mu_` and is completely volatile across restarts (losing dirty modification counts on restart).
   - `EstimateColumnRangeSelectivity()` (`src/optimizer/selectivity_scalar.cpp:710-735`) evaluates queries strictly above `histogram_bounds.back()` (or strictly below `bounds.front()`) to **`0.0` selectivity** (`1.0` row), causing fresh OLTP inserts on monotonic PK/timestamp columns to trigger catastrophic INLJ plan flips.
   - `StatsAnalyzer::ScanAndSampleTable()` scans 100% of every row in the table sequentially under a pinned `REPEATABLE READ` snapshot.
2. **Catalog (`src/catalog/catalog_store.{hpp,cpp}`, `src/catalog/catalog_types.hpp`)**:
   - `CatalogStore::VisibleAndCommittedSnapshots()` (`catalog_store.cpp:1072-1077`) always returns the latest `committed_snapshot_` for read-only transactions without `HasMetaWrites()`, ignoring `viewer_txn->read_ts()`.
   - Every DDL commit copies all 5 object maps and runs full-database `RebuildDerivedIndexes()` (rebuilding all 14 derived maps) under the Commit Leader.
   - `ryow_cache_` leaks entries for aborted DDL transactions until 64 entries accumulate, then wipes all 64.
   - `TableCatalogEntry::RefreshEvolutionLayouts()` (`catalog_types.hpp:481-525`) uses nested linear loops ($O(V \times C^2)$), and `schema_history` has no GC pruning.
3. **Optimizer, Parallel Scans & AQE (`src/optimizer/`, `src/execution/`)**:
   - `CostModel::EstimatePhysicalNode` (`cost_model_physical.cpp:663`) passes `max_parallel_workers` for `PhysicalSeqScan` even when `scan.preserve_order == true` (while `PhysicalSeqScan::SupportsParallel()` disables parallelism when `preserve_order_` is true).
   - `join_order.cpp:1039` hardcodes `idx_e.parallel_eligible = false` for `IndexScan` leaves even though `PhysicalIndexScan` runs parallel when `!preserve_order` and `BuildIndexScanAccessPath` already prices it as parallel.
   - `RuntimeFilterState::FilterChunkComposite()` (`runtime_filter.cpp:1336-1345`) allocates throwaway `Vector(src.type())` buffers on every chunk.
   - `PhysicalIndexNestedLoopJoin` (`index_nested_loop_join.cpp:55`) passes hardcoded `/*rf_probes=*/{}` to its inner `PhysicalIndexScan`, silently dropping attached runtime filter probes.
   - `DynamicRangeQueue::ClaimRange()` (`range_split_utils.cpp:225-230`) never resets `slots_[worker_id].splits_done = 0` when claiming a new range, permanently starving work stealing after any adjacent-key split failure; and `ComputeMidpointKey()` skews to empty tails on `PrefixUpperBound` / big-endian `INT8` keys.
   - `RocksEngine::CollectTableSplitKeys()` (`rocks_engine.cpp:1955-2023`) weights all SSTs equally (unweighted endpoint downsampling) and returns `{}` for single-SST/MemTable tables (causing a Mode A -> Mode B cliff).
   - `AdaptiveHashJoinSource` (AQE-3) duplicates `HashJoin` build/probe pipeline lowering (~350 lines) and blocks parallel build subtrees.
   - `CompileSubqueryPhysicalPlan` re-compiles identical `BoundSubqueryExpr` subqueries across competing optimizer candidates.
   - Missing `CheckCancelled()` checks inside `FkEnforcer` loops, `WindowPageSegmentTree::Build()`, and tombstone-heavy `TxnIterator` skip loops.

### 1.2 Guiding Principles

1. **Zero Parallel / Dual Components**: Every upgrade replaces its existing owner in-place:
   - One `StatsManager` returning immutable `std::shared_ptr<const TableStats>` (delete by-value `TableStats` returns).
   - One `StatsAnalyzer` range-scanning loop (small tables = 1 full range; large tables = $K$ weighted SST ranges feeding the exact same accumulator & builder).
   - One `CatalogStore` versioned snapshot history ring with incremental derived-index updates (zero separate `cf_meta` disk-read cache alongside `CatalogSnapshot`).
   - Retire AQE-3 (`AdaptiveHashJoinSource`) outright; keep lean zero-copy AQE-2.
2. **Strict Acyclic Layer DAG**: Preserve RockSQL's 14-library strictly acyclic CMake DAG (`0` SCCs; `src/storage/` has zero `txn/`/`catalog/` deps; `src/txn/` has zero `catalog/` deps; `<rocksdb/...>` stays private to `rocksql_storage`).
3. **Clean Codebase Naming & Style**: Generous logical blank lines, detailed doc/inline comments, small grouped semantic commits, and ZERO roadmap labels (`phase8`, `p8-5`, `Stage 8.5`, `wave*`) in C++ source comments, test names, `scripts/check_layer_deps.py`, or git commit subjects.

---

## 2. Subsystem 1: Zero-Copy `TableStats`, Online Incremental Bounds & Unified SST Random Sampling

### 2.1 Zero-Copy Immutable `TableStats` & Pre-Encoded Keys (`src/catalog/catalog_types.hpp`, `src/catalog/stats_manager.{hpp,cpp}`, `src/catalog/catalog.{hpp,cpp}`)

1. **Pre-Encoded Canonical Summary Keys on `ColumnStats`**:
   - Add derived, non-persisted fields on `ColumnStats` (excluded from `operator==`, populated deterministically by `ColumnStats::BuildEncodedCaches()` inside `DeserializeTableStatsProto()` and `BuildTableStatsFromSample()`):
     - `std::vector<std::string> encoded_mcv_keys;` — 1:1 aligned with `mcv[i].value` via `KeyCodec::EncodeValueAsc`.
     - `std::vector<std::string> encoded_histogram_bounds;` — 1:1 aligned with `histogram_bounds[i]` via `KeyCodec::EncodeValueAsc`.
     - `std::optional<std::string> encoded_min_key;` and `std::optional<std::string> encoded_max_key;`.
   - `TableStats::BuildEncodedCaches()` populates every column's pre-encoded keys AND builds a compact `ankerl::unordered_dense::map<uint32_t, size_t> col_id_to_idx` lookup index (eliminating $O(C)$ linear scans inside `FindColumnStats()`!).
   - `selectivity_scalar.cpp` and `psp_dispatcher.cpp` binary-search / compare directly against `encoded_mcv_keys` and `encoded_histogram_bounds` without re-encoding `Value` boundaries on every query!

2. **Immutable `std::shared_ptr<const TableStats>` Ownership (Zero Deep Copies)**:
   - Replace `ankerl::unordered_dense::map<uint32_t, TableStats>` in `StatsManager` with `ankerl::unordered_dense::map<uint32_t, std::shared_ptr<const TableStats>>` (both `stats_by_table_id_` and `versioned_stats_by_table_id_`).
   - Change `StatsManager::GetTableStats(uint32_t table_id)` and `Catalog::GetTableStats(uint32_t table_id, const Transaction* viewer_txn)` and `CatalogView::GetTableStats(uint32_t table_id)` to return **`std::shared_ptr<const TableStats>`** (`nullptr` when unanalyzed or invalidated by uncommitted DDL).
   - Update all callers across `src/optimizer/`, `src/execution/`, `src/planner/`, and `src/server/` (`CostModel`, `Selectivity`, `PspDispatcher`, `PhysicalSeqScan`, `AdaptiveInljProbeOp`, `JoinOrder`) to hold `std::shared_ptr<const TableStats>` directly — **zero `TableStats` copies during compilation or `PspDispatcher::ClassifyPspBucket()`**.

3. **64-Shard Atomic Mutation Counters & Periodic Crash-Tolerant Persistence**:
   - Replace the single `mutation_mu_` + `mutation_counters_` map in `StatsManager` with 64 cache-line-aligned shards (`table_id & 63`, each guarding a tiny map of `std::shared_ptr<AtomicTableMutationSlot>` with `std::atomic<uint64_t> total_modifications`, `std::atomic<uint64_t> analyzed_at_modifications`, `std::atomic<int64_t> live_row_delta`, and `std::atomic<bool> dirty_for_persist`).
   - Hot path `RecordCommittedTableMutations(...)`: takes a `shared_lock` on the shard to fetch existing slot (only taking `unique_lock` on first insert for a table) and updates atomics with `fetch_add(relaxed)` — zero global lock contention!
   - **Non-Sync Persistence (`cf_sys["stats_mut:<tid>"]`)**:
     - Add `Status StatsManager::FlushDirtyMutationCounters()` persisting dirty counters (`total_modifications`, `analyzed_at_modifications`, `live_row_delta`) as compact 24-byte binary records into `cf_sys["stats_mut:<tid>"]` in ONE `StorageWriteBatch` with `sync_wal = false`.
     - Invoked periodically by `Database`'s background `AutoAnalyze` / `Gc` tick AND unconditionally during `Database::~Database()` graceful shutdown.
     - Loaded in `StatsManager::LoadFromDisk()` alongside `stats:*` (silently ignoring orphaned/corrupt keys), so restarts preserve `AUTO-ANALYZE` dirty modification counts and online row deltas!
     - `StageDeleteStats(tid, batch)` also stages `batch->DeleteSys("stats_mut:" + tid)` so dropped/truncated tables leave zero orphaned `stats_mut:*` keys.

### 2.2 Online Incremental Row Deltas, Live Hot-Column Bounds & Out-of-Bounds Selectivity Fix

1. **Online Row-Count Delta (`live_row_delta`) & Live Column Min/Max Watermarks**:
   - Extend `TxnManager`'s existing `PostCommitMutationCallback` payload (currently `std::unordered_map<uint32_t, uint64_t>` mutation counts) to `TableCommitStatsDelta`:
     ```cpp
     struct TableCommitStatsDelta {
       uint64_t commit_ts = 0;             // Commit timestamp of this transaction (max ts in commit batch)
       uint64_t total_modifications = 0;   // Existing AUTO-ANALYZE counter (inserts + updates + deletes)
       int64_t net_row_delta = 0;          // +1 per INSERT, -1 per DELETE, 0 per in-place UPDATE
       // Optional encoded ascending min/max of leading PK bytes (`pk_bytes`) observed in this commit.
       std::string min_pk_prefix;
       std::string max_pk_prefix;
     };
     ```
   - Inside `TxnManager::StageAndValidateTxnWrites()` in the SAME single pass over `0x01` keys (where `MultiGetAtTimestamp(kMaxUdtTs)` ALREADY tells us `latest_exists` and `latest_is_tombstone`!):
     - `!entry.is_delete && entry.intent == WriteIntent::INSERT` -> `++net_row_delta`;
     - `entry.is_delete` -> decrement `net_row_delta` (`--net_row_delta`) **strictly when `latest_exists && !latest_is_tombstone`** (so inserting and deleting a new key within the same transaction nets `0` instead of `-1`, with ZERO changes to `WriteEntry` or `TxnWriteBufferCodec` spill format!);
     - For non-delete `0x01` keys: track lexicographical min/max of the raw PK byte suffix (`logical_key.substr(6)`), which is ALREADY MemComparable ascending for the leading PK column! Zero row decoding, zero extra allocations on the hot path!
     - Right before firing `PostCommitMutationCallback` (outside `publish_mu_`), stamp `delta.commit_ts = commit_ts` (for batched callbacks, pass per-table `max_commit_ts` or invoke per-commit).
   - **Linearizable `ANALYZE` vs. Post-Commit Callback Handoff inside `StatsManager`**:
     - Each per-table `AtomicTableMutationSlot` tracks `uint64_t last_analyzed_read_ts`, `int64_t live_row_delta`, `std::string live_min_pk_suffix`, `std::string live_max_pk_suffix`, and (ONLY while an `ANALYZE` on that table is actively in flight) `uint32_t active_analyzes` + a small bounded `std::vector<PendingAnalyzeDelta> pending_analyze_deltas` (`{commit_ts, net_row_delta, min_pk_prefix, max_pk_prefix}`).
     - **Before** `StatsAnalyzer` begins its `REPEATABLE READ` snapshot (`txn->Begin()`), an RAII `AnalyzeStatsScope` calls `StatsManager::BeginAnalyze(table_id)` (incrementing `active_analyzes`).
     - Inside `RecordCommittedTableMutations(tid, delta)`:
       1. Always increment `total_modifications += delta.total_modifications` (atomically).
       2. If `delta.commit_ts <= slot->last_analyzed_read_ts`: skip `net_row_delta` and `min/max_pk` (a delayed callback whose commit was already reflected in published `base->row_count` — zero double-counting!).
       3. Otherwise, apply `delta.net_row_delta` to `live_row_delta` and monotonically widen `live_min/max_pk_suffix`; AND if `slot->active_analyzes > 0`, append `{delta.commit_ts, delta.net_row_delta, delta.min_pk_prefix, delta.max_pk_prefix}` to `slot->pending_analyze_deltas` (capped at 4,096 entries with aggregate fallback).
     - When `ANALYZE` commits and calls `UpdateTableStats(tid, new_stats, analyzed_read_ts)`: under the table's shard lock, advance `slot->last_analyzed_read_ts = std::max(slot->last_analyzed_read_ts, analyzed_read_ts)`, recompute `slot->live_row_delta` and `slot->live_min/max_pk_suffix` strictly from entries in `pending_analyze_deltas` with **`entry.commit_ts > analyzed_read_ts`**, decrement `active_analyzes`, and clear `pending_analyze_deltas` when `active_analyzes == 0`! (On `ANALYZE` abort/error, `~AnalyzeStatsScope()` calls `AbortAnalyze(tid)` to decrement `active_analyzes` and clear `pending_analyze_deltas` strictly when `active_analyzes == 0`, without touching `live_row_delta`.)
     - Result: **100% exact across all 4 interleavings** (commits arriving before `BeginAnalyze`, paused `commit_ts <= analyzed_read_ts` callbacks arriving during OR after `ANALYZE`, and concurrent `commit_ts > analyzed_read_ts` commits arriving during OR after `ANALYZE`) without holding `TxnManager::publish_mu_`!
   - Expose `LiveTableStatsView { std::shared_ptr<const TableStats> base; int64_t live_row_delta = 0; std::optional<std::string> live_min_pk_key; std::optional<std::string> live_max_pk_key; }` (and `uint64_t EffectiveRowCount() const` = `max(0, base->row_count + live_row_delta)`), returned by `StatsManager::GetLiveTableStats(table_id)` / `CatalogView::GetLiveTableStats(table_id)`.
   - Notice: `GetTableStats(table_id)` returns the immutable `std::shared_ptr<const TableStats>` directly; `EstimateSeqScanRows()`, `EstimateColumnRangeSelectivity()`, and `PhysicalSeqScan` parallel gating (`seq_scan.cpp:867`) consult `LiveTableStatsView::EffectiveRowCount()` and `live_min/max_pk_key`, while `pg_class.reltuples` (`pg_catalog/live_tables.cpp:357`) continues exposing `base->row_count` (matching PostgreSQL `ANALYZE` semantics).

2. **Fixing Out-of-Bounds Histogram Selectivity (`src/optimizer/selectivity_scalar.cpp`)**:
   - In `EstimateColumnRangeSelectivity()` (`selectivity_scalar.cpp:710-760`):
     - Let `base_rows = max(1.0, stats.row_count)`, `eff_rows = max(base_rows, base_rows + max(0, live_row_delta))`, and `delta_frac = (eff_rows - base_rows) / eff_rows` (fraction of rows inserted strictly after last `ANALYZE`).
     - When a range query extends strictly beyond `bounds.back()` (e.g., `col > X` where `X >= bounds.back()`, or `col BETWEEN X AND Y` where `Y > bounds.back()`) — and symmetrically strictly below `bounds.front()`:
       1. If `col` is the leading PK column AND `live_max_pk_key > encoded_bounds.back()` (or `live_min_pk_key < encoded_bounds.front()`): linearly interpolate the tail fraction across `(encoded_bounds.back(), live_max_pk_key]` weighted by `max(delta_frac, 1.0 / rem_ndv)`!
       2. Even when `col` is a non-PK column (no live bound) or `live_row_delta > 0`: allocate an out-of-bounds tail probability using `delta_frac` (for open-ended `col > X` past `bounds.back()`: `max(delta_frac * 0.5, 1.0 / max(2.0, rem_ndv))`; for bounded `[X, Y]` past `bounds.back()`: `max(delta_frac * 0.25, 1.0 / max(2.0, rem_ndv))`), smoothly blending `hist_sel = hist_sel * (1.0 - delta_frac) + oob_sel` so **strictly post-`ANALYZE` monotonic ranges NEVER collapse to `0.0` selectivity**!
       3. When `live_row_delta <= 0` (table has not grown since `ANALYZE`) and query is strictly out-of-bounds: preserve a tiny non-zero floor (`min(0.001, 1.0 / max(100.0, base_rows))` so empty-range selectivity stays realistic without causing `0.0` division/underflow, while still allowing contradiction pruning for statically impossible `x < 5 AND x > 10`!).

### 2.3 Unified Single-Path SST Random Range Sampling in `StatsAnalyzer` (`src/storage/rocks_engine.{hpp,cpp}`, `src/storage/storage_access.hpp`, `src/execution/stats/stats_analyzer.{hpp,cpp}`)

1. **Storage Primitive (`StorageAccess::SampleTableKeyRanges` / `RocksEngine::SampleTableKeyRanges`)**:
   - Add to `src/storage/storage_access.hpp`:
     ```cpp
     struct TableSamplePlan {
       bool is_sampled = false;                  // false => exact single-range full scan
       uint64_t estimated_total_bytes = 0;
       uint64_t estimated_total_entries = 0;
       double estimated_sampling_fraction = 1.0; // fraction of keyspace bytes covered by `ranges`
       std::vector<std::pair<std::string, std::string>> ranges;  // disjoint ascending [start, end)
     };
     ```
   - Virtual methods on `StorageAccess` (implemented in `RocksEngine`):
     - `[[nodiscard]] virtual TableSamplePlan PlanTableSampleRanges(uint32_t storage_id, size_t target_buckets, uint64_t min_bytes_for_sampling) const;`
     - `[[nodiscard]] virtual uint64_t EstimateRangesApproximateBytes(std::span<const std::pair<std::string, std::string>> ranges) const;` (calls `impl_->db->GetApproximateSizes(cf_data, ..., INCLUDE_FILES | INCLUDE_MEMTABLES)` strictly scoped to each half-open `[start, end)` range — zero neighboring-table contamination and includes unflushed MemTables!).
     - **UDT User-Key Formatting for `GetApproximateSizes`**: Because `cf_data` uses `BytewiseComparatorWithU64Ts` (`ts_sz = 8`, timestamps sorted descending), `EstimateRangesApproximateBytes` appends `rocksdb::EncodeU64Ts(kMaxUdtTs)` to BOTH `start` (inclusive: first/newest version of `start`) and `end` (exclusive: immediately before the newest version of `end`) for every half-open `[start, end)` range! For an inclusive upper key `last_scanned_key`, the caller passes `last_scanned_key + '\0'` (or `EstimateRangesApproximateBytes` accepts an `inclusive_end` flag appending `rocksdb::EncodeU64Ts(0)` so all versions of `last_scanned_key` are included).
   - **Algorithm in `RocksEngine::PlanTableSampleRanges`**:
     1. Compute table-scoped `estimated_total_bytes = EstimateRangesApproximateBytes({{table_prefix, next_table_prefix}})` via `GetApproximateSizes(INCLUDE_FILES | INCLUDE_MEMTABLES)` (immune to shared multi-table SSTs!).
     2. If `estimated_total_bytes < min_bytes_for_sampling` (default `4 MiB`, configurable for deterministic unit tests) OR `target_buckets <= 1`: return `{ is_sampled = false, estimated_total_bytes, ranges = { {table_prefix, next_table_prefix} } }`.
     3. Collect SST interior boundary keys strictly inside `(table_prefix, next_table_prefix)` from `GetColumnFamilyMetaData(impl_->cf_data, &meta)` via `StripUdtTimestamp` + prefix filter.
     4. **L0 / Single-SST Interior Boundary Fallback**: If fewer than `2` distinct interior SST boundary keys exist (e.g., a multi-GB table sitting inside 1–2 overlapping L0 SSTs whose `[smallest, largest]` straddle `[table_prefix, next_table_prefix)`, or an unflushed MemTable >= `min_bytes_for_sampling`), probe `first_key` and `last_key` in `[table_prefix, next_table_prefix)` via two O(log N) seeks on `cf_data` (`kMaxUdtTs`) and recursively bisect `[first_key, last_key]` with a shared midpoint helper (`ComputeMidpointKey` placed in `src/storage/` — e.g. `KeyCodec::ComputeMidpointKey` — so BOTH `RocksEngine` and `src/execution/range_split_utils` share one implementation with zero layer-DAG violations, up to `target_buckets` disjoint sub-intervals)! Only if keys are unsplittable (`< 2` distinct keys) fall back to `{ is_sampled = false, ranges = {{table_prefix, next_table_prefix}} }`.
     5. Form elementary disjoint intervals from `[table_prefix, interior_0, ..., interior_m, next_table_prefix]`, weight each interval using `EstimateRangesApproximateBytes` (single batched RocksDB call!), deterministically select `K = min(target_buckets, non_empty_intervals)` byte-weighted disjoint `[lo_i, hi_i)` intervals (seeded by `storage_id ^ estimated_total_bytes`), and return `{ is_sampled = true, estimated_total_bytes, estimated_sampling_fraction, ranges }`.

2. **Single-Path `StatsAnalyzer::ScanAndSampleTable`**:
   - Calls `txn->storage_access()->PlanTableSampleRanges(read_sid, kAnalyzeSampleBuckets /*16*/, sampling_threshold_bytes)`.
   - Loops over `plan.ranges` using **ONE** unified scan-and-accumulate loop feeding the exact same `ColumnStatsAccumulator` and `RowReservoirEntry`:
     - When `!plan.is_sampled`: scans the single full range `[prefix, prefix_end)` with **100% exact row counts** (zero behavioral change for all small/medium tables and existing tests!).
     - When `plan.is_sampled`: caps each bucket at `max_rows_per_bucket = max(64, kAnalyzeSampleRows / plan.ranges.size())` (`~1,875` rows for 16 buckets), AND if a bucket hits `max_rows_per_bucket` before accumulating `kMinBucketScanRawBytes` (`64 KiB` raw key+value bytes, ensuring the scanned sub-interval crosses multiple 16 KiB compressed SST data blocks so RocksDB `ApproximateOffsetOf` does not collapse to `0`!), continues scanning that bucket until `bucket_raw_bytes >= 64 KiB` or `bucket_rows >= max_rows_per_bucket * 4` (`hard cap`) or bucket exhaustion!
     - Records each bucket's **actually scanned sub-interval**: `[lo_i, hi_i)` if exhausted, or `[lo_i, last_scanned_key]` (inclusive) if stopped early. After scanning, computes `sampled_approx_bytes = EstimateRangesApproximateBytes(actual_scanned_subranges)` so **both numerator (`estimated_total_bytes`) and denominator (`sampled_approx_bytes`) are in identical table-scoped RocksDB approximate-byte units**!
     - **Sub-Block Zero-Size Defense**: If `sampled_approx_bytes == 0` (e.g., extreme >20:1 Zstd compression where even `hard_cap` rows stay within one 16 KiB SST data block), fall back to `effective_sampled_bytes = std::min(estimated_total_bytes, std::max<uint64_t>(1, total_raw_scanned_bytes))` instead of dividing by `1`! Compute `scale_factor = std::clamp(static_cast<double>(estimated_total_bytes) / static_cast<double>(effective_sampled_bytes), 1.0, max_reasonable_scale)` (where `max_reasonable_scale = std::max(1.0, static_cast<double>(estimated_total_bytes) / std::max<double>(1.0, total_raw_scanned_bytes) * 16.0)` — preventing any `1e6` blowup!) and extrapolate `row_count = round(rows_scanned * scale_factor)`.
     - **Exact NDV Extrapolation Formula (PostgreSQL `analyze.c` / Haas-Stokes)**: Inside `ColumnStatsAccumulator` and `BuildMultiColNdistinct`, track per-value counts capped at `2` (`ankerl::unordered_dense::map<uint64_t, uint8_t>` capped at `kMaxExactNdvSamples`) to know exact sample distinct count $d$ and singleton count $f_1$ (values appearing exactly once in sample). When `sample.is_sampled == true`, compute:
       $$\hat{D} = \text{clamp}\!\left(\text{round}\!\left(\frac{n \cdot d}{n - f_1 + f_1 \cdot \frac{n}{N}}\right),\ d,\ N\right)$$
       where $n$ is non-NULL sample rows and $N = \max(n, \text{round}(n \cdot \text{scale\_factor}))$ is estimated non-NULL table rows (used consistently for both single-column NDV and `BuildMultiColNdistinct`). `null_frac`, `mcv[i].freq`, `histogram_bounds`, and `avg_width` are scale-invariant ratios/quantiles and require ZERO scaling changes!

---

## 3. Subsystem 2: True MVCC Catalog (`CatalogStore` Versioned Snapshot Ring) & Schema History Hygiene

### 3.1 Single-Path Incremental Versioned `CatalogSnapshot` History (`src/catalog/catalog_store.{hpp,cpp}`)

Replaces the global single-snapshot full-rebuild model with ONE unified MVCC snapshot path (zero parallel `cf_meta` disk-read cache!):

1. **Incremental Derived-Index Maintenance (`ApplyIncrementalMetaDelta`)**:
   - Instead of calling full-database `RebuildDerivedIndexes()` (rebuilding all 14 maps over every table, index, view, type, sequence, FK, and extended stat on every DDL commit), add `Status CatalogSnapshot::ApplyObjectDelta(char kind, uint32_t obj_id, const OldObj*, const NewObj*)`:
     - Copies the existing `CatalogSnapshot` map structures (shallow copying `std::shared_ptr<const TableCatalogEntry>` pointers — $O(T)$ pointer copies only, ZERO `TableCatalogEntry` deep copies!), removes old derived-index entries for `OldObj`, and inserts new derived-index entries for `NewObj` (`table_id_by_name`, `index_loc_by_name`, `reverse_fks_by_parent`, `ext_stat_loc_by_name`, `schema_id_by_name`, `view_id_by_name`, `type_id_by_name`, `seq_id_by_name`, `owned_seq_by_table_col`, `table_schema_epochs`, `view_schema_epochs`) in **$O(\text{affected object's indexes + FKs})$**!
     - **Commit-Time Cross-Namespace Uniqueness Parity**: Before inserting any newly created or renamed object's name(s), `ApplyObjectDelta` runs the **exact same cross-namespace collision checks** currently enforced by `RebuildDerivedIndexes()` (`claim_rel_name` across tables/views/sequences/indexes -> `42P07`, schema names -> `42P06`, types & extended stats -> `42710`), rejecting concurrent duplicate `CREATE`/`RENAME` DDLs cleanly even under `REPEATABLE READ`!
     - `RebuildDerivedIndexes()` is retained strictly for `CatalogStore::LoadFromDisk()` initial bootstrap (one-time startup load).
     - `BuildRyowSnapshot()` (for uncommitted in-txn DDL) reuses the EXACT SAME `ApplyIncrementalMetaDelta()` helper!

2. **MVCC Snapshot History Ring (`committed_history_`)**:
   - Replace bare `std::shared_ptr<const CatalogSnapshot> committed_snapshot_` with:
     ```cpp
     struct VersionedCatalogSnapshot {
       uint64_t commit_ts = 0;  // DDL commit timestamp establishing this snapshot (0 for boot snapshot)
       std::shared_ptr<const CatalogSnapshot> snapshot;
     };
     std::deque<VersionedCatalogSnapshot> committed_history_;  // sorted strictly ascending by commit_ts; back() is latest
     ```
   - **Startup (`LoadFromDisk`)**: initializes `committed_history_` with `{commit_ts = 0, initial_snap}`.
   - **DDL Commit (`ValidateStageAndCommitDdl`)**: under `unique_lock(snapshot_mu_)`, appends `{effective_commit_ts, next_snap}` to `committed_history_` and immediately prunes obsolete front entries while `committed_history_.size() > 1 && committed_history_[1].commit_ts <= safe_gc_ts` (where `safe_gc_ts` is supplied via a lightweight callback `oldest_active_read_ts_fn_` wired from `Database::Open` -> `TxnManager::OldestActiveReadTs()`, defaulting to `UINT64_MAX` when no older active txn exists so idle clusters keep strictly `1` snapshot in RAM!).
   - **Background GC Pruning (`CatalogStore::PruneSnapshotHistory(uint64_t safe_gc_ts)`)**: called from `Database::RunVacuumBody()` alongside `DeferredDropQueue::Reclaim(safe_gc_ts)` so old snapshots are reclaimed promptly once long OLAP transactions close, even without subsequent DDL!
   - **Unified MVCC Lookup (`VisibleAndCommittedSnapshots(const Transaction* viewer_txn)`)**:
     - Under `shared_lock(snapshot_mu_)`:
       - `latest = committed_history_.back().snapshot;`
       - If `viewer_txn == nullptr`: return `{latest, latest}`.
       - **Fast path (99.9% of queries)**: if `committed_history_.size() == 1 || viewer_txn->read_ts() >= committed_history_.back().commit_ts`: `base = latest` in **O(1)**!
       - **MVCC Historical Snapshot Path** (for `REPEATABLE READ` / `SERIALIZABLE` transactions whose `read_ts < committed_history_.back().commit_ts`): binary-search `committed_history_` for the newest entry with `entry.commit_ts <= viewer_txn->read_ts()` (`base`)!
         - *Exact MVCC Read vs. Write/DDL/MDL/PlanCache Contracts*:
           1. **Read-Only `SELECT`s (`PhysicalSeqScan` / `PhysicalIndexScan` / `PointExecutor`)**:
              - Resolve target tables/views from `visible` (`base` at `viewer_txn->read_ts()` + RYOW overlay), observing strictly pre-DDL columns, types, indexes, and constraints!
              - Because RocksDB UDT retains every `ts <= read_ts` row and index version intact (and `DeferredDropQueue` will not drop replaced index/storage ranges until `safe_gc_ts > read_ts`), `REPEATABLE READ` / `SERIALIZABLE` `SELECT` queries succeed cleanly with exact pre-DDL schema AND data across concurrent `ALTER TABLE` (`ADD/DROP COLUMN`, `ALTER COLUMN TYPE`, `ADD/DROP PK`), `CREATE/DROP INDEX`, `TRUNCATE`, and `DROP TABLE`!
              - `Catalog::CheckTableSnapshotCompatible(*table, *txn)` stays in place for defense-in-depth (passing naturally because `base`'s `table.min_compatible_read_ts <= read_ts`, while still rejecting synthetic/stale snapshots in unit tests). Update the 3 existing integration tests (`alter_truncate_ctas_fk_test.cpp`, `olap_rewrites_integration_test.cpp`, `constraint_rewrites_integration_test.cpp`) that previously asserted the single-snapshot `40001` workaround on `REPEATABLE READ` `SELECT` after `ALTER TABLE` to assert the stronger true-MVCC invariant (pre-DDL `SELECT` on pre-existing columns succeeds with pre-DDL schema & rows; `constraint_rewrites_integration_test.cpp` subtest `(d)` referencing newly added column `z` inside the pinned `REPEATABLE READ` session asserts `42703 UNDEFINED_COLUMN` because `z` did not exist at `read_ts`; and post-DDL `REPEATABLE READ` DML write raises `40001`)!
           2. **DML Writes, FKs & DDL Optimistic Concurrency (`CheckTableWriteCompatible` + `ValidateStageAndCommitDdl`)**:
              - Add `Status Catalog::CheckTableWriteCompatible(uint32_t table_id, const Transaction& txn) const`: for non-`READ_COMMITTED` transactions (`REPEATABLE READ` / `SERIALIZABLE`), compare `table_id` in `visible` (`base` at `read_ts`) against `latest` (`committed_history_.back()`): if `table_id` was dropped in `latest` OR `latest->table_schema_epochs[table_id] != visible->table_schema_epochs[table_id]` (catching **EVERY** post-snapshot DDL — `ALTER TABLE`, `CREATE/DROP INDEX`, `ADD CHECK/FK`, `SET NOT NULL`, `TRUNCATE`, `DROP TABLE`, `RENAME`!), immediately return `SqlState::SERIALIZATION_FAILURE (40001)`!
              - Call `CheckTableWriteCompatible()` on write targets in `PhysicalInsert`, `PhysicalUpdate`, `PhysicalDelete`, `PhysicalLockRows`, and on both parent & child tables in `FkEnforcer` (preventing DML bound against `visible` from missing newly created `0x02` indexes, `CHECK`s, `NOT NULL`s, or `FK`s!).
              - Inside `CatalogStore::ValidateStageAndCommitDdl`: for every `0x03` object (`table`, `schema`, `view`, `type`, `sequence`) mutated or deleted by a non-`READ_COMMITTED` DDL transaction, verify against `latest` that the object's version/epoch has NOT changed since `txn`'s base snapshot (`base_commit_ts`) — preventing concurrent `REPEATABLE READ` DDLs from silently overwriting each other's columns/indexes in `cf_meta`!
           3. **Shared `PlanCacheManager` & Per-Snapshot Epochs**:
              - Each `CatalogSnapshot` in `committed_history_` retains its own `ddl_epoch`, `schema_ddl_epoch`, `table_schema_epochs`, and `view_schema_epochs`. Add optional `const Transaction* viewer_txn = nullptr` to `Catalog::GetTableSchemaEpoch`, `GetViewSchemaEpoch`, `ddl_epoch`, `schema_ddl_epoch`, and add `bool Catalog::IsHistoricalSnapshot(const Transaction* viewer_txn) const` (`viewer_txn != nullptr && viewer_txn->read_ts() < latest_ddl_commit_ts`).
              - In `PlanCacheManager`: when `catalog.IsHistoricalSnapshot(txn)` is true (rare: only a `REPEATABLE READ` / `SERIALIZABLE` query running after concurrent DDL), bypass reading/writing the shared `PlanCacheState` and compile directly against `VisibleSnapshot(txn)` — zero cache ping-pong across sessions and zero multi-version `PlanCacheState` bloat!
           4. **MDL Locking Across Concurrent `RENAME` & `READ COMMITTED` Freshness Loop**:
              - In `TxnStatementScope` & `Session::AcquireStatementMdl`: preserve the existing `READ COMMITTED` ordering (acquire MDL BEFORE `BeginStatement()` so a statement blocked on MDL while DDL commits advances `read_ts_` past that DDL!), wrapped in a classic lock-and-recheck loop:
                - **Explicit `READ COMMITTED` Fresh Catalog Resolution**: Before `BeginStatement()` has refreshed `active_txn->read_ts_` (Case 2 `EXPLICIT_IN_TXN`), `active_txn->read_ts_` still holds the *previous* statement's timestamp! Therefore, for `READ COMMITTED` MDL target collection and `cached_stmt_mdl` dependency validation (`BuildMdlExecContext` + `Session::AcquireStatementMdl`), resolve against **`latest`** (`CommittedSnapshot` + `active_txn`'s RYOW overlay if `active_txn->HasMetaWrites()`, via `Catalog::LatestSnapshotWithRyow(active_txn)`) rather than `active_txn->read_ts_` — and pass that `MdlExecContext` explicitly into `Session::AcquireStatementMdl` instead of reading `active_txn_.get()`!
                - Snapshot `pre_mdl_ddl_epoch = catalog.ddl_epoch()`, collect & canonical-sort MDL targets, acquire MDLs, then call `BeginStatement()`. If `catalog.ddl_epoch() != pre_mdl_ddl_epoch` (a concurrent DDL committed while waiting for MDL — e.g. `RENAME TABLE`), roll back statement MDL locks to the statement's undo mark and re-run target collection + canonical lock + `BeginStatement()` (bounded retries, e.g. 8)!
              - In `MetadataLockPlanner::CollectMdlTargets` (strictly BEFORE `CanonicalizeMdlTargets` sorts the lock set!): when a historical `REPEATABLE READ` / `SERIALIZABLE` transaction resolves an existing table `(schema, name) -> table_id` in `visible` whose `(schema, name)` changed in `latest` (e.g., concurrent `RENAME t -> t2; CREATE TABLE t`), ALSO append `ACCESS_SHARE` MDL on `(latest_schema, latest_name)` looked up by immutable `table_id` in `latest` (if `table_id` still exists in `latest`) BEFORE `CanonicalizeMdlTargets` sorts and deduplicates the targets! This preserves strict canonical lock ordering (zero deadlocks!) while protecting `table_id` against concurrent `DROP TABLE t2`. (If `table_id` was already dropped in `latest`, `DeferredDropQueue` already pins its physical data until `safe_gc_ts > read_ts`.)

3. **Fixing `ryow_cache_` Leak & `schema_history` / `RefreshEvolutionLayouts()` Hygiene**:
   - **Exact `ryow_cache_` Eviction on Abort**: Add `void CatalogStore::OnTxnAborted(uint64_t txn_id)` (erasing `txn_id` under `ryow_cache_mu_`), wired via a lightweight `TxnManager::SetPostAbortCallback(...)` registered in `Database::Open()` (called strictly on `TxnManager::Abort()` and `~Transaction()` auto-abort when `HasMetaWrites()` was true — zero overhead on non-DDL transactions!).
   - **$O(V \times C)$ `RefreshEvolutionLayouts()` (`src/catalog/catalog_types.hpp`)**: Replace the nested `O(C^2)` inner loop scanning `hist.physical_col_ids` for each `col` with a single `ankerl::unordered_dense::map<uint32_t, uint32_t> col_id_to_phys_slot` built once per historical version ($O(V \times C)$ total!).
   - **Capping & Pruning `TableCatalogEntry::schema_history`**:
     - Keep `kMaxSchemaHistoryVersions = 256` (if a table ever exceeds `256` metadata-only `ADD/DROP COLUMN` evolutions without a rewrite, force a full-table rewrite on the 257th evolution so `schema_history` is strictly bounded!).
     - Note on pruning `schema_history`: unlike `storage_history` (where `TRUNCATE` replaces all rows on disk), historical rows encoded with an older `schema_version` remain on disk until rewritten even after `FullHistoryTsLow()` advances! Therefore `schema_history` entries are cleared strictly on full-table rewrite or `TRUNCATE TABLE` (where the new `storage_id` starts completely empty with zero old-version rows on disk — so `TruncateTableInTxn` safely clears `updated.schema_history.clear()` and refreshes `evolution_layouts`!).

---

## 4. Subsystem 3: Optimizer, Parallel Scan, AQE & Cancellation Reconciliation

### 4.1 Retire Parallelism-Blocking AQE-3 (`AdaptiveHashJoinSource`), Harden Zero-Copy AQE-2

- **Hard Deletion of AQE-3 (`AdaptiveHashJoinSource`)**:
  - Delete `AdaptiveHashJoinSource` from `src/execution/operators/join_operators.hpp` and `src/execution/operators/adaptive_join.cpp`.
  - Remove AQE-3 wrapping from `src/execution/pipeline_builder_joins.cpp` and remove AQE-3 helper gates (`ShouldPreserveParallelProbe`, `IsAdaptiveHashJoinEligible`, etc.) from `src/execution/aqe_safety_gates.{hpp,cpp}` (plus `Pipeline::ExecuteSingleSide` / `PreLoweredSide` helpers used exclusively by AQE-3).
  - Keep AQE-1 (`empty-build-skip` in `HashJoinProbeOp`), AQE-2 (`AdaptiveInljProbeOp`, upgraded to zero-copy `std::shared_ptr<const TableStats>` and `EffectiveRowCount()`), and AQE-4 (`dop-adjusted` in `ParallelGather`) clean and intact!
  - Update `tests/integration/aqe_psp_integration_test.cpp` and `tests/e2e/test_aqe_and_psp.py` to remove the retired `aqe=[build-probe-swap]` assertion and replace it with verification that (a) large `HashJoin` preserves native parallel build/probe execution and (b) online incremental stats select the optimal build side directly at compile time!

### 4.2 Optimizer & Cost-Model Fixes (`src/optimizer/`)

1. **`PhysicalSeqScan` `preserve_order` Parallel Cost Bug (`src/optimizer/cost_model_physical.cpp:663`)**:
   - Pass `const uint32_t eff_workers = scan.preserve_order ? 1u : ctx.config.max_parallel_workers;` to `EstimateAccessPathCost` and `EstimateSeqScanCost` (matching `PhysicalSeqScan::SupportsParallel()`).
2. **DPhyp `idx_e.parallel_eligible` Contradiction (`src/optimizer/join_order.cpp:1039`)**:
   - Replace hardcoded `idx_e.parallel_eligible = false` with `idx_e.parallel_eligible = (sat_mask == 0 && ctx.config.max_parallel_workers > 1 && cand_est.rows >= static_cast<double>(ctx.config.min_parallel_rows))` (matching `PhysicalIndexScan::SupportsParallel()` when `!preserve_order`).
3. **LSM Non-Covering Secondary Index Crossover Calibration (`src/optimizer/cost_model_logical.cpp` / `cost_model_physical.cpp`)**:
   - In `BuildIndexScanAccessPath()` for non-covering secondary index scans (`!spec.is_covering && spec.index.has_value()`): include secondary index key+PK entry width (`cf_index` scan bytes) alongside the primary-table point-lookup cost (`cf_data` random lookup), eliminating underestimation on wide secondary indexes vs `SeqScan`.
4. **`PartitionedTopN` Cost & Streaming Pre-Sorted Mode (`src/optimizer/physical_optimizer.cpp`, `src/optimizer/cost_model_physical.cpp`, `src/execution/operators/partitioned_topn.{hpp,cpp}`)**:
   - Note: `PhysicalOptimizer::LowerLogicalNode` already emits empty `PhysicalProperties{}` when `!partition_by.empty()`. Calibrate `EstimatePhysicalNode(PARTITIONED_TOP_N)` to include hash-partition map overhead + per-partition `K`-heap maintenance (`N * (hash_cost + log2(max(2, K)) * cpu_cmp_cost)`).
   - Add `bool input_presorted = false;` on `PhysicalPartitionedTopNNode` (single operator, zero synthetic `Window + Filter` reconstruction!). When `PhysicalOptimizer::LowerLogicalNode(PARTITIONED_TOP_N)` runs with `!partition_by.empty()`, compare:
     1. Hash-partitioned mode (`input_presorted = false`, empty child `PhysicalProperties{}`, unsorted output), vs.
     2. Streaming pre-sorted mode (`input_presorted = true`, child `OrderSpec` matching `(partition_by, order_by)`, O(1)-RAM per-partition streaming cost `N * cpu_cmp_cost`, **preserving `(partition_by, order_by)` output order** so an already-ordered `IndexScan` eliminates both the hash heap AND any enclosing `PhysicalSort`!),
     and pick the strictly cheaper plan! In `PartitionedTopNOp`, when `input_presorted == true`, track `(current_partition_key, prev_order_key, row_in_partition, rank_in_partition)` and emit rows with `rank <= limit_k` (`ROW_NUMBER`/`RANK`/`DENSE_RANK`) in O(1) memory!
5. **`PspDispatcher` `IN`-List & Trailing Composite Index Coverage (`src/optimizer/psp_dispatcher.cpp`)**:
   - Extend `ExtractCandidatesFromPredicate()` to recognize parameterized `IN ($1, ...)` / `= ANY($1)` equality candidates on skewed columns, AND allow trailing columns of a composite index (`idx.key_columns[pos]`) whenever all preceding prefix columns `0 .. pos - 1` have equality predicates in the same conjunction!
6. **Memoize `BoundSubqueryExpr` Physical Compilation (`src/optimizer/optimizer_context.hpp`, `src/optimizer/physical_expr_lowering.cpp`)**:
   - Place the per-compile memoization map inside `LowerBoundExprToPhysical` (strictly BEFORE allocating temporary `cloned_sub`!) on `OptimizerContext`, keyed by `SubqueryMemoKey { const BoundSelect* orig_subquery; std::vector<std::pair<uint64_t, uint32_t>> outer_slot_fingerprint; }` (where `outer_slot_fingerprint` is empty for uncorrelated subqueries `!sub.is_correlated`, and holds the resolved `(table_index << 32 | col_idx) -> physical_slot` pairs for correlated subqueries!). Competing join/filter candidates with identical outer-slot bindings reuse the already-compiled `std::shared_ptr<const PhysicalPlanNode>` in O(1); candidates with differing outer layouts miss cleanly and compile with exact slot bindings (zero dangling `cloned_sub` pointers and zero wrong-column reads!).

### 4.3 Execution, Parallel Scan & Cancellation Fixes (`src/execution/`, `src/storage/`, `src/txn/`)

1. **`RuntimeFilterState::FilterChunkComposite()` Zero-Allocation Fix (`src/execution/runtime_filter.cpp:1336-1345`)**:
   - Replace `std::vector<Vector> probe_vecs` (which allocated `k` throwaway `VectorBuffer`s per chunk!) with stack-allocated `std::array<const Vector*, 16>` (or small `std::vector<const Vector*>`) pointing directly at `&chunk.data(probe_col_indices[c])` and an overload `EncodeVectorTupleKey(std::span<const Vector* const>, uint32_t row, std::string* out)` — **zero heap allocations per chunk**!
2. **End-to-End `PhysicalIndexNestedLoopJoin` `rf_probes` Propagation & `BKA-INLJ` Preservation (`src/optimizer/runtime_filter_pushdown.cpp`, `src/execution/operators/index_nested_loop_join.cpp`, `src/execution/operators/index_scan.cpp`, `src/execution/operators/adaptive_join.cpp`, `src/execution/pipeline_builder_joins.cpp`)**:
   - In `TraceProbeColumnToScans` (`runtime_filter_pushdown.cpp`): handle `PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN` (tracing through both outer `children[0]` and inner `children[1]`) so Runtime Filters actually push onto INLJ inner scans!
   - Forward `inner_scan_node.rf_probes` into `PhysicalIndexNestedLoopJoin` -> its inner `PhysicalIndexScan` AND into `AdaptiveInljProbeOp` (for BOTH its INLJ branch and its fallback `PhysicalSeqScan` HashJoin branch!).
   - In `PhysicalIndexScan::BatchPointLookup`: extract a shared non-slicing helper `scan_detail::RunRuntimeFilterCascadeMask(const DataChunk& chunk, std::span<const ActiveRuntimeFilter> active_rfs, SelectionVector* out_sel, uint32_t* out_count)` (which `ApplyRuntimeFiltersToChunk` itself calls before `chunk->Slice(...)` — zero duplicated RF cascade code!). In `BatchPointLookup`, evaluate `active_rfs_` via `RunRuntimeFilterCascadeMask` WITHOUT slicing `out_inner_chunk` in-place, build a pass mask over `[0, inner_count)`, and remap `out_outer_to_inner_row[r] = -1` for any inner row that failed the runtime filter (keeping `out_outer_to_inner_row` indices 100% aligned with `out_inner_chunk` and `inner_filter_passed_`, while removing `!rf_probes_.empty()` from `IsSinglePointLookupSpec()` so **`BKA-INLJ` remains 100% enabled when `rf_probes` are attached**!).
3. **`DynamicRangeQueue` `splits_done` Reset & Skew-Resilient Midpoint Splitting (`src/execution/range_split_utils.{hpp,cpp}`, `src/execution/operators/seq_scan.cpp`)**:
   - In `DynamicRangeQueue::ClaimRange()`: reset `slots_[worker_id].splits_done.store(0, std::memory_order_relaxed)` every time a worker claims a new range from `pending_`!
   - In `ComputeMidpointKey(lo, hi)`: strictly preserve `TxnIterator`'s prefix-free `iterate_upper_bound` invariant (`mid` NEVER extends past `min(lo.size(), hi.size())`, and adjacent keys with integer gap `<= 1` still return `std::nullopt`). When `b - a == 1` and both `lo` and `hi` have bytes past `diff_idx`, use multi-byte big-endian arithmetic (`uint16_t` or `uint32_t` over `width = min(4, min_len - diff_idx)`) to compute `mid_val = lo_val + (hi_val - lo_val) / 2` whenever `hi_val - lo_val >= 2`, yielding balanced midpoints on big-endian `INT4`/`INT8` keys!
   - In `PhysicalSeqScan` Mode A setup: probe `first_key` and `last_key` using MVCC+RYOW-aware `txn_->ScanRangeNoSsi(narrowed_start, narrowed_end, FORWARD/BACKWARD, kOlapScanReadOptions)` (2 O(log N) seeks), and use `[first_key, last_key]` **strictly to compute balanced interior pre-split keys** while keeping the first morsel's lower bound at `narrowed_start` and the final morsel's exclusive upper bound at **`narrowed_end`** (zero dropped last row, zero dropped RYOW rows, zero prefix-free violations!).
4. **`RocksEngine::CollectTableSplitKeys` Byte-Weighted Sampling & Mode A/B Cliff Removal (`src/storage/rocks_engine.cpp`, `src/execution/operators/seq_scan.cpp`)**:
   - Weight SST intervals by `GetApproximateSizes(INCLUDE_FILES | INCLUDE_MEMTABLES)` (or `sst.size`) in `CollectTableSplitKeys()` so downsampled interior splits partition data evenly by byte volume rather than unweighted L0 file count.
   - In `PhysicalSeqScan::InitParallelScan()`: when `CollectTableSplitKeys()` returns empty (single-SST or large MemTable table) AND `estimated_rows >= std::max<uint64_t>(exec_ctx->config.min_parallel_rows, 8192)`, probe `first_key` / `last_key` via `txn_->ScanRangeNoSsi` and pre-split interior keys using `ComputeMidpointKey(first_key, last_key)` into `[narrowed_start, mid_1), ..., [mid_k, narrowed_end)` — eliminating the Mode A -> Mode B cliff on large single-SST/MemTable tables while keeping small MemTable scans on low-overhead Mode B!
5. **Closing Remaining `CheckCancelled()` Gaps**:
   - `src/execution/fk_enforcer.cpp`: check `exec_ctx_->CheckCancelled()` every 256 rows inside `FkEnforcer` parent/child scan and cascade loops!
   - `src/execution/operators/window_frame.cpp:818` (`WindowPageSegmentTree::Build`): pass `const ExecContext* exec_ctx` (or `SessionActivity*`) and check cancellation every 4,096 nodes during segment-tree construction!
   - `src/txn/txn_iterator.cpp`: check optional `SessionActivity*` / `CheckCancelled()` every 1,024 skipped versions/tombstones inside tombstone-heavy scan loops (accepting optional `const SessionActivity* activity = nullptr` on `ScanRange`/`ScanPrefix` or `TxnIterator::SetActivity()`, keeping `src/txn/` free of `execution/` deps!).

---

## 5. Verification Plan

1. **Build & Layer Hygiene**:
   - Zero warnings (`-Wall -Wextra -Wpedantic`) across `build`, `build-asan`, `build-tsan`.
   - `python3 scripts/check_layer_deps.py` passes (`0` SCCs, zero upward leaks, zero retired AQE-3 references).
2. **Targeted New & Updated Unit/Integration Tests**:
   - `stats_analyze_test` & `stats_cost_test`: zero-copy `shared_ptr<const TableStats>` pointer identity across repeated `GetTableStats()` calls, pre-encoded key parity, 64-shard mutation counter persistence across restart (`cf_sys["stats_mut:*"]`), online `live_row_delta` + `live_max_pk_key` updating on commit, out-of-bounds histogram selectivity non-zero estimation preventing catastrophic INLJ on freshly inserted monotonic rows, and unified SST random range sampling (`PlanTableSampleRanges` exact small-table path + multi-SST sampled path accuracy & bounded scanned rows).
   - `catalog_test` & `transactional_ddl_test`: true MVCC `CatalogStore` (`REPEATABLE READ` transaction pinned before `ALTER TABLE ADD COLUMN` / `CREATE VIEW` / `DROP TABLE` / `CREATE INDEX` observes strictly pre-DDL schema, while post-DDL `REPEATABLE READ` write raises `40001`), incremental derived-index parity vs full rebuild, `ryow_cache_` zero-leak on aborted DDL, `O(V*C)` `RefreshEvolutionLayouts` + `schema_history` cap/TRUNCATE clear, and GC pruning of `committed_history_`.
   - `optimizer_test`, `psp_plan_cache_test`, `aqe_psp_integration_test`, `native_parallel_exec_test`, `window_paged_spill_test`, `alter_truncate_ctas_fk_test`, `txn_mvcc_test`: `PhysicalSeqScan` `preserve_order` parallel cost parity, DPhyp `IndexScan` `parallel_eligible`, non-covering secondary index width calibration, `PartitionedTopN` order/cost checks, `PspDispatcher` `IN`-list & composite trailing column, `BoundSubqueryExpr` memoization hit count, zero-alloc `FilterChunkComposite`, INLJ `rf_probes` filtering, `DynamicRangeQueue` `splits_done` reset + `INT8` midpoint splitting + byte-weighted SST splits + single-SST Mode A, AQE-3 removal + parallel HashJoin preservation, and `CheckCancelled()` in `FkEnforcer`, `WindowPageSegmentTree::Build`, and tombstone-heavy `TxnIterator`.
3. **Full Regression & E2E Gate**:
   - Full non-E2E CTest on `build`, targeted Stage 8.5 suites on `build-asan` & `build-tsan`, and full E2E pytest (`.venv/bin/pytest tests/e2e/ -v`).
